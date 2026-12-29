// UE 5.6 Left-Handed Z-up Supernova Stage Preview Shaders
// Supports:
// - 2048x2048 Directional Sun Shadow Map (honoring StaticMeshComponent.CastShadow)
// - Procedural Sky & Atmospheric Fog
// - Standard GGX PBR + Tangent-Space Normal Maps + Emissive + Reflective Water + Alpha-Masked / Two-Sided
// - Native DecalActor Alpha-Blended Surface Projection + MD_DeferredDecal WorldGridMaterial Error Guard
// - Supernova M_ServiceParkTerrain (4-layer world-space XY + MF_Terrain4MatBlendVC BGRA sequential lerp
//   lerp(lerp(lerp(lerp(DetailColorMap, M1, R), M2, G), M3, B), M4, A) + MacroNormal + flat/missing layer warning)
// - Supernova M_AsphaltMaster_Adv (exact roughness remap + Base_Tint + UseWSPlanarUV)
// - Supernova MI_MunsterAsphalt1Side_ServicePark (exact UV0.U [0.18..0.25..0.45..1.00] asphalt -> gravel -> Material1 blend)
// - UE5 Backface Debug (magenta on single-sided backfaces) & World Normals
// - BakedData Physics Collision Wireframe + Route Centerline

struct CameraUniform {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,    // xyz = UE cm, w = aspect
    camera_fwd: vec4<f32>,    // xyz = unit forward, w = tan(fov_y * 0.5)
    camera_right: vec4<f32>,  // xyz = unit right, w = 0
    camera_up: vec4<f32>,     // xyz = unit up, w = 0
    sun_dir: vec4<f32>,       // xyz = unit direction toward sun, w = base_fog_density_per_m
    fog_params: vec4<f32>,    // x = fog_z_cm, y = fog_height_falloff_per_m, z = start_dist_m, w = max_opacity
    shadow_params: vec4<f32>, // x = inv_shadow_dim, y = normal_bias_cm, z = shadow_enabled, w = 0
    flags: vec4<u32>,         // x = render_mode (0=pbr, 1=backface, 2=normals), y = output_is_srgb
};

struct MaterialUniform {
    base_color_tint: vec4<f32>,
    emissive_color: vec4<f32>, // xyz = emissive tint/boost, w = has_emissive_tex
    pbr_params: vec4<f32>,     // x = roughness, y = metallic, z = normal_strength, w = 0
    flags: vec4<u32>,          // x = is_masked, y = is_two_sided, z = has_normal_map, w = surface_profile
};

struct LayeredMaterialUniform {
    base_tint: vec4<f32>,       // Base_Tint / Layer1Color
    secondary_tint: vec4<f32>,  // Layer2Color / Material1Tint
    albedo_controls: vec4<f32>, // [brightness_mul, contrast_pow, saturation, 0]
    layer2_controls: vec4<f32>, // [brightness_mul, contrast_pow, saturation, 0]
    layer_sizes: vec4<f32>,     // m per repeat for slots 0..3
    layer_nrm_str: vec4<f32>,   // normal intensity for slots 0..3
    blend_contrasts: vec4<f32>, // Material1..4BlendContrast
    noise_params: vec4<f32>,    // [BlendingNoiseContrast, BlendingNoiseMultiply, Tiling1, Tiling2]
    roughness_remap: vec4<f32>, // x = min, y = max, z = power, w = multiply
    macro_params: vec4<f32>,    // x = color_luminosity, y = fade_offset_cm, z = fade_length_cm, w = base_tiling
    flags: vec4<u32>,           // x = surface_profile, y = flat_mask, z = packed_bits, w = has_macro_col
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;
@group(0) @binding(1)
var shadow_map: texture_depth_2d;
@group(0) @binding(2)
var shadow_sampler: sampler_comparison;

// Standard material bind group (@group(1) for mesh_culled / two_sided / decal pipelines)
@group(1) @binding(0)
var<uniform> mat: MaterialUniform;
@group(1) @binding(1)
var mat_tex: texture_2d<f32>;
@group(1) @binding(2)
var mat_sampler: sampler;
@group(1) @binding(3)
var mat_normal_tex: texture_2d<f32>;
@group(1) @binding(4)
var mat_emissive_tex: texture_2d<f32>;

// Supernova layered material bind group (@group(1) for layered terrain & road pipelines)
@group(1) @binding(0)
var<uniform> lmat: LayeredMaterialUniform;
@group(1) @binding(1)
var lmat_sampler: sampler;
@group(1) @binding(2)
var l0_col_tex: texture_2d<f32>;
@group(1) @binding(3)
var l0_nrm_tex: texture_2d<f32>;
@group(1) @binding(4)
var l0_orm_tex: texture_2d<f32>;
@group(1) @binding(5)
var l1_col_tex: texture_2d<f32>;
@group(1) @binding(6)
var l1_nrm_tex: texture_2d<f32>;
@group(1) @binding(7)
var l1_orm_tex: texture_2d<f32>;
@group(1) @binding(8)
var l2_col_tex: texture_2d<f32>;
@group(1) @binding(9)
var l2_nrm_tex: texture_2d<f32>;
@group(1) @binding(10)
var l2_orm_tex: texture_2d<f32>;
@group(1) @binding(11)
var l3_col_tex: texture_2d<f32>;
@group(1) @binding(12)
var l3_nrm_tex: texture_2d<f32>;
@group(1) @binding(13)
var l3_orm_tex: texture_2d<f32>;
@group(1) @binding(14)
var macro_col_tex: texture_2d<f32>;
@group(1) @binding(15)
var macro_nrm_tex: texture_2d<f32>;

// ---------------------------------------------------------------------------
// Color, Atmosphere, Lighting & Shadow Helpers
// ---------------------------------------------------------------------------

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = clamped * 12.92;
    let high = 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, clamped <= vec3<f32>(0.0031308));
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn finalize_output_alpha(linear_rgb: vec3<f32>, alpha: f32) -> vec4<f32> {
    if (cam.flags.y == 0u) {
        return vec4<f32>(linear_to_srgb(linear_rgb), alpha);
    }
    return vec4<f32>(clamp(linear_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}

fn finalize_output(linear_rgb: vec3<f32>) -> vec4<f32> {
    return finalize_output_alpha(linear_rgb, 1.0);
}

fn eval_sky(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let sun = normalize(cam.sun_dir.xyz);
    let elev = clamp(d.z, -1.0, 1.0);

    let horizon = vec3<f32>(0.58, 0.72, 0.88);
    let zenith = vec3<f32>(0.11, 0.28, 0.62);
    let ground = vec3<f32>(0.14, 0.15, 0.13);

    var sky = select(
        mix(horizon, ground, clamp(-elev * 3.0, 0.0, 1.0)),
        mix(horizon, zenith, pow(clamp(elev, 0.0, 1.0), 0.55)),
        elev >= 0.0,
    );

    let sun_dot = max(dot(d, sun), 0.0);
    let halo = pow(sun_dot, 16.0) * 0.25;
    let disc = smoothstep(0.9985, 0.9996, sun_dot) * 2.4;
    sky += vec3<f32>(1.0, 0.92, 0.76) * (halo + disc);
    return sky;
}

fn sample_sun_shadow(world_pos: vec3<f32>, geom_n: vec3<f32>) -> f32 {
    let sun_dir = normalize(cam.sun_dir.xyz);
    let ndl = max(dot(geom_n, sun_dir), 0.0);
    let slope_bias = (1.0 - ndl) * 4.5 + cam.shadow_params.y;
    let biased_pos = world_pos + geom_n * slope_bias + sun_dir * 2.5;
    let light_clip = cam.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / max(light_clip.w, 1e-5);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z - 0.00035;

    let inv_dim = cam.shadow_params.x;
    let clamped_uv = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
    let clamped_z = clamp(depth, 0.0, 1.0);

    var sum = 0.0;
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(-inv_dim, -inv_dim), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(0.0, -inv_dim), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(inv_dim, -inv_dim), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(-inv_dim, 0.0), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv, clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(inv_dim, 0.0), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(-inv_dim, inv_dim), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(0.0, inv_dim), clamped_z);
    sum += textureSampleCompare(shadow_map, shadow_sampler, clamped_uv + vec2<f32>(inv_dim, inv_dim), clamped_z);
    let pcf = sum * (1.0 / 9.0);

    let in_bounds = uv.x > 0.01 && uv.x < 0.99 && uv.y > 0.01 && uv.y < 0.99 && depth > 0.0 && depth < 1.0;
    let enabled = cam.shadow_params.z > 0.5;
    return select(1.0, pcf, in_bounds && enabled);
}

fn eval_pbr_lit(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32,
    shadow: f32,
    emissive: vec3<f32>,
    mode: u32,
) -> vec3<f32> {
    let sun_dir = normalize(cam.sun_dir.xyz);
    let view_dir = normalize(cam.camera_pos.xyz - world_pos);
    let half_vec = normalize(sun_dir + view_dir);

    let ndl = max(dot(n, sun_dir), 0.0);
    let ndv = max(dot(n, view_dir), 0.001);
    let ndh = max(dot(n, half_vec), 0.0);
    let hdv = max(dot(half_vec, view_dir), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - hdv, 5.0);
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (3.14159265 * denom * denom + 1e-5);
    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k);
    let g_l = ndl / (ndl * (1.0 - k) + k);
    let spec = (d_ggx * g_v * g_l * fresnel) / max(4.0 * ndv * ndl, 0.001);

    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let sun_color = vec3<f32>(2.45, 2.30, 2.05);
    let direct = (kd * albedo / 3.14159265 + spec) * sun_color * ndl * shadow;

    // Hemisphere sky/ground ambient (UE5 Z-up)
    let hemi = n.z * 0.5 + 0.5;
    let sky_amb = vec3<f32>(0.34, 0.46, 0.68);
    let ground_amb = vec3<f32>(0.20, 0.19, 0.16);
    let ambient = mix(ground_amb, sky_amb, hemi) * albedo * ao * (1.0 - 0.5 * metallic);

    var color = direct + ambient + emissive;

    // UE 5.6 ExponentialHeightFog vertical line integral (catches misplaced HeightFog.Z fog soup!)
    let dist_m = max(length(world_pos - cam.camera_pos.xyz) * 0.01 - cam.fog_params.z, 0.0);
    let base_density = cam.sun_dir.w;
    let fog_z_m = cam.fog_params.x * 0.01;
    let falloff = max(cam.fog_params.y, 0.0001);
    let h0 = cam.camera_pos.z * 0.01 - fog_z_m;
    let h1 = world_pos.z * 0.01 - fog_z_m;
    let a_fog = clamp(falloff * h0, -5.0, 20.0);
    let b_fog = clamp(falloff * h1, -5.0, 20.0);
    let d_fog = b_fog - a_fog;
    let avg_exp = select(
        exp(-0.5 * (a_fog + b_fog)),
        (exp(-a_fog) - exp(-b_fog)) / d_fog,
        abs(d_fog) > 0.01,
    );
    let tau = max(base_density * avg_exp * dist_m, 0.0);
    let fog_factor = 1.0 - exp(-tau);
    let fog_strength = select(
        min(fog_factor, cam.fog_params.w),
        min(fog_factor * 0.25, 0.35),
        mode == 1u,
    );
    let fog_color = vec3<f32>(0.62, 0.72, 0.84);
    color = mix(color, fog_color, clamp(fog_strength, 0.0, 0.95));
    return aces_tonemap(color);
}

// ---------------------------------------------------------------------------
// 1. Procedural Sky Fullscreen Triangle
// ---------------------------------------------------------------------------

struct SkyOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = positions[vid];
    var out: SkyOut;
    out.clip_pos = vec4<f32>(p.x, p.y, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let aspect = cam.camera_pos.w;
    let tan_half_fov = cam.camera_fwd.w;
    let ray_dir = normalize(
        cam.camera_fwd.xyz
            + cam.camera_right.xyz * (in.ndc.x * aspect * tan_half_fov)
            + cam.camera_up.xyz * (in.ndc.y * tan_half_fov)
    );
    let sky_lin = aces_tonemap(eval_sky(ray_dir));
    return finalize_output(sky_lin);
}

// ---------------------------------------------------------------------------
// 2. Shared Instanced Mesh Vertex Input & Shadow Depth Pass
// ---------------------------------------------------------------------------

struct MeshVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) vcolor: vec4<f32>,
};

struct InstanceIn {
    @location(5) model_c0: vec4<f32>,
    @location(6) model_c1: vec4<f32>,
    @location(7) model_c2: vec4<f32>,
    @location(8) model_c3: vec4<f32>,
};

struct MeshOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) vcolor: vec4<f32>,
};

@vertex
fn vs_shadow(v: MeshVertexIn, inst: InstanceIn) -> @builtin(position) vec4<f32> {
    let model = mat4x4<f32>(inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3);
    let world_pos4 = model * vec4<f32>(v.position, 1.0);
    return cam.light_view_proj * world_pos4;
}

@vertex
fn vs_mesh(v: MeshVertexIn, inst: InstanceIn) -> MeshOut {
    let model = mat4x4<f32>(inst.model_c0, inst.model_c1, inst.model_c2, inst.model_c3);
    let world_pos4 = model * vec4<f32>(v.position, 1.0);
    let rot_scale = mat3x3<f32>(inst.model_c0.xyz, inst.model_c1.xyz, inst.model_c2.xyz);

    let c0 = cross(rot_scale[1], rot_scale[2]);
    let c1 = cross(rot_scale[2], rot_scale[0]);
    let c2 = cross(rot_scale[0], rot_scale[1]);
    let det = dot(rot_scale[0], c0);
    let normal_mat = mat3x3<f32>(c0, c1, c2);
    let raw_n = select(rot_scale * v.normal, normal_mat * v.normal, abs(det) > 1e-12);
    let det_sign = select(1.0, -1.0, det < 0.0);
    let world_n = normalize(raw_n * det_sign);

    let raw_t = rot_scale * v.tangent.xyz;
    let world_t = select(vec3<f32>(1.0, 0.0, 0.0), normalize(raw_t), dot(raw_t, raw_t) > 1e-12);

    var out: MeshOut;
    out.clip_pos = cam.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_n;
    out.world_tangent = vec4<f32>(world_t, v.tangent.w * det_sign);
    out.uv = v.uv;
    out.vcolor = v.vcolor;
    return out;
}

fn perturb_normal_xy(
    base_n: vec3<f32>,
    world_tangent: vec4<f32>,
    n_xy: vec2<f32>,
) -> vec3<f32> {
    let n_z = sqrt(max(1.0 - clamp(dot(n_xy, n_xy), 0.0, 0.999), 0.001));
    let t_raw = world_tangent.xyz - base_n * dot(world_tangent.xyz, base_n);
    let t_len2 = dot(t_raw, t_raw);
    if (t_len2 < 1e-6) {
        return base_n;
    }
    let t = t_raw * inverseSqrt(t_len2);
    let b = cross(base_n, t) * world_tangent.w;
    return normalize(t * n_xy.x + b * n_xy.y + base_n * n_z);
}

fn perturb_world_xy_normal(base_n: vec3<f32>, n_xy: vec2<f32>) -> vec3<f32> {
    let n_z = sqrt(max(1.0 - clamp(dot(n_xy, n_xy), 0.0, 0.999), 0.001));
    let t_raw = vec3<f32>(1.0, 0.0, 0.0) - base_n * base_n.x;
    let t = select(vec3<f32>(1.0, 0.0, 0.0), normalize(t_raw), dot(t_raw, t_raw) > 1e-6);
    let b = normalize(cross(base_n, t));
    return normalize(t * n_xy.x + b * n_xy.y + base_n * n_z);
}

// ---------------------------------------------------------------------------
// 3. Standard Props, Masked Fences, Water, Projected Decals & DeferredDecal Guard
// ---------------------------------------------------------------------------

@fragment
fn fs_mesh(in: MeshOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // Sample all textures + shadow map unconditionally in uniform control flow before discard.
    let tex_sample = textureSample(mat_tex, mat_sampler, in.uv);
    let normal_sample = textureSample(mat_normal_tex, mat_sampler, in.uv);
    let emissive_sample = textureSample(mat_emissive_tex, mat_sampler, in.uv);
    let geom_n = normalize(in.world_normal);
    let shadow = sample_sun_shadow(in.world_pos, geom_n);

    let mode = cam.flags.x;
    let is_masked = mat.flags.x != 0u;
    let is_two_sided = mat.flags.y != 0u;
    let has_normal_map = mat.flags.z != 0u;
    let surface_profile = mat.flags.w;
    let is_water = surface_profile == 1u;
    let is_decal = surface_profile == 6u;

    if (is_masked && tex_sample.a < 0.45) {
        discard;
    }
    if (is_decal && tex_sample.a < 0.04) {
        discard;
    }

    let facing_n = select(-geom_n, geom_n, is_front);
    let n_xy = (normal_sample.xy * 2.0 - vec2<f32>(1.0)) * mat.pbr_params.z;
    var n = select(facing_n, perturb_normal_xy(facing_n, in.world_tangent, n_xy), has_normal_map);
    if (is_water) {
        let wp = in.world_pos.xy * 0.015;
        let rx = sin(wp.x * 1.9 + wp.y * 0.7) * 0.03 + cos(wp.x * 4.3 - wp.y * 3.1) * 0.015;
        let ry = cos(wp.y * 2.1 - wp.x * 0.9) * 0.03 + sin(wp.y * 4.7 + wp.x * 2.6) * 0.015;
        n = normalize(n + vec3<f32>(rx, ry, 0.0));
    }

    if (mode == 2u) {
        let mapped = n * 0.5 + vec3<f32>(0.5);
        let alpha = select(1.0, tex_sample.a, is_decal);
        return finalize_output_alpha(mapped, alpha);
    }

    if (mode == 1u && !is_front && !is_two_sided) {
        let view_dir = normalize(cam.camera_pos.xyz - in.world_pos);
        let shade = 0.55 + 0.45 * abs(dot(geom_n, view_dir));
        let magenta = vec3<f32>(1.0, 0.04, 0.85) * shade;
        return finalize_output(magenta);
    }

    let albedo = tex_sample.rgb * mat.base_color_tint.rgb;
    if (is_water) {
        let sun_dir = normalize(cam.sun_dir.xyz);
        let view_dir = normalize(cam.camera_pos.xyz - in.world_pos);
        let half_vec = normalize(sun_dir + view_dir);
        let ndl = max(dot(n, sun_dir), 0.0);
        let ndv = max(dot(n, view_dir), 0.001);
        let ndh = max(dot(n, half_vec), 0.0);
        let refl_dir = reflect(-view_dir, n);
        let sky_refl = eval_sky(refl_dir);
        let water_fresnel = 0.04 + 0.96 * pow(clamp(1.0 - ndv, 0.0, 1.0), 4.0);
        let water_body = albedo * (0.28 + 0.42 * ndl * shadow);
        let sun_glint = pow(ndh, 180.0) * vec3<f32>(2.4, 2.2, 1.9) * ndl * shadow;
        let color = mix(water_body, sky_refl * 0.95, clamp(water_fresnel * 1.15, 0.12, 0.92)) + sun_glint;
        return finalize_output(aces_tonemap(color));
    }

    let roughness = clamp(mat.pbr_params.x, 0.08, 0.98);
    let metallic = clamp(mat.pbr_params.y, 0.0, 1.0);
    let emissive = emissive_sample.rgb * mat.emissive_color.rgb;
    let mapped = eval_pbr_lit(in.world_pos, n, albedo, roughness, metallic, 1.0, shadow, emissive, mode);
    let out_alpha = select(1.0, clamp(tex_sample.a * mat.base_color_tint.a, 0.0, 1.0), is_decal);
    return finalize_output_alpha(mapped, out_alpha);
}

// ---------------------------------------------------------------------------
// 4. Supernova Layered Shader (M_ServiceParkTerrain, M_AsphaltMaster_Adv, RoadSideTrim)
// ---------------------------------------------------------------------------

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let d = dot(q, q + vec2<f32>(45.32));
    return fract(d * (q.x + q.y));
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn eval_blending_noise_centered(world_xy_cm: vec2<f32>, noise_params: vec4<f32>) -> f32 {
    let n1 = value_noise_2d(world_xy_cm * noise_params.z);
    let n2 = value_noise_2d(world_xy_cm * noise_params.w);
    let raw = n1 * 0.65 + n2 * 0.35;
    let contrasted = clamp((raw - 0.5) * noise_params.x + 0.5, 0.0, 1.0);
    return (contrasted - 0.5) * noise_params.y;
}

fn apply_blend_contrast(w: f32, noise_centered: f32, contrast: f32) -> f32 {
    if (w <= 0.001) {
        return 0.0;
    }
    if (w >= 0.999) {
        return 1.0;
    }
    let edge_mask = 4.0 * w * (1.0 - w);
    let x = clamp(w + noise_centered * edge_mask * 0.35, 0.0001, 0.9999);
    let p = clamp(0.65 + contrast * 1.25, 0.6, 5.0);
    let a = pow(x, p);
    let b = pow(1.0 - x, p);
    return a / max(a + b, 1e-5);
}

fn apply_albedo_controls(col: vec3<f32>, ctrl: vec4<f32>) -> vec3<f32> {
    let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sat = mix(vec3<f32>(luma), col, clamp(ctrl.z, 0.0, 2.5));
    let con = pow(max(sat, vec3<f32>(0.0001)), vec3<f32>(clamp(ctrl.y, 0.2, 3.0)));
    return max(con * clamp(ctrl.x, 0.05, 4.0), vec3<f32>(0.0));
}

fn flag_flat_layer(col: vec3<f32>, world_xy_m: vec2<f32>, flagged: bool) -> vec3<f32> {
    if (!flagged) {
        return col;
    }
    let stripe = step(0.5, fract((world_xy_m.x + world_xy_m.y) * 1.5));
    let warn = mix(vec3<f32>(1.0, 0.12, 0.72), vec3<f32>(1.0, 0.65, 0.04), stripe);
    return mix(col, warn, 0.55);
}

@fragment
fn fs_layered(in: MeshOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    let mode = cam.flags.x;
    let profile = lmat.flags.x;
    let flat_mask = lmat.flags.y;
    let packed_bits = lmat.flags.z;
    let use_ws_planar = (packed_bits & 1u) != 0u;
    let is_gravel_layered = (packed_bits & 2u) != 0u;
    let has_layer1_tex = (packed_bits & 4u) != 0u;
    let has_macro_col = lmat.flags.w != 0u;

    let world_xy_m = in.world_pos.xy * 0.01;
    let is_terrain = profile == 4u;

    // Layer 0 UV: world_xy_m / Material1Size on terrain; world planar or mesh UV on asphalt/gravel road.
    let uv0 = select(
        select(in.uv * lmat.macro_params.w, world_xy_m * (0.25 * lmat.macro_params.w), use_ws_planar),
        world_xy_m / max(lmat.layer_sizes.x, 0.1),
        is_terrain,
    );
    let uv1 = select(
        select(world_xy_m / max(lmat.layer_sizes.y, 0.1), in.uv * lmat.macro_params.w, is_gravel_layered),
        world_xy_m / max(lmat.layer_sizes.y, 0.1),
        is_terrain,
    );
    let uv2 = world_xy_m / max(lmat.layer_sizes.z, 0.1);
    let uv3 = world_xy_m / max(lmat.layer_sizes.w, 0.1);

    // Sample all layered textures + shadow map unconditionally in uniform control flow.
    let c0_raw = textureSample(l0_col_tex, lmat_sampler, uv0).rgb;
    let n0_raw = textureSample(l0_nrm_tex, lmat_sampler, uv0).xy;
    let o0_raw = textureSample(l0_orm_tex, lmat_sampler, uv0).rgb;

    let c1_raw = textureSample(l1_col_tex, lmat_sampler, uv1).rgb;
    let n1_raw = textureSample(l1_nrm_tex, lmat_sampler, uv1).xy;
    let o1_raw = textureSample(l1_orm_tex, lmat_sampler, uv1).rgb;

    let c2_raw = textureSample(l2_col_tex, lmat_sampler, uv2).rgb;
    let n2_raw = textureSample(l2_nrm_tex, lmat_sampler, uv2).xy;
    let o2_raw = textureSample(l2_orm_tex, lmat_sampler, uv2).rgb;

    let c3_raw = textureSample(l3_col_tex, lmat_sampler, uv3).rgb;
    let n3_raw = textureSample(l3_nrm_tex, lmat_sampler, uv3).xy;
    let o3_raw = textureSample(l3_orm_tex, lmat_sampler, uv3).rgb;

    let macro_col = textureSample(macro_col_tex, lmat_sampler, in.uv).rgb;
    let macro_nrm = textureSample(macro_nrm_tex, lmat_sampler, in.uv).xy;

    let geom_n = normalize(in.world_normal);
    let shadow = sample_sun_shadow(in.world_pos, geom_n);

    if (mode == 1u && !is_front) {
        let view_dir = normalize(cam.camera_pos.xyz - in.world_pos);
        let shade = 0.55 + 0.45 * abs(dot(geom_n, view_dir));
        return finalize_output(vec3<f32>(1.0, 0.04, 0.85) * shade);
    }

    let facing_n = select(-geom_n, geom_n, is_front);
    var albedo = c0_raw;
    var n = facing_n;
    var roughness = 0.82;
    var metallic = 0.0;
    var ao = 1.0;

    if (is_terrain) {
        let c0_ctrl = apply_albedo_controls(c0_raw, lmat.albedo_controls) * lmat.secondary_tint.rgb;
        let c0 = flag_flat_layer(c0_ctrl, world_xy_m, (flat_mask & 1u) != 0u);
        let c1 = flag_flat_layer(c1_raw, world_xy_m, (flat_mask & 2u) != 0u);
        let c2 = flag_flat_layer(c2_raw, world_xy_m, (flat_mask & 4u) != 0u);
        let c3 = flag_flat_layer(c3_raw, world_xy_m, (flat_mask & 8u) != 0u);

        let noise_c = eval_blending_noise_centered(in.world_pos.xy, lmat.noise_params);
        let vc = in.vcolor;
        let w_r = apply_blend_contrast(vc.r, noise_c, lmat.blend_contrasts.x);
        let w_g = apply_blend_contrast(vc.g, noise_c, lmat.blend_contrasts.y);
        let w_b = apply_blend_contrast(vc.b, noise_c, lmat.blend_contrasts.z);
        let w_a = apply_blend_contrast(vc.a, noise_c, lmat.blend_contrasts.w);

        // Exact UE 5.6 MF_Terrain4MatBlendVC formula verified in #218 & #229:
        // Base = DetailColorMap, then R -> M1, G -> M2, B -> M3, A -> M4 with Material1..4BlendContrast & BlendingNoise!
        let base_macro = select(c0, macro_col, has_macro_col);
        var layer_col = mix(base_macro, c0, w_r);
        layer_col = mix(layer_col, c1, w_g);
        layer_col = mix(layer_col, c2, w_b);
        layer_col = mix(layer_col, c3, w_a);

        // Distance macro fade (Fade Offset -> Fade Offset + Fade Lenght) + Color_Luminosity
        let dist_cm = length(in.world_pos - cam.camera_pos.xyz);
        let far_fade = clamp(
            (dist_cm - lmat.macro_params.y) / max(lmat.macro_params.z, 100.0),
            0.0,
            1.0,
        );
        let blended_col = select(layer_col, mix(layer_col, macro_col, far_fade), has_macro_col);
        albedo = blended_col * lmat.macro_params.x;

        let n0_xy = (n0_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.x;
        let n1_xy = (n1_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.y;
        let n2_xy = (n2_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.z;
        let n3_xy = (n3_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.w;
        let macro_n_xy = (macro_nrm * 2.0 - vec2<f32>(1.0));
        var n_xy = mix(macro_n_xy, n0_xy, w_r);
        n_xy = mix(n_xy, n1_xy, w_g);
        n_xy = mix(n_xy, n2_xy, w_b);
        n_xy = mix(n_xy, n3_xy, w_a);
        n_xy = mix(n_xy + macro_n_xy * 0.35, macro_n_xy, far_fade);
        n = perturb_world_xy_normal(facing_n, n_xy);

        var orm = mix(vec3<f32>(1.0, 0.88, 0.0), o0_raw, w_r);
        orm = mix(orm, o1_raw, w_g);
        orm = mix(orm, o2_raw, w_b);
        orm = mix(orm, o3_raw, w_a);
        ao = clamp(orm.r, 0.35, 1.0);
        roughness = clamp(orm.g, 0.25, 0.98);
        metallic = clamp(orm.b, 0.0, 0.3);
    } else if (is_gravel_layered) {
        // M_RoadSurface_Layered (MI_WalesS4HafrenSouthGravelRoad1 / MI_WalesServiceParkGravelRoad)
        // + 2-tier Gravel RoadSide (MI_WalesServiceParkRoadside)
        let l1_col = apply_albedo_controls(c0_raw, lmat.albedo_controls) * lmat.base_tint.rgb;
        let l1_n_xy = (n0_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.x;
        let raw_g = clamp(o0_raw.g, 0.0, 1.0);
        let l1_rough = clamp(mix(lmat.roughness_remap.x, lmat.roughness_remap.y, raw_g), 0.04, 0.98);
        let l1_ao = clamp(o0_raw.r, 0.35, 1.0);

        let l2_col = apply_albedo_controls(c1_raw, lmat.layer2_controls) * lmat.secondary_tint.rgb;
        let l2_n_xy = (n1_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.y;
        let l2_rough = clamp(o1_raw.g, 0.25, 0.98);
        let l2_ao = clamp(o1_raw.r, 0.35, 1.0);

        let track_noise = value_noise_2d(world_xy_m * 0.45);
        let l2_blend = select(0.0, clamp(in.vcolor.g * 0.65 + track_noise * 0.20, 0.0, 0.42), has_layer1_tex);
        let road_col = mix(l1_col, l2_col, l2_blend);
        let road_n_xy = mix(l1_n_xy, l2_n_xy, l2_blend);
        let road_rough = mix(l1_rough, l2_rough, l2_blend);
        let road_ao = mix(l1_ao, l2_ao, l2_blend);

        if (profile == 3u) {
            // 2-tier MI_WalesServiceParkRoadside: UV0.U [0.0..1.0] blends gravel road -> Layer2 shoulder -> Material1 terrain
            let u = clamp(in.uv.x, 0.0, 1.0);
            let ragged = (value_noise_2d(world_xy_m * 1.8) - 0.5) * 0.08;
            let road_w = 1.0 - smoothstep(0.15, 0.45, u + ragged);
            let shoulder_w = 1.0 - smoothstep(0.40, 0.85, u + ragged * 1.2);

            let ext_n_xy = (n2_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.z;
            let edge_col = mix(c2_raw, l2_col, shoulder_w);
            let edge_n_xy = mix(ext_n_xy, l2_n_xy, shoulder_w);
            let edge_rough = mix(clamp(o2_raw.g, 0.25, 0.98), l2_rough, shoulder_w);
            let edge_ao = mix(clamp(o2_raw.r, 0.35, 1.0), l2_ao, shoulder_w);

            albedo = mix(edge_col, road_col, road_w);
            n = perturb_world_xy_normal(facing_n, mix(edge_n_xy, road_n_xy, road_w));
            roughness = mix(edge_rough, road_rough, road_w);
            ao = mix(edge_ao, road_ao, road_w);
        } else {
            albedo = road_col;
            n = perturb_normal_xy(facing_n, in.world_tangent, road_n_xy);
            roughness = road_rough;
            ao = road_ao;
        }
    } else {
        // M_AsphaltMaster_Adv (RoadBaseAsphalt = 2u) & MI_MunsterAsphalt1Side_ServicePark (RoadSideTrim = 3u)
        let asphalt_col = c0_raw * lmat.base_tint.rgb;
        let asphalt_n_xy = (n0_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.x;
        let raw_g = clamp(o0_raw.g, 0.0, 1.0);
        let remapped_r = mix(
            lmat.roughness_remap.x,
            lmat.roughness_remap.y,
            pow(max(raw_g, 0.0001), lmat.roughness_remap.z),
        ) * lmat.roughness_remap.w;
        let asphalt_rough = clamp(remapped_r, 0.04, 0.98);
        let asphalt_ao = clamp(o0_raw.r, 0.35, 1.0);

        if (profile == 3u) {
            // Exact T_AlsaceAsphalt1FlatGravel1_TRIM UV0.U blend verified in #218:
            // U in [0.00..0.18]: 100% pure asphalt
            // U in [0.18..0.25]: ragged asphalt edge -> Trim_Tex gravel
            // U in [0.25..0.45]: Trim_Tex gravel -> Material1 external terrain
            // U in [0.45..1.00]: 100% Material1 external terrain (matched to M_ServiceParkTerrain Material1!)
            let u = clamp(in.uv.x, 0.0, 1.0);
            let ragged = sin(world_xy_m.x * 2.3 + world_xy_m.y * 1.9) * 0.015
                + cos(world_xy_m.x * 5.7 - world_xy_m.y * 4.1) * 0.010;
            let asphalt_w = 1.0 - smoothstep(0.18, 0.25, u + ragged);
            let trim_w = 1.0 - smoothstep(0.25, 0.45, u + ragged * 1.4);

            let ext_col = apply_albedo_controls(c2_raw, lmat.albedo_controls) * lmat.secondary_tint.rgb;
            let trim_n_xy = (n1_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.y;
            let ext_n_xy = (n2_raw * 2.0 - vec2<f32>(1.0)) * lmat.layer_nrm_str.z;

            let edge_col = mix(ext_col, c1_raw, trim_w);
            let edge_n_xy = mix(ext_n_xy, trim_n_xy, trim_w);
            let edge_rough = mix(clamp(o2_raw.g, 0.25, 0.98), clamp(o1_raw.g, 0.25, 0.98), trim_w);
            let edge_ao = mix(clamp(o2_raw.r, 0.35, 1.0), clamp(o1_raw.r, 0.35, 1.0), trim_w);

            albedo = mix(edge_col, asphalt_col, asphalt_w);
            let final_n_xy = mix(edge_n_xy, asphalt_n_xy, asphalt_w);
            n = perturb_world_xy_normal(facing_n, final_n_xy);
            roughness = mix(edge_rough, asphalt_rough, asphalt_w);
            ao = mix(edge_ao, asphalt_ao, asphalt_w);
        } else {
            albedo = asphalt_col;
            n = select(
                perturb_normal_xy(facing_n, in.world_tangent, asphalt_n_xy),
                perturb_world_xy_normal(facing_n, asphalt_n_xy),
                use_ws_planar,
            );
            roughness = asphalt_rough;
            ao = asphalt_ao;
        }
    }

    if (mode == 2u) {
        return finalize_output(n * 0.5 + vec3<f32>(0.5));
    }

    let mapped = eval_pbr_lit(in.world_pos, n, albedo, roughness, metallic, ao, shadow, vec3<f32>(0.0), mode);
    return finalize_output(mapped);
}

// ---------------------------------------------------------------------------
// 5. Physics Collision Wireframe & Route Centerline Overlay Shader
// ---------------------------------------------------------------------------

struct WireIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec3<f32>,
};

struct WireOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec3<f32>,
};

@vertex
fn vs_wire(v: WireIn) -> WireOut {
    var out: WireOut;
    var clip = cam.view_proj * vec4<f32>(v.position, 1.0);
    clip.z += 0.00018 * clip.w;
    out.clip_pos = clip;
    out.color = v.color;
    return out;
}

@fragment
fn fs_wire(in: WireOut) -> @location(0) vec4<f32> {
    return finalize_output(in.color);
}
