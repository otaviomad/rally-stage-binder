//! UE 5.6-accurate `wgpu` Supernova split-screen renderer:
//! - `2048×2048` directional sun shadow map honoring `StaticMeshComponent.CastShadow`
//! - `FrontFace::Ccw` + `CullMode::Back` opaque, `CullMode::None` masked/two-sided, alpha-blended `DecalActor`s
//! - Supernova layered shaders (`M_ServiceParkTerrain`, `M_AsphaltMaster_Adv`, `MI_MunsterAsphalt1Side_ServicePark`)
//! - Shared GPU `TextureView` deduplication across 1,000+ terrain tiles
//! - Reversed-Z main depth buffer + `BakedData` physics wireframe overlay.

use crate::camera::Camera;
use crate::cli::RenderMode;
use crate::materials::{DecodedImage, MaterialData, SurfaceBlend, SurfaceProfile};
use crate::scene::{HeightFogInfo, MeshVertex, StageScene, WireVertex};
use crate::supernova::LayeredMaterialData;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const SHADER_SOURCE: &str = include_str!("shader.wgsl");
const DIVIDER_WIDTH_PX: u32 = 2;
const SHADOW_MAP_DIM: u32 = 2048;

const CAMERA_UNIFORM_BYTES: usize = 256;
const MATERIAL_UNIFORM_BYTES: usize = 64;
const LAYERED_UNIFORM_BYTES: usize = 176;

/// Split-screen or single-viewport layout rectangles in pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewportRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl ViewportRect {
    pub fn aspect(self) -> f32 {
        (self.width.max(1) as f32) / (self.height.max(1) as f32)
    }
}

/// Compute left and optional right viewport rectangles with a crisp 2px vertical divider.
pub fn compute_split_viewports(
    total_width: u32,
    total_height: u32,
    has_right: bool,
) -> (ViewportRect, Option<ViewportRect>) {
    let w = total_width.max(1);
    let h = total_height.max(1);
    if !has_right || w <= DIVIDER_WIDTH_PX + 2 {
        return (
            ViewportRect {
                x: 0,
                y: 0,
                width: w,
                height: h,
            },
            None,
        );
    }
    let left_w = (w - DIVIDER_WIDTH_PX) / 2;
    let right_x = left_w + DIVIDER_WIDTH_PX;
    let right_w = w - right_x;
    (
        ViewportRect {
            x: 0,
            y: 0,
            width: left_w,
            height: h,
        },
        Some(ViewportRect {
            x: right_x,
            y: 0,
            width: right_w,
            height: h,
        }),
    )
}

/// Create a headless `wgpu` device and queue (preferring high-performance hardware adapter).
pub fn create_headless_device() -> Result<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .context("Failed to find a compatible GPU adapter for headless rendering")?;

    let info = adapter.get_info();
    eprintln!(
        "[stage-preview] GPU adapter: {} ({:?})",
        info.name, info.backend
    );

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("stage-preview-headless-device"),
        required_features: wgpu::Features::empty(),
        required_limits: adapter.limits(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .context("Failed to create wgpu Device")?;

    Ok((device, queue))
}

struct GpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
}

struct GpuMaterial {
    bind_group: wgpu::BindGroup,
    blend: SurfaceBlend,
    surface_profile: SurfaceProfile,
}

struct GpuDrawGroup {
    mesh_idx: usize,
    first_index: u32,
    index_count: u32,
    material_idx: usize,
    cast_shadow: bool,
    instance_buf: wgpu::Buffer,
    instance_count: u32,
}

/// GPU-resident uploaded buffers and textures for one loaded [`StageScene`].
pub struct GpuScene {
    pub label: String,
    height_fog: HeightFogInfo,
    meshes: Vec<GpuMesh>,
    materials: Vec<GpuMaterial>,
    opaque_groups: Vec<GpuDrawGroup>,
    layered_groups: Vec<GpuDrawGroup>,
    decal_groups: Vec<GpuDrawGroup>,
    two_sided_groups: Vec<GpuDrawGroup>,
    physics_buf: Option<wgpu::Buffer>,
    physics_vertex_count: u32,
}

/// Per-frame GPU target & command context passed to [`StageRenderer::render_frame`].
pub struct RenderFrameTarget<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    pub view: &'a wgpu::TextureView,
}

/// Per-frame rendering options passed to [`StageRenderer::render_frame`].
#[derive(Debug, Clone, Copy)]
pub struct RenderFrameParams {
    pub width: u32,
    pub height: u32,
    pub camera: Camera,
    pub right_camera_offset_cm: glam::Vec3,
    pub mode: RenderMode,
    pub physics_overlay: bool,
}

/// Core `wgpu` UE 5.6 Supernova renderer owning pipelines, shadow map, samplers, and depth buffer.
pub struct StageRenderer {
    target_format: wgpu::TextureFormat,
    output_is_srgb: bool,
    material_bgl: wgpu::BindGroupLayout,
    layered_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    flat_normal_view: wgpu::TextureView,
    white_1x1_view: wgpu::TextureView,
    default_orm_view: wgpu::TextureView,
    shadow_view: wgpu::TextureView,
    shadow_pipeline: wgpu::RenderPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    mesh_culled_pipeline: wgpu::RenderPipeline,
    mesh_two_sided_pipeline: wgpu::RenderPipeline,
    decal_pipeline: wgpu::RenderPipeline,
    layered_culled_pipeline: wgpu::RenderPipeline,
    layered_two_sided_pipeline: wgpu::RenderPipeline,
    wire_pipeline: wgpu::RenderPipeline,
    left_cam_buf: wgpu::Buffer,
    left_cam_bg: wgpu::BindGroup,
    left_shadow_bg: wgpu::BindGroup,
    right_cam_buf: wgpu::Buffer,
    right_cam_bg: wgpu::BindGroup,
    right_shadow_bg: wgpu::BindGroup,
    depth_size: (u32, u32),
    depth_view: wgpu::TextureView,
}

impl StageRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage-preview-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });

        let camera_bgl = create_camera_bgl(device);
        let shadow_cam_bgl = create_shadow_cam_bgl(device);
        let material_bgl = create_material_bgl(device);
        let layered_bgl = create_layered_bgl(device);

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow-pipeline-layout"),
            bind_group_layouts: &[Some(&shadow_cam_bgl)],
            immediate_size: 0,
        });
        let sky_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky-pipeline-layout"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });
        let mesh_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mesh-pipeline-layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&material_bgl)],
            immediate_size: 0,
        });
        let layered_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layered-pipeline-layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&layered_bgl)],
            immediate_size: 0,
        });
        let wire_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("wire-pipeline-layout"),
            bind_group_layouts: &[Some(&camera_bgl)],
            immediate_size: 0,
        });

        let shadow_pipeline = create_shadow_pipeline(device, &shadow_layout, &shader);
        let sky_pipeline = create_sky_pipeline(device, &sky_layout, &shader, target_format);
        let (mesh_culled_pipeline, mesh_two_sided_pipeline, decal_pipeline) =
            create_standard_mesh_pipelines(device, &mesh_layout, &shader, target_format);
        let (layered_culled_pipeline, layered_two_sided_pipeline) =
            create_layered_mesh_pipelines(device, &layered_layout, &shader, target_format);
        let wire_pipeline = create_wire_pipeline(device, &wire_layout, &shader, target_format);

        let (sampler, shadow_sampler) = create_samplers(device);
        let flat_normal_view = create_flat_normal_view(device, queue);
        let white_1x1_view = create_white_1x1_view(device, queue);
        let default_orm_view = create_default_orm_view(device, queue);
        let shadow_view = create_shadow_depth_view(device, SHADOW_MAP_DIM);

        let (left_cam_buf, left_cam_bg, left_shadow_bg) = create_camera_uniforms(
            device,
            &camera_bgl,
            &shadow_cam_bgl,
            &shadow_view,
            &shadow_sampler,
            "left-cam",
        );
        let (right_cam_buf, right_cam_bg, right_shadow_bg) = create_camera_uniforms(
            device,
            &camera_bgl,
            &shadow_cam_bgl,
            &shadow_view,
            &shadow_sampler,
            "right-cam",
        );

        let depth_w = width.max(1);
        let depth_h = height.max(1);
        let depth_view = create_depth_view(device, depth_w, depth_h);

        Self {
            target_format,
            output_is_srgb: target_format.is_srgb(),
            material_bgl,
            layered_bgl,
            sampler,
            flat_normal_view,
            white_1x1_view,
            default_orm_view,
            shadow_view,
            shadow_pipeline,
            sky_pipeline,
            mesh_culled_pipeline,
            mesh_two_sided_pipeline,
            decal_pipeline,
            layered_culled_pipeline,
            layered_two_sided_pipeline,
            wire_pipeline,
            left_cam_buf,
            left_cam_bg,
            left_shadow_bg,
            right_cam_buf,
            right_cam_bg,
            right_shadow_bg,
            depth_size: (depth_w, depth_h),
            depth_view,
        }
    }

    pub const fn target_format(&self) -> wgpu::TextureFormat {
        self.target_format
    }

    /// Upload a CPU [`StageScene`] to GPU vertex/index/instance buffers and deduplicated textures.
    pub fn upload_scene(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &StageScene,
    ) -> GpuScene {
        let meshes = scene
            .meshes
            .iter()
            .map(|m| GpuMesh {
                vertex_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&m.name),
                    contents: bytemuck::cast_slice(&m.vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                }),
                index_buf: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&m.name),
                    contents: bytemuck::cast_slice(&m.indices),
                    usage: wgpu::BufferUsages::INDEX,
                }),
            })
            .collect();

        let mut shared_tex_cache: HashMap<(usize, bool), wgpu::TextureView> = HashMap::new();
        let materials: Vec<GpuMaterial> = scene
            .materials
            .iter()
            .map(|mat| {
                if let Some(ref layered) = mat.layered {
                    self.upload_layered_material(device, queue, mat, layered, &mut shared_tex_cache)
                } else {
                    self.upload_standard_material(device, queue, mat)
                }
            })
            .collect();

        let mut opaque_groups = Vec::new();
        let mut layered_groups = Vec::new();
        let mut decal_groups = Vec::new();
        let mut two_sided_groups = Vec::new();

        for g in &scene.draw_groups {
            let (Some(mesh), Some(mat)) =
                (scene.meshes.get(g.mesh_idx), materials.get(g.material_idx))
            else {
                continue;
            };
            let Some(sec) = mesh.sections.get(g.section_idx) else {
                continue;
            };
            if g.instances.is_empty() || sec.index_count == 0 {
                continue;
            }
            let instance_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mesh-instances"),
                contents: bytemuck::cast_slice(&g.instances),
                usage: wgpu::BufferUsages::VERTEX,
            });
            let gpu_group = GpuDrawGroup {
                mesh_idx: g.mesh_idx,
                first_index: sec.first_index,
                index_count: sec.index_count,
                material_idx: g.material_idx,
                cast_shadow: g.cast_shadow,
                instance_buf,
                instance_count: g.instances.len() as u32,
            };
            if mat.surface_profile.is_layered() {
                layered_groups.push(gpu_group);
            } else if mat.surface_profile == SurfaceProfile::ProjectedDecal {
                decal_groups.push(gpu_group);
            } else if mat.blend.is_two_sided() {
                two_sided_groups.push(gpu_group);
            } else {
                opaque_groups.push(gpu_group);
            }
        }

        let (physics_buf, physics_vertex_count) = if scene.physics_lines.len() >= 2 {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("physics-wireframe"),
                contents: bytemuck::cast_slice(&scene.physics_lines),
                usage: wgpu::BufferUsages::VERTEX,
            });
            (Some(buf), scene.physics_lines.len() as u32)
        } else {
            (None, 0)
        };

        GpuScene {
            label: scene.label.clone(),
            height_fog: scene.height_fog,
            meshes,
            materials,
            opaque_groups,
            layered_groups,
            decal_groups,
            two_sided_groups,
            physics_buf,
            physics_vertex_count,
        }
    }

    fn upload_standard_material(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mat: &MaterialData,
    ) -> GpuMaterial {
        let diff_format = if mat.is_srgb {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let diff_view = upload_rgba_texture(
            device,
            queue,
            &mat.key,
            mat.width,
            mat.height,
            diff_format,
            &mat.diffuse_rgba,
        );

        let owned_normal_view = mat.normal_rgba.as_deref().map(|bytes| {
            upload_rgba_texture(
                device,
                queue,
                &format!("{}_N", mat.key),
                mat.normal_width,
                mat.normal_height,
                wgpu::TextureFormat::Rgba8Unorm,
                bytes,
            )
        });
        let normal_view = owned_normal_view.as_ref().unwrap_or(&self.flat_normal_view);

        let owned_emissive_view = mat.emissive_rgba.as_deref().map(|bytes| {
            upload_rgba_texture(
                device,
                queue,
                &format!("{}_EMI", mat.key),
                mat.emissive_width,
                mat.emissive_height,
                wgpu::TextureFormat::Rgba8UnormSrgb,
                bytes,
            )
        });
        let emissive_view = owned_emissive_view.as_ref().unwrap_or(&self.white_1x1_view);

        let mat_bytes = pack_material_uniform(mat);
        let mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&mat.key),
            contents: &mat_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&mat.key),
            layout: &self.material_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: mat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&diff_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(normal_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(emissive_view),
                },
            ],
        });

        GpuMaterial {
            bind_group,
            blend: mat.blend,
            surface_profile: mat.surface_profile,
        }
    }

    fn upload_layered_material(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mat: &MaterialData,
        layered: &LayeredMaterialData,
        cache: &mut HashMap<(usize, bool), wgpu::TextureView>,
    ) -> GpuMaterial {
        let mut get_or_upload = |img_opt: Option<&Arc<DecodedImage>>, is_srgb: bool| {
            img_opt.map(|arc| {
                let key = (Arc::as_ptr(arc) as usize, is_srgb);
                cache
                    .entry(key)
                    .or_insert_with(|| {
                        let fmt = if is_srgb {
                            wgpu::TextureFormat::Rgba8UnormSrgb
                        } else {
                            wgpu::TextureFormat::Rgba8Unorm
                        };
                        upload_rgba_texture(
                            device,
                            queue,
                            "layered-shared-tex",
                            arc.width,
                            arc.height,
                            fmt,
                            &arc.rgba,
                        )
                    })
                    .clone()
            })
        };

        let mut layer_views: Vec<(
            Option<wgpu::TextureView>,
            Option<wgpu::TextureView>,
            Option<wgpu::TextureView>,
        )> = Vec::with_capacity(4);
        for layer in &layered.layers {
            layer_views.push((
                get_or_upload(layer.color.as_ref(), true),
                get_or_upload(layer.normal.as_ref(), false),
                get_or_upload(layer.packed_orm.as_ref(), false),
            ));
        }
        let macro_col_v = get_or_upload(layered.macro_color.as_ref(), true);
        let macro_nrm_v = get_or_upload(layered.macro_normal.as_ref(), false);

        let u_bytes = pack_layered_uniform(mat, layered);
        let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(&mat.key),
            contents: &u_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let col_ref = |i: usize| layer_views[i].0.as_ref().unwrap_or(&self.white_1x1_view);
        let nrm_ref = |i: usize| layer_views[i].1.as_ref().unwrap_or(&self.flat_normal_view);
        let orm_ref = |i: usize| layer_views[i].2.as_ref().unwrap_or(&self.default_orm_view);
        let views: [&wgpu::TextureView; 14] = [
            col_ref(0),
            nrm_ref(0),
            orm_ref(0),
            col_ref(1),
            nrm_ref(1),
            orm_ref(1),
            col_ref(2),
            nrm_ref(2),
            orm_ref(2),
            col_ref(3),
            nrm_ref(3),
            orm_ref(3),
            macro_col_v.as_ref().unwrap_or(&self.white_1x1_view),
            macro_nrm_v.as_ref().unwrap_or(&self.flat_normal_view),
        ];
        let bind_group = build_layered_bind_group(
            device,
            &self.layered_bgl,
            &mat.key,
            &u_buf,
            &self.sampler,
            &views,
        );

        GpuMaterial {
            bind_group,
            blend: mat.blend,
            surface_profile: mat.surface_profile,
        }
    }

    /// Resize the internal depth texture if the render target dimensions changed.
    pub fn ensure_depth_size(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.depth_size != (w, h) {
            self.depth_view = create_depth_view(device, w, h);
            self.depth_size = (w, h);
        }
    }

    /// Encode a complete frame (single-viewport or synced split-screen with independent sun shadows).
    pub fn render_frame(
        &mut self,
        target: &mut RenderFrameTarget<'_>,
        params: RenderFrameParams,
        left: &GpuScene,
        right: Option<&GpuScene>,
    ) {
        let w = params.width.max(1);
        let h = params.height.max(1);
        self.ensure_depth_size(target.device, w, h);

        let (left_vp, right_vp) = compute_split_viewports(w, h, right.is_some());

        let left_bytes = pack_camera_uniform(
            &params.camera,
            left_vp.aspect(),
            params.mode,
            self.output_is_srgb,
            left.height_fog,
        );
        target
            .queue
            .write_buffer(&self.left_cam_buf, 0, &left_bytes);
        if let (Some(rvp), Some(rscene)) = (right_vp, right) {
            let mut right_cam = params.camera;
            right_cam.position_cm += params.right_camera_offset_cm;
            let right_bytes = pack_camera_uniform(
                &right_cam,
                rvp.aspect(),
                params.mode,
                self.output_is_srgb,
                rscene.height_fog,
            );
            target
                .queue
                .write_buffer(&self.right_cam_buf, 0, &right_bytes);
        }

        // Left viewport: 2048x2048 directional sun shadow pass -> color pass (clears full target + divider)
        self.render_shadow_pass(target.encoder, &self.left_shadow_bg, left);
        self.render_color_pass(
            target,
            ColorPassArgs {
                vp: left_vp,
                cam_bg: &self.left_cam_bg,
                scene: left,
                mode: params.mode,
                physics_overlay: params.physics_overlay,
                clear_color: true,
            },
        );

        // Right viewport (reuses the single 2048x2048 shadow map cleanly on its own pass)
        if let (Some(rvp), Some(rscene)) = (right_vp, right) {
            self.render_shadow_pass(target.encoder, &self.right_shadow_bg, rscene);
            self.render_color_pass(
                target,
                ColorPassArgs {
                    vp: rvp,
                    cam_bg: &self.right_cam_bg,
                    scene: rscene,
                    mode: params.mode,
                    physics_overlay: params.physics_overlay,
                    clear_color: false,
                },
            );
        }
    }

    fn render_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        shadow_cam_bg: &wgpu::BindGroup,
        scene: &GpuScene,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("sun-shadow-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.shadow_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.shadow_pipeline);
        pass.set_bind_group(0, shadow_cam_bg, &[]);
        draw_shadow_groups(&mut pass, scene, &scene.opaque_groups);
        draw_shadow_groups(&mut pass, scene, &scene.layered_groups);
        draw_shadow_groups(&mut pass, scene, &scene.two_sided_groups);
    }

    fn render_color_pass(&self, target: &mut RenderFrameTarget<'_>, args: ColorPassArgs<'_>) {
        let ColorPassArgs {
            vp,
            cam_bg,
            scene,
            mode,
            physics_overlay,
            clear_color,
        } = args;
        let color_load = if clear_color {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: 0.04,
                g: 0.05,
                b: 0.07,
                a: 1.0,
            })
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = target
            .encoder
            .begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("stage-preview-color-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: color_load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

        pass.set_viewport(
            vp.x as f32,
            vp.y as f32,
            vp.width as f32,
            vp.height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(vp.x, vp.y, vp.width, vp.height);

        // 1. Sky backdrop
        pass.set_pipeline(&self.sky_pipeline);
        pass.set_bind_group(0, cam_bg, &[]);
        pass.draw(0..3, 0..1);

        // 2a. Supernova layered geometry (M_ServiceParkTerrain, RoadBaseAsphalt, RoadSideTrim)
        if !scene.layered_groups.is_empty() {
            let layered_pipe = match mode {
                RenderMode::Backface => &self.layered_two_sided_pipeline,
                RenderMode::Pbr | RenderMode::Normals => &self.layered_culled_pipeline,
            };
            pass.set_pipeline(layered_pipe);
            pass.set_bind_group(0, cam_bg, &[]);
            draw_mesh_groups(&mut pass, scene, &scene.layered_groups);
        }

        // 2b. Opaque single-sided props & meshes
        if !scene.opaque_groups.is_empty() {
            let opaque_pipe = match mode {
                RenderMode::Backface => &self.mesh_two_sided_pipeline,
                RenderMode::Pbr | RenderMode::Normals => &self.mesh_culled_pipeline,
            };
            pass.set_pipeline(opaque_pipe);
            pass.set_bind_group(0, cam_bg, &[]);
            draw_mesh_groups(&mut pass, scene, &scene.opaque_groups);
        }

        // 2c. Alpha-masked & two-sided props (chain-link fences, flags, water, grass tufts)
        if !scene.two_sided_groups.is_empty() {
            pass.set_pipeline(&self.mesh_two_sided_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            draw_mesh_groups(&mut pass, scene, &scene.two_sided_groups);
        }

        // 2d. Native DecalActor projected alpha-blended overlays
        if !scene.decal_groups.is_empty() {
            pass.set_pipeline(&self.decal_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            draw_mesh_groups(&mut pass, scene, &scene.decal_groups);
        }

        // 3. Optional BakedData physics collision wireframe + route centerline
        if physics_overlay
            && scene.physics_vertex_count >= 2
            && let Some(ref wire_buf) = scene.physics_buf
        {
            pass.set_pipeline(&self.wire_pipeline);
            pass.set_bind_group(0, cam_bg, &[]);
            pass.set_vertex_buffer(0, wire_buf.slice(..));
            pass.draw(0..scene.physics_vertex_count, 0..1);
        }
    }
}

fn draw_shadow_groups(pass: &mut wgpu::RenderPass<'_>, scene: &GpuScene, groups: &[GpuDrawGroup]) {
    for group in groups {
        if !group.cast_shadow {
            continue;
        }
        let Some(mesh) = scene.meshes.get(group.mesh_idx) else {
            continue;
        };
        pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, group.instance_buf.slice(..));
        pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(
            group.first_index..group.first_index + group.index_count,
            0,
            0..group.instance_count,
        );
    }
}

fn draw_mesh_groups(pass: &mut wgpu::RenderPass<'_>, scene: &GpuScene, groups: &[GpuDrawGroup]) {
    for group in groups {
        let (Some(mesh), Some(mat)) = (
            scene.meshes.get(group.mesh_idx),
            scene.materials.get(group.material_idx),
        ) else {
            continue;
        };
        pass.set_bind_group(1, &mat.bind_group, &[]);
        pass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
        pass.set_vertex_buffer(1, group.instance_buf.slice(..));
        pass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(
            group.first_index..group.first_index + group.index_count,
            0,
            0..group.instance_count,
        );
    }
}

fn upload_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    rgba: &[u8],
) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: width.max(1),
        height: height.max(1),
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width.max(1) * 4),
            rows_per_image: Some(height.max(1)),
        },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_flat_normal_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    upload_rgba_texture(
        device,
        queue,
        "flat-normal-1x1",
        1,
        1,
        wgpu::TextureFormat::Rgba8Unorm,
        &[128, 128, 255, 255],
    )
}

fn create_white_1x1_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    upload_rgba_texture(
        device,
        queue,
        "white-1x1",
        1,
        1,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        &[255, 255, 255, 255],
    )
}

fn create_default_orm_view(device: &wgpu::Device, queue: &wgpu::Queue) -> wgpu::TextureView {
    upload_rgba_texture(
        device,
        queue,
        "default-orm-1x1",
        1,
        1,
        wgpu::TextureFormat::Rgba8Unorm,
        &[255, 210, 0, 255],
    )
}

// ---------------------------------------------------------------------------
// Pipeline & Uniform Builders
// ---------------------------------------------------------------------------

fn pack_camera_uniform(
    cam: &Camera,
    aspect: f32,
    mode: RenderMode,
    output_is_srgb: bool,
    fog: HeightFogInfo,
) -> [u8; CAMERA_UNIFORM_BYTES] {
    let vp = cam.view_proj_matrix(aspect).to_cols_array();
    let sun = glam::Vec3::new(0.42, -0.52, 0.74).normalize();
    let (light_vp_mat, _half_ext) = cam.sun_shadow_view_proj(sun, SHADOW_MAP_DIM);
    let light_vp = light_vp_mat.to_cols_array();
    let fwd = cam.forward();
    let right = cam.right();
    let up = cam.up();
    let tan_half_fov = (0.5 * cam.fov_y_deg.to_radians()).tan();
    // UE 5.6 ExponentialHeightFog FogDensity (e.g. 0.00216) scales by 0.1/m before vertical falloff.
    let fog_density_per_m = fog.fog_density * 0.1;
    let shadow_enabled = if mode == RenderMode::Pbr { 1.0 } else { 0.0 };

    let mut out = [0u8; CAMERA_UNIFORM_BYTES];
    let mut off = 0usize;
    let mut push = |bytes: [u8; 4]| {
        out[off..off + 4].copy_from_slice(&bytes);
        off += 4;
    };

    for v in vp {
        push(v.to_le_bytes());
    }
    for v in light_vp {
        push(v.to_le_bytes());
    }
    for v in [
        cam.position_cm.x,
        cam.position_cm.y,
        cam.position_cm.z,
        aspect,
    ] {
        push(v.to_le_bytes());
    }
    for v in [fwd.x, fwd.y, fwd.z, tan_half_fov] {
        push(v.to_le_bytes());
    }
    for v in [right.x, right.y, right.z, 0.0] {
        push(v.to_le_bytes());
    }
    for v in [up.x, up.y, up.z, 0.0] {
        push(v.to_le_bytes());
    }
    for v in [sun.x, sun.y, sun.z, fog_density_per_m] {
        push(v.to_le_bytes());
    }
    for v in [
        fog.z_cm,
        fog.fog_height_falloff,
        fog.start_distance_cm * 0.01,
        fog.max_opacity,
    ] {
        push(v.to_le_bytes());
    }
    for v in [1.0 / (SHADOW_MAP_DIM as f32), 2.5, shadow_enabled, 0.0] {
        push(v.to_le_bytes());
    }
    for v in [mode.shader_code(), u32::from(output_is_srgb), 0, 0] {
        push(v.to_le_bytes());
    }
    debug_assert_eq!(off, CAMERA_UNIFORM_BYTES);
    out
}

fn pack_material_uniform(mat: &MaterialData) -> [u8; MATERIAL_UNIFORM_BYTES] {
    let mut out = [0u8; MATERIAL_UNIFORM_BYTES];
    let floats = [
        mat.base_color_tint[0],
        mat.base_color_tint[1],
        mat.base_color_tint[2],
        mat.base_color_tint[3],
        mat.emissive_color[0],
        mat.emissive_color[1],
        mat.emissive_color[2],
        if mat.emissive_rgba.is_some() {
            1.0
        } else {
            0.0
        },
        mat.roughness,
        mat.metallic,
        mat.normal_strength,
        0.0,
    ];
    for (i, v) in floats.into_iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let flags = [
        u32::from(mat.blend.is_masked()),
        u32::from(mat.blend.is_two_sided()),
        u32::from(mat.normal_rgba.is_some()),
        mat.surface_profile.shader_code(),
    ];
    for (i, v) in flags.into_iter().enumerate() {
        let base = 48 + i * 4;
        out[base..base + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn pack_layered_uniform(
    mat: &MaterialData,
    layered: &LayeredMaterialData,
) -> [u8; LAYERED_UNIFORM_BYTES] {
    let mut out = [0u8; LAYERED_UNIFORM_BYTES];
    let floats: [f32; 40] = [
        mat.base_color_tint[0],
        mat.base_color_tint[1],
        mat.base_color_tint[2],
        mat.base_color_tint[3],
        layered.secondary_tint[0],
        layered.secondary_tint[1],
        layered.secondary_tint[2],
        layered.secondary_tint[3],
        layered.albedo_controls[0],
        layered.albedo_controls[1],
        layered.albedo_controls[2],
        layered.albedo_controls[3],
        layered.secondary_albedo_controls[0],
        layered.secondary_albedo_controls[1],
        layered.secondary_albedo_controls[2],
        layered.secondary_albedo_controls[3],
        layered.layers[0].size_m,
        layered.layers[1].size_m,
        layered.layers[2].size_m,
        layered.layers[3].size_m,
        layered.layers[0].normal_intensity,
        layered.layers[1].normal_intensity,
        layered.layers[2].normal_intensity,
        layered.layers[3].normal_intensity,
        layered.layers[0].blend_contrast,
        layered.layers[1].blend_contrast,
        layered.layers[2].blend_contrast,
        layered.layers[3].blend_contrast,
        layered.blending_noise[0],
        layered.blending_noise[1],
        layered.blending_noise[2],
        layered.blending_noise[3],
        layered.roughness_remap[0],
        layered.roughness_remap[1],
        layered.roughness_remap[2],
        layered.roughness_remap[3],
        layered.color_luminosity,
        layered.fade_offset_cm,
        layered.fade_length_cm,
        layered.base_tiling,
    ];
    for (i, v) in floats.into_iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut flat_mask = 0u32;
    for (i, l) in layered.layers.iter().enumerate() {
        if l.is_missing_or_flat {
            flat_mask |= 1u32 << i;
        }
    }
    let packed_bits = u32::from(layered.use_ws_planar_uv)
        | (u32::from(layered.is_gravel_layered) << 1)
        | (u32::from(layered.layers[1].color.is_some()) << 2);
    let flags = [
        mat.surface_profile.shader_code(),
        flat_mask,
        packed_bits,
        u32::from(layered.macro_color.is_some()),
    ];
    for (i, v) in flags.into_iter().enumerate() {
        let base = 160 + i * 4;
        out[base..base + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn create_camera_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("camera-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(CAMERA_UNIFORM_BYTES as u64),
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                count: None,
            },
        ],
    })
}

fn create_shadow_cam_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("shadow-cam-bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(CAMERA_UNIFORM_BYTES as u64),
            },
            count: None,
        }],
    })
}

fn create_material_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(MATERIAL_UNIFORM_BYTES as u64),
                },
                count: None,
            },
            tex_entry(1),
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            tex_entry(3),
            tex_entry(4),
        ],
    })
}

fn create_layered_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let mut entries = Vec::with_capacity(16);
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: NonZeroU64::new(LAYERED_UNIFORM_BYTES as u64),
        },
        count: None,
    });
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 1,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });
    for b in 2..=15 {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: b,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        });
    }
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("layered-material-bgl"),
        entries: &entries,
    })
}

fn create_camera_uniforms(
    device: &wgpu::Device,
    camera_bgl: &wgpu::BindGroupLayout,
    shadow_cam_bgl: &wgpu::BindGroupLayout,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    label: &str,
) -> (wgpu::Buffer, wgpu::BindGroup, wgpu::BindGroup) {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: CAMERA_UNIFORM_BYTES as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: camera_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
        ],
    });
    let shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(&format!("{label}-shadow")),
        layout: shadow_cam_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buf.as_entire_binding(),
        }],
    });
    (buf, cam_bg, shadow_bg)
}

fn create_depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stage-preview-depth"),
        size: wgpu::Extent3d {
            width: width.max(1),
            height: height.max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

fn create_shadow_depth_view(device: &wgpu::Device, dim: u32) -> wgpu::TextureView {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("stage-preview-sun-shadow"),
        size: wgpu::Extent3d {
            width: dim,
            height: dim,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    tex.create_view(&wgpu::TextureViewDescriptor::default())
}

const MESH_VERT_ATTRS: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
    0 => Float32x3,
    1 => Float32x3,
    2 => Float32x4,
    3 => Float32x2,
    4 => Float32x4,
];
const MESH_INST_ATTRS: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
    5 => Float32x4,
    6 => Float32x4,
    7 => Float32x4,
    8 => Float32x4,
];

fn create_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sun-shadow-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_shadow"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<MeshVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &MESH_VERT_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: 64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &MESH_INST_ATTRS,
                }),
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState {
                constant: 2,
                slope_scale: 2.0,
                clamp: 0.0,
            },
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: None,
        multiview_mask: None,
        cache: None,
    })
}

fn create_sky_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Cw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[derive(Clone, Copy)]
struct ColorPassArgs<'a> {
    vp: ViewportRect,
    cam_bg: &'a wgpu::BindGroup,
    scene: &'a GpuScene,
    mode: RenderMode,
    physics_overlay: bool,
    clear_color: bool,
}

fn create_samplers(device: &wgpu::Device) -> (wgpu::Sampler, wgpu::Sampler) {
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("stage-preview-linear-sampler"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        address_mode_w: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("stage-preview-shadow-sampler"),
        address_mode_u: wgpu::AddressMode::ClampToEdge,
        address_mode_v: wgpu::AddressMode::ClampToEdge,
        address_mode_w: wgpu::AddressMode::ClampToEdge,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        compare: Some(wgpu::CompareFunction::LessEqual),
        ..Default::default()
    });
    (sampler, shadow_sampler)
}

fn build_layered_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    label: &str,
    u_buf: &wgpu::Buffer,
    sampler: &wgpu::Sampler,
    views: &[&wgpu::TextureView; 14],
) -> wgpu::BindGroup {
    let mut entries = Vec::with_capacity(16);
    entries.push(wgpu::BindGroupEntry {
        binding: 0,
        resource: u_buf.as_entire_binding(),
    });
    entries.push(wgpu::BindGroupEntry {
        binding: 1,
        resource: wgpu::BindingResource::Sampler(sampler),
    });
    for (i, &view) in views.iter().enumerate() {
        entries.push(wgpu::BindGroupEntry {
            binding: (2 + i) as u32,
            resource: wgpu::BindingResource::TextureView(view),
        });
    }
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn create_standard_mesh_pipelines(
    device: &wgpu::Device,
    mesh_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> (
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
    wgpu::RenderPipeline,
) {
    let culled = create_mesh_pipeline(
        device,
        mesh_layout,
        shader,
        target_format,
        MeshPipelineConfig {
            fragment_entry: "fs_mesh",
            cull_mode: Some(wgpu::Face::Back),
            alpha_blend: false,
            depth_write: true,
            label: "mesh-pbr-culled",
        },
    );
    let two_sided = create_mesh_pipeline(
        device,
        mesh_layout,
        shader,
        target_format,
        MeshPipelineConfig {
            fragment_entry: "fs_mesh",
            cull_mode: None,
            alpha_blend: false,
            depth_write: true,
            label: "mesh-two-sided-masked",
        },
    );
    let decal = create_mesh_pipeline(
        device,
        mesh_layout,
        shader,
        target_format,
        MeshPipelineConfig {
            fragment_entry: "fs_mesh",
            cull_mode: None,
            alpha_blend: true,
            depth_write: false,
            label: "decal-actor-blend",
        },
    );
    (culled, two_sided, decal)
}

fn create_layered_mesh_pipelines(
    device: &wgpu::Device,
    layered_layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let culled = create_mesh_pipeline(
        device,
        layered_layout,
        shader,
        target_format,
        MeshPipelineConfig {
            fragment_entry: "fs_layered",
            cull_mode: Some(wgpu::Face::Back),
            alpha_blend: false,
            depth_write: true,
            label: "layered-supernova-culled",
        },
    );
    let two_sided = create_mesh_pipeline(
        device,
        layered_layout,
        shader,
        target_format,
        MeshPipelineConfig {
            fragment_entry: "fs_layered",
            cull_mode: None,
            alpha_blend: false,
            depth_write: true,
            label: "layered-supernova-backface",
        },
    );
    (culled, two_sided)
}

#[derive(Clone, Copy)]
struct MeshPipelineConfig<'a> {
    fragment_entry: &'a str,
    cull_mode: Option<wgpu::Face>,
    alpha_blend: bool,
    depth_write: bool,
    label: &'a str,
}

fn create_mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    cfg: MeshPipelineConfig<'_>,
) -> wgpu::RenderPipeline {
    let blend = if cfg.alpha_blend {
        wgpu::BlendState::ALPHA_BLENDING
    } else {
        wgpu::BlendState::REPLACE
    };

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(cfg.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_mesh"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<MeshVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &MESH_VERT_ATTRS,
                }),
                Some(wgpu::VertexBufferLayout {
                    array_stride: 64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &MESH_INST_ATTRS,
                }),
            ],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: cfg.cull_mode,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(cfg.depth_write),
            depth_compare: Some(if cfg.alpha_blend {
                wgpu::CompareFunction::GreaterEqual
            } else {
                wgpu::CompareFunction::Greater
            }),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(cfg.fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn create_wire_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    const WIRE_ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
    ];

    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("wire-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_wire"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<WireVertex>() as wgpu::BufferAddress,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &WIRE_ATTRS,
            })],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_wire"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_viewport_inserts_two_pixel_divider_and_preserves_full_width() {
        let (left, right) = compute_split_viewports(1920, 960, true);
        let right = right.expect("split mode must produce right viewport");
        assert_eq!(left.x, 0);
        assert_eq!(left.width, 959);
        assert_eq!(right.x, 961);
        assert_eq!(right.width, 959);
        assert_eq!(left.width + DIVIDER_WIDTH_PX + right.width, 1920);
        assert_eq!(left.height, 960);
        assert_eq!(right.height, 960);

        let (single, none) = compute_split_viewports(1920, 960, false);
        assert_eq!(single.width, 1920);
        assert!(none.is_none());
    }

    #[test]
    fn wgsl_shaders_and_supernova_pipelines_compile_cleanly() {
        let Ok((device, queue)) = create_headless_device() else {
            return;
        };
        let renderer = StageRenderer::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            128,
            128,
        );
        assert_eq!(
            renderer.target_format(),
            wgpu::TextureFormat::Rgba8UnormSrgb
        );
    }
}
