use anyhow::{Result, bail};

use crate::texture2d::{MipStorage, PixelFormat, Texture2DAsset, Texture2DMip};

/// Default ACR 0.7 `RVT_<Stage>` tile count matching official Supernova stages.
pub const DEFAULT_RVT_TILE_COUNT: u32 = 6;
/// Default ACR 0.7 `SVT_<Stage>` low-mip streaming count (`StreamLowMips = 12`).
pub const DEFAULT_SVT_STREAM_LOW_MIPS: u32 = 12;

/// World-aligned 2D bounds in UE5 centimeters (`X`, `Y`) for `RVT_<Stage>` / `SVT_<Stage>`
/// aligned to `PhysicsWorldBounds`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SvtBounds {
    pub min_x_cm: f64,
    pub min_y_cm: f64,
    pub max_x_cm: f64,
    pub max_y_cm: f64,
}

impl SvtBounds {
    pub fn new(min_x_cm: f64, min_y_cm: f64, max_x_cm: f64, max_y_cm: f64) -> Result<Self> {
        if !min_x_cm.is_finite()
            || !min_y_cm.is_finite()
            || !max_x_cm.is_finite()
            || !max_y_cm.is_finite()
        {
            bail!("SvtBounds coordinates must be finite");
        }
        if max_x_cm <= min_x_cm || max_y_cm <= min_y_cm {
            bail!(
                "SvtBounds must have positive extent (x: {min_x_cm}..{max_x_cm}, y: {min_y_cm}..{max_y_cm})"
            );
        }
        Ok(Self {
            min_x_cm,
            min_y_cm,
            max_x_cm,
            max_y_cm,
        })
    }

    pub fn extent_x(&self) -> f64 {
        self.max_x_cm - self.min_x_cm
    }

    pub fn extent_y(&self) -> f64 {
        self.max_y_cm - self.min_y_cm
    }

    pub fn center_cm(&self) -> [f64; 2] {
        [
            f64::midpoint(self.min_x_cm, self.max_x_cm),
            f64::midpoint(self.min_y_cm, self.max_y_cm),
        ]
    }

    /// Map a UE5 world `(x_cm, y_cm)` point into normalized `[0.0, 1.0]` virtual texture UV space.
    pub fn world_to_uv(&self, x_cm: f64, y_cm: f64) -> [f64; 2] {
        [
            (x_cm - self.min_x_cm) / self.extent_x(),
            (y_cm - self.min_y_cm) / self.extent_y(),
        ]
    }

    /// Map normalized virtual texture UV `(u, v)` back to UE5 world `(x_cm, y_cm)`.
    pub fn uv_to_world(&self, u: f64, v: f64) -> [f64; 2] {
        [
            self.min_x_cm + u * self.extent_x(),
            self.min_y_cm + v * self.extent_y(),
        ]
    }

    pub fn contains(&self, x_cm: f64, y_cm: f64) -> bool {
        x_cm >= self.min_x_cm
            && x_cm <= self.max_x_cm
            && y_cm >= self.min_y_cm
            && y_cm <= self.max_y_cm
    }
}

/// Terrain tile albedo image positioned in UE5 world space for SVT compositing.
#[derive(Debug, Clone)]
pub struct TerrainTileAlbedo {
    pub bounds: SvtBounds,
    pub width: u32,
    pub height: u32,
    /// sRGB `RGBA8` pixels (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
}

impl TerrainTileAlbedo {
    pub fn from_rgba(bounds: SvtBounds, width: u32, height: u32, rgba: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("TerrainTileAlbedo requires non-zero dimensions ({width}x{height})");
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| anyhow::anyhow!("TerrainTileAlbedo size overflow"))?;
        if rgba.len() != expected {
            bail!(
                "TerrainTileAlbedo RGBA buffer len {} does not match {width}x{height}x4 ({expected})",
                rgba.len()
            );
        }
        Ok(Self {
            bounds,
            width,
            height,
            rgba,
        })
    }

    pub fn from_rgb(bounds: SvtBounds, width: u32, height: u32, rgb: &[u8]) -> Result<Self> {
        if width == 0 || height == 0 {
            bail!("TerrainTileAlbedo requires non-zero dimensions ({width}x{height})");
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| anyhow::anyhow!("TerrainTileAlbedo RGB size overflow"))?;
        if rgb.len() != expected {
            bail!(
                "TerrainTileAlbedo RGB buffer len {} does not match {width}x{height}x3 ({expected})",
                rgb.len()
            );
        }
        let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for px in rgb.as_chunks::<3>().0 {
            rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        Ok(Self {
            bounds,
            width,
            height,
            rgba,
        })
    }

    /// Bilinearly sample this tile's sRGB RGBA8 albedo at normalized local `(u, v)` in `[0, 1]`.
    pub fn sample_bilinear(&self, u: f64, v: f64) -> [u8; 4] {
        let fx =
            (u.clamp(0.0, 1.0) * f64::from(self.width) - 0.5).clamp(0.0, f64::from(self.width - 1));
        let fy = (v.clamp(0.0, 1.0) * f64::from(self.height) - 0.5)
            .clamp(0.0, f64::from(self.height - 1));

        let x0 = fx.floor() as u32;
        let y0 = fy.floor() as u32;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let tx = (fx - f64::from(x0)) as f32;
        let ty = (fy - f64::from(y0)) as f32;

        let p00 = self.pixel(x0, y0);
        let p10 = self.pixel(x1, y0);
        let p01 = self.pixel(x0, y1);
        let p11 = self.pixel(x1, y1);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        let mut out = [0u8; 4];
        for c in 0..3 {
            let lin = srgb_u8_to_linear(p00[c]) * w00
                + srgb_u8_to_linear(p10[c]) * w10
                + srgb_u8_to_linear(p01[c]) * w01
                + srgb_u8_to_linear(p11[c]) * w11;
            out[c] = linear_to_srgb_u8(lin);
        }
        let a = f32::from(p00[3]) * w00
            + f32::from(p10[3]) * w10
            + f32::from(p01[3]) * w01
            + f32::from(p11[3]) * w11;
        out[3] = a.clamp(0.0, 255.0).round() as u8;
        out
    }

    fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        let off = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        [
            self.rgba[off],
            self.rgba[off + 1],
            self.rgba[off + 2],
            self.rgba[off + 3],
        ]
    }
}

/// Configuration for baking a pre-baked ACR 0.7 `SVT_<Stage>` / `RVT_<Stage>` virtual texture.
#[derive(Debug, Clone)]
pub struct SvtBakeConfig {
    /// Stage identifier suffix (e.g. `"WrcgDePanzerplatte"` -> `SVT_WrcgDePanzerplatte`).
    pub stage_name: String,
    /// Target UE folder package root (e.g. `"/Game/Environments/WrcgDePanzerplatte/VirtualTexture"`).
    pub package_root: String,
    /// Square power-of-two base resolution (e.g. `512`, `1024`, `2048`, `4096`).
    pub resolution: u32,
    /// Stage world bounds (`PhysicsWorldBounds`) mapped to `[0, 1]^2`.
    pub world_bounds: SvtBounds,
    /// `RVT_<Stage>` tile count (default `6`).
    pub tile_count: u32,
    /// `SVT_<Stage>` `StreamLowMips` count (default `12`).
    pub stream_low_mips: u32,
    /// Official ACR 0.7 `bUseStreamingMipsOnly = true` (eliminates `WrcgRvtWriter_*` actors).
    pub use_streaming_mips_only: bool,
    /// Fallback sRGB `RGBA8` color for texels outside all terrain tiles.
    pub background_rgba: [u8; 4],
    /// Optional minimum mip dimension placed into external `.ubulk` (`None` keeps all mips inline).
    pub external_ubulk_min_dim: Option<u32>,
}

impl SvtBakeConfig {
    pub fn new(
        stage_name: impl Into<String>,
        package_root: impl Into<String>,
        resolution: u32,
        world_bounds: SvtBounds,
    ) -> Self {
        Self {
            stage_name: stage_name.into(),
            package_root: package_root.into(),
            resolution,
            world_bounds,
            tile_count: DEFAULT_RVT_TILE_COUNT,
            stream_low_mips: DEFAULT_SVT_STREAM_LOW_MIPS,
            use_streaming_mips_only: true,
            background_rgba: [64, 72, 52, 255],
            external_ubulk_min_dim: None,
        }
    }
}

/// ACR 0.7 `RuntimeVirtualTextureComponent` binding metadata for `RVT_<Stage>` + `SVT_<Stage>`.
#[derive(Debug, Clone, PartialEq)]
pub struct RvtSvtMetadata {
    pub rvt_package_path: String,
    pub rvt_object_name: String,
    pub svt_package_path: String,
    pub svt_object_name: String,
    pub material_type: &'static str,
    pub tile_count: u32,
    pub stream_low_mips: u32,
    pub use_streaming_mips_only: bool,
    pub bounds: SvtBounds,
}

/// Result of pre-baking a stage's terrain albedo into an ACR 0.7 `SVT_<Stage>` `Texture2DAsset`.
#[derive(Debug, Clone)]
pub struct BakedSvt {
    pub metadata: RvtSvtMetadata,
    pub texture: Texture2DAsset,
}

/// Composite one or more world-positioned terrain albedo tiles into a single square `RGBA8` canvas.
pub fn composite_terrain_albedo(
    world_bounds: &SvtBounds,
    resolution: u32,
    background_rgba: [u8; 4],
    tiles: &[TerrainTileAlbedo],
) -> Result<Vec<u8>> {
    validate_svt_resolution(resolution)?;

    let res = resolution as usize;
    let mut canvas = Vec::with_capacity(res * res * 4);
    for _ in 0..(res * res) {
        canvas.extend_from_slice(&background_rgba);
    }

    for tile in tiles {
        let [u0, v0] = world_bounds.world_to_uv(tile.bounds.min_x_cm, tile.bounds.min_y_cm);
        let [u1, v1] = world_bounds.world_to_uv(tile.bounds.max_x_cm, tile.bounds.max_y_cm);

        let x_start = ((u0.min(u1) * f64::from(resolution)).floor() as i64)
            .clamp(0, i64::from(resolution)) as u32;
        let x_end = ((u0.max(u1) * f64::from(resolution)).ceil() as i64)
            .clamp(0, i64::from(resolution)) as u32;
        let y_start = ((v0.min(v1) * f64::from(resolution)).floor() as i64)
            .clamp(0, i64::from(resolution)) as u32;
        let y_end = ((v0.max(v1) * f64::from(resolution)).ceil() as i64)
            .clamp(0, i64::from(resolution)) as u32;

        for py in y_start..y_end {
            let world_v = (f64::from(py) + 0.5) / f64::from(resolution);
            for px in x_start..x_end {
                let world_u = (f64::from(px) + 0.5) / f64::from(resolution);
                let [wx, wy] = world_bounds.uv_to_world(world_u, world_v);
                if !tile.bounds.contains(wx, wy) {
                    continue;
                }
                let [tu, tv] = tile.bounds.world_to_uv(wx, wy);
                let sample = tile.sample_bilinear(tu, tv);
                let dst_off = ((py as usize) * res + (px as usize)) * 4;
                alpha_blend_srgb_over(&mut canvas[dst_off..dst_off + 4], sample);
            }
        }
    }

    Ok(canvas)
}

/// Downsample an sRGB `RGBA8` image by 2x using linear-light box filtering so albedo mipmaps
/// preserve energy without darkening artifacts.
pub fn downsample_rgba_mip_2x(src: &[u8], src_w: u32, src_h: u32) -> Result<(u32, u32, Vec<u8>)> {
    if src_w == 0 || src_h == 0 {
        bail!("Cannot downsample empty image ({src_w}x{src_h})");
    }
    let expected = (src_w as usize) * (src_h as usize) * 4;
    if src.len() != expected {
        bail!(
            "Source RGBA len {} does not match {src_w}x{src_h}x4 ({expected})",
            src.len()
        );
    }

    let dst_w = (src_w / 2).max(1);
    let dst_h = (src_h / 2).max(1);
    let mut dst = Vec::with_capacity((dst_w as usize) * (dst_h as usize) * 4);

    for dy in 0..dst_h {
        let sy0 = (dy * 2).min(src_h - 1);
        let sy1 = (dy * 2 + 1).min(src_h - 1);
        for dx in 0..dst_w {
            let sx0 = (dx * 2).min(src_w - 1);
            let sx1 = (dx * 2 + 1).min(src_w - 1);

            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let mut lin = [0.0f32; 3];
            let mut alpha = 0.0f32;

            for (sx, sy) in coords {
                let off = ((sy as usize) * (src_w as usize) + (sx as usize)) * 4;
                lin[0] += srgb_u8_to_linear(src[off]);
                lin[1] += srgb_u8_to_linear(src[off + 1]);
                lin[2] += srgb_u8_to_linear(src[off + 2]);
                alpha += f32::from(src[off + 3]);
            }

            dst.push(linear_to_srgb_u8(lin[0] * 0.25));
            dst.push(linear_to_srgb_u8(lin[1] * 0.25));
            dst.push(linear_to_srgb_u8(lin[2] * 0.25));
            dst.push((alpha * 0.25).clamp(0.0, 255.0).round() as u8);
        }
    }

    Ok((dst_w, dst_h, dst))
}

/// Convert `RGBA8` pixels into UE5 `PF_B8G8R8A8` (`BGRA8`) byte order.
pub fn rgba_to_bgra(rgba: &[u8]) -> Result<Vec<u8>> {
    if !rgba.len().is_multiple_of(4) {
        bail!("RGBA buffer length {} is not a multiple of 4", rgba.len());
    }
    let mut out = Vec::with_capacity(rgba.len());
    for px in rgba.as_chunks::<4>().0 {
        out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
    }
    Ok(out)
}

/// Generate a complete mip chain down to `1x1` in UE5 `PF_B8G8R8A8` format.
pub fn build_bgra_mip_chain(
    base_rgba: &[u8],
    width: u32,
    height: u32,
    external_ubulk_min_dim: Option<u32>,
) -> Result<Vec<Texture2DMip>> {
    if width == 0 || height == 0 || !width.is_power_of_two() || !height.is_power_of_two() {
        bail!("Mip chain requires non-zero power-of-two dimensions (got {width}x{height})");
    }
    let expected = (width as usize) * (height as usize) * 4;
    if base_rgba.len() != expected {
        bail!(
            "Base RGBA len {} does not match {width}x{height}x4 ({expected})",
            base_rgba.len()
        );
    }

    let mut mips = Vec::new();
    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_rgba = base_rgba.to_vec();

    loop {
        let storage = match external_ubulk_min_dim {
            Some(min_dim) if cur_w.max(cur_h) >= min_dim => MipStorage::ExternalUbulk,
            _ => MipStorage::Inline,
        };
        let bgra = rgba_to_bgra(&cur_rgba)?;
        mips.push(Texture2DMip {
            size_x: cur_w as i32,
            size_y: cur_h as i32,
            size_z: 1,
            data: bgra,
            storage,
        });
        if cur_w == 1 && cur_h == 1 {
            break;
        }
        let (nw, nh, next_rgba) = downsample_rgba_mip_2x(&cur_rgba, cur_w, cur_h)?;
        cur_w = nw;
        cur_h = nh;
        cur_rgba = next_rgba;
    }

    Ok(mips)
}

/// Bake a stage's terrain albedo tiles directly into an ACR 0.7 pre-baked `SVT_<Stage>`
/// `PF_B8G8R8A8` `Texture2DAsset` + `RVT_<Stage>` component metadata (`bUseStreamingMipsOnly=true`),
/// eliminating Sando's duplicate `WrcgRvtWriter_*` terrain actors.
pub fn bake_svt_albedo(config: &SvtBakeConfig, tiles: &[TerrainTileAlbedo]) -> Result<BakedSvt> {
    if config.stage_name.is_empty() || config.package_root.is_empty() {
        bail!("SvtBakeConfig requires non-empty stage_name and package_root");
    }
    validate_svt_resolution(config.resolution)?;

    let root = config.package_root.trim_end_matches('/');
    let rvt_object_name = format!("RVT_{}", config.stage_name);
    let svt_object_name = format!("SVT_{}", config.stage_name);
    let rvt_package_path = format!("{root}/{rvt_object_name}");
    let svt_package_path = format!("{root}/{svt_object_name}");

    let composite_rgba = composite_terrain_albedo(
        &config.world_bounds,
        config.resolution,
        config.background_rgba,
        tiles,
    )?;
    let mips = build_bgra_mip_chain(
        &composite_rgba,
        config.resolution,
        config.resolution,
        config.external_ubulk_min_dim,
    )?;

    let mut texture = Texture2DAsset::new(
        svt_package_path.clone(),
        svt_object_name.clone(),
        PixelFormat::B8G8R8A8,
        config.resolution as i32,
        config.resolution as i32,
        true,
        mips,
    );
    texture.never_stream = !config.use_streaming_mips_only;

    let metadata = RvtSvtMetadata {
        rvt_package_path,
        rvt_object_name,
        svt_package_path,
        svt_object_name,
        material_type: "BaseColor",
        tile_count: config.tile_count,
        stream_low_mips: config.stream_low_mips.min(texture.mips.len() as u32),
        use_streaming_mips_only: config.use_streaming_mips_only,
        bounds: config.world_bounds,
    };

    Ok(BakedSvt { metadata, texture })
}

fn validate_svt_resolution(resolution: u32) -> Result<()> {
    if !(4..=16_384).contains(&resolution) || !resolution.is_power_of_two() {
        bail!("SVT resolution must be a power of two in 4..=16384 (got {resolution})");
    }
    Ok(())
}

fn alpha_blend_srgb_over(dst: &mut [u8], src: [u8; 4]) {
    if src[3] == 255 {
        dst.copy_from_slice(&src);
        return;
    }
    if src[3] == 0 {
        return;
    }
    let a = f32::from(src[3]) / 255.0;
    let inv_a = 1.0 - a;
    for c in 0..3 {
        let blended = srgb_u8_to_linear(src[c]) * a + srgb_u8_to_linear(dst[c]) * inv_a;
        dst[c] = linear_to_srgb_u8(blended);
    }
    dst[3] = 255;
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let s = f32::from(v) / 255.0;
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8(lin: f32) -> u8 {
    let c = lin.clamp(0.0, 1.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn svt_bounds_world_uv_roundtrip_and_validation() {
        assert!(SvtBounds::new(100.0, 0.0, 100.0, 50.0).is_err());
        assert!(SvtBounds::new(f64::NAN, 0.0, 100.0, 50.0).is_err());

        let bounds = SvtBounds::new(-50_000.0, -25_000.0, 150_000.0, 75_000.0).unwrap();
        assert!((bounds.extent_x() - 200_000.0).abs() < 1e-6);
        assert!((bounds.extent_y() - 100_000.0).abs() < 1e-6);
        assert_eq!(bounds.center_cm(), [50_000.0, 25_000.0]);

        let uv = bounds.world_to_uv(50_000.0, 25_000.0);
        assert!((uv[0] - 0.5).abs() < 1e-9);
        assert!((uv[1] - 0.5).abs() < 1e-9);
        let world = bounds.uv_to_world(uv[0], uv[1]);
        assert!((world[0] - 50_000.0).abs() < 1e-6);
        assert!((world[1] - 25_000.0).abs() < 1e-6);
    }

    #[test]
    fn bake_svt_albedo_composites_tiles_generates_full_bgra_mip_chain_and_roundtrips_uasset() {
        let world = SvtBounds::new(0.0, 0.0, 10_000.0, 10_000.0).unwrap();
        // West half: red (R=220, G=40, B=30); East half: blue (R=20, G=60, B=210)
        let west_tile = TerrainTileAlbedo::from_rgba(
            SvtBounds::new(0.0, 0.0, 5_000.0, 10_000.0).unwrap(),
            4,
            4,
            [220u8, 40, 30, 255].repeat(16),
        )
        .unwrap();
        let east_tile = TerrainTileAlbedo::from_rgb(
            SvtBounds::new(5_000.0, 0.0, 10_000.0, 10_000.0).unwrap(),
            4,
            4,
            &[20u8, 60, 210].repeat(16),
        )
        .unwrap();

        let mut cfg = SvtBakeConfig::new(
            "TestStage",
            "/Game/Environments/TestStage/VirtualTexture",
            32,
            world,
        );
        cfg.external_ubulk_min_dim = Some(16);

        let baked = bake_svt_albedo(&cfg, &[west_tile, east_tile]).unwrap();

        assert_eq!(baked.metadata.rvt_object_name, "RVT_TestStage");
        assert_eq!(baked.metadata.svt_object_name, "SVT_TestStage");
        assert_eq!(
            baked.metadata.rvt_package_path,
            "/Game/Environments/TestStage/VirtualTexture/RVT_TestStage"
        );
        assert_eq!(
            baked.metadata.svt_package_path,
            "/Game/Environments/TestStage/VirtualTexture/SVT_TestStage"
        );
        assert_eq!(baked.metadata.material_type, "BaseColor");
        assert_eq!(baked.metadata.tile_count, 6);
        assert!(baked.metadata.use_streaming_mips_only);

        // 32 -> 16 -> 8 -> 4 -> 2 -> 1 = 6 mips
        assert_eq!(baked.texture.pixel_format, PixelFormat::B8G8R8A8);
        assert_eq!(baked.texture.mips.len(), 6);
        assert!(baked.texture.srgb);
        assert!(!baked.texture.never_stream);
        assert_eq!(baked.texture.mips[0].storage, MipStorage::ExternalUbulk);
        assert_eq!(baked.texture.mips[1].storage, MipStorage::ExternalUbulk);
        assert_eq!(baked.texture.mips[2].storage, MipStorage::Inline);
        assert_eq!(baked.texture.mips[5].size_x, 1);
        assert_eq!(baked.texture.mips[5].size_y, 1);

        // Verify BGRA channel order at mip 0: west pixel [B=30, G=40, R=220, A=255],
        // east pixel [B=210, G=60, R=20, A=255].
        let mip0 = &baked.texture.mips[0].data;
        let west_off = 0usize;
        let east_off = 24 * 4;
        assert_eq!(&mip0[west_off..west_off + 4], &[30, 40, 220, 255]);
        assert_eq!(&mip0[east_off..east_off + 4], &[210, 60, 20, 255]);

        // Verify 1x1 top mip averages west & east in linear space (energy-preserving: > naive sRGB midpoint!)
        let top = &baked.texture.mips[5].data;
        let expected_r =
            linear_to_srgb_u8(f32::midpoint(srgb_u8_to_linear(220), srgb_u8_to_linear(20)));
        let expected_b =
            linear_to_srgb_u8(f32::midpoint(srgb_u8_to_linear(30), srgb_u8_to_linear(210)));
        assert!((i16::from(top[2]) - i16::from(expected_r)).abs() <= 1);
        assert!((i16::from(top[0]) - i16::from(expected_b)).abs() <= 1);
        assert_eq!(top[3], 255);

        // Verify the baked Texture2DAsset serializes and parses back cleanly via UE 5.6 binary codec!
        let bin = baked.texture.to_bytes().unwrap();
        assert!(bin.ubulk.is_some());
        let decoded =
            Texture2DAsset::from_bytes(&bin.uasset, &bin.uexp, bin.ubulk.as_deref()).unwrap();
        assert_eq!(decoded.object_name, "SVT_TestStage");
        assert_eq!(decoded.pixel_format, PixelFormat::B8G8R8A8);
        assert_eq!(decoded.mips, baked.texture.mips);
    }

    #[test]
    fn svt_rejects_non_power_of_two_and_bad_buffers() {
        let world = SvtBounds::new(0.0, 0.0, 1_000.0, 1_000.0).unwrap();
        let cfg = SvtBakeConfig::new("Bad", "/Game/Test", 30, world);
        assert!(bake_svt_albedo(&cfg, &[]).is_err());
        assert!(rgba_to_bgra(&[1, 2, 3]).is_err());
        assert!(build_bgra_mip_chain(&[0; 12], 2, 2, None).is_err());
    }
}
