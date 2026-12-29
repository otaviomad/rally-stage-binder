//! Offscreen GPU snapshot rendering and PNG encoding (headless CLI + interactive `F12`).

use crate::cli::{CameraPreset, CliArgs, PresetSelection};
use crate::renderer::{
    GpuScene, RenderFrameParams, RenderFrameTarget, StageRenderer, create_headless_device,
};
use crate::scene::{StageScene, SyncedCameraSetup};
use anyhow::{Context, Result};
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// Derive a preset-suffixed PNG path (e.g. `compare.png` + `mid` -> `compare_mid.png`).
pub fn preset_snapshot_path(base_path: &Path, preset: CameraPreset) -> PathBuf {
    let stem = base_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("preview");
    let ext = base_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("png");
    let file_name = format!("{stem}_{}.{ext}", preset.label());
    match base_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

/// Render the loaded stage(s) offscreen on the GPU and write one or all preset PNGs without opening a window.
pub fn run_headless_snapshot(
    args: &CliArgs,
    left_scene: &StageScene,
    right_scene: Option<&StageScene>,
    sync: SyncedCameraSetup,
    out_path: &Path,
) -> Result<Vec<PathBuf>> {
    let (device, queue) = create_headless_device()?;
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = StageRenderer::new(&device, &queue, format, args.width, args.height);

    let left_gpu = renderer.upload_scene(&device, &queue, left_scene);
    let right_gpu = right_scene.map(|s| renderer.upload_scene(&device, &queue, s));

    let targets: Vec<(CameraPreset, PathBuf)> = match args.preset {
        PresetSelection::Single(p) => vec![(p, out_path.to_path_buf())],
        PresetSelection::All => CameraPreset::ALL
            .into_iter()
            .map(|p| (p, preset_snapshot_path(out_path, p)))
            .collect(),
    };

    let mut written = Vec::with_capacity(targets.len());
    for (preset, dst) in targets {
        let camera = sync.presets.get(preset);
        eprintln!(
            "[stage-preview] snapshot {}x{} @ {} ({:?}) pos=({:.1}, {:.1}, {:.1})m yaw={:.1} pitch={:.1} -> {}",
            args.width,
            args.height,
            preset.label(),
            args.mode,
            camera.position_cm.x * 0.01,
            camera.position_cm.y * 0.01,
            camera.position_cm.z * 0.01,
            camera.yaw_deg,
            camera.pitch_deg,
            dst.display(),
        );

        render_offscreen_to_png(
            &device,
            &queue,
            &mut renderer,
            RenderFrameParams {
                width: args.width,
                height: args.height,
                camera,
                right_camera_offset_cm: sync.right_camera_offset_cm,
                mode: args.mode,
                physics_overlay: args.flags.physics_overlay,
            },
            &left_gpu,
            right_gpu.as_ref(),
            &dst,
        )?;
        written.push(dst);
    }

    Ok(written)
}

/// Render one frame into an offscreen GPU texture, read pixels back, and save as RGBA8 PNG.
pub fn render_offscreen_to_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    renderer: &mut StageRenderer,
    params: RenderFrameParams,
    left: &GpuScene,
    right: Option<&GpuScene>,
    out_path: &Path,
) -> Result<()> {
    let width = params.width.max(1);
    let height = params.height.max(1);

    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("snapshot-color-target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: renderer.target_format(),
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let unpadded_bytes_per_row = width * 4;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
    let readback_size = u64::from(padded_bytes_per_row) * u64::from(height);

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("snapshot-readback-staging"),
        size: readback_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("snapshot-encoder"),
    });
    renderer.render_frame(
        &mut RenderFrameTarget {
            device,
            queue,
            encoder: &mut encoder,
            view: &color_view,
        },
        params,
        left,
        right,
    );
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &color_tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .context("GPU device poll failed during snapshot readback")?;
    rx.recv()
        .context("Snapshot readback channel closed")?
        .context("Failed to map snapshot staging buffer")?;

    let mapped = slice
        .get_mapped_range()
        .context("Failed to obtain mapped range for snapshot readback")?;
    let is_bgra = matches!(
        renderer.target_format(),
        wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
    );
    let rgba = unpack_readback_rows(
        &mapped,
        width as usize,
        height as usize,
        padded_bytes_per_row as usize,
        is_bgra,
    );
    drop(mapped);
    staging.unmap();

    write_rgba8_png(out_path, width, height, &rgba)
}

fn unpack_readback_rows(
    src: &[u8],
    width: usize,
    height: usize,
    padded_row_bytes: usize,
    swizzle_bgra: bool,
) -> Vec<u8> {
    let row_bytes = width * 4;
    let mut out = Vec::with_capacity(row_bytes * height);
    for y in 0..height {
        let row = &src[y * padded_row_bytes..y * padded_row_bytes + row_bytes];
        if swizzle_bgra {
            for px in row.as_chunks::<4>().0 {
                out.extend_from_slice(&[px[2], px[1], px[0], px[3]]);
            }
        } else {
            out.extend_from_slice(row);
        }
    }
    out
}

/// Write a tightly packed RGBA8 pixel buffer to disk as a valid PNG image.
pub fn write_rgba8_png(out_path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(out_path)
        .with_context(|| format!("Failed to create {}", out_path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder
        .write_header()
        .context("Failed to write PNG header")?;
    writer
        .write_image_data(rgba)
        .context("Failed to encode PNG image data")?;
    writer.finish().context("Failed to finalize PNG stream")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bgra_row_unpack_strips_padding_and_swizzles_to_rgba() {
        let mut padded = vec![0u8; 512];
        padded[0..8].copy_from_slice(&[10, 20, 30, 255, 40, 50, 60, 255]);
        padded[256..264].copy_from_slice(&[70, 80, 90, 255, 100, 110, 120, 255]);

        let rgba = unpack_readback_rows(&padded, 2, 2, 256, true);
        assert_eq!(
            rgba,
            vec![
                30, 20, 10, 255, 60, 50, 40, 255, 90, 80, 70, 255, 120, 110, 100, 255
            ]
        );
    }

    #[test]
    fn preset_snapshot_path_appends_preset_label() {
        assert_eq!(
            preset_snapshot_path(Path::new("out/compare.png"), CameraPreset::Mid),
            PathBuf::from("out/compare_mid.png")
        );
        assert_eq!(
            preset_snapshot_path(Path::new("compare.png"), CameraPreset::Overview),
            PathBuf::from("compare_overview.png")
        );
    }
}
