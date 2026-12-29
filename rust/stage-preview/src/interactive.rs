//! Interactive synced split-screen `winit 0.30` window mode for `stage-preview`.

use crate::camera::{Camera, CameraPresets};
use crate::cli::{CameraPreset, CliArgs, RenderMode};
use crate::renderer::{GpuScene, RenderFrameParams, RenderFrameTarget, StageRenderer};
use crate::scene::{StageScene, SyncedCameraSetup};
use crate::snapshot::render_offscreen_to_png;
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

/// Launch an interactive synced split-screen `winit` window.
pub fn run_interactive_window(
    args: &CliArgs,
    left_scene: StageScene,
    right_scene: Option<StageScene>,
    sync: SyncedCameraSetup,
) -> Result<()> {
    let camera = sync.presets.get(args.preset.initial_preset());
    let event_loop = EventLoop::new().context("Failed to create winit EventLoop")?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = PreviewApp {
        width: args.width,
        height: args.height,
        left_scene: Some(left_scene),
        right_scene,
        presets: sync.presets,
        right_camera_offset_cm: sync.right_camera_offset_cm,
        camera,
        mode: args.mode,
        physics_overlay: args.flags.physics_overlay,
        base_speed_cm_s: 3_500.0,
        keys_held: HashSet::new(),
        rmb_held: false,
        last_cursor: None,
        last_frame: Instant::now(),
        snapshot_counter: 0,
        gpu: None,
        init_error: None,
    };

    event_loop
        .run_app(&mut app)
        .context("winit event loop terminated with error")?;
    if let Some(err) = app.init_error {
        return Err(err);
    }
    Ok(())
}

struct InteractiveGpu {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    renderer: StageRenderer,
    left: GpuScene,
    right: Option<GpuScene>,
}

struct PreviewApp {
    width: u32,
    height: u32,
    left_scene: Option<StageScene>,
    right_scene: Option<StageScene>,
    presets: CameraPresets,
    right_camera_offset_cm: glam::Vec3,
    camera: Camera,
    mode: RenderMode,
    physics_overlay: bool,
    base_speed_cm_s: f32,
    keys_held: HashSet<KeyCode>,
    rmb_held: bool,
    last_cursor: Option<(f64, f64)>,
    last_frame: Instant,
    snapshot_counter: u32,
    gpu: Option<InteractiveGpu>,
    init_error: Option<anyhow::Error>,
}

impl PreviewApp {
    fn init_gpu(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let left_cpu = self
            .left_scene
            .take()
            .context("Interactive window missing left stage scene")?;
        let right_cpu = self.right_scene.take();

        let attrs = Window::default_attributes()
            .with_title("Stage Preview")
            .with_inner_size(LogicalSize::new(self.width, self.height));
        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .context("Failed to create preview window")?,
        );

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(Arc::clone(&window))
            .context("Failed to create wgpu Surface for window")?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .context("No compatible GPU adapter found for window surface")?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("stage-preview-window-device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .context("Failed to create wgpu Device for window")?;

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .context("Window surface reported no supported texture formats")?;
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else {
            caps.present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };

        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: Vec::new(),
        };
        surface.configure(&device, &config);

        let renderer = StageRenderer::new(&device, &queue, format, config.width, config.height);
        let left = renderer.upload_scene(&device, &queue, &left_cpu);
        let right = right_cpu
            .as_ref()
            .map(|s| renderer.upload_scene(&device, &queue, s));

        self.gpu = Some(InteractiveGpu {
            window,
            surface,
            config,
            device,
            queue,
            renderer,
            left,
            right,
        });
        self.update_window_title();
        Ok(())
    }

    fn update_window_title(&self) {
        let Some(ref gpu) = self.gpu else {
            return;
        };
        let scene_label = match gpu.right {
            Some(ref r) => format!("{}  |  {}", gpu.left.label, r.label),
            None => gpu.left.label.clone(),
        };
        let phys = if self.physics_overlay { "ON" } else { "OFF" };
        let title = format!(
            "Stage Preview — {scene_label} | Mode: {} | Physics: {phys} | Pos: ({:.0}, {:.0}, {:.0})m",
            self.mode.label(),
            self.camera.position_cm.x * 0.01,
            self.camera.position_cm.y * 0.01,
            self.camera.position_cm.z * 0.01,
        );
        gpu.window.set_title(&title);
    }

    fn update_camera_from_keys(&mut self, dt_s: f32) {
        let shift = self.keys_held.contains(&KeyCode::ShiftLeft)
            || self.keys_held.contains(&KeyCode::ShiftRight);
        let speed = self.base_speed_cm_s * if shift { 5.0 } else { 1.0 } * dt_s;

        let mut fwd = 0.0f32;
        let mut right = 0.0f32;
        let mut up = 0.0f32;
        if self.keys_held.contains(&KeyCode::KeyW) {
            fwd += speed;
        }
        if self.keys_held.contains(&KeyCode::KeyS) {
            fwd -= speed;
        }
        if self.keys_held.contains(&KeyCode::KeyD) {
            right += speed;
        }
        if self.keys_held.contains(&KeyCode::KeyA) {
            right -= speed;
        }
        if self.keys_held.contains(&KeyCode::KeyE) {
            up += speed;
        }
        if self.keys_held.contains(&KeyCode::KeyQ) {
            up -= speed;
        }
        if fwd != 0.0 || right != 0.0 || up != 0.0 {
            self.camera.translate_local(fwd, right, up);
        }
    }

    fn handle_key_press(&mut self, code: KeyCode, event_loop: &ActiveEventLoop) {
        match code {
            KeyCode::Escape => event_loop.exit(),
            KeyCode::Digit1 => {
                self.camera = self.presets.get(CameraPreset::Start);
                self.update_window_title();
            }
            KeyCode::Digit2 => {
                self.camera = self.presets.get(CameraPreset::Corner2);
                self.update_window_title();
            }
            KeyCode::Digit3 => {
                self.camera = self.presets.get(CameraPreset::Verge);
                self.update_window_title();
            }
            KeyCode::Digit4 => {
                self.camera = self.presets.get(CameraPreset::Mudrut);
                self.update_window_title();
            }
            KeyCode::Digit5 => {
                self.camera = self.presets.get(CameraPreset::Hairpin);
                self.update_window_title();
            }
            KeyCode::Digit6 => {
                self.camera = self.presets.get(CameraPreset::Ground);
                self.update_window_title();
            }
            KeyCode::Digit7 => {
                self.camera = self.presets.get(CameraPreset::Mid);
                self.update_window_title();
            }
            KeyCode::Digit8 => {
                self.camera = self.presets.get(CameraPreset::Overview);
                self.update_window_title();
            }
            KeyCode::KeyB => {
                self.mode = if self.mode == RenderMode::Backface {
                    RenderMode::Pbr
                } else {
                    RenderMode::Backface
                };
                self.update_window_title();
            }
            KeyCode::KeyN => {
                self.mode = if self.mode == RenderMode::Normals {
                    RenderMode::Pbr
                } else {
                    RenderMode::Normals
                };
                self.update_window_title();
            }
            KeyCode::KeyP => {
                self.physics_overlay = !self.physics_overlay;
                self.update_window_title();
            }
            KeyCode::F12 => {
                self.save_live_snapshot();
            }
            _ => {}
        }
    }

    fn save_live_snapshot(&mut self) {
        self.snapshot_counter += 1;
        let out_path = PathBuf::from(format!(
            "stage_preview_snap_{:03}.png",
            self.snapshot_counter
        ));
        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        let params = RenderFrameParams {
            width: gpu.config.width,
            height: gpu.config.height,
            camera: self.camera,
            right_camera_offset_cm: self.right_camera_offset_cm,
            mode: self.mode,
            physics_overlay: self.physics_overlay,
        };
        match render_offscreen_to_png(
            &gpu.device,
            &gpu.queue,
            &mut gpu.renderer,
            params,
            &gpu.left,
            gpu.right.as_ref(),
            &out_path,
        ) {
            Ok(()) => eprintln!("[stage-preview] saved snapshot -> {}", out_path.display()),
            Err(e) => eprintln!("[stage-preview] failed to save snapshot: {e}"),
        }
    }

    fn redraw(&mut self) {
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().clamp(0.0, 0.1);
        self.last_frame = now;
        self.update_camera_from_keys(dt);

        let Some(ref mut gpu) = self.gpu else {
            return;
        };
        if gpu.config.width == 0 || gpu.config.height == 0 {
            return;
        }

        let frame = match gpu.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                return;
            }
            wgpu::CurrentSurfaceTexture::Timeout
            | wgpu::CurrentSurfaceTexture::Occluded
            | wgpu::CurrentSurfaceTexture::Validation => return,
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("interactive-frame-encoder"),
            });
        gpu.renderer.render_frame(
            &mut RenderFrameTarget {
                device: &gpu.device,
                queue: &gpu.queue,
                encoder: &mut encoder,
                view: &view,
            },
            RenderFrameParams {
                width: gpu.config.width,
                height: gpu.config.height,
                camera: self.camera,
                right_camera_offset_cm: self.right_camera_offset_cm,
                mode: self.mode,
                physics_overlay: self.physics_overlay,
            },
            &gpu.left,
            gpu.right.as_ref(),
        );
        gpu.queue.submit([encoder.finish()]);
        gpu.queue.present(frame);
        gpu.window.request_redraw();
    }
}

impl ApplicationHandler for PreviewApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gpu.is_none() {
            if let Err(err) = self.init_gpu(event_loop) {
                self.init_error = Some(err);
                event_loop.exit();
            } else if let Some(ref gpu) = self.gpu {
                gpu.window.request_redraw();
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if let Some(ref mut gpu) = self.gpu
                    && new_size.width > 0
                    && new_size.height > 0
                {
                    gpu.config.width = new_size.width;
                    gpu.config.height = new_size.height;
                    gpu.surface.configure(&gpu.device, &gpu.config);
                    gpu.window.request_redraw();
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            let fresh = self.keys_held.insert(code);
                            if fresh && !event.repeat {
                                self.handle_key_press(code, event_loop);
                            }
                        }
                        ElementState::Released => {
                            self.keys_held.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                self.rmb_held = state == ElementState::Pressed;
                if !self.rmb_held {
                    self.last_cursor = None;
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.rmb_held {
                    if let Some((lx, ly)) = self.last_cursor {
                        let dx = (position.x - lx) as f32;
                        let dy = (position.y - ly) as f32;
                        self.camera.rotate(dx * 0.18, -dy * 0.18);
                    }
                    self.last_cursor = Some((position.x, position.y));
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll_y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(pos) => (pos.y as f32) * 0.05,
                };
                let factor = if scroll_y > 0.0 { 1.2 } else { 1.0 / 1.2 };
                self.base_speed_cm_s = (self.base_speed_cm_s * factor).clamp(200.0, 50_000.0);
            }
            WindowEvent::RedrawRequested => {
                self.redraw();
            }
            _ => {}
        }
    }
}
