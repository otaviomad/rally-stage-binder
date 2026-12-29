use anyhow::Result;
use stage_preview::cli::CliArgs;
use stage_preview::interactive::run_interactive_window;
use stage_preview::scene::{
    LoadOptions, compute_shared_presets, load_stage_scene, print_parity_telemetry,
};
use stage_preview::snapshot::run_headless_snapshot;
use std::time::Instant;

fn main() -> Result<()> {
    let args = CliArgs::parse_from_iter(std::env::args())?;
    if args.show_help {
        eprint!("{}", CliArgs::help_text());
        return Ok(());
    }

    let t0 = Instant::now();
    let load_opts = LoadOptions {
        max_tex_dim: args.max_tex_dim,
        usmap_path: args.usmap.clone(),
        enable_proxies: args.flags.enable_proxies,
    };

    let left_scene = load_stage_scene(&args.left, &load_opts)?;
    let right_scene = match args.right.as_deref() {
        Some(right_dir) => Some(load_stage_scene(right_dir, &load_opts)?),
        None => None,
    };
    let sync = compute_shared_presets(&left_scene, right_scene.as_ref(), args.flags.align_origins);
    print_parity_telemetry(
        &left_scene,
        right_scene.as_ref(),
        sync.right_camera_offset_cm,
    );

    eprintln!(
        "[stage-preview] scenes loaded in {:.2}s",
        t0.elapsed().as_secs_f64()
    );

    if let Some(ref snapshot_path) = args.snapshot {
        let written = run_headless_snapshot(
            &args,
            &left_scene,
            right_scene.as_ref(),
            sync,
            snapshot_path,
        )?;
        eprintln!(
            "[stage-preview] wrote {} snapshot(s) in {:.2}s total",
            written.len(),
            t0.elapsed().as_secs_f64()
        );
        return Ok(());
    }

    run_interactive_window(&args, left_scene, right_scene, sync)
}
