use crate::queue::Outcome;
use crate::state::now_hms;
use acr_builder::{
    ExportOptions, ExportPhase, ExportProgressEvent, MaintenanceReport, check_installed,
    repair_installed, rollback_repair, run_stage_export_with_progress,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub(crate) enum JobRequest {
    Export {
        items: Vec<(String, String)>,
        workers: usize,
        install: bool,
        keep_wrcg: bool,
    },
    CheckInstalled {
        acr: PathBuf,
        profile: PathBuf,
    },
    PreviewRepairs {
        acr: PathBuf,
        profile: PathBuf,
    },
    RepairInstalled {
        acr: PathBuf,
        profile: PathBuf,
    },
    RollbackRepair {
        profile: PathBuf,
        repair_id: String,
    },
}

impl JobRequest {
    pub(crate) fn initial_phase(&self) -> String {
        match self {
            Self::Export { .. } => "Preparing export".into(),
            Self::CheckInstalled { .. } => "Checking installed maps".into(),
            Self::PreviewRepairs { .. } => "Previewing available repairs".into(),
            Self::RepairInstalled { .. } => "Repairing installed maps".into(),
            Self::RollbackRepair { repair_id, .. } => format!("Rolling back {repair_id}"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JobOutcome {
    Succeeded,
    NeedsAttention,
    Failed,
}

#[derive(Debug)]
pub(crate) enum JobEvent {
    Log(String),
    Phase(String),
    Progress {
        slug: String,
        event: ExportProgressEvent,
    },
    Variant {
        slug: String,
        outcome: Outcome,
    },
    Report(MaintenanceReport),
    Finished {
        outcome: JobOutcome,
        message: String,
    },
}

pub(crate) struct RunningJob {
    pub(crate) rx: Receiver<JobEvent>,
    pub(crate) log_file: Option<PathBuf>,
}

pub(crate) fn spawn_job(root: PathBuf, req: JobRequest) -> RunningJob {
    let (tx, rx) = mpsc::channel();
    let log_file = create_log_file(&root);
    let log_file_thread = log_file.clone();

    thread::spawn(move || {
        let tx = Mutex::new(tx);
        let emit = |event: JobEvent| {
            if let Ok(sender) = tx.lock() {
                let _ = sender.send(event);
            }
        };
        let log = |line: &str| {
            let stamped = format!("[{}] {line}", now_hms());
            if let Ok(sender) = tx.lock() {
                if let Some(ref p) = log_file_thread
                    && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p)
                {
                    let _ = writeln!(f, "{stamped}");
                }
                let _ = sender.send(JobEvent::Log(stamped));
            }
        };

        run_job_body(&root, &req, &emit, &log);
    });

    RunningJob { rx, log_file }
}

fn create_log_file(root: &Path) -> Option<PathBuf> {
    let logs = root.join("work").join("logs");
    fs::create_dir_all(&logs).ok()?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Some(logs.join(format!("rally_stage_binder_{stamp}.log")))
}

fn run_job_body(
    root: &Path,
    req: &JobRequest,
    emit: &(impl Fn(JobEvent) + Sync),
    log: &(impl Fn(&str) + Sync),
) {
    match req {
        JobRequest::Export {
            items,
            workers,
            install,
            keep_wrcg,
        } => {
            run_export_job(root, items, *workers, *install, *keep_wrcg, emit, log);
        }
        JobRequest::CheckInstalled { acr, profile } => run_check_job(root, acr, profile, emit, log),
        JobRequest::PreviewRepairs { acr, profile } => {
            run_repair_job(root, acr, profile, false, emit, log);
        }
        JobRequest::RepairInstalled { acr, profile } => {
            run_repair_job(root, acr, profile, true, emit, log);
        }
        JobRequest::RollbackRepair { profile, repair_id } => {
            run_rollback_job(profile, repair_id, emit, log);
        }
    }
}

fn format_phase_log(name: &str, event: &ExportProgressEvent) -> String {
    if event.total > 1 {
        let unit = if event.phase == ExportPhase::Terrain {
            "tiles"
        } else {
            "items"
        };
        format!("{name}: {} ({} {unit})", event.detail, event.total)
    } else {
        format!("{name}: {}", event.detail)
    }
}

fn run_export_job(
    root: &Path,
    items: &[(String, String)],
    workers: usize,
    install: bool,
    keep_wrcg: bool,
    emit: &(impl Fn(JobEvent) + Sync),
    log: &(impl Fn(&str) + Sync),
) {
    let mut failed = 0;
    for (i, (slug, name)) in items.iter().enumerate() {
        let phase = format!("Converting {name} | {} of {}", i + 1, items.len());
        log(&phase);
        emit(JobEvent::Phase(phase));
        emit(JobEvent::Variant {
            slug: slug.clone(),
            outcome: Outcome::Running,
        });
        let options = ExportOptions {
            slug: slug.clone(),
            workers,
            install,
            keep_wrcg,
            road_tile_resolution: None,
        };
        let last_phase = Mutex::new(None::<ExportPhase>);
        let last_waiting = AtomicBool::new(false);
        let outcome = match run_stage_export_with_progress(root, &options, &|event| {
            let phase_changed = last_phase
                .lock()
                .is_ok_and(|mut prev| prev.replace(event.phase) != Some(event.phase));
            if phase_changed && !event.waiting_for_game {
                log(&format_phase_log(name, &event));
            }
            let prev_waiting = last_waiting.swap(event.waiting_for_game, Ordering::AcqRel);
            if event.waiting_for_game && !prev_waiting {
                log("Waiting for Assetto Corsa Rally to close...");
            }
            emit(JobEvent::Progress {
                slug: slug.clone(),
                event,
            });
        }) {
            Ok(s) => {
                let metrics = format!(
                    "{:.1} s | {} terrain tiles | {} cells | {} textures | {} mips | {} reflections | {} colliders | {} grass groups | {} crowds | {} chunks",
                    s.elapsed_secs,
                    s.terrain_tiles,
                    s.wp_cells,
                    s.pbr_orm_textures,
                    s.svt_mips,
                    s.reflection_captures,
                    s.simple_colliders,
                    s.grass_containers,
                    s.crowd_spawners,
                    s.iostore_chunks
                );
                log(&format!("{name}: {metrics}"));
                Outcome::Success(metrics)
            }
            Err(error) => {
                failed += 1;
                log(&format!("ERROR: {name}: {error:#}"));
                Outcome::Failed(format!("{error:#}"))
            }
        };
        emit(JobEvent::Variant {
            slug: slug.clone(),
            outcome,
        });
    }
    let outcome = if failed == 0 {
        JobOutcome::Succeeded
    } else if failed == items.len() {
        JobOutcome::Failed
    } else {
        JobOutcome::NeedsAttention
    };
    let verb = if install { "installed" } else { "built" };
    let message = format!("{} {verb} | {failed} failed", items.len() - failed);
    log(&message);
    emit(JobEvent::Finished { outcome, message });
}

fn run_check_job(
    root: &Path,
    acr: &Path,
    profile: &Path,
    emit: &(impl Fn(JobEvent) + Sync),
    log: &(impl Fn(&str) + Sync),
) {
    log(&format!(
        "Checking installed maps in {} against ACR {}",
        profile.display(),
        acr.display()
    ));
    match check_installed(root, acr, profile) {
        Ok(report) => emit_report("Installed map check", report, emit, log),
        Err(e) => {
            let msg = format!("Installed map check failed: {e:#}");
            log(&format!("ERROR: {msg}"));
            emit(JobEvent::Finished {
                outcome: JobOutcome::Failed,
                message: msg,
            });
        }
    }
}

fn run_repair_job(
    root: &Path,
    acr: &Path,
    profile: &Path,
    apply: bool,
    emit: &(impl Fn(JobEvent) + Sync),
    log: &(impl Fn(&str) + Sync),
) {
    let title = if apply {
        log(&format!(
            "Applying lossless journaled repairs in {}",
            profile.display()
        ));
        emit(JobEvent::Phase(
            "Applying journaled repairs (waiting if ACR is running)".into(),
        ));
        "Installed map repair"
    } else {
        log(&format!(
            "Previewing repairs (dry-run) in {}",
            profile.display()
        ));
        "Repair preview"
    };
    match repair_installed(root, acr, profile, apply) {
        Ok(report) => emit_report(title, report, emit, log),
        Err(e) => {
            let msg = format!("{title} failed: {e:#}");
            log(&format!("ERROR: {msg}"));
            emit(JobEvent::Finished {
                outcome: JobOutcome::Failed,
                message: msg,
            });
        }
    }
}

fn run_rollback_job(
    profile: &Path,
    repair_id: &str,
    emit: &(impl Fn(JobEvent) + Sync),
    log: &(impl Fn(&str) + Sync),
) {
    log(&format!(
        "Rolling back repair journal {repair_id} in {}",
        profile.display()
    ));
    match rollback_repair(profile, repair_id) {
        Ok(()) => {
            let msg = format!("Successfully rolled back {repair_id}.");
            log(&msg);
            emit(JobEvent::Finished {
                outcome: JobOutcome::Succeeded,
                message: msg,
            });
        }
        Err(e) => {
            let msg = format!("Rollback failed for {repair_id}: {e:#}");
            log(&format!("ERROR: {msg}"));
            emit(JobEvent::Finished {
                outcome: JobOutcome::Failed,
                message: msg,
            });
        }
    }
}

fn emit_report(
    title: &str,
    report: MaintenanceReport,
    emit: &(impl Fn(JobEvent) + Sync),
    log: &(impl Fn(&str) + Sync),
) {
    if let Ok(pretty) = serde_json::to_string_pretty(&report) {
        for line in pretty.lines() {
            log(line);
        }
    }
    let exit_code = report.exit_code();
    let status_pretty = report.status.replace('_', " ");
    let msg = format!(
        "{title}: {status_pretty} ({} container(s) checked, {} repair(s), {} issue(s)).",
        report.containers_checked,
        report.repairs.len(),
        report.issues.len()
    );
    emit(JobEvent::Report(report));
    emit(JobEvent::Finished {
        outcome: if exit_code == 0 {
            JobOutcome::Succeeded
        } else {
            JobOutcome::NeedsAttention
        },
        message: msg,
    });
}
