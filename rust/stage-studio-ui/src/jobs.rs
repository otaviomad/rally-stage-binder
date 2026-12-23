use crate::state::now_hms;
use acr_builder::{
    ExportOptions, MaintenanceReport, check_installed, repair_installed, rollback_repair,
    run_stage_export,
};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub enum JobRequest {
    ExportStage {
        slug: String,
        display_name: String,
        workers: usize,
        install: bool,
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
    pub fn initial_phase(&self) -> String {
        match self {
            Self::ExportStage { display_name, .. } => {
                format!("Exporting {display_name}…")
            }
            Self::CheckInstalled { .. } => "Checking installed maps…".into(),
            Self::PreviewRepairs { .. } => "Previewing available repairs…".into(),
            Self::RepairInstalled { .. } => "Repairing installed maps…".into(),
            Self::RollbackRepair { repair_id, .. } => {
                format!("Rolling back {repair_id}…")
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum JobEvent {
    Log(String),
    Phase(String),
    Report(MaintenanceReport),
    Finished {
        ok: bool,
        attention: bool,
        message: String,
    },
}

pub struct RunningJob {
    pub rx: Receiver<JobEvent>,
    pub log_file: Option<PathBuf>,
}

pub fn spawn_job(root: PathBuf, req: JobRequest) -> RunningJob {
    let (tx, rx) = mpsc::channel();
    let log_file = create_log_file(&root);
    let log_file_thread = log_file.clone();

    thread::spawn(move || {
        let log = |line: &str| {
            let stamped = format!("[{}] {}", now_hms(), line);
            if let Some(ref p) = log_file_thread
                && let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p)
            {
                let _ = writeln!(f, "{stamped}");
            }
            let _ = tx.send(JobEvent::Log(stamped));
        };

        run_job_body(&root, &req, &tx, &log);
    });

    RunningJob { rx, log_file }
}

fn create_log_file(root: &Path) -> Option<PathBuf> {
    let logs = root.join("work").join("logs");
    fs::create_dir_all(&logs).ok()?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Some(logs.join(format!("stagestudio_rust_{stamp}.log")))
}

fn run_job_body(
    root: &Path,
    req: &JobRequest,
    tx: &Sender<JobEvent>,
    log: &impl Fn(&str),
) {
    match req {
        JobRequest::ExportStage {
            slug,
            display_name,
            workers,
            install,
        } => {
            log(&format!(
                "Starting pure-Rust export for '{display_name}' (slug={slug}, workers={workers}, install={install})"
            ));
            let _ = tx.send(JobEvent::Phase(format!(
                "Exporting {display_name} ({workers} workers)…"
            )));
            let opts = ExportOptions {
                slug: slug.clone(),
                workers: *workers,
                install: *install,
                keep_wrcg: false,
            };
            match run_stage_export(root, &opts) {
                Ok(summary) => {
                    if let Ok(pretty) = serde_json::to_string_pretty(&summary) {
                        for line in pretty.lines() {
                            log(line);
                        }
                    }
                    let msg = if *install {
                        format!("Export completed and installed: {display_name}.")
                    } else {
                        format!("Export completed (not installed): {display_name}.")
                    };
                    log(&msg);
                    let _ = tx.send(JobEvent::Finished {
                        ok: true,
                        attention: false,
                        message: msg,
                    });
                }
                Err(e) => {
                    let msg = format!("Export failed for {display_name}: {e:#}");
                    log(&format!("ERROR: {msg}"));
                    let _ = tx.send(JobEvent::Finished {
                        ok: false,
                        attention: false,
                        message: msg,
                    });
                }
            }
        }

        JobRequest::CheckInstalled { acr, profile } => {
            log(&format!(
                "Checking installed maps in {} against ACR {}",
                profile.display(),
                acr.display()
            ));
            match check_installed(root, acr, profile) {
                Ok(report) => emit_report("Installed map check", report, tx, log),
                Err(e) => {
                    let msg = format!("Installed map check failed: {e:#}");
                    log(&format!("ERROR: {msg}"));
                    let _ = tx.send(JobEvent::Finished {
                        ok: false,
                        attention: false,
                        message: msg,
                    });
                }
            }
        }

        JobRequest::PreviewRepairs { acr, profile } => {
            log(&format!(
                "Previewing repairs (dry-run) in {}",
                profile.display()
            ));
            match repair_installed(root, acr, profile, false) {
                Ok(report) => emit_report("Repair preview", report, tx, log),
                Err(e) => {
                    let msg = format!("Repair preview failed: {e:#}");
                    log(&format!("ERROR: {msg}"));
                    let _ = tx.send(JobEvent::Finished {
                        ok: false,
                        attention: false,
                        message: msg,
                    });
                }
            }
        }

        JobRequest::RepairInstalled { acr, profile } => {
            log(&format!(
                "Applying lossless journaled repairs in {}",
                profile.display()
            ));
            let _ = tx.send(JobEvent::Phase(
                "Applying journaled repairs (waiting if ACR is running)…".into(),
            ));
            match repair_installed(root, acr, profile, true) {
                Ok(report) => emit_report("Installed map repair", report, tx, log),
                Err(e) => {
                    let msg = format!("Installed map repair failed: {e:#}");
                    log(&format!("ERROR: {msg}"));
                    let _ = tx.send(JobEvent::Finished {
                        ok: false,
                        attention: false,
                        message: msg,
                    });
                }
            }
        }

        JobRequest::RollbackRepair { profile, repair_id } => {
            log(&format!(
                "Rolling back repair journal {repair_id} in {}",
                profile.display()
            ));
            match rollback_repair(profile, repair_id) {
                Ok(()) => {
                    let msg = format!("Successfully rolled back {repair_id}.");
                    log(&msg);
                    let _ = tx.send(JobEvent::Finished {
                        ok: true,
                        attention: false,
                        message: msg,
                    });
                }
                Err(e) => {
                    let msg = format!("Rollback failed for {repair_id}: {e:#}");
                    log(&format!("ERROR: {msg}"));
                    let _ = tx.send(JobEvent::Finished {
                        ok: false,
                        attention: false,
                        message: msg,
                    });
                }
            }
        }
    }
}

fn emit_report(
    title: &str,
    report: MaintenanceReport,
    tx: &Sender<JobEvent>,
    log: &impl Fn(&str),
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
    let _ = tx.send(JobEvent::Report(report));
    let _ = tx.send(JobEvent::Finished {
        ok: true,
        attention: exit_code != 0,
        message: msg,
    });
}
