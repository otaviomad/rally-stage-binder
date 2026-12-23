use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use stage_core::fs_ops::{PidLock, atomic_write_json, is_acr_running, random_hex, sha256_file};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;
use ue_asset::CompatDatabase;
use ue_iostore::{IoStoreToc, needs_repack, repair_bootstrap, scan_triplets};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepairItem {
    pub file: String,
    pub rule: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaintenanceReport {
    pub status: String, // "verified" | "needs_repair" | "applied" | "attention_required" | "unsupported_game"
    pub profile: PathBuf,
    pub acr_install: PathBuf,
    pub containers_checked: usize,
    pub repairs: Vec<RepairItem>,
    pub issues: Vec<String>,
    pub rollback_id: Option<String>,
}

impl MaintenanceReport {
    /// Exit codes matching README.md & `wr_maintenance.py`:
    /// 0 = clean/applied, 2 = repairs available, 3 = unresolved/unsupported.
    pub fn exit_code(&self) -> i32 {
        match self.status.as_str() {
            "verified" | "applied" => 0,
            "needs_repair" => 2,
            _ => 3,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalFileEntry {
    pub name: String,
    pub before: Option<String>,
    pub after: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RepairJournal {
    pub repair_id: String,
    pub status: String, // "preparing" | "prepared" | "applying" | "applied" | "rolled_back" | "rollback_failed"
    pub profile: PathBuf,
    pub files: Vec<JournalFileEntry>,
}

pub fn backup_root(profile: &Path) -> Result<PathBuf> {
    let resolved = profile
        .canonicalize()
        .unwrap_or_else(|_| profile.to_path_buf());
    let grandparent = resolved
        .parent()
        .and_then(|p| p.parent())
        .ok_or_else(|| anyhow::anyhow!("Cannot resolve backup root for {}", profile.display()))?;
    Ok(grandparent.join("previous-stage-maintenance"))
}

fn check_no_interrupted_repairs(profile: &Path) -> Result<()> {
    let b_root = backup_root(profile)?;
    if !b_root.is_dir() {
        return Ok(());
    }
    for entry in fs::read_dir(&b_root)? {
        let dir = entry?.path();
        let jpath = dir.join("journal.json");
        if !jpath.is_file() {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&jpath)
            && let Ok(j) = serde_json::from_str::<RepairJournal>(&text)
            && (j.status == "applying" || j.status == "rollback_failed")
        {
            bail!(
                "Interrupted repair detected ({}). Run `rollback-repair {}` first.",
                j.status,
                j.repair_id
            );
        }
    }
    Ok(())
}

fn acquire_profile_lock(profile: &Path) -> Result<PidLock> {
    let parent = profile
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Profile path has no parent: {}", profile.display()))?;
    PidLock::acquire(parent.join(".wrcg-maintenance.lock"))
}

/// Pure-Rust `check-installed` audit:
/// Verifies game ABI (`global.utoc`), scans WRCG containers in `profile`, checks triplet completeness,
/// parses TOC v8 headers, detects compressed bootstrap blocks (`bootstrap-storage`), and reports issues.
pub fn check_installed(
    tool_root: &Path,
    acr_install: &Path,
    profile: &Path,
) -> Result<MaintenanceReport> {
    let _lock = acquire_profile_lock(profile)?;
    check_no_interrupted_repairs(profile)?;

    let mut repairs = Vec::new();
    let mut issues = Vec::new();

    // 1. Verify ACR game catalog ABI
    if let Ok(compat) = CompatDatabase::load(tool_root) {
        let stock_paks = acr_install.join("acr").join("Content").join("Paks");
        if let Err(e) = compat.verify_acr_catalog(&stock_paks) {
            return Ok(MaintenanceReport {
                status: "unsupported_game".into(),
                profile: profile.to_path_buf(),
                acr_install: acr_install.to_path_buf(),
                containers_checked: 0,
                repairs,
                issues: vec![e.to_string()],
                rollback_id: None,
            });
        }
    }

    // 2. Scan installed containers in profile
    let triplets = scan_triplets(profile)?;
    let mut checked = 0usize;

    for t in &triplets {
        let is_wrcg = t.stem.contains("Wrcg");
        if !is_wrcg {
            continue;
        }
        checked += 1;
        if !t.complete {
            issues.push(format!(
                "Incomplete container triplet for {} (missing .pak/.ucas/.utoc sibling)",
                t.stem
            ));
            continue;
        }
        match IoStoreToc::open(&t.utoc) {
            Ok(toc) => {
                // Only flag bootstrap blocks that were erroneously compressed
                let bad_boot = toc
                    .bootstrap_blocks
                    .iter()
                    .any(|&b| toc.blocks[b].method_index != 0);
                if bad_boot {
                    let file = t
                        .utoc
                        .file_name()
                        .map_or_else(|| t.stem.clone(), |n| n.to_string_lossy().into_owned());
                    repairs.push(RepairItem {
                        file,
                        rule: "bootstrap-storage".into(),
                        detail: "Container has compressed ScriptObjects/ContainerHeader bootstrap blocks".into(),
                    });
                } else if needs_repack(&toc) {
                    // Valid uncompressed container is left intact per README policy
                }
            }
            Err(e) => {
                issues.push(format!("Corrupt IoStore TOC {}: {e}", t.utoc.display()));
            }
        }
    }

    let status = if !issues.is_empty() {
        "attention_required"
    } else if !repairs.is_empty() {
        "needs_repair"
    } else {
        "verified"
    };

    Ok(MaintenanceReport {
        status: status.into(),
        profile: profile.to_path_buf(),
        acr_install: acr_install.to_path_buf(),
        containers_checked: checked,
        repairs,
        issues,
        rollback_id: None,
    })
}

/// Pure-Rust `repair-installed` (dry-run by default; `--apply` executes journaled lossless repairs).
pub fn repair_installed(
    tool_root: &Path,
    acr_install: &Path,
    profile: &Path,
    apply: bool,
) -> Result<MaintenanceReport> {
    let mut report = check_installed(tool_root, acr_install, profile)?;
    if !apply || report.repairs.is_empty() || !report.issues.is_empty() {
        return Ok(report);
    }

    let _lock = acquire_profile_lock(profile)?;
    wait_for_acr_exit();

    let repair_id = format!("repair-{}", random_hex(8));
    let j_dir = backup_root(profile)?.join(&repair_id);
    let before_dir = j_dir.join("before");
    let after_dir = j_dir.join("after");
    fs::create_dir_all(&before_dir)?;
    fs::create_dir_all(&after_dir)?;

    let mut journal_entries = Vec::new();
    let mut staged_triplets: Vec<(PathBuf, PathBuf)> = Vec::new();

    for item in &report.repairs {
        if item.rule == "bootstrap-storage" {
            let src_toc = profile.join(&item.file);
            let dst_toc = after_dir.join(&item.file);
            repair_bootstrap(&src_toc, &dst_toc)
                .with_context(|| format!("Failed bootstrap repair for {}", src_toc.display()))?;

            for ext in ["pak", "ucas", "utoc"] {
                let s = src_toc.with_extension(ext);
                let d = dst_toc.with_extension(ext);
                let fname = s
                    .file_name()
                    .ok_or_else(|| anyhow::anyhow!("Missing file name on {}", s.display()))?
                    .to_string_lossy()
                    .into_owned();
                let before_hash = if s.is_file() {
                    fs::copy(&s, before_dir.join(&fname))?;
                    Some(sha256_file(&s)?)
                } else {
                    None
                };
                let after_hash = if d.is_file() {
                    Some(sha256_file(&d)?)
                } else {
                    None
                };
                journal_entries.push(JournalFileEntry {
                    name: fname,
                    before: before_hash,
                    after: after_hash,
                });
                if d.is_file() {
                    staged_triplets.push((d, s));
                }
            }
        }
    }

    let mut journal = RepairJournal {
        repair_id: repair_id.clone(),
        status: "applying".into(),
        profile: profile.to_path_buf(),
        files: journal_entries,
    };
    atomic_write_json(&j_dir.join("journal.json"), &journal)?;

    // Publish atomically
    for (staged, target) in &staged_triplets {
        let tmp = target.with_extension("wr_tmp");
        fs::copy(staged, &tmp)?;
        fs::rename(&tmp, target)?;
    }

    journal.status = "applied".into();
    atomic_write_json(&j_dir.join("journal.json"), &journal)?;

    report.status = "applied".into();
    report.rollback_id = Some(repair_id);
    Ok(report)
}

fn is_valid_repair_id(repair_id: &str) -> bool {
    repair_id.strip_prefix("repair-").is_some_and(|hex| {
        hex.len() == 16 && hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    })
}

/// Pure-Rust `rollback-repair <repair_id>` with SHA-256 tamper protection.
pub fn rollback_repair(profile: &Path, repair_id: &str) -> Result<()> {
    if !is_valid_repair_id(repair_id) {
        bail!("Invalid repair ID '{repair_id}' (expected repair-<16 hex>)");
    }
    let _lock = acquire_profile_lock(profile)?;
    if is_acr_running() {
        bail!("Close Assetto Corsa Rally before rolling back a repair");
    }

    let j_dir = backup_root(profile)?.join(repair_id);
    let j_path = j_dir.join("journal.json");
    let text = fs::read_to_string(&j_path)
        .with_context(|| format!("Repair journal not found: {}", j_path.display()))?;
    let mut journal: RepairJournal = serde_json::from_str(&text)?;

    // Verify no later installation modified tracked files
    let mut verified_backups: BTreeMap<String, Option<PathBuf>> = BTreeMap::new();
    for entry in &journal.files {
        let live = profile.join(&entry.name);
        let current_sha = if live.is_file() {
            Some(sha256_file(&live)?)
        } else {
            None
        };
        if current_sha != entry.after && current_sha != entry.before {
            bail!(
                "Refusing rollback: {} was modified after repair {}",
                entry.name,
                repair_id
            );
        }
        if let Some(ref b_sha) = entry.before {
            let backup = j_dir.join("before").join(&entry.name);
            if !backup.is_file() || &sha256_file(&backup)? != b_sha {
                bail!("Corrupt or missing backup file for {}", entry.name);
            }
            verified_backups.insert(entry.name.clone(), Some(backup));
        } else {
            verified_backups.insert(entry.name.clone(), None);
        }
    }

    for (name, backup_opt) in verified_backups {
        let live = profile.join(&name);
        match backup_opt {
            Some(backup) => {
                let tmp = live.with_extension("wr_rb_tmp");
                fs::copy(&backup, &tmp)?;
                fs::rename(&tmp, &live)?;
            }
            None => {
                if live.is_file() {
                    fs::remove_file(&live)?;
                }
            }
        }
    }

    journal.status = "rolled_back".into();
    atomic_write_json(&j_path, &journal)?;
    Ok(())
}

fn wait_for_acr_exit() {
    while is_acr_running() {
        eprintln!("Waiting for Assetto Corsa Rally to close...");
        thread::sleep(Duration::from_secs(2));
    }
}
