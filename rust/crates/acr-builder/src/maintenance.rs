use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use stage_core::fs_ops::{
    PidLock, atomic_write_json, is_acr_running, random_hex, remove_dir_retry, sha256_file,
};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime};
use ue_asset::CompatDatabase;
use ue_iostore::{IoStoreToc, needs_repack, repair_bootstrap, scan_triplets};

/// Default number of completed backup snapshots retained per stage inside
/// `previous-stage-maintenance` after a commit.
pub const DEFAULT_BACKUP_RETENTION_PER_STAGE: usize = 1;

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

    if let Err(err) = prune_backup_snapshots(profile, DEFAULT_BACKUP_RETENTION_PER_STAGE) {
        eprintln!("Warning: backup retention pruning failed: {err}");
    }

    report.status = "applied".into();
    report.rollback_id = Some(repair_id);
    Ok(report)
}

fn extract_stage_slug_from_filename(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    let base = lower.rsplit('.').nth(1).unwrap_or(&lower);
    let stem = base.rsplit_once('-').map_or(base, |(_, tail)| tail);
    if let Some(rest) = stem.strip_prefix("wrcgzzstage_") {
        let slug = rest.strip_suffix("_p").unwrap_or(rest);
        let slug = slug
            .rsplit_once('_')
            .filter(|(_, prio)| !prio.is_empty() && prio.bytes().all(|b| b.is_ascii_digit()))
            .map_or(slug, |(s, _)| s);
        if !slug.is_empty() {
            return Some(slug.to_string());
        }
    }
    if stem.starts_with("wrcgmenu") {
        return Some("menu".to_string());
    }
    if stem.contains("wrcg") {
        let cleaned = stem.strip_suffix("_p").unwrap_or(stem);
        let cleaned = cleaned
            .rsplit_once('_')
            .filter(|(_, prio)| !prio.is_empty() && prio.bytes().all(|b| b.is_ascii_digit()))
            .map_or(cleaned, |(s, _)| s);
        if !cleaned.is_empty() {
            return Some(cleaned.to_string());
        }
    }
    None
}

fn snapshot_group_keys(journal: &serde_json::Value) -> Option<Vec<String>> {
    let status = journal.get("status").and_then(serde_json::Value::as_str)?;
    if !matches!(status, "applied" | "rolled_back") {
        return None;
    }
    if journal.get("deploy_id").is_some() || journal.get("slug").is_some() {
        let slug = journal
            .get("slug")
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| "unknown".to_string(), str::to_ascii_lowercase);
        return Some(vec![format!("deploy:{slug}")]);
    }
    if let Some(files) = journal.get("files").and_then(serde_json::Value::as_array) {
        let mut keys = Vec::new();
        for entry in files {
            if let Some(name) = entry.get("name").and_then(serde_json::Value::as_str)
                && let Some(slug) = extract_stage_slug_from_filename(name)
            {
                let key = format!("repair:{slug}");
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        if keys.is_empty() {
            keys.push("repair:unknown".to_string());
        }
        return Some(keys);
    }
    None
}

struct SnapshotEntry {
    path: PathBuf,
    dir_name: String,
    timestamp: Option<SystemTime>,
    group_keys: Vec<String>,
}

/// Prune completed backup snapshots inside `backup_root`, keeping only the newest
/// `keep_per_stage` snapshots per `(kind, stage)` group (`deploy:<slug>`, `repair:<slug>`).
///
/// Active/interrupted journals (`applying`, `rollback_failed`, `preparing`, `prepared`) and
/// directories without a readable `journal.json` are never deleted. Directories are removed with
/// [`stage_core::fs_ops::remove_dir_retry`] for Windows file-lock resilience.
pub fn prune_backup_dir(backup_root: &Path, keep_per_stage: usize) -> Result<Vec<PathBuf>> {
    if !backup_root.is_dir() {
        return Ok(Vec::new());
    }
    let mut snapshots = Vec::new();
    for entry in fs::read_dir(backup_root)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let j_path = path.join("journal.json");
        if !j_path.is_file() {
            continue;
        }
        let Ok(text) = fs::read_to_string(&j_path) else {
            continue;
        };
        let Ok(journal) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        let Some(group_keys) = snapshot_group_keys(&journal) else {
            continue;
        };
        let timestamp = fs::metadata(&j_path)
            .and_then(|m| m.modified())
            .ok()
            .or_else(|| fs::metadata(&path).and_then(|m| m.modified()).ok());
        let dir_name = entry.file_name().to_string_lossy().into_owned();
        snapshots.push(SnapshotEntry {
            path,
            dir_name,
            timestamp,
            group_keys,
        });
    }

    let mut groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, snap) in snapshots.iter().enumerate() {
        for key in &snap.group_keys {
            groups.entry(key.clone()).or_default().push(idx);
        }
    }

    let mut keep: HashSet<usize> = HashSet::new();
    for indices in groups.values_mut() {
        indices.sort_by(|&a, &b| {
            snapshots[b]
                .timestamp
                .cmp(&snapshots[a].timestamp)
                .then_with(|| snapshots[b].dir_name.cmp(&snapshots[a].dir_name))
        });
        for &idx in indices.iter().take(keep_per_stage) {
            keep.insert(idx);
        }
    }

    let mut removed = Vec::new();
    for (idx, snap) in snapshots.into_iter().enumerate() {
        if keep.contains(&idx) {
            continue;
        }
        remove_dir_retry(&snap.path).with_context(|| {
            format!(
                "Failed to prune old backup snapshot {}",
                snap.path.display()
            )
        })?;
        removed.push(snap.path);
    }
    Ok(removed)
}

/// Prune completed backup snapshots inside [`backup_root(profile)`], keeping the newest
/// `keep_per_stage` snapshots per stage.
pub fn prune_backup_snapshots(profile: &Path, keep_per_stage: usize) -> Result<Vec<PathBuf>> {
    prune_backup_dir(&backup_root(profile)?, keep_per_stage)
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::time::UNIX_EPOCH;

    fn write_fake_snapshot(
        root: &Path,
        name: &str,
        journal: &serde_json::Value,
        secs_since_epoch: u64,
    ) -> PathBuf {
        let dir = root.join(name);
        fs::create_dir_all(dir.join("before")).expect("create snapshot before dir");
        fs::write(dir.join("before").join("dummy.utoc"), b"backup").expect("write dummy backup");
        let j_path = dir.join("journal.json");
        let text = serde_json::to_string_pretty(journal).expect("serialize journal");
        fs::write(&j_path, text).expect("write journal");
        let file = File::options()
            .write(true)
            .open(&j_path)
            .expect("open journal for mtime");
        file.set_modified(UNIX_EPOCH + Duration::from_secs(secs_since_epoch))
            .expect("set journal modified time");
        dir
    }

    #[test]
    fn prune_backup_dir_keeps_newest_one_snapshot_per_stage_and_preserves_active_journals() {
        let root = std::env::temp_dir().join(format!("wrcg-maint-prune-{}", random_hex(8)));
        fs::create_dir_all(&root).expect("create temp backup root");

        let mut jp_dirs = Vec::new();
        for i in 1..=5u64 {
            let j = serde_json::json!({
                "deploy_id": format!("deploy-000000000000000{i}"),
                "slug": "JP_Japan",
                "status": "applied",
            });
            jp_dirs.push(write_fake_snapshot(
                &root,
                &format!("2026-12-0{i}_deploy-jp"),
                &j,
                1_700_000_000 + i * 60,
            ));
        }
        // Active/interrupted snapshot older than everything must never be pruned.
        let active_dir = write_fake_snapshot(
            &root,
            "2026-11-01_deploy-applying",
            &serde_json::json!({
                "deploy_id": "deploy-aaaaaaaaaaaaaaaa",
                "slug": "JP_Japan",
                "status": "applying",
            }),
            1_600_000_000,
        );
        // Separate stage retains its own snapshot.
        let mx_dir = write_fake_snapshot(
            &root,
            "2026-11-10_deploy-mx",
            &serde_json::json!({
                "deploy_id": "deploy-bbbbbbbbbbbbbbbb",
                "slug": "MX_Mexico",
                "status": "applied",
            }),
            1_650_000_000,
        );
        // Four repair snapshots for one stage keep only the newest 1.
        let mut rep_dirs = Vec::new();
        for i in 1..=4u64 {
            let j = serde_json::json!({
                "repair_id": format!("repair-000000000000000{i}"),
                "status": "applied",
                "files": [{ "name": "pakchunk99-WrcgZZStage_JP_Japan_70_P.utoc" }],
            });
            rep_dirs.push(write_fake_snapshot(
                &root,
                &format!("2026-12-0{i}_repair-jp"),
                &j,
                1_710_000_000 + i * 60,
            ));
        }

        let removed =
            prune_backup_dir(&root, DEFAULT_BACKUP_RETENTION_PER_STAGE).expect("prune backups");
        assert_eq!(
            removed.len(),
            7,
            "expected 4 jp deploys + 3 jp repairs pruned, got {removed:?}"
        );

        assert!(!jp_dirs[0].exists());
        assert!(!jp_dirs[1].exists());
        assert!(!jp_dirs[2].exists());
        assert!(!jp_dirs[3].exists());
        assert!(jp_dirs[4].exists());

        assert!(active_dir.exists(), "active applying snapshot must survive");
        assert!(mx_dir.exists(), "other stage snapshot must survive");

        assert!(!rep_dirs[0].exists());
        assert!(!rep_dirs[1].exists());
        assert!(!rep_dirs[2].exists());
        assert!(rep_dirs[3].exists());

        let _ = remove_dir_retry(&root);
    }
}
