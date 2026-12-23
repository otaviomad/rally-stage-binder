use anyhow::{Context, Result};
use regex::Regex;
use stage_core::config::STAGE_PREFIX;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::hash::BuildHasher;
use std::path::{Path, PathBuf};

pub const TRIPLET_SUFFIXES: [&str; 3] = ["pak", "ucas", "utoc"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstalledState {
    Installed,
    Incomplete,
}

#[derive(Debug, Clone)]
pub struct TripletInfo {
    pub stem: String,
    pub utoc: PathBuf,
    pub priority: i64,
    pub complete: bool,
}

/// Exact port of `wr_gui.py:installed_stage_states`:
/// Recognizes `pakchunk99-WrcgZZStage_<slug>(?:_(\d+))?_P.utoc`, longest slug first,
/// picks highest generation, and verifies `.pak`/`.ucas`/`.utoc` triplet completeness.
pub fn installed_stage_states(
    profile: &Path,
    slugs: &[String],
) -> Result<BTreeMap<String, InstalledState>> {
    if !profile.is_dir() {
        return Ok(BTreeMap::new());
    }
    let mut files = HashSet::new();
    let mut utocs = Vec::new();
    for entry in fs::read_dir(profile)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            files.insert(name.to_string());
            if path.extension().and_then(|e| e.to_str()) == Some("utoc") {
                utocs.push((name.to_string(), path));
            }
        }
    }

    let mut sorted_slugs: Vec<String> = slugs.to_vec();
    sorted_slugs.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    sorted_slugs.dedup();

    let mut patterns: Vec<(String, Regex)> = Vec::with_capacity(sorted_slugs.len());
    for slug in sorted_slugs {
        let pat = format!(
            r"^{}_{}(?:_(\d+))?_P\.utoc$",
            regex::escape(STAGE_PREFIX),
            regex::escape(&slug)
        );
        let re = Regex::new(&pat).with_context(|| format!("Invalid stage regex '{pat}'"))?;
        patterns.push((slug, re));
    }

    let mut candidates: BTreeMap<String, Vec<(i64, PathBuf)>> = BTreeMap::new();
    for (name, path) in utocs {
        for (slug, re) in &patterns {
            if let Some(caps) = re.captures(&name) {
                let ver = caps
                    .get(1)
                    .and_then(|m| m.as_str().parse::<i64>().ok())
                    .unwrap_or(-1);
                candidates
                    .entry(slug.clone())
                    .or_default()
                    .push((ver, path));
                break;
            }
        }
    }

    let mut states = BTreeMap::new();
    for (slug, mut versions) in candidates {
        versions.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let Some((_, toc)) = versions.pop() else {
            continue;
        };
        let complete = TRIPLET_SUFFIXES.iter().all(|ext| {
            toc.with_extension(ext)
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| files.contains(n))
        });
        states.insert(
            slug,
            if complete {
                InstalledState::Installed
            } else {
                InstalledState::Incomplete
            },
        );
    }
    Ok(states)
}

/// Scan all `.utoc` triplets in a directory sorted by `(priority, lowercase_name)`.
pub fn scan_triplets(dir: &Path) -> Result<Vec<TripletInfo>> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let prio_re = Regex::new(r"_(\d+)_P\.utoc$").context("Invalid priority regex")?;
    let mut out = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|e| e.to_str()) != Some("utoc") {
            continue;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let priority = prio_re
            .captures(&name)
            .and_then(|c| c.get(1))
            .and_then(|m| m.as_str().parse::<i64>().ok())
            .unwrap_or(-1);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let complete = TRIPLET_SUFFIXES
            .iter()
            .all(|ext| path.with_extension(ext).is_file());
        out.push(TripletInfo {
            stem,
            utoc: path,
            priority,
            complete,
        });
    }
    out.sort_by(|a, b| {
        a.priority.cmp(&b.priority).then_with(|| {
            a.stem
                .to_ascii_lowercase()
                .cmp(&b.stem.to_ascii_lowercase())
        })
    });
    Ok(out)
}

/// Compute next patch priority across directories (`max(max_ours, max_other + 1)`),
/// matching `wr_mounts.py:patch_priority`.
pub fn patch_priority<S: BuildHasher>(
    dirs: &[&Path],
    managed_stems: &HashSet<String, S>,
) -> Result<u64> {
    let mut max_ours: i64 = 0;
    let mut max_other: i64 = 0;
    for dir in dirs {
        for t in scan_triplets(dir)? {
            if t.priority < 0 {
                continue;
            }
            if managed_stems.contains(&t.stem) {
                max_ours = max_ours.max(t.priority);
            } else {
                max_other = max_other.max(t.priority);
            }
        }
    }
    Ok(max_ours.max(max_other + 1).max(1) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use stage_core::fs_ops::{random_hex, remove_dir_retry};

    fn touch_triplet(dir: &Path, stem: &str, exts: &[&str]) {
        for ext in exts {
            fs::write(dir.join(format!("{stem}.{ext}")), b"x").unwrap();
        }
    }

    #[test]
    fn installed_stage_states_picks_longest_slug_and_highest_generation() {
        let dir = std::env::temp_dir().join(format!("ue_iostore_mounts_{}", random_hex(6)));
        fs::create_dir_all(&dir).unwrap();

        // Prefix overlap: "panzer" vs "panzer_long" — longest slug must match first.
        touch_triplet(
            &dir,
            &format!("{STAGE_PREFIX}_panzer_long_1_P"),
            &["pak", "ucas", "utoc"],
        );
        // Two generations for "panzer": gen 1 is complete, gen 2 is missing .ucas -> Incomplete.
        touch_triplet(
            &dir,
            &format!("{STAGE_PREFIX}_panzer_1_P"),
            &["pak", "ucas", "utoc"],
        );
        touch_triplet(
            &dir,
            &format!("{STAGE_PREFIX}_panzer_2_P"),
            &["pak", "utoc"],
        );

        let slugs = vec!["panzer".to_string(), "panzer_long".to_string()];
        let states = installed_stage_states(&dir, &slugs).unwrap();
        assert_eq!(states.get("panzer_long"), Some(&InstalledState::Installed));
        assert_eq!(states.get("panzer"), Some(&InstalledState::Incomplete));

        // Priority: our managed stem has prio 5, foreign mod has prio 7 -> next priority = 8.
        touch_triplet(&dir, "pakchunk99-OtherMod_7_P", &["pak", "ucas", "utoc"]);
        touch_triplet(
            &dir,
            &format!("{STAGE_PREFIX}_panzer_5_P"),
            &["pak", "ucas", "utoc"],
        );
        let managed: HashSet<String> = [format!("{STAGE_PREFIX}_panzer_5_P")].into_iter().collect();
        assert_eq!(patch_priority(&[dir.as_path()], &managed).unwrap(), 8);

        remove_dir_retry(&dir).unwrap();
    }
}
