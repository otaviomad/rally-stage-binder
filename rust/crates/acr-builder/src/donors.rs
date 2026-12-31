//! Automatic clean-room extraction of stock Assetto Corsa Rally 0.7 donor assets.
//!
//! All 25 path-qualified filters in [`ACR07_DONOR_FILTERS`] are extracted locally
//! from the user's own Steam copy of ACR using a single multi-`-f` `retoc.exe to-legacy`
//! pass (no `oo2core_9_win64.dll` required). A SHA-256 stamp of stock ACR's `global.utoc`
//! makes repeated runs return immediately when every donor pair is already present.

use anyhow::{Context, Result, bail};
use stage_core::InstallsConfig;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// Single source of truth for every stock ACR 0.7 donor asset required to build a stage.
pub const ACR07_DONOR_FILTERS: &[&str] = &[
    "Levels/WalesS4HafrenSouth.umap",
    "Levels/LimboLevel.umap",
    "Data/Pacenote/Tables/DT_PacenoteHafrenSouthForward.uasset",
    "Props/LivignoProps/ItaLivPoles/MI_ItaLivPoles.uasset",
    "Props/MonteCarloProps/MOnBolStoneWallB/MI_MonBolStoneWallB.uasset",
    "Props/Walls/ChainlinkFenceA/MI_ChainlinkFenceANet.uasset",
    "Props/Fences/SmallFencesA/MI_SmallFencesAMetalSquaresNet.uasset",
    "Environments/AlsaceS4Saverne/DecalMaterialInstances/MI_SaverneMeshDecals0203Drainage1.uasset",
    "Environments/AlsaceS2Munster/AsphaltMaterial/MI_MunsterAsphalt1.uasset",
    "Environments/MonteCarloS1Bollene/AsphaltMaterial/MI_BolleneAsphalt1.uasset",
    "Environments/WalesS4HafrenSouth/GravelMaterial/MI_WalesS4HafrenSouthGravelRoad1.uasset",
    "Environments/WalesShared/WalesServicePark/MI_WalesServiceParkGravelRoad.uasset",
    "Environments/GreeceS4Loutraki/TerrainMaterial/MI_LoutrakiOcean.uasset",
    "Environments/AlsaceShared/WaterMaterial/Water_FarMesh.uasset",
    "Props/MonteCarloProps/MonBolStreetLampB/MI_MonBolStreetLampB.uasset",
    "Props/MonteCarloProps/MonBolStreetLampA/MI_MonBolStreetLampA.uasset",
    "Foliage/Trees/AleppoPine/MI_AleppoPine07LeafMat.uasset",
    "Foliage/Trees/Olivetree/MI_Olivetree01OliveleafMat.uasset",
    "Props/MonteCarloBuildings/MonBolHotelA/MI_MonBolHotelAGlass.uasset",
    "Props/AlsaceProps/LightPoleB/MI_LightPoleBGlass.uasset",
    "Environments/AlsaceShared/AlsaceServicePark/MI_AlsaceServiceParkTerrain.uasset",
    "Environments/WalesShared/WalesServicePark/MI_WalesTerrainServicePark.uasset",
    "Props/MonteCarloProps/MonSisCliffs/MI_MonSisCliffParent.uasset",
    "Props/Misc/MetalConstructionFenceA/MI_MetalConstructionFenceAOpacity.uasset",
    "Foliage/Trees/Silverbirch/MI_Silverbirch03BarkMat.uasset",
];

const GLOBAL_STAMP_FILENAME: &str = ".source-global-sha256";

/// Root directory storing extracted stock ACR 0.7 donor assets (`work/acr/acr07-donors`).
#[must_use]
pub fn donors_root(root: &Path) -> PathBuf {
    root.join("work").join("acr").join("acr07-donors")
}

/// Content root inside [`donors_root`] (`work/acr/acr07-donors/acr/Content`).
#[must_use]
pub fn donors_content_root(root: &Path) -> PathBuf {
    donors_root(root).join("acr").join("Content")
}

fn has_asset_pair(content_root: &Path, rel: &str) -> bool {
    let primary = content_root.join(rel);
    primary.is_file() && primary.with_extension("uexp").is_file()
}

fn select_donors_to_extract(content_root: &Path, stamp_matches: bool) -> Vec<&'static str> {
    if !stamp_matches {
        return ACR07_DONOR_FILTERS.to_vec();
    }
    ACR07_DONOR_FILTERS
        .iter()
        .copied()
        .filter(|rel| !has_asset_pair(content_root, rel))
        .collect()
}

fn replace_file(src: &Path, dst: &Path) -> Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if dst.exists() {
        let _ = fs::remove_file(dst);
    }
    match fs::rename(src, dst) {
        Ok(()) => Ok(()),
        Err(rename_err) => {
            // Fallback if staging dir ever lands on a different volume.
            fs::copy(src, dst).with_context(|| {
                format!(
                    "Failed to move {} -> {} (rename error: {rename_err})",
                    src.display(),
                    dst.display()
                )
            })?;
            let _ = fs::remove_file(src);
            Ok(())
        }
    }
}

fn move_extracted_donors(tmp_content: &Path, dst_content: &Path, filters: &[&str]) -> Result<()> {
    let mut missing = Vec::new();
    for rel in filters {
        if !has_asset_pair(tmp_content, rel) {
            missing.push(*rel);
        }
    }
    if !missing.is_empty() {
        bail!(
            "retoc finished without producing {} expected stock ACR donor asset(s) (.uasset/.umap + .uexp): {}",
            missing.len(),
            missing.join(", ")
        );
    }
    for rel in filters {
        let src_primary = tmp_content.join(rel);
        let dst_primary = dst_content.join(rel);
        replace_file(&src_primary, &dst_primary)?;
        replace_file(
            &src_primary.with_extension("uexp"),
            &dst_primary.with_extension("uexp"),
        )?;
    }
    Ok(())
}

/// Ensure all 25 stock ACR 0.7 donor assets exist under `work/acr/acr07-donors/acr/Content/`
/// matching the user's current `global.utoc` SHA-256.
///
/// Returns immediately in under a millisecond when the stamp matches and every donor pair is
/// already extracted; otherwise extracts the full set (on stamp mismatch) or only missing pairs
/// in a single `retoc.exe to-legacy` invocation.
pub fn ensure_acr_donors_extracted(root: &Path, installs: &InstallsConfig) -> Result<()> {
    let stock_paks = installs.acr_stock_paks();
    let global_utoc = stock_paks.join("global.utoc");
    if !global_utoc.is_file() {
        bail!(
            "Stock ACR global catalog missing at {}; verify the ACR install path in Settings.",
            global_utoc.display()
        );
    }
    let global_sha = stage_core::sha256_file(&global_utoc)?;
    let root_dir = donors_root(root);
    let content_root = donors_content_root(root);
    let stamp_path = root_dir.join(GLOBAL_STAMP_FILENAME);
    let existing_stamp = fs::read_to_string(&stamp_path)
        .ok()
        .map(|s| s.trim().to_ascii_lowercase());
    let stamp_matches = existing_stamp.as_deref() == Some(global_sha.as_str());

    let to_extract = select_donors_to_extract(&content_root, stamp_matches);
    if to_extract.is_empty() {
        return Ok(());
    }

    let retoc = root.join("bin").join("retoc").join("retoc.exe");
    if !retoc.is_file() {
        bail!(
            "Missing {} needed to extract stock ACR donor assets.",
            retoc.display()
        );
    }

    let started = Instant::now();
    let tmp_dir = root.join("work").join("acr").join(format!(
        ".acr07-donors-tmp-{}",
        stage_core::fs_ops::random_hex(6)
    ));
    fs::create_dir_all(&tmp_dir)?;

    let result = (|| -> Result<()> {
        let mut cmd = Command::new(&retoc);
        cmd.args([
            "to-legacy",
            "--version",
            "UE5_6",
            "--no-shaders",
            "--no-script-objects",
        ]);
        for filter in &to_extract {
            cmd.arg("-f").arg(filter);
        }
        let output = cmd
            .arg(&stock_paks)
            .arg(&tmp_dir)
            .output()
            .with_context(|| format!("Failed to invoke {}", retoc.display()))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let stdout = String::from_utf8_lossy(&output.stdout);
            bail!(
                "retoc failed extracting {} stock ACR donor asset(s) (status {}): {}{}",
                to_extract.len(),
                output.status,
                stderr.trim(),
                if stderr.trim().is_empty() && !stdout.trim().is_empty() {
                    stdout.trim()
                } else {
                    ""
                }
            );
        }
        let tmp_content = tmp_dir.join("acr").join("Content");
        move_extracted_donors(&tmp_content, &content_root, &to_extract)?;
        stage_core::atomic_write_bytes(&stamp_path, global_sha.as_bytes())?;
        Ok(())
    })();

    let _ = stage_core::fs_ops::remove_dir_retry(&tmp_dir);
    result?;

    eprintln!(
        "[rust-exporter] extracted {} stock ACR donor asset(s) in {:.2}s",
        to_extract.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "acr_builder_donors_{label}_{}_{}",
            std::process::id(),
            stage_core::fs_ops::random_hex(4)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fake_pair(content_root: &Path, rel: &str) {
        let p = content_root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, b"hdr").unwrap();
        fs::write(p.with_extension("uexp"), b"exp").unwrap();
    }

    #[test]
    fn donor_filters_cover_25_unique_path_qualified_assets() {
        assert_eq!(ACR07_DONOR_FILTERS.len(), 25);
        let unique: BTreeSet<&str> = ACR07_DONOR_FILTERS.iter().copied().collect();
        assert_eq!(unique.len(), 25);
        for filter in ACR07_DONOR_FILTERS {
            assert!(
                filter.contains('/'),
                "donor filter must be path-qualified: {filter}"
            );
            assert!(
                Path::new(filter)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("uasset")
                        || ext.eq_ignore_ascii_case("umap")),
                "unexpected donor extension: {filter}"
            );
            assert!(
                !filter.contains('\\'),
                "donor filter must use forward slashes: {filter}"
            );
        }
        assert!(ACR07_DONOR_FILTERS.contains(&"Levels/WalesS4HafrenSouth.umap"));
        assert!(ACR07_DONOR_FILTERS.contains(&"Levels/LimboLevel.umap"));
        assert!(
            ACR07_DONOR_FILTERS
                .contains(&"Data/Pacenote/Tables/DT_PacenoteHafrenSouthForward.uasset")
        );
        assert!(
            ACR07_DONOR_FILTERS.contains(&"Foliage/Trees/AleppoPine/MI_AleppoPine07LeafMat.uasset")
        );
    }

    #[test]
    fn select_donors_handles_stamp_mismatch_partial_and_complete_cache() {
        let root = unique_temp_dir("select");
        let content = donors_content_root(&root);
        for rel in ACR07_DONOR_FILTERS {
            write_fake_pair(&content, rel);
        }

        // Complete cache with matching stamp skips extraction entirely.
        assert_eq!(select_donors_to_extract(&content, true), [] as [&str; 0]);
        // Stamp mismatch forces full refresh even when all files exist.
        assert_eq!(
            select_donors_to_extract(&content, false).len(),
            ACR07_DONOR_FILTERS.len()
        );
        // Removing only the `.uexp` companion marks that asset missing.
        let target = "Props/Walls/ChainlinkFenceA/MI_ChainlinkFenceANet.uasset";
        fs::remove_file(content.join(target).with_extension("uexp")).unwrap();
        assert_eq!(select_donors_to_extract(&content, true), vec![target]);

        stage_core::remove_dir_retry(&root).unwrap();
    }

    #[test]
    fn move_extracted_donors_requires_complete_pairs_before_moving() {
        let root = unique_temp_dir("move");
        let tmp = root.join("tmp");
        let dst = root.join("dst");
        let subset = &[
            "Levels/LimboLevel.umap",
            "Props/Walls/ChainlinkFenceA/MI_ChainlinkFenceANet.uasset",
        ];

        write_fake_pair(&tmp, subset[0]);
        fs::create_dir_all(tmp.join(subset[1]).parent().unwrap()).unwrap();
        fs::write(tmp.join(subset[1]), b"hdr-only").unwrap();
        assert!(move_extracted_donors(&tmp, &dst, subset).is_err());
        assert!(!dst.exists(), "must not partially move incomplete batch");

        fs::write(tmp.join(subset[1]).with_extension("uexp"), b"exp").unwrap();
        move_extracted_donors(&tmp, &dst, subset).unwrap();
        for rel in subset {
            assert!(has_asset_pair(&dst, rel));
        }

        stage_core::remove_dir_retry(&root).unwrap();
    }
}
