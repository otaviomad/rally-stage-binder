use crate::route_preview::StageRoutePreview;
pub(crate) use crate::util::{
    default_acr_profile, find_tool_root, format_elapsed, now_hms, open_logs_folder,
};
use acr_builder::maintenance::{RepairJournal, backup_root};
use stage_core::config::{ExportMetaConfig, STAGE_PREFIX, StageBuildConfig, StageStatus};
use stage_core::{InstallsConfig, MemoryBudget, find_game_installs};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use ue_iostore::{InstalledState, installed_stage_states};
use wrcg_formats::gamefs::WrcgFs;
use wrcg_formats::inventory::{WrcgStageEntry, WrcgStageSurface, discover_wrcg_stages};

#[derive(Debug, Clone)]
pub(crate) struct StageItem {
    pub(crate) slug: String,
    pub(crate) base_key: String,
    pub(crate) reverse: bool,
    pub(crate) partner_slug: Option<String>,
    pub(crate) display_name: String,
    pub(crate) rally_name: String,
    pub(crate) rally_code: String,
    pub(crate) fia_code: String,
    pub(crate) ss_code: String,
    pub(crate) surface: String,
    pub(crate) split: [u8; 3],
    pub(crate) status: StageStatus,
    pub(crate) route: Arc<StageRoutePreview>,
}

#[derive(Debug, Clone)]
pub(crate) struct LocationGroup {
    pub(crate) key: String,
    pub(crate) label: String,
    pub(crate) installed_count: usize,
    pub(crate) total_count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct RepairJournalSummary {
    pub(crate) repair_id: String,
    pub(crate) status: String,
    pub(crate) file_count: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct StudioCatalog {
    pub(crate) root: PathBuf,
    pub(crate) installs: InstallsConfig,
    pub(crate) installs_auto: bool,
    pub(crate) installs_valid: bool,
    pub(crate) installs_error: Option<String>,
    pub(crate) stages: Vec<StageItem>,
    pub(crate) locations: Vec<LocationGroup>,
    pub(crate) memory: MemoryBudget,
    pub(crate) repair_journals: Vec<RepairJournalSummary>,
}

impl StudioCatalog {
    pub(crate) fn load(root: PathBuf) -> Self {
        let InstallSetup {
            config: installs,
            workers_auto: installs_auto,
            error: installs_error,
        } = resolve_installs(&root);
        let profile = installs.resolved_profile();
        let overrides = StageBuildConfig::load_all(&root).unwrap_or_default();
        let configs = load_merged_stage_configs(&root, &installs, overrides);
        let (stages, locations) = build_stages(&root, &profile, configs);
        Self {
            root,
            installs,
            installs_auto,
            installs_valid: installs_error.is_none(),
            installs_error,
            stages,
            locations,
            memory: MemoryBudget::query(),
            repair_journals: scan_repair_journals(&profile),
        }
    }

    pub(crate) fn stage(&self, slug: &str) -> Option<&StageItem> {
        stage_index(&self.stages, slug).map(|i| &self.stages[i])
    }

    pub(crate) fn stage_counts(&self) -> (usize, usize) {
        self.locations
            .iter()
            .fold((0, 0), |(installed, total), rally| {
                (installed + rally.installed_count, total + rally.total_count)
            })
    }
}

struct InstallSetup {
    config: InstallsConfig,
    workers_auto: bool,
    error: Option<String>,
}

fn resolve_installs(root: &Path) -> InstallSetup {
    let (mut config, workers_auto) = match InstallsConfig::load(root) {
        Ok(config) => (config, false),
        Err(err) => {
            let config = InstallsConfig {
                wrcg: PathBuf::new(),
                acr: PathBuf::new(),
                acr_profile: None,
                workers: std::thread::available_parallelism()
                    .map_or(4, std::num::NonZeroUsize::get)
                    .min(64),
                install_after_export: true,
            };
            // Only a missing file permits automatic setup. Preserve malformed user files.
            if err
                .downcast_ref::<std::io::Error>()
                .is_none_or(|e| e.kind() != ErrorKind::NotFound)
            {
                return InstallSetup {
                    config,
                    workers_auto: true,
                    error: Some(format!("Could not load game folders: {err:#}")),
                };
            }
            (config, true)
        }
    };
    let missing_wrcg = config.wrcg.as_os_str().is_empty();
    let missing_acr = config.acr.as_os_str().is_empty();
    if missing_wrcg || missing_acr {
        let (wrcg, acr) = find_game_installs();
        if missing_wrcg {
            config.wrcg = wrcg.unwrap_or_default();
        }
        if missing_acr {
            config.acr = acr.unwrap_or_default();
        }
    }

    // The exporter reopens installs.json independently of the catalog.
    let error = match config.validate() {
        Err(err) => Some(err.to_string()),
        Ok(()) if missing_wrcg || missing_acr => config
            .save(root)
            .err()
            .map(|err| format!("Could not save detected game folders: {err:#}")),
        Ok(()) => None,
    };
    InstallSetup {
        config,
        workers_auto,
        error,
    }
}

fn stage_index(stages: &[StageItem], slug: &str) -> Option<usize> {
    stages
        .binary_search_by(|stage| stage.slug.as_str().cmp(slug))
        .ok()
}

fn load_merged_stage_configs(
    root: &Path,
    installs: &InstallsConfig,
    overrides: Vec<StageBuildConfig>,
) -> Vec<StageBuildConfig> {
    let cache_root = root.join("work/wrcg_fs");
    let has_cache = cache_root
        .join("COMMON/TUNING/FACTORIES/RALLIES.CFG")
        .is_file();
    let has_install = !installs.wrcg.as_os_str().is_empty() && installs.wrcg.is_dir();
    if !has_install && !has_cache {
        return overrides;
    }
    let wrcg_fs = WrcgFs::new(installs.wrcg.clone(), cache_root);
    match discover_wrcg_stages(&wrcg_fs) {
        Ok(discovered) if !discovered.is_empty() => merge_stage_configs(discovered, overrides),
        _ => overrides,
    }
}

fn merge_stage_configs(
    discovered: Vec<WrcgStageEntry>,
    overrides: Vec<StageBuildConfig>,
) -> Vec<StageBuildConfig> {
    let has_panzerplatte = overrides.iter().any(|c| c.slug == "panzerplatte");
    let mut merged: Vec<StageBuildConfig> = overrides
        .into_iter()
        .filter(|c| !(has_panzerplatte && c.slug == "panzerplatte_rust"))
        .collect();
    let override_slugs: HashSet<String> =
        merged.iter().map(|c| c.slug.to_ascii_lowercase()).collect();
    let override_stage_ids: HashSet<String> = merged
        .iter()
        .filter_map(|c| c.stage_id.as_deref().map(str::to_ascii_lowercase))
        .collect();

    for entry in discovered {
        if override_slugs.contains(&entry.slug.to_ascii_lowercase())
            || override_stage_ids.contains(&entry.stage_id.to_ascii_lowercase())
        {
            continue;
        }
        merged.push(stage_config_from_discovered(entry));
    }
    merged.sort_by(|a, b| a.slug.cmp(&b.slug));
    merged
}

fn surface_label(surface: WrcgStageSurface) -> &'static str {
    match surface {
        WrcgStageSurface::Tarmac => "Tarmac",
        WrcgStageSurface::Gravel => "Gravel",
        WrcgStageSurface::Snow => "Snow",
    }
}

fn stage_config_from_discovered(entry: WrcgStageEntry) -> StageBuildConfig {
    let primary = surface_label(entry.surface);
    let surface_note = match entry.secondary_surface {
        Some(secondary) => format!("{primary} / {}", surface_label(secondary)),
        None => primary.to_owned(),
    };
    let note = if entry.length_m >= 500.0 {
        format!(
            "{}: {}, {}, {:.0} m, {surface_note}",
            entry.stage_id, entry.display_name, entry.rally_name, entry.length_m
        )
    } else {
        format!(
            "{}: {}, {}, {surface_note}",
            entry.stage_id, entry.display_name, entry.rally_name
        )
    };
    let mut extra = BTreeMap::new();
    extra.insert(
        "manual_notes".to_owned(),
        serde_json::Value::Array(vec![serde_json::Value::String(note)]),
    );
    let name = format!("Wrcg{}", entry.slug.replace('_', ""));
    StageBuildConfig {
        slug: entry.slug,
        name,
        wrcg_level: entry.level_folder,
        stage_id: Some(entry.stage_id),
        kind: "spline".to_owned(),
        anchor: "route_centre".to_owned(),
        track_name: None,
        variant_row: None,
        stage_name: Some(entry.display_name.clone()),
        short_name: None,
        start_lat_lon: None,
        weather_row: None,
        weather_distribution: None,
        air_temperature_c: None,
        acr_surface: Some(primary.to_owned()),
        car_setup: None,
        tyres: None,
        tyre_degradation: None,
        location: None,
        road_width_m: None,
        road_roughness: None,
        road_albedo: None,
        road_tile_resolution: None,
        pre_start_m: None,
        vegetation: None,
        props: None,
        decals: None,
        start_marshal: None,
        finish_marshal: None,
        crowd: None,
        crowd_tag: None,
        startends_stage: None,
        ground_cover: None,
        rvt: None,
        replay_cameras: None,
        lamp_lights: None,
        skids: None,
        tyre_marks: None,
        skinned_meshes: true,
        route_clearance: true,
        route_clearance_keep_paths: Vec::new(),
        terrain_far_grades: Vec::new(),
        sky: None,
        export: Some(ExportMetaConfig {
            vegetation: None,
            ui_name: Some(format!("{} ({})", entry.display_name, entry.rally_name)),
            release: None,
        }),
        extra,
    }
}

fn build_stages(
    root: &Path,
    profile: &Path,
    configs: Vec<StageBuildConfig>,
) -> (Vec<StageItem>, Vec<LocationGroup>) {
    let slugs: Vec<_> = configs.iter().map(|c| c.slug.clone()).collect();
    let installed = installed_stage_states(profile, &slugs).unwrap_or_default();
    let mut groups = BTreeMap::new();
    let mut stages = Vec::with_capacity(configs.len());
    // load_all sorts by slug, so a reverse's primary has already been processed.
    for (cfg, mut base_key) in configs.into_iter().zip(slugs) {
        let primary = cfg
            .slug
            .strip_suffix('r')
            .and_then(|base| stage_index(&stages, base))
            .map(|i| &mut stages[i])
            .filter(|item| !item.reverse);
        let route = StageRoutePreview::load(root, &cfg, primary.as_ref().map(|s| s.route.as_ref()));
        let reverse = primary.is_some();
        let already_counted = primary
            .as_ref()
            .is_some_and(|s| s.status == StageStatus::Installed);
        let partner_slug = primary.map(|item| {
            item.partner_slug = Some(cfg.slug.clone());
            base_key.pop();
            item.slug.clone()
        });

        let inst_flag = installed
            .get(&cfg.slug)
            .map(|s| *s == InstalledState::Installed);
        let built = inst_flag.is_none() && built_locally(root, &cfg.slug);
        let status = StageStatus::resolve(inst_flag, built, true);
        let (code, fia, title) = rally_plate_meta(&cfg.wrcg_level);
        let group = groups.entry(code).or_insert_with(|| LocationGroup {
            key: code.to_owned(),
            label: title.to_owned(),
            installed_count: 0,
            total_count: 0,
        });
        group.total_count += usize::from(!reverse);
        group.installed_count += usize::from(status == StageStatus::Installed && !already_counted);

        let rally_name = cfg
            .export
            .as_ref()
            .and_then(|e| e.ui_name.as_deref())
            .and_then(|name| name.split_once('('))
            .and_then(|(_, tail)| tail.rsplit_once(')'))
            .map(|(rally, _)| rally.trim())
            .filter(|rally| !rally.is_empty())
            .unwrap_or(title)
            .to_owned();
        let split = surface_split(&cfg);
        let display_name = cfg.stage_name.or(cfg.track_name).unwrap_or(cfg.name);
        stages.push(StageItem {
            slug: cfg.slug,
            base_key,
            reverse,
            partner_slug,
            display_name: base_title(display_name),
            rally_name,
            rally_code: code.to_owned(),
            fia_code: fia.to_owned(),
            ss_code: ss_code(cfg.stage_id.as_deref()),
            surface: cfg.acr_surface.unwrap_or_else(|| "Gravel".into()),
            split,
            status,
            route: Arc::new(route),
        });
    }

    let mut locations: Vec<_> = groups.into_values().collect();
    locations.sort_unstable_by(|a, b| {
        b.installed_count
            .cmp(&a.installed_count)
            .then_with(|| a.key.cmp(&b.key))
    });
    (stages, locations)
}

fn base_title(mut name: String) -> String {
    let trimmed = name.trim();
    let base = match trimmed.rsplit_once(char::is_whitespace) {
        Some((base, suffix)) if suffix.eq_ignore_ascii_case("reverse") => base.trim_end(),
        _ => trimmed,
    };
    if base.len() == name.len() {
        return name;
    }
    if name.starts_with(base) {
        name.truncate(base.len());
        name
    } else {
        base.to_owned()
    }
}

fn ss_code(stage_id: Option<&str>) -> String {
    let Some(tag) = stage_id.and_then(|id| id.rsplit('/').next()) else {
        return "SS 01".into();
    };
    let upper = tag.to_ascii_uppercase();
    let cleaned = upper.trim_end_matches('R');
    if let Some(num) = cleaned.strip_prefix("SS")
        && let Ok(n) = num.parse::<u32>()
    {
        return format!("SS {n:02}");
    }
    cleaned.to_owned()
}

fn surface_split(cfg: &StageBuildConfig) -> [u8; 3] {
    let surface = cfg
        .acr_surface
        .as_deref()
        .unwrap_or("Gravel")
        .to_ascii_lowercase();
    if surface.contains("snow") {
        return if cfg.wrcg_level.starts_with("MC_") {
            [65, 0, 35]
        } else {
            [0, 5, 95]
        };
    }
    if surface.contains("tarmac") || surface.contains("asphalt") {
        return [100, 0, 0];
    }
    let mixed = cfg
        .extra
        .get("manual_notes")
        .and_then(|notes| notes.as_array())
        .is_some_and(|notes| {
            notes.iter().filter_map(|v| v.as_str()).any(|note| {
                let note = note.to_ascii_lowercase();
                note.contains("tarmac") || note.contains("asphalt") || note.contains("cobbles")
            })
        });
    if mixed { [8, 92, 0] } else { [0, 100, 0] }
}

fn rally_plate_meta(level: &str) -> (&'static str, &'static str, &'static str) {
    match level {
        "MC_MONTECARLO" => ("MC", "MCO", "Rallye Monte-Carlo"),
        "SE_SWEDEN" | "SE2_SWEDEN" => ("SE", "SWE", "Rally Sweden"),
        "GB_WALESGB" => ("GB", "GBR", "Wales Rally GB"),
        "DE_DEUTSCHLAND" | "SSS_DE_PANZERPLATTE" => ("DE", "DEU", "Rallye Deutschland"),
        "ES_SPAIN" | "ES2_SPAIN" | "SSS_ES_MONTJUIC" => ("ES", "ESP", "RallyRACC Catalunya"),
        "FR_FRANCECORSE" => ("FR", "FRA", "Tour de Corse"),
        "GR_ACROPOLIS" => ("GR", "GRC", "Acropolis Rally Greece"),
        "IT_SANREMO" | "IT_ITALIASARDEGNA" | "SSS_IT_ITTIRI" => ("IT", "ITA", "Rally Italia"),
        "PT2_PORTUGAL" | "SSS_PT_LOUSADA" => ("PT", "PRT", "Rally de Portugal"),
        "FI_FINLAND" | "FI2_FINLAND" | "SSS_FI_HARJU" => ("FI", "FIN", "Rally Finland"),
        "KE_KENYA" | "SSS_KE_KASARANI" => ("KE", "KEN", "Safari Rally Kenya"),
        "JP_JAPAN" => ("JP", "JPN", "Rally Japan"),
        "HR_CROATIA" => ("HR", "HRV", "Croatia Rally"),
        "BE_YPRES" => ("BE", "BEL", "Ypres Rally Belgium"),
        "EE_ESTONIA" | "SSS_EE_TARTU" => ("EE", "EST", "Rally Estonia"),
        "MX_MEXICO" | "SSS_MX_AUTODROMO_LEON" => ("MX", "MEX", "Rally Guanajuato México"),
        "NO_NORWAY" => ("NO", "NOR", "Rally Norway"),
        "CL_CHILE" => ("CL", "CHL", "Rally Chile"),
        "AR_ARGENTINA" | "SSS_AR_FERNET_BRANCA" => ("AR", "ARG", "Rally Argentina"),
        "NZ_NEWZEALAND" | "NZ_NEW_ZEALAND" => ("NZ", "NZL", "Rally New Zealand"),
        "TK_TURKEY" | "SSS_TK_MARMARIS" => ("TR", "TUR", "Rally Turkey"),
        _ => ("WR", "FIA", "WRC Stage"),
    }
}

fn built_locally(root: &Path, slug: &str) -> bool {
    let acr = root.join("work/acr");
    acr.join("rust-builds")
        .join(slug)
        .join("summary.json")
        .is_file()
        || acr
            .join("mods/selected_stages/out")
            .join(format!("{STAGE_PREFIX}_{slug}_P.utoc"))
            .is_file()
}

pub(crate) fn scan_repair_journals(profile: &Path) -> Vec<RepairJournalSummary> {
    let Ok(b_root) = backup_root(profile) else {
        return Vec::new();
    };
    if !b_root.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(&b_root) {
        for entry in entries.flatten() {
            let jpath = entry.path().join("journal.json");
            if !jpath.is_file() {
                continue;
            }
            if let Ok(text) = fs::read_to_string(&jpath)
                && let Ok(j) = serde_json::from_str::<RepairJournal>(&text)
                && matches!(
                    j.status.as_str(),
                    "applied" | "rollback_failed" | "applying"
                )
            {
                out.push(RepairJournalSummary {
                    repair_id: j.repair_id,
                    status: j.status,
                    file_count: j.files.len(),
                });
            }
        }
    }
    out.sort_by(|a, b| b.repair_id.cmp(&a.repair_id));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_counts_paired_directions_as_one_stage_and_keeps_standalone_stages() {
        let configs: Vec<StageBuildConfig> = serde_json::from_str(
            r#"[
                {"slug":"de_ss1","name":"Hill","wrcg_level":"DE_DEUTSCHLAND","stage_id":"DE/SS1"},
                {"slug":"de_ss1r","name":"Hill Reverse","wrcg_level":"DE_DEUTSCHLAND","stage_id":"DE/SS1R"},
                {"slug":"other","name":"Other","wrcg_level":"SSS_DE_PANZERPLATTE","stage_id":"DE/SSS"}
            ]"#,
        )
        .unwrap();
        let profile =
            std::env::temp_dir().join(format!("rally-count-{}", stage_core::fs_ops::random_hex(6)));
        fs::create_dir(&profile).unwrap();
        let install = |slug: &str| {
            for ext in ["utoc", "ucas", "pak"] {
                fs::write(profile.join(format!("{STAGE_PREFIX}_{slug}_P.{ext}")), b"x").unwrap();
            }
        };
        install("de_ss1r");
        let (_, reverse_only) = build_stages(&profile, &profile, configs.clone());
        install("de_ss1");
        let (stages, locations) = build_stages(&profile, &profile, configs);
        stage_core::fs_ops::remove_dir_retry(&profile).unwrap();
        assert_eq!(stages[0].partner_slug.as_deref(), Some("de_ss1r"));
        assert!(stages[1].reverse);
        assert_eq!(stages[1].partner_slug.as_deref(), Some("de_ss1"));
        assert_eq!(stages[1].base_key, stages[0].slug);
        assert_eq!(stages[1].display_name, "Hill");
        assert_eq!(stages[1].ss_code, "SS 01");
        assert!(!stages[2].reverse);
        assert_eq!(stages[2].base_key, "other");
        assert_eq!(stages[2].partner_slug, None);
        assert_eq!(stages[2].ss_code, "SSS");
        assert_eq!(locations.len(), 1);
        assert_eq!(locations[0].total_count, 2);
        assert_eq!(reverse_only[0].installed_count, 1);
        assert_eq!(locations[0].installed_count, 1);
    }

    struct SampleDiscovered<'a> {
        slug: &'a str,
        level: &'a str,
        stage_id: &'a str,
        name: &'a str,
        rally: &'a str,
        length_m: f64,
        surface: WrcgStageSurface,
        secondary_surface: Option<WrcgStageSurface>,
    }

    fn sample_discovered(spec: &SampleDiscovered<'_>) -> WrcgStageEntry {
        WrcgStageEntry {
            stage_id: spec.stage_id.to_owned(),
            level_folder: spec.level.to_owned(),
            stage_tag: spec.stage_id.rsplit('/').next().unwrap_or("SS1").to_owned(),
            slug: spec.slug.to_owned(),
            display_name: spec.name.to_owned(),
            rally_name: spec.rally.to_owned(),
            country: "Germany".to_owned(),
            country_code: "DE".to_owned(),
            length_m: spec.length_m,
            surface: spec.surface,
            surface_ratio_pct: if spec.secondary_surface.is_some() {
                80
            } else {
                100
            },
            secondary_surface: spec.secondary_surface,
            is_reverse: spec.stage_id.ends_with('R'),
            is_super_special: spec.stage_id.ends_with("SSS"),
            selective_load_id: None,
            loading_texture: None,
            rally_screenshot_skin: None,
            speed_per_country: None,
        }
    }

    #[test]
    fn merge_stage_configs_applies_overrides_hides_panzerplatte_rust_and_keeps_lengths() {
        let overrides: Vec<StageBuildConfig> = serde_json::from_str(
            r#"[
                {"slug":"panzerplatte","name":"WrcgDePanzerplatte","wrcg_level":"SSS_DE_PANZERPLATTE","stage_id":"SSS_DE_PANZERPLATTE/SSS","stage_name":"Arena Panzerplatte","acr_surface":"Tarmac"},
                {"slug":"panzerplatte_rust","name":"WrcgDePanzerplatteRust","wrcg_level":"SSS_DE_PANZERPLATTE","stage_id":"SSS_DE_PANZERPLATTE/SSS","stage_name":"Arena Panzerplatte (Rust 0.7)","acr_surface":"Tarmac"}
            ]"#,
        )
        .unwrap();
        let discovered = vec![
            sample_discovered(&SampleDiscovered {
                slug: "de_sss",
                level: "SSS_DE_PANZERPLATTE",
                stage_id: "SSS_DE_PANZERPLATTE/SSS",
                name: "Arena Panzerplatte",
                rally: "ADAC Rallye Deutschland",
                length_m: 2881.0,
                surface: WrcgStageSurface::Tarmac,
                secondary_surface: None,
            }),
            sample_discovered(&SampleDiscovered {
                slug: "gb_es1",
                level: "GB_WALESGB",
                stage_id: "GB_WALESGB/ES1",
                name: "Hafren",
                rally: "Wales Rally GB",
                length_m: 17_540.0,
                surface: WrcgStageSurface::Gravel,
                secondary_surface: Some(WrcgStageSurface::Tarmac),
            }),
        ];

        let merged = merge_stage_configs(discovered.clone(), overrides);
        let slugs: Vec<&str> = merged.iter().map(|c| c.slug.as_str()).collect();
        assert_eq!(slugs, vec!["gb_es1", "panzerplatte"]);
        assert_eq!(merged[0].stage_name.as_deref(), Some("Hafren"));
        assert_eq!(surface_split(&merged[0]), [8, 92, 0]);
        let preview = StageRoutePreview::load(Path::new("."), &merged[0], None);
        assert_eq!(preview.distance_label(), "17.54 km");

        // Without panzerplatte, panzerplatte_rust stays visible.
        let rust_only: Vec<StageBuildConfig> = serde_json::from_str(
            r#"[{"slug":"panzerplatte_rust","name":"WrcgDePanzerplatteRust","wrcg_level":"SSS_DE_PANZERPLATTE","stage_id":"SSS_DE_PANZERPLATTE/SSS"}]"#,
        )
        .unwrap();
        let merged_rust = merge_stage_configs(discovered.clone(), rust_only.clone());
        let rust_slugs: Vec<&str> = merged_rust.iter().map(|c| c.slug.as_str()).collect();
        assert_eq!(rust_slugs, vec!["gb_es1", "panzerplatte_rust"]);

        // Empty WRCG path and missing cache fall back gracefully to overrides.
        let installs = InstallsConfig {
            wrcg: PathBuf::new(),
            acr: PathBuf::new(),
            acr_profile: None,
            workers: 4,
            install_after_export: true,
        };
        let missing_root = std::env::temp_dir().join(format!(
            "studio-no-wrcg-{}",
            stage_core::fs_ops::random_hex(6)
        ));
        let fallback = load_merged_stage_configs(&missing_root, &installs, rust_only);
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].slug, "panzerplatte_rust");
    }
}
