use acr_builder::maintenance::{RepairJournal, backup_root};
use anyhow::Result;
use stage_core::config::{PackConfig, StageBuildConfig, StageStatus};
use stage_core::{
    InstallsConfig, MemoryBudget, WorkerBudget, country_name, find_game_installs,
    real_user_profile,
};
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use ue_iostore::{InstalledState, installed_stage_states};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortColumn {
    Name,
    Surface,
    Status,
    Pack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortDir {
    Asc,
    Desc,
}

impl SortDir {
    pub fn flip(self) -> Self {
        match self {
            Self::Asc => Self::Desc,
            Self::Desc => Self::Asc,
        }
    }

    pub fn arrow(self) -> &'static str {
        match self {
            Self::Asc => " ▲",
            Self::Desc => " ▼",
        }
    }
}

#[derive(Debug, Clone)]
pub struct StageItem {
    pub config: StageBuildConfig,
    pub display_name: String,
    pub rally_name: String,
    pub location_key: String,
    pub location_label: String,
    pub is_sss: bool,
    pub surface: String,
    pub weather: String,
    pub status: StageStatus,
    pub built_locally: bool,
    pub last_built_label: Option<String>,
    pub in_pack: bool,
    pub supported: bool,
}

impl StageItem {
    pub fn slug(&self) -> &str {
        &self.config.slug
    }

    pub fn status_rank(&self) -> u8 {
        match self.status {
            StageStatus::Installed => 0,
            StageStatus::IncompleteInstall => 1,
            StageStatus::BuiltLocally => 2,
            StageStatus::NotExportedHere => 3,
            StageStatus::NotSupported => 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocationGroup {
    pub key: String,
    pub label: String,
    pub is_sss: bool,
    pub installed_count: usize,
    pub total_count: usize,
    pub in_pack_count: usize,
}

#[derive(Debug, Clone)]
pub struct RepairJournalSummary {
    pub repair_id: String,
    pub status: String,
    pub file_count: usize,
}

#[derive(Debug, Clone)]
pub struct StudioCatalog {
    pub root: PathBuf,
    pub installs: InstallsConfig,
    pub installs_valid: bool,
    pub installs_error: Option<String>,
    pub pack: PackConfig,
    pub stages: Vec<StageItem>,
    pub locations: Vec<LocationGroup>,
    pub memory: MemoryBudget,
    pub worker_budget: WorkerBudget,
    pub repair_journals: Vec<RepairJournalSummary>,
}

impl StudioCatalog {
    pub fn load(root: PathBuf) -> Self {
        let installs = load_or_default_installs(&root);
        let (installs_valid, installs_error) = match installs.validate() {
            Ok(()) => (true, None),
            Err(e) => (false, Some(e.to_string())),
        };
        let pack = PackConfig::load(&root).unwrap_or_default();
        let pack_set: HashSet<String> = pack.stages.iter().cloned().collect();

        let configs = StageBuildConfig::load_all(&root).unwrap_or_default();
        let slugs: Vec<String> = configs.iter().map(|c| c.slug.clone()).collect();
        let profile = installs.resolved_profile();
        let installed_map = installed_stage_states(&profile, &slugs).unwrap_or_default();

        let mut stages = Vec::with_capacity(configs.len());
        for cfg in configs {
            let inst_state = installed_map.get(&cfg.slug).copied();
            let inst_flag = inst_state.map(|s| s == InstalledState::Installed);
            let build_summary = local_build_summary_path(&root, &cfg.slug);
            let built_locally = build_summary.is_some();
            let last_built_label = build_summary.as_deref().and_then(format_file_mtime);
            let supported = true;
            let status = StageStatus::resolve(inst_flag, built_locally, supported);

            let display_name = cfg
                .stage_name
                .clone()
                .or_else(|| cfg.track_name.clone())
                .unwrap_or_else(|| cfg.name.clone());
            let location_key = cfg.wrcg_level.clone();
            let is_sss = location_key.starts_with("SSS_");
            let location_label = location_display_name(&cfg);
            let rally_name = cfg
                .export
                .as_ref()
                .and_then(|e| e.ui_name.clone())
                .unwrap_or_else(|| location_label.clone());
            let surface = cfg
                .acr_surface
                .clone()
                .unwrap_or_else(|| "Gravel".to_string());
            let weather = cfg
                .weather_distribution
                .clone()
                .or_else(|| cfg.weather_row.clone())
                .unwrap_or_else(|| "Default".to_string());
            let in_pack = pack_set.contains(&cfg.slug);

            stages.push(StageItem {
                config: cfg,
                display_name,
                rally_name,
                location_key,
                location_label,
                is_sss,
                surface,
                weather,
                status,
                built_locally,
                last_built_label,
                in_pack,
                supported,
            });
        }

        let mut loc_map: BTreeMap<String, LocationGroup> = BTreeMap::new();
        for st in &stages {
            let entry = loc_map
                .entry(st.location_key.clone())
                .or_insert_with(|| LocationGroup {
                    key: st.location_key.clone(),
                    label: st.location_label.clone(),
                    is_sss: st.is_sss,
                    installed_count: 0,
                    total_count: 0,
                    in_pack_count: 0,
                });
            entry.total_count += 1;
            if st.status == StageStatus::Installed {
                entry.installed_count += 1;
            }
            if st.in_pack {
                entry.in_pack_count += 1;
            }
        }

        let mut locations: Vec<LocationGroup> = loc_map.into_values().collect();
        locations.sort_by(|a, b| {
            b.installed_count
                .cmp(&a.installed_count)
                .then_with(|| a.is_sss.cmp(&b.is_sss))
                .then_with(|| a.label.cmp(&b.label))
        });

        let memory = MemoryBudget::query();
        let worker_budget = WorkerBudget::compute(installs.workers.clamp(1, 64), false, memory);
        let repair_journals = scan_repair_journals(&profile);

        Self {
            root,
            installs,
            installs_valid,
            installs_error,
            pack,
            stages,
            locations,
            memory,
            worker_budget,
            repair_journals,
        }
    }

    pub fn total_installed(&self) -> usize {
        self.stages
            .iter()
            .filter(|s| s.status == StageStatus::Installed)
            .count()
    }

    pub fn save_pack_toggle(&mut self, slug: &str) -> Result<bool> {
        let now_in_pack = if let Some(pos) = self.pack.stages.iter().position(|s| s == slug) {
            self.pack.stages.remove(pos);
            false
        } else {
            self.pack.stages.push(slug.to_string());
            true
        };
        self.pack.save(&self.root)?;
        for st in &mut self.stages {
            if st.slug() == slug {
                st.in_pack = now_in_pack;
            }
        }
        self.recompute_location_counts();
        Ok(now_in_pack)
    }

    pub fn remove_from_pack(&mut self, slug: &str) -> Result<bool> {
        let existed = if let Some(pos) = self.pack.stages.iter().position(|s| s == slug) {
            self.pack.stages.remove(pos);
            true
        } else {
            false
        };
        if existed {
            self.pack.save(&self.root)?;
            for st in &mut self.stages {
                if st.slug() == slug {
                    st.in_pack = false;
                }
            }
            self.recompute_location_counts();
        }
        Ok(existed)
    }

    fn recompute_location_counts(&mut self) {
        for loc in &mut self.locations {
            loc.in_pack_count = self
                .stages
                .iter()
                .filter(|s| s.location_key == loc.key && s.in_pack)
                .count();
            loc.installed_count = self
                .stages
                .iter()
                .filter(|s| s.location_key == loc.key && s.status == StageStatus::Installed)
                .count();
        }
    }
}

pub fn find_tool_root() -> PathBuf {
    if let Ok(explicit) = env::var("STAGE_STUDIO_ROOT") {
        let p = PathBuf::from(explicit);
        if p.is_dir() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        for ancestor in cwd.ancestors() {
            if ancestor.join("custom").is_dir() && ancestor.join("bin").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors() {
            if ancestor.join("custom").is_dir() && ancestor.join("bin").is_dir() {
                return ancestor.to_path_buf();
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

pub fn default_acr_profile() -> PathBuf {
    real_user_profile()
        .join("AppData")
        .join("Local")
        .join("acr")
        .join("Saved")
        .join("Paks")
}

fn load_or_default_installs(root: &Path) -> InstallsConfig {
    if let Ok(cfg) = InstallsConfig::load(root) {
        return cfg;
    }
    let (auto_wrcg, auto_acr) = find_game_installs();
    InstallsConfig {
        wrcg: auto_wrcg.unwrap_or_default(),
        acr: auto_acr.unwrap_or_default(),
        acr_profile: Some(default_acr_profile()),
        workers: 4,
        install_after_export: true,
    }
}

fn local_build_summary_path(root: &Path, slug: &str) -> Option<PathBuf> {
    let rust_summary = root
        .join("work")
        .join("acr")
        .join("rust-builds")
        .join(slug)
        .join("summary.json");
    if rust_summary.is_file() {
        return Some(rust_summary);
    }
    let legacy_stage_dir = root
        .join("work")
        .join("acr")
        .join("mods")
        .join("selected_stages")
        .join("out");
    if legacy_stage_dir.is_dir() {
        let toc = legacy_stage_dir.join(format!("pakchunk99-WrcgZZStage_{slug}_P.utoc"));
        if toc.is_file() {
            return Some(toc);
        }
    }
    None
}

fn location_display_name(cfg: &StageBuildConfig) -> String {
    if let Some(ref loc) = cfg.location {
        let base = country_name(loc);
        if !base.is_empty() {
            return if cfg.wrcg_level.starts_with("SSS_") {
                format!("{base} · Special")
            } else {
                base
            };
        }
    }
    match cfg.wrcg_level.as_str() {
        "ES2_SPAIN" | "ES_SPAIN" => "Spain".into(),
        "SSS_ES_MONTJUIC" => "Spain · Special".into(),
        "MC_MONTECARLO" => "Monaco".into(),
        "HR_CROATIA" => "Croatia".into(),
        "JP_JAPAN" => "Japan".into(),
        "BE_YPRES" => "Belgium".into(),
        "DE_DEUTSCHLAND" => "Germany".into(),
        "SSS_DE_PANZERPLATTE" => "Germany · Special".into(),
        "FR_FRANCECORSE" => "France · Corsica".into(),
        "IT_SANREMO" => "Italy · Sanremo".into(),
        "IT_ITALIASARDEGNA" => "Italy · Sardinia".into(),
        "SSS_IT_ITTIRI" => "Italy · Special".into(),
        "GB_WALESGB" => "Wales".into(),
        "TK_TURKEY" => "Turkey".into(),
        "SSS_TK_MARMARIS" => "Turkey · Special".into(),
        "GR_ACROPOLIS" => "Greece".into(),
        "MX_MEXICO" => "Mexico".into(),
        "SSS_MX_AUTODROMO_LEON" => "Mexico · Special".into(),
        "PT2_PORTUGAL" => "Portugal".into(),
        "SSS_PT_LOUSADA" => "Portugal · Special".into(),
        "EE_ESTONIA" => "Estonia".into(),
        "SSS_EE_TARTU" => "Estonia · Special".into(),
        "KE_KENYA" => "Kenya".into(),
        "SSS_KE_KASARANI" => "Kenya · Special".into(),
        "FI_FINLAND" | "FI2_FINLAND" => "Finland".into(),
        "SSS_FI_HARJU" => "Finland · Special".into(),
        "SE_SWEDEN" | "SE2_SWEDEN" => "Sweden".into(),
        "NO_NORWAY" => "Norway".into(),
        "CL_CHILE" => "Chile".into(),
        "AR_ARGENTINA" => "Argentina".into(),
        "SSS_AR_FERNET_BRANCA" => "Argentina · Special".into(),
        "NZ_NEWZEALAND" | "NZ_NEW_ZEALAND" => "New Zealand".into(),
        other => other.replace('_', " "),
    }
}

pub fn scan_repair_journals(profile: &Path) -> Vec<RepairJournalSummary> {
    let Ok(b_root) = backup_root(profile) else {
        return Vec::new();
    };
    if !b_root.is_dir() {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Ok(entries) = fs::read_dir(&b_root) {
        for entry in entries.flatten() {
            let dir = entry.path();
            let jpath = dir.join("journal.json");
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

pub fn open_logs_folder(root: &Path) -> Result<PathBuf> {
    let folder = root.join("work").join("logs");
    fs::create_dir_all(&folder)?;
    #[cfg(windows)]
    {
        std::process::Command::new("explorer.exe")
            .arg(&folder)
            .spawn()?;
    }
    Ok(folder)
}

pub fn format_elapsed(d: Duration) -> String {
    let secs = d.as_secs();
    if secs >= 60 {
        format!("{} min {:02} s", secs / 60, secs % 60)
    } else {
        format!("{secs} s")
    }
}

pub fn now_hms() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let h = (secs / 3600) % 24;
    let m = (secs / 60) % 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn format_file_mtime(path: &Path) -> Option<String> {
    let meta = fs::metadata(path).ok()?;
    let mtime = meta.modified().ok()?;
    let age = SystemTime::now().duration_since(mtime).ok()?;
    let secs = age.as_secs();
    if secs < 60 {
        Some("just now".into())
    } else if secs < 3600 {
        Some(format!("{}m ago", secs / 60))
    } else if secs < 86_400 {
        Some(format!("{}h ago", secs / 3600))
    } else {
        Some(format!("{}d ago", secs / 86_400))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elapsed_formatting() {
        assert_eq!(format_elapsed(Duration::from_secs(0)), "0 s");
        assert_eq!(format_elapsed(Duration::from_secs(42)), "42 s");
        assert_eq!(format_elapsed(Duration::from_secs(65)), "1 min 05 s");
        assert_eq!(format_elapsed(Duration::from_secs(130)), "2 min 10 s");
    }

    #[test]
    fn sort_dir_flip_and_arrow() {
        assert_eq!(SortDir::Asc.flip(), SortDir::Desc);
        assert_eq!(SortDir::Desc.flip(), SortDir::Asc);
        assert_eq!(SortDir::Asc.arrow(), " ▲");
        assert_eq!(SortDir::Desc.arrow(), " ▼");
    }

    #[test]
    fn catalog_loads_workspace_configs() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf();
        let cat = StudioCatalog::load(root);
        assert!(
            !cat.stages.is_empty(),
            "expected custom/data/stage_builds/*.json to load"
        );
        assert!(
            cat.stages.iter().any(|s| s.slug() == "panzerplatte"),
            "expected panzerplatte stage config in catalog"
        );
        assert!(!cat.locations.is_empty());
    }
}
