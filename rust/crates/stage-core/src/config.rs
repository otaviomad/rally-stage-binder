use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::fs_ops::atomic_write_json;
use crate::steam::real_user_profile;

pub const WRCG_DIR_NAME: &str = "WRC Generations - The FIA WRC Official Game";
pub const ACR_DIR_NAME: &str = "Assetto Corsa Rally";
pub const STAGE_PREFIX: &str = "pakchunk99-WrcgZZStage";
pub const MENU_STEM: &str = "pakchunk99-WrcgZZStageMenu_P";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstallsConfig {
    pub wrcg: PathBuf,
    pub acr: PathBuf,
    #[serde(default)]
    pub acr_profile: Option<PathBuf>,
    #[serde(default = "default_workers")]
    pub workers: usize,
    #[serde(default = "default_true")]
    pub install_after_export: bool,
}

fn default_workers() -> usize {
    4
}

fn default_true() -> bool {
    true
}

impl InstallsConfig {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("custom").join("installs.json");
        let text = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let cfg: Self = serde_json::from_str(&text)
            .with_context(|| format!("Invalid JSON in {}", path.display()))?;
        Ok(cfg)
    }

    pub fn save(&self, root: &Path) -> Result<()> {
        let path = root.join("custom").join("installs.json");
        atomic_write_json(&path, self)
    }

    pub fn resolved_profile(&self) -> PathBuf {
        if let Some(ref p) = self.acr_profile
            && !p.as_os_str().is_empty()
        {
            return p.clone();
        }
        real_user_profile()
            .join("AppData")
            .join("Local")
            .join("acr")
            .join("Saved")
            .join("Paks")
    }

    pub fn acr_stock_paks(&self) -> PathBuf {
        self.acr.join("acr").join("Content").join("Paks")
    }

    pub fn validate(&self) -> Result<()> {
        if !self.wrcg.is_dir() {
            bail!(
                "WRC Generations folder does not exist: {}",
                self.wrcg.display()
            );
        }
        let global_utoc = self.acr_stock_paks().join("global.utoc");
        if !global_utoc.is_file() {
            bail!(
                "Assetto Corsa Rally folder missing acr/Content/Paks/global.utoc: {}",
                self.acr.display()
            );
        }
        if self.workers == 0 || self.workers > 64 {
            bail!("workers must be between 1 and 64 (got {})", self.workers);
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PackConfig {
    #[serde(rename = "_comment", skip_serializing_if = "Option::is_none")]
    pub comment: Option<String>,
    #[serde(default)]
    pub stages: Vec<String>,
}

impl PackConfig {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("custom").join("pack.json");
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("Invalid JSON in {}", path.display()))
    }

    pub fn save(&self, root: &Path) -> Result<()> {
        let path = root.join("custom").join("pack.json");
        atomic_write_json(&path, self)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PackKeyEntry {
    pub key: String,
    pub time: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub native_abi: Option<String>,
}

pub type PackKeysMap = BTreeMap<String, PackKeyEntry>;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkyConfig {
    pub latitude: f64,
    pub longitude: f64,
    pub utc_offset: i32,
    pub month: u32,
    pub day: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PropsConfig {
    #[serde(default)]
    pub include: Vec<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportMetaConfig {
    #[serde(default)]
    pub vegetation: Option<String>,
    #[serde(default)]
    pub ui_name: Option<String>,
    #[serde(default)]
    pub release: Option<bool>,
}

/// Complete schema of `custom/data/stage_builds/<slug>.json`.
/// Preserves unknown/optional extension fields in `extra` for 100% round-trip compatibility.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageBuildConfig {
    pub slug: String,
    pub name: String,
    pub wrcg_level: String,
    #[serde(default)]
    pub stage_id: Option<String>,
    #[serde(default = "default_kind")]
    pub kind: String,
    #[serde(default = "default_anchor")]
    pub anchor: String,
    #[serde(default)]
    pub track_name: Option<String>,
    #[serde(default)]
    pub variant_row: Option<String>,
    #[serde(default)]
    pub stage_name: Option<String>,
    #[serde(default)]
    pub short_name: Option<String>,
    #[serde(default)]
    pub start_lat_lon: Option<[f64; 2]>,
    #[serde(default)]
    pub weather_row: Option<String>,
    #[serde(default)]
    pub weather_distribution: Option<String>,
    #[serde(default)]
    pub air_temperature_c: Option<f64>,
    #[serde(default)]
    pub acr_surface: Option<String>,
    #[serde(default)]
    pub car_setup: Option<String>,
    #[serde(default)]
    pub tyres: Option<String>,
    #[serde(default)]
    pub tyre_degradation: Option<String>,
    #[serde(default)]
    pub location: Option<String>,
    #[serde(default)]
    pub road_width_m: Option<f64>,
    #[serde(default)]
    pub road_roughness: Option<u32>,
    #[serde(default)]
    pub road_albedo: Option<f64>,
    #[serde(default)]
    pub pre_start_m: Option<f64>,
    #[serde(default)]
    pub vegetation: Option<bool>,
    #[serde(default)]
    pub props: Option<PropsConfig>,
    #[serde(default)]
    pub decals: Option<bool>,
    #[serde(default)]
    pub start_marshal: Option<bool>,
    #[serde(default)]
    pub finish_marshal: Option<bool>,
    #[serde(default)]
    pub crowd: Option<bool>,
    #[serde(default)]
    pub crowd_tag: Option<String>,
    #[serde(default)]
    pub startends_stage: Option<String>,
    #[serde(default)]
    pub ground_cover: Option<bool>,
    #[serde(default)]
    pub rvt: Option<bool>,
    #[serde(default)]
    pub replay_cameras: Option<bool>,
    #[serde(default)]
    pub lamp_lights: Option<bool>,
    #[serde(default)]
    pub skids: Option<bool>,
    #[serde(default)]
    pub tyre_marks: Option<bool>,
    #[serde(default = "default_true")]
    pub skinned_meshes: bool,
    #[serde(default = "default_true")]
    pub route_clearance: bool,
    #[serde(default)]
    pub route_clearance_keep_paths: Vec<String>,
    #[serde(default)]
    pub terrain_far_grades: Vec<[u32; 2]>,
    #[serde(default)]
    pub sky: Option<SkyConfig>,
    #[serde(default)]
    pub export: Option<ExportMetaConfig>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

fn default_kind() -> String {
    "spline".to_string()
}

fn default_anchor() -> String {
    "route_centre".to_string()
}

impl StageBuildConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read stage config {}", path.display()))?;
        serde_json::from_str(&text)
            .with_context(|| format!("Invalid stage config JSON {}", path.display()))
    }

    pub fn load_all(root: &Path) -> Result<Vec<Self>> {
        let dir = root.join("custom").join("data").join("stage_builds");
        if !dir.is_dir() {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                out.push(Self::load(&path)?);
            }
        }
        out.sort_by(|a, b| a.slug.cmp(&b.slug));
        Ok(out)
    }

    pub fn is_snow(&self) -> bool {
        self.acr_surface
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("snow"))
    }
}

/// Deep-merge JSON objects (mirroring `wr.py:_merge`).
pub fn merge_json(base: Value, extra: Value) -> Value {
    match (base, extra) {
        (Value::Object(mut base_map), Value::Object(extra_map)) => {
            for (k, v) in extra_map {
                let merged = if let Some(existing) = base_map.remove(&k) {
                    merge_json(existing, v)
                } else {
                    v
                };
                base_map.insert(k, merged);
            }
            Value::Object(base_map)
        }
        (_, other) => other,
    }
}

/// Stage installation & local-cache status matching `wr_gui.py:stage_status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageStatus {
    Installed,
    IncompleteInstall,
    BuiltLocally,
    NotSupported,
    NotExportedHere,
}

impl StageStatus {
    pub fn resolve(installed: Option<bool>, built: bool, supported: bool) -> Self {
        match installed {
            Some(true) => Self::Installed,
            Some(false) => Self::IncompleteInstall,
            None if built => Self::BuiltLocally,
            None if !supported => Self::NotSupported,
            None => Self::NotExportedHere,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Installed => "Installed",
            Self::IncompleteInstall => "Incomplete install",
            Self::BuiltLocally => "Built locally",
            Self::NotSupported => "Not supported",
            Self::NotExportedHere => "Not exported here",
        }
    }
}
