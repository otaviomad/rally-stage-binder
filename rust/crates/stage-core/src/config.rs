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

/// Default baked road-tile albedo resolution (`4096x4096` BC1 over a 128 m tile = 32 px/m).
pub const DEFAULT_ROAD_TILE_RESOLUTION: u32 = 4096;
pub const MIN_ROAD_TILE_RESOLUTION: u32 = 512;
pub const MAX_ROAD_TILE_RESOLUTION: u32 = 4096;

/// Normalize a requested road-tile albedo resolution to a power of two in `512..=4096`.
#[must_use]
pub fn normalize_road_tile_resolution(requested: u32) -> u32 {
    if requested == 0 {
        return DEFAULT_ROAD_TILE_RESOLUTION;
    }
    let clamped = requested.clamp(MIN_ROAD_TILE_RESOLUTION, MAX_ROAD_TILE_RESOLUTION);
    if clamped.is_power_of_two() {
        clamped
    } else {
        clamped.next_power_of_two().min(MAX_ROAD_TILE_RESOLUTION)
    }
}

/// Resolve the effective road-tile resolution with CLI override precedence over stage config.
#[must_use]
pub fn resolve_road_tile_resolution(cli_override: Option<u32>, config_value: Option<u32>) -> u32 {
    normalize_road_tile_resolution(cli_override.or(config_value).unwrap_or(0))
}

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
    /// Baked road-tile albedo resolution (`512..=4096` power of two; default `4096`).
    #[serde(default)]
    pub road_tile_resolution: Option<u32>,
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

    /// Effective baked road-tile albedo resolution (default `4096`, normalized to power of two).
    pub fn resolved_road_tile_resolution(&self) -> u32 {
        resolve_road_tile_resolution(None, self.road_tile_resolution)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_cfg(extra: &str) -> StageBuildConfig {
        let json = format!(r#"{{"slug":"test","name":"Test","wrcg_level":"SSS_TEST"{extra}}}"#);
        serde_json::from_str(&json).expect("valid stage config")
    }

    #[test]
    fn road_tile_resolution_defaults_to_4096_and_reads_json_override() {
        assert_eq!(
            parse_cfg("").resolved_road_tile_resolution(),
            4096,
            "missing road_tile_resolution must default to 4096"
        );
        assert_eq!(
            parse_cfg(r#","road_tile_resolution":2048"#).resolved_road_tile_resolution(),
            2048
        );
        assert_eq!(
            parse_cfg(r#","road_tile_resolution":1024"#).resolved_road_tile_resolution(),
            1024
        );
    }

    #[test]
    fn road_tile_resolution_cli_override_takes_precedence_and_normalizes() {
        assert_eq!(resolve_road_tile_resolution(Some(2048), Some(4096)), 2048);
        assert_eq!(resolve_road_tile_resolution(Some(1024), None), 1024);
        assert_eq!(resolve_road_tile_resolution(None, Some(2048)), 2048);
        assert_eq!(resolve_road_tile_resolution(None, None), 4096);
        assert_eq!(normalize_road_tile_resolution(256), 512);
        assert_eq!(normalize_road_tile_resolution(8192), 4096);
        assert_eq!(normalize_road_tile_resolution(0), 4096);
        assert_eq!(normalize_road_tile_resolution(3000), 4096);
    }
}
