//! Native WRC Generations stage inventory auto-discovery directly from game config & localisation
//! files (`RALLIES.CFG`, `BONUS_RALLIES.CFG`, `RALLIESMETRICS.CFG`, `SECTIONS.CFG`,
//! `LOCALISATION.LUA`, `LOCALISATION_EN.PLOC`) — zero hand-maintained stage JSON files required.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::gamefs::WrcgFs;
use crate::pkg::PkgCollection;

/// Directory inside WRCG `.PKG` archives containing full-resolution loading screen `.PTX` files.
pub const LOADING_TEXTURE_DIR: &str = "WIN32/GUI_WRC/TEXTURES/CHARGEMENT";

/// Fallback loading screen `.PTX` virtual path when neither stage nor rally textures resolve.
pub const DEFAULT_LOADING_PTX_PATH: &str = "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/DEFAULT_LOADING.PTX";

/// Directory inside WRCG `.PKG` archives containing rounded rally plate logo `.PTX` files.
pub const RALLY_LOGO_DIR: &str = "WIN32/GUI_WRC/TEXTURES/INGAME/RALLIES";

/// WRC Generations rally-level AI pace tier parsed from `WrcSpeedPerCountry.<TIER>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WrcgSpeedTier {
    Low,
    Middle,
    High,
}

impl WrcgSpeedTier {
    fn from_wrc_token(token: &str) -> Option<Self> {
        let leaf = token.trim().rsplit('.').next()?;
        match leaf.to_ascii_uppercase().as_str() {
            "LOW" => Some(Self::Low),
            "MIDDLE" | "MEDIUM" => Some(Self::Middle),
            "HIGH" => Some(Self::High),
            _ => None,
        }
    }
}

/// Canonical road surface class for a discovered WRC Generations stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum WrcgStageSurface {
    Tarmac,
    Gravel,
    Snow,
}

impl WrcgStageSurface {
    fn from_wrc_token(token: &str) -> Option<Self> {
        let upper = token.trim().to_ascii_uppercase();
        if upper.contains("SNOW") || upper.contains("ICE") {
            Some(Self::Snow)
        } else if upper.contains("GRAVEL") || upper.contains("DIRT") {
            Some(Self::Gravel)
        } else if upper.contains("TARMAC") || upper.contains("ASPHALT") {
            Some(Self::Tarmac)
        } else {
            None
        }
    }
}

/// A single rally special stage discovered directly from WRC Generations configuration files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WrcgStageEntry {
    /// Canonical stage identifier (e.g. `"GB_WALESGB/SS1"`, `"SSS_DE_PANZERPLATTE/SSS"`).
    pub stage_id: String,
    /// WRCG level folder name (e.g. `"GB_WALESGB"`, `"SSS_DE_PANZERPLATTE"`).
    pub level_folder: String,
    /// Stage tag inside the level (e.g. `"SS1"`, `"SS1R"`, `"ES1"`, `"SSS"`).
    pub stage_tag: String,
    /// Stable lowercase slug (e.g. `"gb_ss1"`, `"de_sss"`, `"mc_es1r"`).
    pub slug: String,
    /// Human-readable English stage display name from `LOCALISATION_EN.PLOC`.
    pub display_name: String,
    /// Human-readable English rally name (e.g. `"Wales Rally GB"`).
    pub rally_name: String,
    /// Human-readable country name (e.g. `"United Kingdom"`).
    pub country: String,
    /// Two-letter WRC rally plate / country code (e.g. `"GB"`, `"MC"`, `"DE"`).
    pub country_code: String,
    /// Stage length in meters (from `SECTIONS.CFG` / `RALLIESMETRICS.CFG` / `RALLIES.CFG`).
    pub length_m: f64,
    /// Primary road surface (`Tarmac`, `Gravel`, or `Snow`).
    pub surface: WrcgStageSurface,
    /// Primary surface percentage (`0..=100`).
    pub surface_ratio_pct: u8,
    /// Optional secondary surface for mixed-surface stages (e.g. Monte Carlo tarmac/snow).
    pub secondary_surface: Option<WrcgStageSurface>,
    /// True for reverse-direction stage variants (`Reverse = true` / `*R`).
    pub is_reverse: bool,
    /// True for Super Special Stages (`WrcStageTypes.SSS`).
    pub is_super_special: bool,
    /// Optional `SelectiveLoadId` from `RALLIES.CFG`.
    pub selective_load_id: Option<u32>,
    /// Stage loading screen texture stem from `RALLIES.CFG` / `BONUS_RALLIES.CFG`
    /// (e.g. `"Fond_De_SSS"`).
    #[serde(default)]
    pub loading_texture: Option<String>,
    /// Rally-level fallback loading screen texture stem (`ScreenshotSkin`, e.g. `"Fond_De_Main"`).
    #[serde(default)]
    pub rally_screenshot_skin: Option<String>,
    /// Rally-level AI pace tier from `SpeedPerCountry = WrcSpeedPerCountry.<TIER>`.
    #[serde(default)]
    pub speed_per_country: Option<WrcgSpeedTier>,
}

/// Return candidate `.PKG` virtual paths for a stage's loading screen `.PTX` under
/// `WIN32/GUI_WRC/TEXTURES/CHARGEMENT/`, ordered from most specific to fallback:
/// 1. stage `loading_texture`,
/// 2. rally `rally_screenshot_skin`,
/// 3. `DEFAULT_LOADING.PTX`.
#[must_use]
pub fn resolve_stage_loading_ptx_path(entry: &WrcgStageEntry) -> Vec<String> {
    let mut out = Vec::with_capacity(3);
    for candidate in [
        entry.loading_texture.as_deref(),
        entry.rally_screenshot_skin.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if let Some(path) = normalize_loading_ptx_path(candidate)
            && !out.contains(&path)
        {
            out.push(path);
        }
    }
    let default_path = DEFAULT_LOADING_PTX_PATH.to_string();
    if !out.contains(&default_path) {
        out.push(default_path);
    }
    out
}

fn normalize_loading_ptx_path(stem_or_name: &str) -> Option<String> {
    let trimmed = stem_or_name.trim().replace('\\', "/");
    if trimmed.is_empty() {
        return None;
    }
    let file = trimmed.rsplit('/').next().unwrap_or(&trimmed);
    let stem = file
        .strip_suffix(".PTX")
        .or_else(|| file.strip_suffix(".ptx"))
        .unwrap_or(file);
    if stem.is_empty() {
        return None;
    }
    Some(format!(
        "{LOADING_TEXTURE_DIR}/{}.PTX",
        stem.to_ascii_uppercase()
    ))
}

/// Resolve a rally's rounded logo plate `.PTX` virtual path under
/// `WIN32/GUI_WRC/TEXTURES/INGAME/RALLIES/<CODE>_FRONT.PTX`, returning `Some(path)` only
/// when the mapped plate is usable (skipping opaque `GB_FRONT.PTX`) and exists in `wrcg_fs`.
#[must_use]
pub fn resolve_rally_logo_ptx_path(
    wrcg_fs: &WrcgFs,
    country_code: &str,
    rally_hint: Option<&str>,
) -> Option<String> {
    let code = map_rally_logo_code(country_code, rally_hint)?;
    let path = format!("{RALLY_LOGO_DIR}/{code}_FRONT.PTX");
    if wrcg_fs.resolve(&path).is_some() {
        return Some(path);
    }
    let pkgs = wrcg_fs.open_pkg_collection().ok()?;
    pkgs.find_entry(&path).map(|_| path)
}

fn map_rally_logo_code(country_code: &str, rally_hint: Option<&str>) -> Option<&'static str> {
    let upper = country_code.trim().to_ascii_uppercase();
    // GB_FRONT.PTX is opaque #2B2B2B DXT1 (0% alpha) and Wales is stock in ACR.
    if upper == "GB" {
        return None;
    }
    if let Some(hint) = rally_hint {
        let lower = hint.to_ascii_lowercase();
        if lower.contains("sanremo") || lower.contains("san_remo") || lower.contains("san remo") {
            return Some("SR");
        }
    }
    match upper.as_str() {
        "AR" => Some("AR"),
        "CL" => Some("CL"),
        "DE" => Some("DE"),
        "ES" => Some("ES"),
        "FI" => Some("FI"),
        "FR" => Some("FR"),
        "GR" => Some("GR"),
        "IT" => Some("IT"),
        "JP" => Some("JP"),
        "KE" => Some("KE"),
        "MC" => Some("MC"),
        "MX" => Some("MX"),
        "NZ" => Some("NZ"),
        "PT" => Some("PT"),
        "SE" => Some("SE"),
        "HR" | "CR" => Some("CR"),
        "EE" | "ET" => Some("ET"),
        "TR" | "TK" => Some("TK"),
        "BE" | "YP" => Some("YP"),
        "SR" => Some("SR"),
        _ => None,
    }
}

struct DiscoveryContext<'a> {
    locales: &'a HashMap<String, String>,
    metrics_m: &'a HashMap<(String, String), f64>,
    used_slugs: &'a mut HashSet<String>,
}

struct RallyMeta {
    default_level: String,
    rally_name: String,
    country: String,
    country_code: String,
    screenshot_skin: Option<String>,
    speed_per_country: Option<WrcgSpeedTier>,
}

/// Discover every rally special stage directly from WRC Generations' `.CFG` and localisation files
/// via `WrcgFs` (checking local cache first and falling back transparently to `WIN32/PKG`).
pub fn discover_wrcg_stages(fs: &WrcgFs) -> Result<Vec<WrcgStageEntry>> {
    let pkgs = fs.open_pkg_collection().ok();
    let locales = load_english_locales(fs, pkgs.as_ref());
    let metrics_m = load_stage_lengths_m(fs, pkgs.as_ref());

    let mut raw_cfgs = Vec::new();
    let main_cfg = fs
        .read_bytes_with_pkg("COMMON/TUNING/FACTORIES/RALLIES.CFG", pkgs.as_ref())
        .context("Failed to read COMMON/TUNING/FACTORIES/RALLIES.CFG")?;
    raw_cfgs.push(String::from_utf8_lossy(&main_cfg).into_owned());

    if let Ok(bonus_cfg) =
        fs.read_bytes_with_pkg("COMMON/TUNING/FACTORIES/BONUS_RALLIES.CFG", pkgs.as_ref())
    {
        raw_cfgs.push(String::from_utf8_lossy(&bonus_cfg).into_owned());
    }

    let mut entries = Vec::new();
    let mut used_slugs = HashSet::new();
    let mut ctx = DiscoveryContext {
        locales: &locales,
        metrics_m: &metrics_m,
        used_slugs: &mut used_slugs,
    };

    for cfg_text in &raw_cfgs {
        let stripped = strip_lua_comments(cfg_text);
        parse_rallies_cfg(&stripped, &mut ctx, &mut entries);
    }

    Ok(entries)
}

fn load_english_locales(fs: &WrcgFs, pkgs: Option<&PkgCollection>) -> HashMap<String, String> {
    let Ok(lua_raw) = fs.read_bytes_with_pkg("COMMON/SCRIPTS/LOCALISATION.LUA", pkgs) else {
        return HashMap::new();
    };
    let Ok(ploc_raw) = fs.read_bytes_with_pkg("COMMON/LOCALISATION/LOCALISATION_EN.PLOC", pkgs)
    else {
        return HashMap::new();
    };
    let strings = parse_ploc_utf16le(&ploc_raw);
    if strings.is_empty() {
        return HashMap::new();
    }

    let lua_text = String::from_utf8_lossy(&lua_raw);
    let mut map = HashMap::new();
    for line in lua_text.lines() {
        let trimmed = line.trim();
        let Some((lhs, rhs)) = trimmed.split_once('=') else {
            continue;
        };
        let key = lhs.trim();
        if key.is_empty() || key.contains(' ') || key.starts_with('-') {
            continue;
        }
        let num_str = rhs.trim().trim_end_matches(',').trim();
        if let Ok(idx) = num_str.parse::<usize>()
            && let Some(text) = strings.get(idx)
        {
            map.insert(key.to_string(), text.clone());
        }
    }
    map
}

fn parse_ploc_utf16le(raw: &[u8]) -> Vec<String> {
    if raw.len() < 6 {
        return Vec::new();
    }
    // 4-byte header followed by null-terminated UTF-16LE strings in LocalesId index order.
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for pair in raw[4..].as_chunks::<2>().0 {
        let unit = u16::from_le_bytes(*pair);
        if unit == 0 {
            out.push(String::from_utf16_lossy(&cur));
            cur.clear();
        } else {
            cur.push(unit);
        }
    }
    out
}

/// Parse exact stage lengths in meters keyed by `(LEVEL_UPPER, TAG_UPPER)` from `SECTIONS.CFG`
/// and `RALLIESMETRICS.CFG`.
fn load_stage_lengths_m(
    fs: &WrcgFs,
    pkgs: Option<&PkgCollection>,
) -> HashMap<(String, String), f64> {
    let mut out = HashMap::new();

    if let Ok(raw) = fs.read_bytes_with_pkg("COMMON/TUNING/RALLIESMETRICS.CFG", pkgs) {
        let text = strip_lua_comments(&String::from_utf8_lossy(&raw));
        parse_level_metrics_table(&text, 1000.0, &mut out);
    }
    // SECTIONS.CFG stores exact lengths in meters and overrides RALLIESMETRICS when present.
    if let Ok(raw) = fs.read_bytes_with_pkg("COMMON/TUNING/STATS/SECTIONS.CFG", pkgs) {
        let text = strip_lua_comments(&String::from_utf8_lossy(&raw));
        parse_level_metrics_table(&text, 1.0, &mut out);
    }

    out
}

fn parse_level_metrics_table(
    text: &str,
    unit_scale_m: f64,
    out: &mut HashMap<(String, String), f64>,
) {
    let mut pos = 0usize;
    let bytes = text.as_bytes();
    while let Some(rel) = text[pos..].find("[\"DATA:/LEVELS/") {
        let key_start = pos + rel + 2;
        let Some(key_end_rel) = text[key_start..].find("\"]") else {
            break;
        };
        let level_uri = &text[key_start..key_start + key_end_rel];
        let level_folder = extract_level_folder(level_uri);
        let search_brace = key_start + key_end_rel + 2;
        let Some((blk_start, blk_end)) = find_next_brace_block(bytes, search_brace) else {
            break;
        };
        let block = &text[blk_start + 1..blk_end];
        parse_named_length_subblocks(block, &level_folder, unit_scale_m, out);
        pos = blk_end + 1;
    }
}

fn parse_named_length_subblocks(
    block: &str,
    level_folder: &str,
    unit_scale_m: f64,
    out: &mut HashMap<(String, String), f64>,
) {
    let bytes = block.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
            i += 1;
        }
        let name_start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let entry_name = &block[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            if let Some((b_start, b_end)) = find_next_brace_block(bytes, i) {
                let inner = &block[b_start + 1..b_end];
                if let Some(len_val) =
                    extract_scalar_field(inner, "Length").and_then(|s| s.parse::<f64>().ok())
                    && let Some(tag) = normalize_metrics_tag(entry_name)
                {
                    out.insert((level_folder.to_string(), tag), len_val * unit_scale_m);
                }
                i = b_end + 1;
                continue;
            }
        }
        i += 1;
    }
}

fn normalize_metrics_tag(entry_name: &str) -> Option<String> {
    let upper = entry_name.to_ascii_uppercase();
    if upper.contains("SHORT") || upper.contains("SHK") {
        return None;
    }
    let stripped = upper
        .strip_suffix("_RACETRACK")
        .or_else(|| upper.strip_suffix("_RACE"))
        .unwrap_or(&upper);
    let token = stripped.rsplit('_').next().unwrap_or(stripped);
    if token.starts_with("SS") || token.starts_with("ES") {
        Some(token.to_string())
    } else {
        None
    }
}

fn parse_rallies_cfg(text: &str, ctx: &mut DiscoveryContext<'_>, out: &mut Vec<WrcgStageEntry>) {
    let bytes = text.as_bytes();
    let Some(rallies_pos) = text.find("Rallies") else {
        return;
    };
    let Some((root_start, root_end)) = find_next_brace_block(bytes, rallies_pos) else {
        return;
    };
    let root = &text[root_start + 1..root_end];
    let rbytes = root.as_bytes();

    let mut pos = 0usize;
    while let Some(rel) = root[pos..].find("Rally_") {
        let abs = pos + rel;
        let Some((blk_start, blk_end)) = find_next_brace_block(rbytes, abs) else {
            break;
        };
        let rally_block = &root[blk_start + 1..blk_end];
        parse_single_rally(rally_block, ctx, out);
        pos = blk_end + 1;
    }
}

fn parse_single_rally(
    rally_block: &str,
    ctx: &mut DiscoveryContext<'_>,
    out: &mut Vec<WrcgStageEntry>,
) {
    let rally_bytes = rally_block.as_bytes();
    let Some(spec_pos) = rally_block.find("Specials") else {
        return;
    };
    let Some((spec_start, spec_end)) = find_next_brace_block(rally_bytes, spec_pos) else {
        return;
    };

    let header_and_footer = format!(
        "{}\n{}",
        &rally_block[..spec_pos],
        &rally_block[spec_end + 1..]
    );
    let default_level = extract_quoted_field(&header_and_footer, "Level")
        .map(|u| extract_level_folder(&u))
        .unwrap_or_default();
    if default_level.is_empty() {
        return;
    }

    let country_code = extract_quoted_field(&header_and_footer, "RallyPlateState")
        .or_else(|| {
            extract_scalar_field(&header_and_footer, "Country")
                .and_then(|s| s.rsplit('.').next().map(str::to_string))
        })
        .unwrap_or_else(|| default_level.split('_').next().unwrap_or("XX").to_string())
        .to_ascii_uppercase();

    let rally_name = extract_locale_field(&header_and_footer, "Name", ctx.locales)
        .or_else(|| {
            extract_quoted_field(&header_and_footer, "SkinName")
                .and_then(|s| s.rsplit('.').next().map(str::to_string))
        })
        .unwrap_or_else(|| default_level.clone());

    let country = extract_locale_field(&header_and_footer, "CountryLoca", ctx.locales).map_or_else(
        || stage_core::places::country_name(&rally_name),
        |c| stage_core::places::country_name(&c),
    );

    let screenshot_skin =
        extract_quoted_field(&header_and_footer, "ScreenshotSkin").filter(|s| !s.trim().is_empty());
    let speed_per_country = extract_scalar_field(&header_and_footer, "SpeedPerCountry")
        .and_then(|s| WrcgSpeedTier::from_wrc_token(&s));

    let rally = RallyMeta {
        default_level,
        rally_name,
        country,
        country_code,
        screenshot_skin,
        speed_per_country,
    };

    let specials_inner = &rally_block[spec_start + 1..spec_end];
    let sbytes = specials_inner.as_bytes();
    let mut cur = 0usize;
    while cur < sbytes.len() {
        let Some((b_start, b_end)) = find_next_brace_block(sbytes, cur) else {
            break;
        };
        let sp = &specials_inner[b_start + 1..b_end];
        if let Some(entry) = build_stage_entry(sp, &rally, ctx) {
            out.push(entry);
        }
        cur = b_end + 1;
    }
}

fn build_stage_entry(
    sp: &str,
    rally: &RallyMeta,
    ctx: &mut DiscoveryContext<'_>,
) -> Option<WrcgStageEntry> {
    let stage_type = extract_scalar_field(sp, "StageType").unwrap_or_default();
    if stage_type.contains("SHK") || extract_quoted_field(sp, "ShortStage").is_some() {
        return None;
    }
    let name_token = extract_scalar_field(sp, "Name")?;
    let is_reverse =
        extract_scalar_field(sp, "Reverse").is_some_and(|v| v.eq_ignore_ascii_case("true"));
    let is_super_special = stage_type.contains("SSS");

    let level_folder = extract_quoted_field(sp, "Level")
        .map(|u| extract_level_folder(&u))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| rally.default_level.clone());

    let stage_tag = derive_stage_tag(&name_token, sp, is_reverse, is_super_special);
    let stage_id = format!("{level_folder}/{stage_tag}");

    let raw_slug = make_unique_slug(
        &rally.country_code,
        &level_folder,
        &stage_tag,
        ctx.used_slugs,
    );
    let display_name = extract_locale_field(sp, "Name", ctx.locales)
        .unwrap_or_else(|| format!("{} {}", rally.rally_name, stage_tag));

    let cfg_len_m = extract_scalar_field(sp, "Length")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.0)
        * 1000.0;
    let length_m = ctx
        .metrics_m
        .get(&(level_folder.clone(), stage_tag.clone()))
        .or_else(|| {
            if is_super_special {
                ctx.metrics_m
                    .get(&(level_folder.clone(), "SS1".to_string()))
                    .or_else(|| {
                        ctx.metrics_m
                            .get(&(level_folder.clone(), "SSS".to_string()))
                    })
            } else {
                None
            }
        })
        .copied()
        .unwrap_or(cfg_len_m);

    let surface = extract_scalar_field(sp, "Surface")
        .and_then(|s| WrcgStageSurface::from_wrc_token(&s))
        .unwrap_or(WrcgStageSurface::Gravel);
    let surface_ratio_pct = extract_scalar_field(sp, "SurfaceRatio")
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(100);
    let secondary_surface = extract_scalar_field(sp, "Surface2")
        .and_then(|s| WrcgStageSurface::from_wrc_token(&s))
        .filter(|&s2| s2 != surface && surface_ratio_pct < 100);
    let selective_load_id =
        extract_scalar_field(sp, "SelectiveLoadId").and_then(|s| s.parse::<u32>().ok());
    let loading_texture =
        extract_quoted_field(sp, "LoadingTexture").filter(|s| !s.trim().is_empty());

    Some(WrcgStageEntry {
        stage_id,
        level_folder,
        stage_tag,
        slug: raw_slug,
        display_name,
        rally_name: rally.rally_name.clone(),
        country: rally.country.clone(),
        country_code: rally.country_code.clone(),
        length_m,
        surface,
        surface_ratio_pct,
        secondary_surface,
        is_reverse,
        is_super_special,
        selective_load_id,
        loading_texture,
        rally_screenshot_skin: rally.screenshot_skin.clone(),
        speed_per_country: rally.speed_per_country,
    })
}

fn derive_stage_tag(
    name_token: &str,
    sp: &str,
    is_reverse: bool,
    is_super_special: bool,
) -> String {
    let key = name_token.rsplit('.').next().unwrap_or(name_token);
    if let Some(last) = key.rsplit('_').next() {
        let up = last.to_ascii_uppercase();
        if up.starts_with("SS") || up.starts_with("ES") {
            return up;
        }
    }
    if let Some(skin) = extract_quoted_field(sp, "TrackSkin")
        && let Some((_, suffix)) = skin.split_once('.')
    {
        let mut tag = suffix.to_ascii_uppercase();
        if is_reverse && !tag.ends_with('R') {
            tag.push('R');
        }
        return tag;
    }
    if is_super_special {
        "SSS".to_string()
    } else if is_reverse {
        "SS1R".to_string()
    } else {
        "SS1".to_string()
    }
}

fn make_unique_slug(
    country_code: &str,
    level_folder: &str,
    stage_tag: &str,
    used: &mut HashSet<String>,
) -> String {
    let base = format!(
        "{}_{}",
        country_code.to_ascii_lowercase(),
        stage_tag.to_ascii_lowercase()
    );
    if used.insert(base.clone()) {
        return base;
    }
    let alt = format!(
        "{}_{}",
        level_folder.to_ascii_lowercase(),
        stage_tag.to_ascii_lowercase()
    );
    if used.insert(alt.clone()) {
        return alt;
    }
    let mut n = 2usize;
    loop {
        let cand = format!("{alt}_{n}");
        if used.insert(cand.clone()) {
            return cand;
        }
        n += 1;
    }
}

fn extract_level_folder(uri: &str) -> String {
    let clean = uri.replace('\\', "/");
    let parts: Vec<&str> = clean.split('/').filter(|s| !s.is_empty()).collect();
    if let Some(idx) = parts.iter().position(|p| p.eq_ignore_ascii_case("LEVELS"))
        && let Some(folder) = parts.get(idx + 1)
    {
        return folder.to_ascii_uppercase();
    }
    parts
        .last()
        .map(|s| {
            s.strip_suffix(".PLM")
                .or_else(|| s.strip_suffix(".plm"))
                .unwrap_or(s)
                .to_ascii_uppercase()
        })
        .unwrap_or_default()
}

fn extract_locale_field(
    block: &str,
    field: &str,
    locales: &HashMap<String, String>,
) -> Option<String> {
    let raw = extract_scalar_field(block, field)?;
    let key = raw.strip_prefix("LocalesId.").unwrap_or(&raw);
    locales.get(key).cloned()
}

fn extract_quoted_field(block: &str, field: &str) -> Option<String> {
    let val = extract_field_rhs(block, field)?;
    let rest = val.strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn extract_scalar_field(block: &str, field: &str) -> Option<String> {
    let val = extract_field_rhs(block, field)?;
    if let Some(rest) = val.strip_prefix('"') {
        let end = rest.find('"')?;
        return Some(rest[..end].to_string());
    }
    let end = val.find([',', '\r', '\n', '}']).unwrap_or(val.len());
    let tok = val[..end].trim();
    if tok.is_empty() {
        None
    } else {
        Some(tok.to_string())
    }
}

fn extract_field_rhs<'a>(block: &'a str, field: &str) -> Option<&'a str> {
    let bytes = block.as_bytes();
    let fbytes = field.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_str = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => depth = depth.saturating_sub(1),
            _ if depth == 0 && bytes[i..].starts_with(fbytes) => {
                let prev_ok =
                    i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
                let after = i + fbytes.len();
                let next_ok = after >= bytes.len()
                    || !(bytes[after].is_ascii_alphanumeric() || bytes[after] == b'_');
                if prev_ok && next_ok {
                    let mut j = after;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'=' {
                        j += 1;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        return Some(&block[j..]);
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_next_brace_block(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    let mut i = start;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
        } else if b == b'{' {
            break;
        }
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }

    let open = i;
    let mut depth = 0usize;
    in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some((open, i));
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Strip Lua multi-line block comments (`--[[ ... ]]`) and single-line comments (`-- ...`)
/// while preserving double-quoted string literals.
fn strip_lua_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;

    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            out.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                i += 1;
                out.push(bytes[i] as char);
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push('"');
            i += 1;
            continue;
        }
        if b == b'-' && i + 1 < bytes.len() && bytes[i + 1] == b'-' {
            if i + 3 < bytes.len() && bytes[i + 2] == b'[' && bytes[i + 3] == b'[' {
                i += 4;
                while i + 1 < bytes.len() && !(bytes[i] == b']' && bytes[i + 1] == b']') {
                    if bytes[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
                // Handle trailing `--` after `]]` (WRCG commonly writes `]]--`).
                if i + 1 < bytes.len() && bytes[i] == b'-' && bytes[i + 1] == b'-' {
                    i += 2;
                }
                continue;
            }
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        out.push(b as char);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const DEFAULT_WRCG_INSTALL: &str =
        r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game";

    fn workspace_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
    }

    #[test]
    fn strip_lua_comments_handles_block_and_line_comments() {
        let input = r#"
            Name = "Keep -- not a comment", -- trailing comment
            --[[
                Level = "DATA:/LEVELS/COMMENTED_OUT/X.PLM",
            ]]--
            Length = 7.532,
        "#;
        let stripped = strip_lua_comments(input);
        assert!(stripped.contains("Keep -- not a comment"));
        assert!(!stripped.contains("COMMENTED_OUT"));
        assert!(stripped.contains("Length = 7.532"));
    }

    #[test]
    fn discover_wrcg_stages_from_cache_and_pkg() {
        let cache_root = workspace_root().join("work").join("wrcg_fs");
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if !cache_root
            .join("COMMON/TUNING/FACTORIES/RALLIES.CFG")
            .is_file()
            && !install_root.join("WIN32/PKG").is_dir()
        {
            eprintln!("Skipping stage auto-discovery test (missing cache & install)");
            return;
        }

        let fs = WrcgFs::new(install_root, cache_root);
        let stages = discover_wrcg_stages(&fs).expect("discover_wrcg_stages");
        assert!(
            stages.len() >= 140,
            "Expected >= 140 WRCG special stages across 21 rallies, got {}",
            stages.len()
        );

        // Verify Panzerplatte SSS discovery (Germany bonus rally)
        let panzer = stages
            .iter()
            .find(|s| s.level_folder == "SSS_DE_PANZERPLATTE")
            .expect("Missing SSS_DE_PANZERPLATTE in discovered inventory");
        assert!(panzer.is_super_special);
        assert_eq!(panzer.surface, WrcgStageSurface::Tarmac);
        assert!(panzer.length_m > 1500.0);
        assert_ne!(panzer.display_name, "");

        // Verify Wales (GB_WALESGB) 8 stages: SS1/SS1R gravel, SS2/SS2R tarmac, SS3/ES1 mixed
        let wales: Vec<&WrcgStageEntry> = stages
            .iter()
            .filter(|s| s.level_folder == "GB_WALESGB")
            .collect();
        assert_eq!(wales.len(), 8, "Expected 8 GB_WALESGB stages");
        let wales_ss1 = wales
            .iter()
            .find(|s| s.stage_tag == "SS1")
            .expect("Missing GB_WALESGB/SS1");
        assert_eq!(wales_ss1.surface, WrcgStageSurface::Gravel);
        assert!(!wales_ss1.is_reverse);
        let wales_ss2 = wales
            .iter()
            .find(|s| s.stage_tag == "SS2")
            .expect("Missing GB_WALESGB/SS2");
        assert_eq!(wales_ss2.surface, WrcgStageSurface::Tarmac);
        let wales_es1 = wales
            .iter()
            .find(|s| s.stage_tag == "ES1")
            .expect("Missing GB_WALESGB/ES1");
        assert_eq!(wales_es1.surface, WrcgStageSurface::Gravel);
        assert_eq!(wales_es1.secondary_surface, Some(WrcgStageSurface::Tarmac));
        assert!(wales_es1.length_m > 17_000.0);
        assert!(wales.iter().any(|s| s.is_reverse));

        // Verify Snow (Sweden) and mixed Tarmac+Snow (Monte Carlo) surfaces
        assert!(stages.iter().any(|s| s.surface == WrcgStageSurface::Snow));
        assert!(stages.iter().any(|s| {
            s.level_folder == "MC_MONTECARLO"
                && s.surface == WrcgStageSurface::Tarmac
                && s.secondary_surface == Some(WrcgStageSurface::Snow)
        }));

        // Verify slugs are strictly unique and non-empty
        let uniq_slugs: HashSet<&str> = stages.iter().map(|s| s.slug.as_str()).collect();
        assert_eq!(uniq_slugs.len(), stages.len());

        eprintln!(
            "Discovered {} WRCG stages (Panzerplatte='{}' {:.0} m, loading={:?}, speed={:?}, Wales count={}, sample='{}')",
            stages.len(),
            panzer.display_name,
            panzer.length_m,
            panzer.loading_texture,
            panzer.speed_per_country,
            wales.len(),
            wales[0].display_name
        );

        assert_eq!(panzer.loading_texture.as_deref(), Some("Fond_De_SSS"));
        assert_eq!(
            panzer.rally_screenshot_skin.as_deref(),
            Some("Fond_De_Main")
        );
        assert_eq!(panzer.speed_per_country, Some(WrcgSpeedTier::High));
        assert_eq!(
            resolve_stage_loading_ptx_path(panzer),
            vec![
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_DE_SSS.PTX",
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_DE_MAIN.PTX",
                DEFAULT_LOADING_PTX_PATH,
            ]
        );
        if let Ok(pkgs) = fs.open_pkg_collection() {
            for candidate in resolve_stage_loading_ptx_path(panzer) {
                assert!(
                    pkgs.find_entry(&candidate).is_some(),
                    "Expected loading PTX '{candidate}' inside WRCG PKG archives"
                );
            }
        }
    }

    #[test]
    fn parse_loading_texture_screenshot_skin_and_speed_tier() {
        let cfg = strip_lua_comments(
            r#"
            Rallies = {
                Rally_1 = {
                    SpeedPerCountry = WrcSpeedPerCountry.LOW, -- comment ignored
                    ScreenshotSkin = "Fond_Mc_Main",
                    Specials = {
                        {
                            Name = LocalesId.STAGENAME_MC_ES1,
                            Length = 12.345,
                            Surface = WrcSurfaceTypes.TARMAC,
                            LoadingTexture = "Fond_Mc_ES1",
                        },
                        {
                            Name = LocalesId.STAGENAME_MC_ES2,
                            Length = 5.0,
                            Surface = WrcSurfaceTypes.SNOW,
                        },
                    },
                    Level = "DATA:/LEVELS/MC_MONTECARLO/MC_MONTECARLO.PLM",
                    RallyPlateState = "MC",
                },
                Rally_2 = {
                    SpeedPerCountry = WrcSpeedPerCountry.MIDDLE,
                    ScreenshotSkin = "Fond_De_Main",
                    Specials = {
                        {
                            Name = LocalesId.STAGENAME_DE_SSS,
                            Length = 2.953,
                            Surface = WrcSurfaceTypes.TARMAC,
                            StageType = WrcStageTypes.SSS,
                            LoadingTexture = "Fond_De_SSS",
                            ScreenshotSkin = "Deutschland_SSS",
                            Level = "DATA:/LEVELS/SSS_DE_PANZERPLATTE/SSS_DE_PANZERPLATTE.PLM",
                        },
                    },
                    Level = "DATA:/LEVELS/DE_DEUTSCHLAND/DE_DEUTSCHLAND.PLM",
                    RallyPlateState = "DE",
                },
            }
            "#,
        );
        let locales = HashMap::new();
        let metrics_m = HashMap::new();
        let mut used_slugs = HashSet::new();
        let mut ctx = DiscoveryContext {
            locales: &locales,
            metrics_m: &metrics_m,
            used_slugs: &mut used_slugs,
        };
        let mut entries = Vec::new();
        parse_rallies_cfg(&cfg, &mut ctx, &mut entries);
        assert_eq!(entries.len(), 3);

        // Stage with explicit LoadingTexture + rally ScreenshotSkin + LOW tier.
        assert_eq!(entries[0].loading_texture.as_deref(), Some("Fond_Mc_ES1"));
        assert_eq!(
            entries[0].rally_screenshot_skin.as_deref(),
            Some("Fond_Mc_Main")
        );
        assert_eq!(entries[0].speed_per_country, Some(WrcgSpeedTier::Low));
        assert_eq!(
            resolve_stage_loading_ptx_path(&entries[0]),
            vec![
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_MC_ES1.PTX",
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_MC_MAIN.PTX",
                DEFAULT_LOADING_PTX_PATH,
            ]
        );

        // Stage missing LoadingTexture falls back to rally ScreenshotSkin then DEFAULT_LOADING.
        assert_eq!(entries[1].loading_texture, None);
        assert_eq!(
            resolve_stage_loading_ptx_path(&entries[1]),
            vec![
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_MC_MAIN.PTX",
                DEFAULT_LOADING_PTX_PATH,
            ]
        );

        // Per-stage ScreenshotSkin ("Deutschland_SSS") must NOT override rally Fond_De_Main.
        let panzer = &entries[2];
        assert_eq!(panzer.level_folder, "SSS_DE_PANZERPLATTE");
        assert_eq!(panzer.loading_texture.as_deref(), Some("Fond_De_SSS"));
        assert_eq!(
            panzer.rally_screenshot_skin.as_deref(),
            Some("Fond_De_Main")
        );
        assert_eq!(panzer.speed_per_country, Some(WrcgSpeedTier::Middle));
        assert_eq!(
            resolve_stage_loading_ptx_path(panzer),
            vec![
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_DE_SSS.PTX",
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_DE_MAIN.PTX",
                DEFAULT_LOADING_PTX_PATH,
            ]
        );

        // Deduplicates when stage LoadingTexture equals rally ScreenshotSkin.
        let mut dup = panzer.clone();
        dup.loading_texture = Some("fond_de_main.ptx".to_string());
        assert_eq!(
            resolve_stage_loading_ptx_path(&dup),
            vec![
                "WIN32/GUI_WRC/TEXTURES/CHARGEMENT/FOND_DE_MAIN.PTX",
                DEFAULT_LOADING_PTX_PATH,
            ]
        );
    }

    #[test]
    fn resolve_rally_logo_ptx_maps_all_plates_aliases_gb_and_unknown() {
        let tmp = std::env::temp_dir().join(format!(
            "wrcg-rally-logos-{}",
            stage_core::fs_ops::random_hex(6)
        ));
        let logo_dir = tmp
            .join("WIN32")
            .join("GUI_WRC")
            .join("TEXTURES")
            .join("INGAME")
            .join("RALLIES");
        std::fs::create_dir_all(&logo_dir).expect("create logo dir");
        for code in [
            "AR", "CL", "CR", "DE", "ES", "ET", "FI", "FR", "GB", "GR", "IT", "JP", "KE", "MC",
            "MX", "NZ", "PT", "SE", "SR", "TK", "YP",
        ] {
            std::fs::write(logo_dir.join(format!("{code}_FRONT.PTX")), b"ptx").expect("write ptx");
        }
        let fs = WrcgFs::new(PathBuf::new(), tmp.clone());

        // Direct 2-letter codes.
        for code in [
            "AR", "CL", "DE", "ES", "FI", "FR", "GR", "IT", "JP", "KE", "MC", "MX", "NZ", "PT",
            "SE", "CR", "ET", "TK", "YP", "SR",
        ] {
            let expected = format!("{RALLY_LOGO_DIR}/{code}_FRONT.PTX");
            assert_eq!(
                resolve_rally_logo_ptx_path(&fs, code, None).as_deref(),
                Some(expected.as_str()),
                "direct code {code}"
            );
        }

        // Case/whitespace normalization and ISO-to-WRCG plate aliases.
        for (input, hint, expected_code) in [
            ("de", None, "DE"),
            ("  mc  ", None, "MC"),
            ("HR", None, "CR"),
            ("ee", None, "ET"),
            ("TR", None, "TK"),
            ("be", None, "YP"),
            ("IT", Some("IT_SANREMO"), "SR"),
            ("IT", Some("Rallye San_Remo"), "SR"),
            ("IT", Some("San Remo"), "SR"),
            ("", Some("sanremo"), "SR"),
        ] {
            let expected = format!("{RALLY_LOGO_DIR}/{expected_code}_FRONT.PTX");
            assert_eq!(
                resolve_rally_logo_ptx_path(&fs, input, hint).as_deref(),
                Some(expected.as_str()),
                "alias ({input:?}, {hint:?})"
            );
        }

        // Opaque GB_FRONT.PTX is intentionally skipped even though the file exists.
        assert_eq!(resolve_rally_logo_ptx_path(&fs, "GB", None), None);
        assert_eq!(
            resolve_rally_logo_ptx_path(&fs, "gb", Some("GB_WALESGB")),
            None
        );

        // Unknown codes return None.
        assert_eq!(resolve_rally_logo_ptx_path(&fs, "XX", None), None);
        assert_eq!(resolve_rally_logo_ptx_path(&fs, "", None), None);

        // Missing file in WrcgFs returns None even for a mapped code.
        std::fs::remove_file(logo_dir.join("DE_FRONT.PTX")).expect("remove DE_FRONT.PTX");
        assert_eq!(resolve_rally_logo_ptx_path(&fs, "DE", None), None);

        stage_core::fs_ops::remove_dir_retry(&tmp).expect("cleanup temp dir");

        // Verify all 20 usable plates against real WRCG PKG archives when installed.
        let install_root = PathBuf::from(DEFAULT_WRCG_INSTALL);
        if install_root.join("WIN32/PKG").is_dir() {
            let real_fs = WrcgFs::new(install_root, workspace_root().join("work").join("wrcg_fs"));
            for (code, hint, expected_code) in [
                ("AR", None, "AR"),
                ("CL", None, "CL"),
                ("DE", None, "DE"),
                ("ES", None, "ES"),
                ("FI", None, "FI"),
                ("FR", None, "FR"),
                ("GR", None, "GR"),
                ("IT", None, "IT"),
                ("IT", Some("IT_SANREMO"), "SR"),
                ("JP", None, "JP"),
                ("KE", None, "KE"),
                ("MC", None, "MC"),
                ("MX", None, "MX"),
                ("NZ", None, "NZ"),
                ("PT", None, "PT"),
                ("SE", None, "SE"),
                ("HR", None, "CR"),
                ("EE", None, "ET"),
                ("TR", None, "TK"),
                ("BE", None, "YP"),
            ] {
                let expected = format!("{RALLY_LOGO_DIR}/{expected_code}_FRONT.PTX");
                assert_eq!(
                    resolve_rally_logo_ptx_path(&real_fs, code, hint).as_deref(),
                    Some(expected.as_str()),
                    "real PKG plate ({code:?}, {hint:?})"
                );
            }
            assert_eq!(resolve_rally_logo_ptx_path(&real_fs, "GB", None), None);
        }
    }
}
