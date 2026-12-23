use anyhow::{Result, bail};
use glam::{DVec3, DVec4};

pub const UNSET_U32: u32 = u32::MAX;

/// Check whether a WRCG string/reference property value represents an unset marker
/// (`""`, `"-1"` when `signed=true`, `"4294967295"`), matching `wr_source_values.py`.
pub fn is_unset_str(value: &str, signed: bool) -> bool {
    let s = value.trim();
    if s.is_empty() || s == "4294967295" {
        return true;
    }
    signed && s == "-1"
}

pub fn parse_semicolon_vec3(value: &str) -> Result<DVec3> {
    let parts: Vec<&str> = value.trim().split(';').collect();
    if parts.len() != 3 {
        bail!("Expected 3 semicolon-separated floats, got '{value}'");
    }
    Ok(DVec3::new(
        parts[0].trim().parse()?,
        parts[1].trim().parse()?,
        parts[2].trim().parse()?,
    ))
}

pub fn parse_semicolon_vec4(value: &str) -> Result<DVec4> {
    let parts: Vec<&str> = value.trim().split(';').collect();
    if parts.len() != 4 {
        bail!("Expected 4 semicolon-separated floats, got '{value}'");
    }
    Ok(DVec4::new(
        parts[0].trim().parse()?,
        parts[1].trim().parse()?,
        parts[2].trim().parse()?,
        parts[3].trim().parse()?,
    ))
}

/// Normalize a WRCG `DATA:/...` URI into a virtual relative path `WIN32/...`.
pub fn resolve_data_uri(uri: &str) -> String {
    let cleaned = uri.replace('\\', "/");
    if let Some((_, rest)) = cleaned.split_once(":/") {
        format!("WIN32/{}", rest.trim_start_matches('/'))
    } else {
        cleaned.trim_start_matches('/').to_string()
    }
}
