//! Semantic PBR material classification and metadata extraction for WRC Generations
//! `.PMA` (`.P3D` prop/decal/environment materials) and `.PRM` (`RMat` road/spline materials).

use crate::p3d::PmaMaterial;

/// Semantic surface/shader family for routing WRCG materials into ACR 0.7 master shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WrcgMaterialClass {
    /// Paved tarmac, asphalt, or concrete road surfaces (`M_AsphaltMaster_Adv`).
    RoadAsphalt,
    /// Unpaved gravel, dirt, mud, or sand road surfaces (`M_RoadSurface_Layered`).
    RoadGravel,
    /// Snow or ice road surfaces (`M_RoadSurface_Layered` + snow layer).
    RoadSnow,
    /// Multi-layer splatted terrain surfaces (`M_TerrainMaster_light`).
    Terrain,
    /// Standard opaque prop/architecture materials (`M_Simple` opaque).
    PropOpaque,
    /// Alpha-tested or two-sided cutout props such as fences, haystacks, nets (`M_Simple` masked two-sided).
    PropMaskedTwoSided,
    /// Vegetation, trees, bushes, grass, and leaf cards (`M_SpeedTree` / `M_GrassNew`).
    Foliage,
    /// Projected or surface road/terrain decals (`M_MasterDecals_WorldSpace`).
    Decal,
    /// Lakes, rivers, oceans, and water planes (`M_Water`).
    Water,
    /// Transmissive glass and window surfaces.
    Glass,
    /// Self-illuminated signs, lights, beacons, and screens (`M_Simple` emissive).
    Emissive,
}

impl WrcgMaterialClass {
    /// Returns `true` for any road surface variant (`RoadAsphalt`, `RoadGravel`, `RoadSnow`).
    #[must_use]
    pub const fn is_road(self) -> bool {
        matches!(self, Self::RoadAsphalt | Self::RoadGravel | Self::RoadSnow)
    }

    /// Returns `true` when surfaces of this class default to two-sided rendering.
    #[must_use]
    pub const fn is_two_sided_default(self) -> bool {
        matches!(self, Self::PropMaskedTwoSided | Self::Foliage)
    }
}

/// Extracted semantic PBR metadata shared by `.PMA` and `.PRM` materials.
#[derive(Debug, Clone, PartialEq)]
pub struct WrcgPbrMetadata<'a> {
    pub class: WrcgMaterialClass,
    pub diffuse_map: Option<&'a str>,
    pub normal_map: Option<&'a str>,
    pub ior_map: Option<&'a str>,
    pub emissive_map: Option<&'a str>,
    /// Linear/RGBA base tint (`[r, g, b, a]`), defaulting to `[1.0, 1.0, 1.0, 1.0]`.
    pub tint_rgba: [f32; 4],
    /// UV scale and offset `(su, sv, ou, ov)`, defaulting to `[1.0, 1.0, 0.0, 0.0]`.
    pub uv_tiling: [f32; 4],
    pub alpha_tested: bool,
    pub two_sided: bool,
}

/// Optional secondary snow overlay metadata extracted from `.PMA` materials such as `ROCK.PFX`
/// when `Use Secondary Material` is enabled and `SecondaryDiffuseMap` references snow.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WrcgMaterialOverlaySummary {
    pub secondary_snow_diffuse_map: Option<String>,
    pub secondary_snow_normal_map: Option<String>,
    pub mask_opacity: Option<f32>,
    pub mask_sharpness: Option<f32>,
}

impl WrcgMaterialOverlaySummary {
    /// Returns `true` when an enabled secondary snow overlay diffuse map was extracted.
    #[must_use]
    pub const fn has_secondary_snow_overlay(&self) -> bool {
        self.secondary_snow_diffuse_map.is_some()
    }
}

/// Extract secondary snow overlay metadata from a parsed `.PMA` material.
///
/// Populates `secondary_snow_diffuse_map` only when the `Use Secondary Material` switch is
/// enabled (`!= 0`) and `SecondaryDiffuseMap` contains `"SNOW"` (case-insensitive).
/// This matches `ROCK.PFX` snow boulders (`ROCK_02_SNOW.PMA`, `SEA_ROCK_SNOW.PMA`) while
/// excluding dry secondary-rock blends (`ROCK_02.PMA`) and disabled switches (`TUNNEL_CLIFF_03.PMA`).
#[must_use]
pub fn extract_pma_snow_overlay(pma: &PmaMaterial) -> WrcgMaterialOverlaySummary {
    let secondary_enabled = pma
        .switches
        .get("Use Secondary Material")
        .copied()
        .unwrap_or(0)
        != 0;
    if !secondary_enabled {
        return WrcgMaterialOverlaySummary::default();
    }
    let Some(sec_diff) = pma.texture_param("SecondaryDiffuseMap") else {
        return WrcgMaterialOverlaySummary::default();
    };
    if !sec_diff.to_ascii_uppercase().contains("SNOW") {
        return WrcgMaterialOverlaySummary::default();
    }
    WrcgMaterialOverlaySummary {
        secondary_snow_diffuse_map: Some(sec_diff.to_string()),
        secondary_snow_normal_map: pma.texture_param("SecondaryNormalMap").map(str::to_string),
        mask_opacity: pma.float_param("MaskOpacity").filter(|v| v.is_finite()),
        mask_sharpness: pma.float_param("MaskSharpness").filter(|v| v.is_finite()),
    }
}

pub(crate) struct MaterialClassificationInput<'a> {
    pub shader: &'a str,
    pub name: &'a str,
    pub diffuse_map: Option<&'a str>,
    pub secondary_map: Option<&'a str>,
    pub emissive_map: Option<&'a str>,
    pub self_illum_strength: f32,
    pub self_illum_enabled: bool,
    pub alpha_tested: bool,
    pub two_sided_switch: bool,
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

pub(crate) fn classify_material(input: &MaterialClassificationInput<'_>) -> WrcgMaterialClass {
    let shader = input.shader.to_ascii_uppercase();

    if shader.contains("DECAL") {
        return WrcgMaterialClass::Decal;
    }
    if contains_any(&shader, &["WATER", "OCEAN", "LAKE", "RIVER"]) {
        return WrcgMaterialClass::Water;
    }
    if contains_any(&shader, &["GLASS", "WINDOW", "TRANSPARENT"]) {
        return WrcgMaterialClass::Glass;
    }
    if shader.contains("TERRAIN") {
        return WrcgMaterialClass::Terrain;
    }
    if contains_any(&shader, &["PROCEDURALROAD", "ROAD"]) {
        return classify_road_surface(input.name, input.diffuse_map, input.secondary_map);
    }
    if contains_any(
        &shader,
        &[
            "FOLIAGE",
            "VEGETATION",
            "SPEEDTREE",
            "TREE",
            "LEAF",
            "LEAVES",
            "GRASS",
            "BUSH",
            "PLANT",
            "BILLBOARD",
        ],
    ) {
        return WrcgMaterialClass::Foliage;
    }
    if contains_any(&shader, &["SELFILLUM", "EMISSIVE"])
        || input.self_illum_enabled
        || input.emissive_map.is_some()
        || input.self_illum_strength > 0.0
    {
        return WrcgMaterialClass::Emissive;
    }
    if input.alpha_tested || input.two_sided_switch {
        return WrcgMaterialClass::PropMaskedTwoSided;
    }
    WrcgMaterialClass::PropOpaque
}

fn classify_road_surface(
    name: &str,
    diffuse_map: Option<&str>,
    secondary_map: Option<&str>,
) -> WrcgMaterialClass {
    let hints = [name, diffuse_map.unwrap_or(""), secondary_map.unwrap_or("")];
    for raw in hints {
        let upper = raw.to_ascii_uppercase();
        if contains_any(&upper, &["SNOW", "ICE", "FROST"]) {
            return WrcgMaterialClass::RoadSnow;
        }
    }
    for raw in hints {
        let upper = raw.to_ascii_uppercase();
        if contains_any(
            &upper,
            &["GRAVEL", "DIRT", "MUD", "SAND", "EARTH", "SOIL", "CLAY"],
        ) {
            return WrcgMaterialClass::RoadGravel;
        }
    }
    WrcgMaterialClass::RoadAsphalt
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_classification_uses_shader_effect_never_asset_name() {
        for name in [
            "ROCK_RIVER_ROUGH_MEDIUM001",
            "WATER_TOWER",
            "WATER_TROUGH",
            "RIVER_FORD",
        ] {
            let class = classify_material(&MaterialClassificationInput {
                shader: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/GENERIC.PFX",
                name,
                diffuse_map: Some("DATA:/GRAPH/PROPS/WATER_TROUGH_DIFF.PTX"),
                secondary_map: None,
                emissive_map: None,
                self_illum_strength: 0.0,
                self_illum_enabled: false,
                alpha_tested: false,
                two_sided_switch: false,
            });
            assert_eq!(
                class,
                WrcgMaterialClass::PropOpaque,
                "{name} with GENERIC.PFX must not classify as Water"
            );
        }
        for shader in [
            "DATA:/ENGINE/EFFECTS/SURFACES/PBR/WATERFLOWMAP.PFX",
            "DATA:/ENGINE/EFFECTS/SURFACES/PBR/LAKEMATERIAL.PFX",
            "DATA:/ENGINE/EFFECTS/WATEROCEANDISPLACEMENT.PFX",
        ] {
            let class = classify_material(&MaterialClassificationInput {
                shader,
                name: "SURFACE_01",
                diffuse_map: None,
                secondary_map: None,
                emissive_map: None,
                self_illum_strength: 0.0,
                self_illum_enabled: false,
                alpha_tested: false,
                two_sided_switch: false,
            });
            assert_eq!(
                class,
                WrcgMaterialClass::Water,
                "{shader} must classify as Water"
            );
        }
    }

    #[test]
    fn pma_snow_overlay_extracts_rock_pfx_snow_and_rejects_dry_or_disabled() {
        use crate::p3d::{PmaParam, read_pma};
        use std::collections::BTreeMap;
        use std::path::PathBuf;

        let mk_rock_pma = |use_secondary: u32, sec_diff: &str| PmaMaterial {
            version: 7,
            name: "ROCK_TEST".to_string(),
            effect: "DATA:/ENGINE/EFFECTS/SURFACES/PBR/ROCK.PFX".to_string(),
            has_blend: false,
            blend_bytes: [0; 5],
            switches: BTreeMap::from([("Use Secondary Material".to_string(), use_secondary)]),
            params: BTreeMap::from([
                (
                    "SecondaryDiffuseMap".to_string(),
                    PmaParam::Texture(sec_diff.to_string()),
                ),
                (
                    "SecondaryNormalMap".to_string(),
                    PmaParam::Texture(
                        "DATA:/GRAPH/TEXTURES/TERRAIN/SNOW/TE_SNOW_SMOOTH_BLUE_01_NRMIOR.PTX"
                            .to_string(),
                    ),
                ),
                ("MaskOpacity".to_string(), PmaParam::Float(1.0)),
                ("MaskSharpness".to_string(), PmaParam::Float(8.49)),
            ]),
        };

        let snow_diff = "DATA:/GRAPH/TEXTURES/TERRAIN/SNOW/TE_SNOW_SMOOTH_BLUE_01_DIFFHM.PTX";
        let snow = extract_pma_snow_overlay(&mk_rock_pma(1, snow_diff));
        assert!(snow.has_secondary_snow_overlay());
        assert_eq!(snow.secondary_snow_diffuse_map.as_deref(), Some(snow_diff));
        assert_eq!(
            snow.secondary_snow_normal_map.as_deref(),
            Some("DATA:/GRAPH/TEXTURES/TERRAIN/SNOW/TE_SNOW_SMOOTH_BLUE_01_NRMIOR.PTX")
        );
        assert_eq!(snow.mask_opacity, Some(1.0));
        assert_eq!(snow.mask_sharpness, Some(8.49));

        let dry = extract_pma_snow_overlay(&mk_rock_pma(
            1,
            "DATA:/GRAPH/PROPS/ROCKS/STONES/TEXTURES/ROCK_CLIFF_ULUJFANGA_DIFF.PTX",
        ));
        assert!(!dry.has_secondary_snow_overlay());
        assert!(dry.secondary_snow_diffuse_map.is_none());

        let disabled = extract_pma_snow_overlay(&mk_rock_pma(0, snow_diff));
        assert!(!disabled.has_secondary_snow_overlay());
        assert!(disabled.secondary_snow_diffuse_map.is_none());

        // Real WRCG PKG oracle (skipped cleanly when game install is absent).
        let install_root = PathBuf::from(
            r"D:\SteamLibrary\steamapps\common\WRC Generations - The FIA WRC Official Game",
        );
        if !install_root.join("WIN32").join("PKG").is_dir() {
            return;
        }
        let fs = crate::gamefs::WrcgFs::new(
            install_root,
            PathBuf::from("__nonexistent_cache_for_snow_overlay_test__"),
        );
        let pkgs = fs.open_pkg_collection().expect("open PKG");
        for path in [
            "WIN32/GRAPH/PROPS/ROCKS/STONES/PMA/ROCK_02_SNOW.PMA",
            "WIN32/GRAPH/PROPS/ROCKS/SEA/PMA/SEA_ROCK_SNOW.PMA",
        ] {
            let pma = read_pma(&fs.read_bytes_with_pkg(path, Some(&pkgs)).expect(path))
                .expect("parse snow rock PMA");
            let overlay = extract_pma_snow_overlay(&pma);
            assert!(
                overlay.has_secondary_snow_overlay(),
                "{path} must detect secondary snow overlay"
            );
            assert_eq!(
                overlay.secondary_snow_diffuse_map.as_deref(),
                Some(snow_diff)
            );
        }
        for path in [
            "WIN32/GRAPH/PROPS/ROCKS/STONES/PMA/ROCK_02.PMA",
            "WIN32/GRAPH/PROPS/ROCKS/WINTER_ROCKS/PMA/TUNNEL_CLIFF_03.PMA",
        ] {
            let pma = read_pma(&fs.read_bytes_with_pkg(path, Some(&pkgs)).expect(path))
                .expect("parse non-snow rock PMA");
            let overlay = extract_pma_snow_overlay(&pma);
            assert!(
                !overlay.has_secondary_snow_overlay(),
                "{path} must not report secondary snow overlay"
            );
        }
    }
}
