//! Semantic PBR material classification and metadata extraction for WRC Generations
//! `.PMA` (`.P3D` prop/decal/environment materials) and `.PRM` (`RMat` road/spline materials).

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
}
