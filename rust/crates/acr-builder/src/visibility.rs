use glam::DVec3;

/// Largest LOD0 dimension (m) -> draw distance (cm), matching `wr_perf.py:DRAW_BY_SIZE`.
pub const DRAW_BY_SIZE: [(f64, f64); 5] = [
    (0.6, 10_000.0),
    (1.5, 20_000.0),
    (4.0, 35_000.0),
    (10.0, 70_000.0),
    (25.0, 150_000.0),
];

pub const LINEAR_MIN_CM: f64 = 150_000.0;
pub const SHRUB_MIN_CM: f64 = 45_000.0;

const NO_LIMIT_WORDS: [&str; 5] = [
    "PYLON",
    "HIGHVOLTAGE",
    "SPLINESPAWNERLINES",
    "ELECTRIC_LINE",
    "POWER_LINE",
];

const SHRUB_WORDS: [&str; 9] = [
    "BUSH",
    "SHRUB",
    "BOXTHORN",
    "AZALEA",
    "BROOMCREEPER",
    "ROSEMARY",
    "HEATHER",
    "MYRTLE",
    "LAVENDER",
];

const LINEAR_WORDS: [&str; 13] = [
    "HIGHWAY",
    "RAIL",
    "WALL",
    "FENCE",
    "BARRIER",
    "SIDEWALK",
    "KERB",
    "CURB",
    "GUARD",
    "_MIDDLE",
    "GRID",
    "GRILLE",
    "CHAINLINK",
];

#[derive(Debug, Clone)]
pub struct PropVisibilityInput {
    pub stem: String,
    pub psi: String,
    pub lod0_max_dim_m: f64,
    pub world_pos_cm: DVec3,
    pub existing_draw_cm: f64,
}

/// Compute monotonic draw distance in cm (`None` = unlimited / never distance culled),
/// matching `wr_perf.py` & `wr_visibility.py`.
pub fn compute_draw_distance_cm(
    input: &PropVisibilityInput,
    floor_m: f64,
    linear_m: f64,
    long_view_xy_cm: &[[f64; 2]],
) -> Option<f64> {
    // Long straight open-approach check (< 100 m = 10,000 cm)
    for &[lx, ly] in long_view_xy_cm {
        let dx = input.world_pos_cm.x - lx;
        let dy = input.world_pos_cm.y - ly;
        if dx * dx + dy * dy < 10_000.0 * 10_000.0 {
            return None;
        }
    }

    let psi_upper = input.psi.to_ascii_uppercase();
    if NO_LIMIT_WORDS.iter().any(|w| psi_upper.contains(w)) {
        return None;
    }

    let mut cm = DRAW_BY_SIZE
        .iter()
        .find(|&&(lim, _)| input.lod0_max_dim_m <= lim)
        .map(|&(_, d)| d)?;

    cm = cm.max(floor_m * 100.0);

    let leaf = psi_upper
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_string();
    let stem_upper = input.stem.to_ascii_uppercase();
    let text = format!("{stem_upper} {leaf}");
    if LINEAR_WORDS.iter().any(|w| text.contains(w)) {
        cm = cm.max(LINEAR_MIN_CM).max(linear_m * 100.0);
    }
    if SHRUB_WORDS.iter().any(|w| stem_upper.contains(w)) {
        cm = cm.max(SHRUB_MIN_CM);
    }

    // Never reduce an existing explicit draw distance (monotonic visibility policy)
    if input.existing_draw_cm > 0.0 {
        cm = cm.max(input.existing_draw_cm);
    }
    Some(cm)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draw_distance_bands_and_linear_override() {
        let rail = PropVisibilityInput {
            stem: "SMALLHIGHWAY_MID".into(),
            psi: "DATA:/GRAPH/PROPS/SMALLHIGHWAY_MID.PSI".into(),
            lod0_max_dim_m: 3.0,
            world_pos_cm: DVec3::ZERO,
            existing_draw_cm: 0.0,
        };
        assert_eq!(
            compute_draw_distance_cm(&rail, 0.0, 0.0, &[]),
            Some(150_000.0)
        );

        let pylon = PropVisibilityInput {
            stem: "PYLON_01".into(),
            psi: "DATA:/GRAPH/PROPS/HIGHVOLTAGE_PYLON.PSI".into(),
            lod0_max_dim_m: 12.0,
            world_pos_cm: DVec3::ZERO,
            existing_draw_cm: 0.0,
        };
        assert_eq!(compute_draw_distance_cm(&pylon, 0.0, 0.0, &[]), None);
    }
}
