use anyhow::{Context, Result};
use glam::DVec3;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutePoint {
    pub s_m: f64,
    pub pos: DVec3,
}

/// Read `route_centerline_1m.csv` or `route_full_1m.csv` (`s,x,y,z` with 1 header line).
pub fn read_route_csv(path: &Path) -> Result<Vec<RoutePoint>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("Failed to read route CSV {}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        if idx == 0 || line.trim().is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() >= 4 {
            let s_m: f64 = cols[0].trim().parse()?;
            let x: f64 = cols[1].trim().parse()?;
            let y: f64 = cols[2].trim().parse()?;
            let z: f64 = cols[3].trim().parse()?;
            out.push(RoutePoint {
                s_m,
                pos: DVec3::new(x, y, z),
            });
        }
    }
    Ok(out)
}

pub fn write_route_csv(path: &Path, points: &[RoutePoint]) -> Result<()> {
    let mut out = String::with_capacity(points.len() * 48 + 32);
    out.push_str("s,x,y,z\n");
    for p in points {
        let _ = writeln!(
            out,
            "{:.4},{:.6},{:.6},{:.6}",
            p.s_m, p.pos.x, p.pos.y, p.pos.z
        );
    }
    stage_core::fs_ops::atomic_write_bytes(path, out.as_bytes())
}

/// Project a 3D point onto a route polyline, returning `(perp_distance_m, arc_s_m)`.
pub fn project_on_polyline(route: &[RoutePoint], pt: DVec3) -> (f64, f64) {
    if route.is_empty() {
        return (f64::INFINITY, 0.0);
    }
    if route.len() == 1 {
        return (route[0].pos.distance(pt), route[0].s_m);
    }
    let mut best_d2 = f64::INFINITY;
    let mut best_s = route[0].s_m;
    for w in route.windows(2) {
        let a = w[0].pos;
        let b = w[1].pos;
        let ab = b - a;
        let len2 = ab.length_squared();
        let t = if len2 > 1e-12 {
            ((pt - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = a + ab * t;
        let d2 = proj.distance_squared(pt);
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = w[0].s_m + t * (w[1].s_m - w[0].s_m);
        }
    }
    (best_d2.sqrt(), best_s)
}

/// Uniformly resample a Catmull-Rom spline control polyline at `spacing_m` over `[s_start, s_end]`.
pub fn catmull_rom_resample(
    control: &[DVec3],
    closed: bool,
    s_start: f64,
    s_end: f64,
    spacing_m: f64,
) -> Vec<RoutePoint> {
    // Dense oversampling per segment to build accurate arc-length table
    const SUB: usize = 16;
    if control.len() < 2 {
        return Vec::new();
    }
    let seg_count = if closed {
        control.len()
    } else {
        control.len() - 1
    };
    let get = |i: isize| -> DVec3 {
        let n = control.len() as isize;
        if closed {
            control[i.rem_euclid(n) as usize]
        } else {
            control[i.clamp(0, n - 1) as usize]
        }
    };

    let mut dense = Vec::with_capacity(seg_count * SUB + 1);
    let mut cum_s = 0.0f64;
    let mut prev = control[0];
    dense.push(RoutePoint {
        s_m: 0.0,
        pos: prev,
    });

    for seg in 0..seg_count {
        let p0 = get(seg as isize - 1);
        let p1 = get(seg as isize);
        let p2 = get(seg as isize + 1);
        let p3 = get(seg as isize + 2);
        for k in 1..=SUB {
            let t = k as f64 / SUB as f64;
            let t2 = t * t;
            let t3 = t2 * t;
            let pos = 0.5
                * ((2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3);
            cum_s += pos.distance(prev);
            dense.push(RoutePoint { s_m: cum_s, pos });
            prev = pos;
        }
    }

    let lo = s_start.max(0.0);
    let hi = s_end.min(cum_s);
    if hi <= lo || spacing_m <= 0.0 {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut s = lo;
    let mut cursor = 0usize;
    while s <= hi + 1e-6 {
        let target = s.min(hi);
        while cursor + 1 < dense.len() && dense[cursor + 1].s_m < target {
            cursor += 1;
        }
        let pos = if cursor + 1 < dense.len() {
            let a = dense[cursor];
            let b = dense[cursor + 1];
            let span = (b.s_m - a.s_m).max(1e-12);
            let f = ((target - a.s_m) / span).clamp(0.0, 1.0);
            a.pos.lerp(b.pos, f)
        } else {
            dense.last().map_or(prev, |p| p.pos)
        };
        out.push(RoutePoint {
            s_m: target - lo,
            pos,
        });
        if (target - hi).abs() < 1e-6 {
            break;
        }
        s += spacing_m;
    }
    out
}

/// Match WRCG composite route timing-lane markers (`StartLane` / `StartingLane` / `StartLine` /
/// `EndLane` / `EndingLane` / `EndLine`), case-insensitively across both prefix-tagged forms
/// (`SS1_StartLane`, `SS1RStartLine`, `ES2_SS4R_EndingLane`, `ES1_End_Line`, `Starting_Lane`,
/// `Ending_Lane`) and suffix-tagged forms (`StartLane_SS1`, `EndLane_SS1`, `StartLane_ES`,
/// `EndLane_ESR_1`, `StartLane_P1`, `StartLane_1`, `StartLine_SS2R`).
///
/// Rejects unrelated words (`NotStartLane`) and junction/numbered clones
/// (`JP_ES1R_StartLane_Junction*`, `ES2_SS4_StartingLane_122`).
pub fn classify_lane_marker(node_name: &str) -> Option<(Option<String>, bool)> {
    const MARKERS: [(&str, bool); 12] = [
        ("STARTING_LANE", true),
        ("ENDING_LANE", false),
        ("STARTINGLANE", true),
        ("ENDINGLANE", false),
        ("START_LANE", true),
        ("END_LANE", false),
        ("STARTLANE", true),
        ("ENDLANE", false),
        ("START_LINE", true),
        ("END_LINE", false),
        ("STARTLINE", true),
        ("ENDLINE", false),
    ];

    let upper = node_name.to_ascii_uppercase();
    let (pos, marker, is_start) = MARKERS
        .iter()
        .find_map(|&(m, start)| upper.find(m).map(|idx| (idx, m, start)))?;

    let prefix = &upper[..pos];
    let suffix = &upper[pos + marker.len()..];

    let prefix_tag = if prefix.is_empty() {
        None
    } else if let Some(before_sep) = prefix.strip_suffix('_') {
        let candidate = before_sep.rsplit('_').next().unwrap_or(before_sep);
        is_stage_tag(candidate).then(|| candidate.to_string())
    } else if is_stage_tag(prefix) {
        Some(prefix.to_string())
    } else {
        return None;
    };

    let suffix_tag = if suffix.is_empty() {
        None
    } else {
        let after_sep = suffix.strip_prefix('_')?;
        match parse_lane_suffix_tag(after_sep) {
            LaneSuffix::Tag(tag) => tag,
            LaneSuffix::Invalid => return None,
        }
    };

    Some((prefix_tag.or(suffix_tag), is_start))
}

enum LaneSuffix {
    Tag(Option<String>),
    Invalid,
}

fn parse_lane_suffix_tag(after_sep: &str) -> LaneSuffix {
    // Allow optional trailing single-digit duplicate index after a stage suffix (e.g. `ESR_1`).
    let mut parts = after_sep.split('_');
    let Some(first) = parts.next() else {
        return LaneSuffix::Invalid;
    };
    let second = parts.next();
    if parts.next().is_some() {
        return LaneSuffix::Invalid;
    }
    if let Some(s) = second
        && !(s.len() == 1 && matches!(s.as_bytes()[0], b'1'..=b'9'))
    {
        return LaneSuffix::Invalid;
    }
    if is_stage_tag(first) {
        return LaneSuffix::Tag(Some(first.to_string()));
    }
    if matches!(first, "ES" | "ESR" | "SS" | "SSR") || is_pair_tag(first) {
        return LaneSuffix::Tag(None);
    }
    if second.is_none() && first.len() == 1 && matches!(first.as_bytes()[0], b'1'..=b'9') {
        return LaneSuffix::Tag(None);
    }
    LaneSuffix::Invalid
}

fn is_pair_tag(token: &str) -> bool {
    let Some(digits) = token.strip_prefix('P') else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

fn is_stage_tag(token: &str) -> bool {
    let Some(rest) = token
        .strip_prefix("SS")
        .or_else(|| token.strip_prefix("ES"))
    else {
        return false;
    };
    let digits = rest.strip_suffix('R').unwrap_or(rest);
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_lane_marker_matches_tagged_and_local_forms() {
        assert_eq!(
            classify_lane_marker("SS1_StartLane"),
            Some((Some("SS1".to_string()), true))
        );
        assert_eq!(
            classify_lane_marker("Track_ES02R_EndLane"),
            Some((Some("ES02R".to_string()), false))
        );
        assert_eq!(
            classify_lane_marker("X_SS12_StartingLane"),
            Some((Some("SS12".to_string()), true))
        );
        assert_eq!(
            classify_lane_marker("ES2_SS4R_EndingLane"),
            Some((Some("SS4R".to_string()), false))
        );
        assert_eq!(
            classify_lane_marker("SS1R_Startlane"),
            Some((Some("SS1R".to_string()), true))
        );
        assert_eq!(classify_lane_marker("StartLane"), Some((None, true)));
        assert_eq!(classify_lane_marker("Track_EndLane"), Some((None, false)));
        assert_eq!(classify_lane_marker("SS_StartLane"), Some((None, true)));
        assert_eq!(classify_lane_marker("Starting_Lane"), Some((None, true)));
        assert_eq!(classify_lane_marker("Ending_Lane"), Some((None, false)));
        assert_eq!(classify_lane_marker("EndingLane"), Some((None, false)));
        // Suffix-tagged forms (MX_MEXICO, AR_ARGENTINA, DE_DEUTSCHLAND, FR, GB, IT, TK)
        assert_eq!(
            classify_lane_marker("StartLane_SS1"),
            Some((Some("SS1".to_string()), true))
        );
        assert_eq!(
            classify_lane_marker("EndLane_SS1"),
            Some((Some("SS1".to_string()), false))
        );
        assert_eq!(
            classify_lane_marker("StartLane_SS1R"),
            Some((Some("SS1R".to_string()), true))
        );
        assert_eq!(
            classify_lane_marker("StartingLane_SS2"),
            Some((Some("SS2".to_string()), true))
        );
        assert_eq!(
            classify_lane_marker("StartLine_SS2R"),
            Some((Some("SS2R".to_string()), true))
        );
        assert_eq!(classify_lane_marker("StartLane_ES"), Some((None, true)));
        assert_eq!(classify_lane_marker("EndLane_ESR_1"), Some((None, false)));
        assert_eq!(classify_lane_marker("StartLane_P1"), Some((None, true)));
        assert_eq!(classify_lane_marker("EndLane_P2"), Some((None, false)));
        assert_eq!(classify_lane_marker("StartLane_1"), Some((None, true)));
        assert_eq!(classify_lane_marker("StartingLane_1"), Some((None, true)));
        // Chile compact/underscored StartLine/EndLine forms
        assert_eq!(
            classify_lane_marker("SS1RStartLine"),
            Some((Some("SS1R".to_string()), true))
        );
        assert_eq!(
            classify_lane_marker("SS2EndLine"),
            Some((Some("SS2".to_string()), false))
        );
        assert_eq!(
            classify_lane_marker("ES1_End_Line"),
            Some((Some("ES1".to_string()), false))
        );
        assert_eq!(
            classify_lane_marker("ES1R_Start_Line"),
            Some((Some("ES1R".to_string()), true))
        );
        // Reject unrelated names, junction markers, and multi-digit clone indices
        assert_eq!(classify_lane_marker("NotStartLane"), None);
        assert_eq!(classify_lane_marker("JP_ES1R_StartLane_Junction*"), None);
        assert_eq!(classify_lane_marker("ES2_SS4_StartingLane_122"), None);
        assert_eq!(classify_lane_marker("SS1_StartLane_Extra"), None);
    }
}
