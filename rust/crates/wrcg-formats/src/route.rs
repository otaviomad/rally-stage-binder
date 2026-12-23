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

/// Match WRCG composite route timing-lane markers (`StartLane` / `StartingLane` / `EndLane`),
/// matching `_internal/wr_composite_routes.py`.
pub fn classify_lane_marker(node_name: &str) -> Option<(Option<String>, bool)> {
    let (prefix, is_start) = node_name
        .strip_suffix("StartingLane")
        .map(|p| (p, true))
        .or_else(|| node_name.strip_suffix("StartLane").map(|p| (p, true)))
        .or_else(|| node_name.strip_suffix("EndLane").map(|p| (p, false)))?;

    if prefix.is_empty() {
        return Some((None, is_start));
    }
    let before_sep = prefix.strip_suffix('_')?;
    let candidate = before_sep.rsplit('_').next().unwrap_or(before_sep);
    if is_stage_tag(candidate) {
        Some((Some(candidate.to_string()), is_start))
    } else {
        Some((None, is_start))
    }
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
        assert_eq!(classify_lane_marker("StartLane"), Some((None, true)));
        assert_eq!(classify_lane_marker("Track_EndLane"), Some((None, false)));
        assert_eq!(classify_lane_marker("SS_StartLane"), Some((None, true)));
        assert_eq!(classify_lane_marker("NotStartLane"), None);
    }
}
