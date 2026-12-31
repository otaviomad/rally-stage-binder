use stage_core::config::StageBuildConfig;
use std::f64::consts::{PI, TAU};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::Path;
use wrcg_formats::route::{RoutePoint, read_route_csv};

#[derive(Debug)]
pub(crate) struct StageRoutePreview {
    /// Roadbook coordinates in a 280 × 124 view box.
    pub(crate) points: Vec<[f64; 2]>,
    /// Elevation relative to the stage's range, in percent.
    pub(crate) elev_profile: Vec<f64>,
    length_km: Option<f64>,
    pub(crate) elev_gain_m: u32,
    pub(crate) is_real_spline: bool,
    // Preserve full-resolution descent for reverse stages without their own extraction.
    descent_m: u32,
}

impl StageRoutePreview {
    pub(crate) fn load(root: &Path, cfg: &StageBuildConfig, forward: Option<&Self>) -> Self {
        let dir = root.join("work/wrcg").join(&cfg.slug);
        for file in ["route_centerline_1m.csv", "route_full_1m.csv"] {
            let path = dir.join(file);
            if path.is_file()
                && let Ok(samples) = read_route_csv(&path)
                && let Some(route) = Self::from_samples(&samples)
            {
                return route;
            }
        }
        if let Some(forward) = forward {
            let mut route = forward.reversed();
            if !route.is_real_spline
                && let Some(km) = length_from_notes(cfg)
            {
                route.length_km = Some(km);
            }
            return route;
        }
        Self::illustrative(&cfg.slug, length_from_notes(cfg))
    }

    pub(crate) fn length_km(&self) -> Option<f64> {
        self.length_km
    }

    pub(crate) fn distance_label(&self) -> String {
        self.length_km
            .map_or_else(|| "Length unknown".into(), |km| format!("{km:.2} km"))
    }

    fn reversed(&self) -> Self {
        Self {
            points: self.points.iter().rev().copied().collect(),
            elev_profile: self.elev_profile.iter().rev().copied().collect(),
            length_km: self.length_km,
            elev_gain_m: self.descent_m,
            descent_m: self.elev_gain_m,
            is_real_spline: self.is_real_spline,
        }
    }

    fn from_samples(samples: &[RoutePoint]) -> Option<Self> {
        let [first, .., last] = samples else {
            return None;
        };
        let mut min = first.pos;
        let mut max = first.pos;
        let mut previous_z = first.pos.z;
        let mut ascent = 0.0;
        let mut descent = 0.0;
        for point in samples {
            if !point.pos.is_finite() {
                return None;
            }
            min = min.min(point.pos);
            max = max.max(point.pos);
            let delta = point.pos.z - previous_z;
            ascent += delta.max(0.0);
            descent += (-delta).max(0.0);
            previous_z = point.pos.z;
        }
        let distance = (last.s_m - first.s_m).abs();
        let length_m = if distance.is_finite() && distance > 1.0 {
            distance
        } else {
            samples
                .windows(2)
                .map(|w| w[0].pos.distance(w[1].pos))
                .sum()
        };

        // Fit the XY footprint above the elevation strip, preserving the aspect ratio.
        let span = max - min;
        let scale = (232.0 / span.x.max(1.0)).min(82.0 / span.y.max(1.0));
        let left = 140.0 - span.x * scale * 0.5;
        let top = 57.0 - span.y * scale * 0.5;
        let count = samples.len().min(56);
        let points = (0..count)
            .map(|i| {
                let p = samples[i * (samples.len() - 1) / (count - 1)].pos;
                [
                    round1(left + (p.x - min.x) * scale),
                    round1(top + (max.y - p.y) * scale),
                ]
            })
            .collect();
        let elev_profile = (0..24)
            .map(|i| {
                let z = samples[i * (samples.len() - 1) / 23].pos.z;
                round1(12.0 + 82.0 * (z - min.z) / span.z.max(1.0))
            })
            .collect();
        Some(Self {
            points,
            elev_profile,
            length_km: Some((length_m / 10.0).round() / 100.0),
            elev_gain_m: ascent.round() as u32,
            descent_m: descent.round() as u32,
            is_real_spline: true,
        })
    }

    fn illustrative(slug: &str, fallback_km: Option<f64>) -> Self {
        let mut hasher = DefaultHasher::new();
        slug.hash(&mut hasher);
        let seed = hasher.finish();
        let phase_a = (seed & 0xff) as f64 / 255.0 * TAU;
        let phase_b = ((seed >> 8) & 0xff) as f64 / 255.0 * TAU;
        let freq_a = 1.4 + ((seed >> 16) & 0xf) as f64 / 15.0 * 1.6;
        let freq_b = 2.6 + ((seed >> 20) & 0xf) as f64 / 15.0 * 2.2;
        let slope = if (seed >> 24) & 1 == 0 { 1.0 } else { -1.0 };
        let mut points = Vec::with_capacity(14);
        let mut elev_profile = Vec::with_capacity(14);
        for i in 0..14 {
            let t = f64::from(i) / 13.0;
            let x = 22.0 + t * 236.0 + (t * PI * freq_b + phase_b).sin() * 9.0;
            let y = 54.0
                + slope * (0.5 - t) * 32.0
                + (t * TAU * freq_a + phase_a).sin() * 19.0
                + (t * TAU * freq_b + phase_b).cos() * 7.0;
            points.push([round1(x.clamp(20.0, 260.0)), round1(y.clamp(18.0, 94.0))]);
            let elevation = 20.0
                + 52.0 * (0.5 + 0.5 * (t * PI * 1.3 + phase_a).sin())
                + 18.0 * (t * TAU + phase_b).cos().abs();
            elev_profile.push(round1(elevation.clamp(12.0, 94.0)));
        }
        Self {
            points,
            elev_profile,
            length_km: fallback_km,
            elev_gain_m: 0,
            descent_m: 0,
            is_real_spline: false,
        }
    }
}

fn length_from_notes(cfg: &StageBuildConfig) -> Option<f64> {
    let notes = cfg.extra.get("manual_notes")?.as_array()?;
    for note in notes.iter().filter_map(|v| v.as_str()) {
        let mut previous = "";
        for token in note.split_whitespace() {
            if token.trim_matches(|c: char| !c.is_ascii_alphabetic()) == "m" {
                let raw =
                    previous.trim_matches(|c: char| !c.is_ascii_digit() && c != ',' && c != '.');
                let meters = if raw.contains(',') {
                    raw.replace(',', "").parse::<f64>()
                } else {
                    raw.parse::<f64>()
                };
                if let Ok(meters) = meters
                    && (500.0..=60_000.0).contains(&meters)
                {
                    return Some((meters / 10.0).round() / 100.0);
                }
            }
            previous = token;
        }
    }
    None
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverse_uses_full_resolution_descent_and_swaps_the_endpoints() {
        let samples: Vec<_> = (0..=100)
            .map(|i| {
                let x = f64::from(i) * 10.0;
                let z = match i {
                    2 => 50.0, // A peak between elevation buckets.
                    100 => 30.0,
                    _ => 10.0,
                };
                RoutePoint {
                    s_m: x,
                    pos: [x, 0.0, z].into(),
                }
            })
            .collect();
        let forward = StageRoutePreview::from_samples(&samples).unwrap();
        let reverse = forward.reversed();
        assert!(reverse.is_real_spline);
        assert_eq!(forward.elev_gain_m, 60);
        assert_eq!(reverse.elev_gain_m, 40);
        assert!((reverse.length_km.unwrap() - 1.0).abs() < f64::EPSILON);
        assert_eq!(reverse.distance_label(), "1.00 km");
        assert_eq!(reverse.points.first(), Some(&[256.0, 57.0]));
        assert_eq!(reverse.points.last(), Some(&[24.0, 57.0]));
        assert_eq!(reverse.elev_profile.first(), Some(&53.0));
        assert_eq!(reverse.elev_profile.last(), Some(&12.0));
    }
}
