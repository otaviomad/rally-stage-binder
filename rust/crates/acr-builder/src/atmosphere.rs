//! ACR 0.7 Atmosphere, Reflections, Sky, Weather Occlusion & Automated Night Lighting Pass.
//!
//! Generates Supernova-authentic ACR 0.7 global & corridor lighting specs:
//! - Road-corridor `BoxReflectionCapture` actors (~30 m × 11.5 m × 25 m every ~75 m,
//!   `bRelight = true`, `bBoxCenterFollowsCamera = true`, `BoxTransitionDistance = 300 cm`,
//!   `BoxTransitionMultiplierXAxis = 4.5`).
//! - True-GPS `BC_DMSky_*` + `ExponentialHeightFogComponent` (`bEnableVolumetricFog = true`,
//!   `VolumetricFogDistance = 15_000 cm`, `FogDensity = 0.00216`, `FogHeightFalloff = 0.0074`)
//!   derived from `stage_core::places`.
//! - `WeatherOcclusionVolume` boxes covering tunnel/underpass segments so rain/snow stops indoors.
//! - `EnvLitEntityControllerBase` scheduled night street-lamp lights (`PrivateProperties`,
//!   `PublicProperties`, `Rally`).

use glam::DVec2;
use serde::{Deserialize, Serialize};
use stage_core::places::{place_for_location, utc_offset};
use wrcg_formats::route::RoutePoint;

/// Default spacing (meters) between road-corridor `BoxReflectionCapture` actors.
pub const DEFAULT_REFLECTION_SPACING_M: f64 = 75.0;
/// Official ACR 0.7 road-corridor reflection capture box dimensions in cm (`30 m × 11.5 m × 25 m`).
pub const DEFAULT_REFLECTION_BOX_EXTENT_CM: [f64; 3] = [3_000.0, 1_150.0, 2_500.0];
/// Official ACR 0.7 `BoxTransitionDistance` in cm.
pub const DEFAULT_BOX_TRANSITION_DISTANCE_CM: f32 = 300.0;
/// Official ACR 0.7 `BoxTransitionMultiplierXAxis`.
pub const DEFAULT_BOX_TRANSITION_MULT_X: f32 = 4.5;

/// Official ACR 0.7 volumetric fog defaults (`BC_DMSky_*::HeightFog`).
pub const DEFAULT_VOLUMETRIC_FOG_DISTANCE_CM: f32 = 15_000.0;
pub const DEFAULT_FOG_DENSITY: f32 = 0.002_16;
pub const DEFAULT_FOG_HEIGHT_FALLOFF: f32 = 0.007_4;

/// Road-corridor `BoxReflectionCapture` placement spec matching official ACR 0.7 stages.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoadReflectionCapture {
    pub name: String,
    /// Center position in UE5 Z-up cm.
    pub position_cm: [f64; 3],
    /// Heading yaw around UE +Z axis in degrees.
    pub yaw_deg: f64,
    /// Full capture volume dimensions `(length, width, height)` in UE5 cm (`30 m × 11.5 m × 25 m`).
    pub box_extent_cm: [f64; 3],
    pub box_transition_distance_cm: f32,
    pub box_transition_multiplier_x_axis: f32,
    pub relight: bool,
    pub box_center_follows_camera: bool,
}

/// True-GPS `BC_DMSky_*` + `ExponentialHeightFogComponent` configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DmSkyConfig {
    pub blueprint_class: String,
    pub weather_region: String,
    pub latitude: f64,
    pub longitude: f64,
    pub utc_offset_hours: i32,
    pub month: u32,
    pub day: u32,
    pub enable_volumetric_fog: bool,
    pub volumetric_fog_distance_cm: f32,
    pub fog_density: f32,
    pub fog_height_falloff: f32,
    pub fog_colors_from_sky_atmosphere: bool,
}

/// Covered tunnel / underpass interval along the route polyline (meters).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TunnelSegment {
    pub start_s_m: f64,
    pub end_s_m: f64,
    pub half_width_m: f64,
    pub height_m: f64,
}

/// `WeatherOcclusionVolume` oriented box preventing precipitation inside tunnels/underpasses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeatherOcclusionVolumeSpec {
    pub name: String,
    /// Center position in UE5 Z-up cm.
    pub center_cm: [f64; 3],
    /// Yaw around UE +Z axis in degrees.
    pub yaw_deg: f64,
    /// Half-extents `(hx, hy, hz)` in UE5 cm.
    pub half_extent_cm: [f64; 3],
}

/// Official ACR 0.7 `EEnvLitEntityType` schedule category for `BC_EnvironmentLightsManager_C`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EnvLitEntityType {
    /// House windows & private yards (19:00–23:00 & 06:00–08:00 ± random offset).
    PrivateProperties,
    /// Street lamps & public infrastructure (19:00–06:00).
    PublicProperties,
    /// Rally start/stop & service area floodlights (night active).
    Rally,
}

impl EnvLitEntityType {
    /// Active `(start_hour, end_hour)` schedule windows matching `BC_EnvironmentLightsManager_C`.
    #[must_use]
    pub const fn schedule_windows_hours(self) -> &'static [(u8, u8)] {
        match self {
            Self::PrivateProperties => &[(19, 23), (6, 8)],
            Self::PublicProperties => &[(19, 6)],
            Self::Rally => &[(18, 7)],
        }
    }
}

/// Scheduled night lamp (`EnvLitEntityControllerBase` + `SpotLightComponent`) placement spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NightLampSpec {
    pub name: String,
    pub entity_type: EnvLitEntityType,
    /// Lamp head position in UE5 Z-up cm.
    pub position_cm: [f64; 3],
    /// Aim yaw around UE +Z axis in degrees.
    pub yaw_deg: f64,
    pub intensity_candela: f32,
    pub attenuation_radius_cm: f32,
    pub outer_cone_angle_deg: f32,
    pub random_offset_max: f32,
}

/// Complete ACR 0.7 atmosphere, reflection, sky, occlusion, and night-lighting bundle for a stage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageAtmospherePlan {
    pub sky: DmSkyConfig,
    pub reflection_captures: Vec<RoadReflectionCapture>,
    pub weather_occlusion_volumes: Vec<WeatherOcclusionVolumeSpec>,
    pub night_lamps: Vec<NightLampSpec>,
}

/// Build the official ACR 0.7 true-GPS `BC_DMSky_*` + volumetric `ExponentialHeightFogComponent`
/// configuration from a WRCG location folder (e.g. `"SSS_DE_PANZERPLATTE"`, `"GB_WALESGB"`).
#[must_use]
pub fn build_dm_sky_config(location_folder: &str, is_snow: bool) -> DmSkyConfig {
    let place = place_for_location(location_folder);
    let utc = utc_offset(location_folder, place.month);
    let blueprint_class = if is_snow || place.weather_row == "Livigno" {
        "BC_DMSky_Livigno_C"
    } else {
        match place.weather_row {
            "Greece" => "BC_DMSky_CandidateGreece_C",
            "MonteCarlo" => "BC_DMSky_MonteCarlo_C",
            "Sweden" => "BC_DMSky_Sweden_C",
            _ => "BC_DMSky_Candidate_C",
        }
    };

    DmSkyConfig {
        blueprint_class: blueprint_class.to_string(),
        weather_region: place.weather_row.to_string(),
        latitude: place.lat,
        longitude: place.lon,
        utc_offset_hours: utc,
        month: place.month,
        day: place.day,
        enable_volumetric_fog: true,
        volumetric_fog_distance_cm: DEFAULT_VOLUMETRIC_FOG_DISTANCE_CM,
        fog_density: DEFAULT_FOG_DENSITY,
        fog_height_falloff: DEFAULT_FOG_HEIGHT_FALLOFF,
        fog_colors_from_sky_atmosphere: true,
    }
}

/// Generate oriented road-corridor `BoxReflectionCapture` actors spaced every `spacing_m` meters
/// along the stage centerline (default ~75 m, matching 111–155 captures on official ACR 0.7 stages).
#[must_use]
pub fn generate_road_reflection_captures(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    spacing_m: f64,
) -> Vec<RoadReflectionCapture> {
    if route.len() < 2 {
        return Vec::new();
    }
    let step_m = spacing_m.max(15.0);
    let mut out: Vec<RoadReflectionCapture> = Vec::new();
    let mut next_s = route[0].s_m;

    for (i, pt) in route.iter().enumerate() {
        let is_last = i + 1 == route.len();
        if pt.s_m < next_s && !is_last {
            continue;
        }
        if is_last && let Some(last_cap) = out.last() {
            let cur_ue = wrcg_m_to_ue_cm(pt.pos, shift_m);
            let dx = cur_ue[0] - last_cap.position_cm[0];
            let dy = cur_ue[1] - last_cap.position_cm[1];
            if dx.hypot(dy) < step_m * 35.0 {
                break;
            }
        }

        let prev = route[i.saturating_sub(1)].pos;
        let next = route[(i + 1).min(route.len() - 1)].pos;
        let yaw_deg = ue_yaw_deg_from_wrcg_tangent(prev, next);
        let mut pos_cm = wrcg_m_to_ue_cm(pt.pos, shift_m);
        // Elevate box center +450 cm above tarmac so the 25 m volume covers road + car + canopy.
        pos_cm[2] += 450.0;

        out.push(RoadReflectionCapture {
            name: format!("BoxReflectionCapture_{:03}", out.len()),
            position_cm: pos_cm,
            yaw_deg,
            box_extent_cm: DEFAULT_REFLECTION_BOX_EXTENT_CM,
            box_transition_distance_cm: DEFAULT_BOX_TRANSITION_DISTANCE_CM,
            box_transition_multiplier_x_axis: DEFAULT_BOX_TRANSITION_MULT_X,
            relight: true,
            box_center_follows_camera: true,
        });
        next_s = pt.s_m + step_m;
    }

    out
}

/// Generate oriented `WeatherOcclusionVolume` boxes for every tunnel / covered road segment.
#[must_use]
pub fn generate_weather_occlusion_volumes(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    tunnels: &[TunnelSegment],
) -> Vec<WeatherOcclusionVolumeSpec> {
    if route.len() < 2 || tunnels.is_empty() {
        return Vec::new();
    }

    let mut volumes = Vec::new();
    for (idx, seg) in tunnels.iter().enumerate() {
        if seg.end_s_m <= seg.start_s_m {
            continue;
        }
        let start_pt = sample_route_at_s(route, seg.start_s_m);
        let end_pt = sample_route_at_s(route, seg.end_s_m);
        let start_ue = wrcg_m_to_ue_cm(start_pt, shift_m);
        let end_ue = wrcg_m_to_ue_cm(end_pt, shift_m);

        let dx = end_ue[0] - start_ue[0];
        let dy = end_ue[1] - start_ue[1];
        let length_cm = dx.hypot(dy).max(200.0);
        let yaw_deg = dy.atan2(dx).to_degrees();
        let half_h_cm = (seg.height_m.max(3.5) * 50.0).max(175.0);
        let center_cm = [
            f64::midpoint(start_ue[0], end_ue[0]),
            f64::midpoint(start_ue[1], end_ue[1]),
            f64::midpoint(start_ue[2], end_ue[2]) + half_h_cm,
        ];

        volumes.push(WeatherOcclusionVolumeSpec {
            name: format!("WeatherOcclusionVolume_{idx:02}"),
            center_cm,
            yaw_deg,
            half_extent_cm: [
                length_cm * 0.5 + 100.0,
                (seg.half_width_m.max(3.0) * 100.0) + 100.0,
                half_h_cm + 50.0,
            ],
        });
    }
    volumes
}

/// Generate `EnvLitEntityControllerBase` night street-lamp lights from explicit WRCG lamp
/// coordinates, or synthesize start/finish rally service-zone lamps when no explicit lamps exist.
#[must_use]
pub fn generate_night_lamps(
    route: &[RoutePoint],
    shift_m: [f32; 3],
    explicit_lamps_wrcg_m: &[[f64; 3]],
    entity_type: EnvLitEntityType,
) -> Vec<NightLampSpec> {
    if !explicit_lamps_wrcg_m.is_empty() {
        return explicit_lamps_wrcg_m
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let mut pos_cm = wrcg_m_to_ue_cm(glam::DVec3::from_array(p), shift_m);
                pos_cm[2] += 550.0;
                NightLampSpec {
                    name: format!("EnvLitStreetLamp_{i:03}"),
                    entity_type,
                    position_cm: pos_cm,
                    yaw_deg: 0.0,
                    intensity_candela: 3_500.0,
                    attenuation_radius_cm: 2_200.0,
                    outer_cone_angle_deg: 62.0,
                    random_offset_max: if entity_type == EnvLitEntityType::PrivateProperties {
                        100.0
                    } else {
                        20.0
                    },
                }
            })
            .collect();
    }

    if route.len() < 4 {
        return Vec::new();
    }

    // Place rally start-line & finish-line floodlights on alternating roadsides.
    let anchors = [
        (0usize, -1.0f64),
        (10.min(route.len() - 1), 1.0),
        (route.len().saturating_sub(11), -1.0),
        (route.len() - 1, 1.0),
    ];
    let mut lamps = Vec::with_capacity(anchors.len());
    for (idx, (pt_idx, side)) in anchors.into_iter().enumerate() {
        let prev = route[pt_idx.saturating_sub(1)].pos;
        let curr = route[pt_idx].pos;
        let next = route[(pt_idx + 1).min(route.len() - 1)].pos;
        let dir = DVec2::new(next.x - prev.x, next.y - prev.y).normalize_or(DVec2::X);
        let right = DVec2::new(dir.y, -dir.x);
        let offset = glam::DVec3::new(
            curr.x + right.x * (side * 5.5),
            curr.y + right.y * (side * 5.5),
            curr.z + 6.0,
        );
        lamps.push(NightLampSpec {
            name: format!("EnvLitRallyLamp_{idx:02}"),
            entity_type: EnvLitEntityType::Rally,
            position_cm: wrcg_m_to_ue_cm(offset, shift_m),
            yaw_deg: ue_yaw_deg_from_wrcg_tangent(prev, next),
            intensity_candela: 4_800.0,
            attenuation_radius_cm: 2_800.0,
            outer_cone_angle_deg: 68.0,
            random_offset_max: 0.0,
        });
    }
    lamps
}

/// Build the complete ACR 0.7 atmosphere plan for a stage.
#[must_use]
pub fn build_stage_atmosphere_plan(
    location_folder: &str,
    is_snow: bool,
    route: &[RoutePoint],
    shift_m: [f32; 3],
    tunnels: &[TunnelSegment],
) -> StageAtmospherePlan {
    StageAtmospherePlan {
        sky: build_dm_sky_config(location_folder, is_snow),
        reflection_captures: generate_road_reflection_captures(
            route,
            shift_m,
            DEFAULT_REFLECTION_SPACING_M,
        ),
        weather_occlusion_volumes: generate_weather_occlusion_volumes(route, shift_m, tunnels),
        night_lamps: generate_night_lamps(route, shift_m, &[], EnvLitEntityType::PublicProperties),
    }
}

fn sample_route_at_s(route: &[RoutePoint], target_s_m: f64) -> glam::DVec3 {
    if target_s_m <= route[0].s_m {
        return route[0].pos;
    }
    for pair in route.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if target_s_m <= b.s_m {
            let span = (b.s_m - a.s_m).max(1e-6);
            let t = ((target_s_m - a.s_m) / span).clamp(0.0, 1.0);
            return a.pos.lerp(b.pos, t);
        }
    }
    route[route.len() - 1].pos
}

#[inline]
fn wrcg_m_to_ue_cm(p: glam::DVec3, shift_m: [f32; 3]) -> [f64; 3] {
    [
        (p.x - f64::from(shift_m[0])) * 100.0,
        -(p.y - f64::from(shift_m[1])) * 100.0,
        (p.z - f64::from(shift_m[2])) * 100.0,
    ]
}

#[inline]
fn ue_yaw_deg_from_wrcg_tangent(prev: glam::DVec3, next: glam::DVec3) -> f64 {
    let dx = next.x - prev.x;
    let dy = -(next.y - prev.y); // Y negated into UE left-handed Z-up
    dy.atan2(dx).to_degrees()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DVec3;

    fn straight_route(len_m: usize) -> Vec<RoutePoint> {
        (0..=len_m)
            .map(|i| RoutePoint {
                s_m: i as f64,
                pos: DVec3::new(i as f64, 0.0, 10.0),
            })
            .collect()
    }

    #[test]
    fn reflection_captures_follow_road_spacing_and_acr07_relight_flags() {
        let route = straight_route(300);
        let caps = generate_road_reflection_captures(&route, [150.0, 0.0, 10.0], 75.0);
        assert_eq!(caps.len(), 5); // 0, 75, 150, 225, 300 m
        for cap in &caps {
            assert!(cap.relight);
            assert!(cap.box_center_follows_camera);
            assert_eq!(cap.box_extent_cm, [3_000.0, 1_150.0, 2_500.0]);
            assert!((cap.box_transition_distance_cm - 300.0).abs() < 1e-3);
            assert!((cap.box_transition_multiplier_x_axis - 4.5).abs() < 1e-3);
            assert!((cap.position_cm[2] - 450.0).abs() < 1e-6);
            assert!(cap.yaw_deg.abs() < 1e-6);
        }
        assert!((caps[0].position_cm[0] - (-15_000.0)).abs() < 1e-3);
        assert!((caps[4].position_cm[0] - 15_000.0).abs() < 1e-3);
    }

    #[test]
    fn dm_sky_config_uses_true_gps_and_volumetric_fog() {
        let wales = build_dm_sky_config("GB_WALESGB", false);
        assert!((wales.latitude - 53.3).abs() < 1e-3);
        assert!((wales.longitude - (-3.85)).abs() < 1e-3);
        assert!(wales.enable_volumetric_fog);
        assert!((wales.volumetric_fog_distance_cm - 15_000.0).abs() < 1e-3);
        assert!((wales.fog_density - 0.002_16).abs() < 1e-6);

        let sweden = build_dm_sky_config("SE2_SWEDEN", true);
        assert_eq!(sweden.blueprint_class, "BC_DMSky_Livigno_C");
        assert!(sweden.latitude > 60.0);
    }

    #[test]
    fn weather_occlusion_volumes_and_night_lamps_invariants() {
        let route = straight_route(200);
        let tunnels = vec![TunnelSegment {
            start_s_m: 60.0,
            end_s_m: 110.0,
            half_width_m: 4.5,
            height_m: 6.0,
        }];
        let vols = generate_weather_occlusion_volumes(&route, [0.0, 0.0, 10.0], &tunnels);
        assert_eq!(vols.len(), 1);
        assert!((vols[0].center_cm[0] - 8_500.0).abs() < 1e-3);
        assert!(vols[0].half_extent_cm[0] >= 2_500.0);
        assert!(vols[0].half_extent_cm[1] >= 450.0);

        let rally_lamps = generate_night_lamps(
            &route,
            [0.0, 0.0, 10.0],
            &[],
            EnvLitEntityType::PublicProperties,
        );
        assert_eq!(rally_lamps.len(), 4);
        assert!(rally_lamps.iter().all(|l| l.position_cm[2] > 500.0));
        assert_eq!(
            EnvLitEntityType::PrivateProperties
                .schedule_windows_hours()
                .len(),
            2
        );
    }
}
