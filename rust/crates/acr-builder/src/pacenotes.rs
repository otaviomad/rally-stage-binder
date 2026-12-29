use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use glam::DVec3;
use ue_asset::Usmap;
use ue_asset::datatable_asset::{DataTableAsset, PacenoteEntry};
use wrcg_formats::route::RoutePoint;
use wrcg_formats::stage_extract::WrcgPacenote;

/// Fraction of a corner's peak yaw rate used to trim its entry/exit boundaries.
pub const CORNER_FRAC: f64 = 0.3;
/// Minimum absolute yaw rate (deg/m) required for a sample to belong to a corner.
pub const CORNER_MIN_RATE_DEG_PER_M: f64 = 0.6;
/// Minimum contiguous run length (m) above [`CORNER_MIN_RATE_DEG_PER_M`] to detect a corner.
pub const CORNER_MIN_M: f64 = 5.0;

const CORNER_MAX_SPAN_M: f64 = 85.0;
const MAX_ROUTE_OFFSET_M: f64 = 25.0;
const DEDUP_GAP_M: f64 = 3.0;
const EARLY_FINISH_FRAC: f64 = 0.85;
const MIN_STAGE_LEN_FOR_FINISH_GUARD_M: f64 = 100.0;
const MIN_FIRST_NOTE_S_M: f64 = 25.0;
const MIN_ENTRY_DS_M: f64 = 8.0;
const ROW_GAP_M: f64 = 0.3;
const MIN_ROW_LEN_M: f64 = 1.0;
const MIN_DIST_ROW_GAP_M: f64 = 35.0;
const UNLABELLED_DIST_ROW_GAP_M: f64 = 80.0;
const DIST_ROW_LINK_CAP_M: f64 = 375.0;
const LINK_CORNER_MAX_GAP_M: f64 = 38.0;
const LINK_SAME_NOTE_MAX_GAP_M: f64 = 60.0;
const MAX_LINK_CHAIN: usize = 2;
const MAX_CHAINED_CORNER_LEN_M: f64 = 80.0;
const CORNER_SNAP_WINDOW_M: f64 = 45.0;
const DEFAULT_NON_CORNER_LEN_M: f64 = 15.0;
const DEFAULT_FALLBACK_STEP_M: f64 = 30.0;

/// Verified sorted ACR 0.7 `DT_PacenoteTokens_EA` vocabulary (280 tokens).
pub const ACR07_VALID_TOKENS: &[&str] = &[
    "After",
    "AfterCrossroad",
    "AfterEnd",
    "AfterJunction",
    "AfterTheSign",
    "AfterTheSigns",
    "And",
    "AroundBale",
    "AroundBarrel",
    "AroundPole",
    "AroundSign",
    "AroundSigns",
    "AroundTyres",
    "Asphalt",
    "AtJunction",
    "AtTheBale",
    "AtTheBarrel",
    "AtTheCrossroad",
    "AtTheGate",
    "AtTheHouse",
    "AtThePoles",
    "AtTheRail",
    "AtTheRoundabout",
    "AtTheSign",
    "AtTheSigns",
    "AtTheTyres",
    "BadCamber",
    "Bale",
    "Barrel",
    "BigCrest",
    "BigCut",
    "BigDip",
    "Blind",
    "Brake",
    "Bridge",
    "Bump",
    "Bumps",
    "Caution",
    "CautionInside",
    "CautionOutside",
    "Chicane",
    "Cobbles",
    "Concrete",
    "Crest",
    "Crossroad",
    "Cut",
    "CutIn",
    "Dip",
    "Dist100",
    "Dist130",
    "Dist150",
    "Dist170",
    "Dist200",
    "Dist250",
    "Dist300",
    "Dist350",
    "Dist40",
    "Dist400",
    "Dist50",
    "Dist60",
    "Dist70",
    "Dist80",
    "Dist90",
    "Ditch",
    "DitchInside",
    "DitchOutside",
    "Dont",
    "DontCut",
    "Down",
    "Downhill",
    "Early",
    "EventBackward",
    "EventCollide",
    "EventCount0",
    "EventCount1",
    "EventCount2",
    "EventCount3",
    "EventCount4",
    "EventCount5",
    "EventCountdown",
    "EventCountdownGo",
    "EventDisqualified1",
    "EventDisqualified2",
    "EventEndMarshals",
    "EventEndVeryFast",
    "EventEndVerySlow",
    "EventFinishedAnd",
    "EventFinishedIn",
    "EventFinishedMins",
    "EventFinishedSecs",
    "EventOutOfTrack",
    "EventPostCollide",
    "EventPreSemBegin",
    "EventPreSemEnd",
    "EventStart",
    "EventStill",
    "EventTooFast",
    "Finish",
    "FlatCrest",
    "FlatOut",
    "Ford",
    "Gate",
    "GoLeft",
    "GoRight",
    "GoStraight",
    "Gravel",
    "Handbrake",
    "HeavyBrake",
    "Hidden",
    "Hole",
    "Holes",
    "Ice",
    "Immediate",
    "Inside",
    "Into",
    "IntoDip",
    "Jump",
    "JumpBig",
    "JumpMaybe",
    "JumpSmall",
    "Junction",
    "KeepIn",
    "KeepLeft",
    "KeepMiddle",
    "KeepOut",
    "KeepRight",
    "Kinks",
    "KinksStartingLeft",
    "KinksStartingRight",
    "Late",
    "Left1",
    "Left2",
    "Left3",
    "Left4",
    "Left5",
    "Left6",
    "LeftAcuteHP",
    "LeftChicane",
    "LeftChicaneEntry",
    "LeftFlat",
    "LeftHP",
    "LeftKink",
    "LeftOpenHP",
    "LeftRight",
    "LeftSquare",
    "Logs",
    "LogsInside",
    "LogsOutside",
    "Long",
    "LongMale",
    "LongStraight",
    "Loose",
    "LoseGravel",
    "Minus",
    "Mud",
    "Narrows",
    "NarrowsInside",
    "NarrowsLeft",
    "NarrowsOutside",
    "NarrowsRight",
    "Numb01",
    "Numb02",
    "Numb03",
    "Numb04",
    "Numb05",
    "Numb06",
    "Numb07",
    "Numb08",
    "Numb09",
    "Numb10",
    "Numb11",
    "Numb12",
    "Numb13",
    "Numb14",
    "Numb15",
    "OnAsphalt",
    "OnCobbles",
    "OnConcrete",
    "OnGravel",
    "OnIce",
    "OnLooseGravel",
    "OnPavement",
    "OnSnow",
    "OnSnowAndIce",
    "Opens",
    "OpensLate",
    "Outside",
    "Over",
    "OverBigJump",
    "OverBridge",
    "OverBump",
    "OverBumps",
    "OverCrest",
    "OverJump",
    "OverJumpSmall",
    "Pause0.1s",
    "Pause0.1s_Reset",
    "Pause0.25s",
    "Pause0.25s_Reset",
    "Pause0.5s",
    "Pause0.5s_Reset",
    "Pause1.5s",
    "Pause1.5s_Reset",
    "Pause1s",
    "Pause1s_Reset",
    "Pavement",
    "Plus",
    "Pole",
    "Pothole1",
    "Pothole2",
    "Potholes1",
    "Potholes2",
    "Right1",
    "Right2",
    "Right3",
    "Right4",
    "Right5",
    "Right6",
    "RightAcuteHP",
    "RightChicane",
    "RightChicaneEntry",
    "RightFlat",
    "RightHP",
    "RightKink",
    "RightLeft",
    "RightOpenHP",
    "RightSquare",
    "Rock",
    "Rocks",
    "RocksInside",
    "RocksOutside",
    "Rough",
    "Roundabout",
    "Ruts",
    "Short",
    "ShortMale",
    "Sign",
    "Signs",
    "Slippery",
    "SlowDown",
    "SmallCrest",
    "SmallCut",
    "Snow",
    "SnowAndIce",
    "StopAtMarshals",
    "Sudden",
    "SuddenLeft",
    "SuddenRight",
    "Threes",
    "ThreesInside",
    "ThreesOutside",
    "ThroughGate",
    "ThroughTunnel",
    "ThroughWater",
    "Tighten1",
    "Tighten2",
    "Tighten3",
    "Tighten4",
    "Tighten5",
    "Tightens",
    "TightensLate",
    "Tree",
    "TreeInside",
    "TreeOutside",
    "Tunnel",
    "Tyres",
    "UnderBridge",
    "Up",
    "UpHill",
    "VeryLong",
    "VeryLongStraight",
    "Water",
    "WaterSplash",
    "Wet",
    "Widens",
    "WidensInside",
    "WidensLeft",
    "WidensOutside",
    "WidensRight",
    "Yes",
];

const DISTANCE_BUCKETS: &[(f64, &str)] = &[
    (40.0, "Dist40"),
    (50.0, "Dist50"),
    (60.0, "Dist60"),
    (70.0, "Dist70"),
    (80.0, "Dist80"),
    (90.0, "Dist90"),
    (100.0, "Dist100"),
    (130.0, "Dist130"),
    (150.0, "Dist150"),
    (170.0, "Dist170"),
    (200.0, "Dist200"),
    (250.0, "Dist250"),
    (300.0, "Dist300"),
    (350.0, "Dist350"),
    (400.0, "Dist400"),
];

/// Turn direction detected from route yaw-rate sign (`dyaw > 0` is left in WRCG XY).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CornerSide {
    Left,
    Right,
}

/// Semantic kind of a split pacenote element.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementKind {
    Corner,
    Feature,
    Finish,
}

/// One corner, road feature, or finish element split out of a raw WRCG `.PLM` note.
#[derive(Debug, Clone, PartialEq)]
pub struct SplitElement {
    pub tokens: Vec<String>,
    pub kind: ElementKind,
    pub side: Option<CornerSide>,
    pub trailing_dist_m: Option<f64>,
    pub joined_by_into: bool,
}

/// Real geometric corner detected from the route centerline yaw-rate profile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetectedCorner {
    pub start_s: f64,
    pub end_s: f64,
    pub peak_s: f64,
    pub peak_rate_deg_per_m: f64,
    pub total_deg: f64,
    pub side: CornerSide,
}

impl DetectedCorner {
    pub fn length_m(&self) -> f64 {
        (self.end_s - self.start_s).max(0.0)
    }
}

#[derive(Debug, Clone)]
struct PlannedRow {
    source_idx: usize,
    el_idx: usize,
    base_name: String,
    description: String,
    start_m: f64,
    end_m: f64,
    tokens: Vec<String>,
    kind: ElementKind,
    side: Option<CornerSide>,
    trailing_dist_m: Option<f64>,
    switch_dist_m: Option<f64>,
    raw_note_s_m: f64,
    overlap_clamped: bool,
    link_to_next: bool,
}

impl PlannedRow {
    fn length_m(&self) -> f64 {
        (self.end_m - self.start_m).max(0.0)
    }
}

/// Check whether `token` exists in the verified ACR 0.7 `DT_PacenoteTokens_EA` vocabulary.
pub fn is_valid_acr07_token(token: &str) -> bool {
    ACR07_VALID_TOKENS.binary_search(&token).is_ok()
}

/// Canonical ACR 0.7 slot ordering:
/// `0: Conj -> 1: Caution -> 2: Brake -> 3: Corner/Finish -> 4: Hazard/Landmark -> 5: Modifier/Keep -> 6: Cut -> 7: Dist`.
pub fn token_slot(token: &str) -> u8 {
    match token {
        "And" | "Into" | "Over" | "After" => 0,
        "Caution" | "CautionInside" | "CautionOutside" | "Blind" | "Hidden" | "Sudden"
        | "Immediate" | "SlowDown" | "Late" | "Early" => 1,
        "Brake" | "HeavyBrake" | "Handbrake" | "FlatOut" => 2,
        t if is_acr_corner_or_finish(t) => 3,
        t if is_acr_modifier_or_keep(t) => 5,
        "Cut" | "SmallCut" | "BigCut" | "CutIn" | "DontCut" | "Dont" => 6,
        t if t.starts_with("Dist") || matches!(t, "LongStraight" | "VeryLongStraight") => 7,
        _ => 4,
    }
}

/// Map a true inter-corner spline gap (in meters) to the nearest ACR 0.7 `Dist40..Dist400` token.
pub fn distance_token_for_gap_m(gap_m: f64) -> &'static str {
    if gap_m >= 400.0 {
        return "Dist400";
    }
    let mut best_tok = DISTANCE_BUCKETS[0].1;
    let mut best_err = f64::INFINITY;
    for &(bucket_m, tok) in DISTANCE_BUCKETS {
        let err = (gap_m - bucket_m).abs();
        if err < best_err - 1e-9 {
            best_err = err;
            best_tok = tok;
        }
    }
    best_tok
}

/// Emit an authoritative ACR 0.7 `DT_Pacenote<Stage>` `UDataTable` using compound-note splitting,
/// curvature-based corner snapping, canonical slot ordering, and standalone gap-sized distance rows.
pub fn emit_stage_pacenotes_datatable_for_route(
    root: &Path,
    legacy_root: &Path,
    stage_name: &str,
    pacenotes: &[WrcgPacenote],
    route: &[RoutePoint],
    shift_m: [f32; 3],
    usmap: &Usmap,
) -> Result<(usize, Option<String>)> {
    let entries = build_pacenote_entries(pacenotes, route, shift_m);
    if entries.is_empty() {
        return Ok((0, None));
    }
    let Some(donor_path) = find_donor_pacenote_table(root) else {
        return Ok((0, None));
    };
    let mut dt = DataTableAsset::read_from_files(&donor_path, usmap)?;
    let obj_name = format!("DT_Pacenote{stage_name}");
    let pkg_path = format!("/Game/Data/Pacenote/Tables/{stage_name}/{obj_name}");
    dt.header.folder_name.clone_from(&pkg_path);
    let obj_idx = dt.ensure_name(&obj_name);
    if !dt.header.exports.is_empty() {
        dt.header.exports[0].object_name = (obj_idx, 0);
    }

    let count = entries.len();
    dt.replace_pacenote_rows(&entries);
    let dst = legacy_root
        .join("acr/Content/Data/Pacenote/Tables")
        .join(stage_name)
        .join(format!("{obj_name}.uasset"));
    dt.write_to_files(&dst, usmap)?;
    Ok((count, Some(pkg_path)))
}

/// Pure end-to-end builder producing ordered ACR 0.7 [`PacenoteEntry`] rows from WRCG `.PLM`
/// pacenotes and a route centerline.
pub fn build_pacenote_entries(
    pacenotes: &[WrcgPacenote],
    route: &[RoutePoint],
    shift_m: [f32; 3],
) -> Vec<PacenoteEntry> {
    let filtered = filter_and_dedup_pacenotes(pacenotes, route);
    if filtered.is_empty() {
        return Vec::new();
    }
    let route_len_m = route
        .last()
        .map_or(filtered.last().map_or(0.0, |p| p.s_m + 20.0), |r| r.s_m);
    let corners = detect_route_corners(route);

    let (mut course_rows, finish_row) = expand_notes_to_rows(&filtered);
    place_rows_on_corners(&mut course_rows, &corners, route_len_m);
    resolve_row_overlaps(&mut course_rows, route_len_m);

    let mut final_rows = insert_distance_rows_and_links(course_rows, finish_row, route_len_m);
    for row in &mut final_rows {
        row.tokens.retain(|t| is_valid_acr07_token(t));
    }
    final_rows.retain(|r| !r.tokens.is_empty());

    final_rows
        .into_iter()
        .enumerate()
        .map(|(idx, row)| {
            let saved_location_cm = sample_route_pos_at_s(route, row.start_m).map(|p| {
                [
                    (p.x - f64::from(shift_m[0])) * 100.0,
                    -(p.y - f64::from(shift_m[1])) * 100.0,
                    (p.z - f64::from(shift_m[2])) * 100.0,
                ]
            });
            PacenoteEntry {
                row_name: format!("R{idx:04}"),
                spline_distance_m: row.start_m as f32,
                length_m: row.length_m() as f32,
                description: row.description,
                tokens: row.tokens,
                link_to_next: row.link_to_next,
                saved_location_cm,
            }
        })
        .collect()
}

/// Filter WRCG `.PLM` pacenotes to the active stage's spline corridor (`<= 25 m` lateral distance
/// when `route` is provided), deduplicate overlapping multi-stage calls within `3.0 m`
/// `SplineDistanceM`, strip stray sibling-stage `FINISH` calls before `85%` of stage length, and
/// truncate at the active stage's real `FINISH` call.
pub fn filter_and_dedup_pacenotes(
    pacenotes: &[WrcgPacenote],
    route: &[RoutePoint],
) -> Vec<WrcgPacenote> {
    if pacenotes.is_empty() {
        return Vec::new();
    }
    let mut kept: Vec<WrcgPacenote> = pacenotes
        .iter()
        .filter(|pn| {
            if route.is_empty() {
                return true;
            }
            let px = f64::from(pn.world_pos[0]);
            let py = f64::from(pn.world_pos[1]);
            let min_d2 = route
                .iter()
                .map(|rp| (rp.pos.x - px).powi(2) + (rp.pos.y - py).powi(2))
                .fold(f64::INFINITY, f64::min);
            min_d2 <= MAX_ROUTE_OFFSET_M * MAX_ROUTE_OFFSET_M
        })
        .cloned()
        .collect();
    kept.sort_by(|a, b| a.s_m.total_cmp(&b.s_m));

    let stage_len_m = route.last().map_or(0.0, |r| r.s_m);
    let min_finish_s_m = if stage_len_m > MIN_STAGE_LEN_FOR_FINISH_GUARD_M {
        stage_len_m * EARLY_FINISH_FRAC
    } else {
        0.0
    };

    let mut deduped: Vec<WrcgPacenote> = Vec::with_capacity(kept.len());
    for mut pn in kept {
        if let Some(prev) = deduped.last()
            && (pn.s_m - prev.s_m).abs() < DEDUP_GAP_M
        {
            continue;
        }
        if pn.s_m < min_finish_s_m {
            pn.tokens.retain(|t| !t.eq_ignore_ascii_case("FINISH"));
            if pn.tokens.is_empty() {
                continue;
            }
        }
        let is_finish = pn.tokens.iter().any(|t| t.eq_ignore_ascii_case("FINISH"));
        deduped.push(pn);
        if is_finish {
            break;
        }
    }
    deduped
}

/// Split a compound WRCG `.PLM` token list on `_into` / `_and` / multi-corner sequences into
/// canonical ACR 0.7 elements, stripping raw inline `mXXX` distance tokens while preserving
/// trailing distances for gap-sized standalone distance rows.
pub fn split_elements(raw_tokens: &[String]) -> Vec<SplitElement> {
    let mut raw_groups: Vec<(Vec<String>, Option<f64>, bool)> = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    let mut cur_has_anchor = false;
    let mut cur_has_corner = false;
    let mut cur_dist: Option<f64> = None;
    let mut cur_into = false;

    for raw in raw_tokens {
        let up = raw.trim().to_ascii_uppercase();
        if up.is_empty() || matches!(up.as_str(), "_FOR" | "FOR" | "MEDIUM" | "AAA_NONE" | "NONE") {
            continue;
        }
        if let Some(meters) = parse_plm_distance_m(&up) {
            if cur_has_anchor {
                cur_dist = Some(f64::from(meters));
            }
            continue;
        }
        let is_conj_split = matches!(up.as_str(), "_INTO" | "INTO" | "_AND" | "AND");
        if is_conj_split && cur_has_anchor {
            raw_groups.push((std::mem::take(&mut cur), cur_dist.take(), cur_into));
            cur_has_anchor = false;
            cur_has_corner = false;
            cur_into = matches!(up.as_str(), "_INTO" | "INTO");
            cur.push(up);
            continue;
        }
        let is_corner = is_wrcg_corner_token(&up);
        let is_finish = up == "FINISH";
        if (is_corner && cur_has_corner) || (is_finish && cur_has_anchor) {
            let carried = pop_leading_precorner_tokens(&mut cur);
            raw_groups.push((std::mem::take(&mut cur), cur_dist.take(), cur_into));
            cur = carried;
            cur_has_anchor = false;
            cur_has_corner = false;
            cur_into = false;
        }
        if is_corner {
            cur_has_corner = true;
            cur_has_anchor = true;
        } else if is_finish || is_wrcg_feature_token(&up) {
            cur_has_anchor = true;
        }
        if up == "_INTO" || up == "INTO" {
            cur_into = true;
        }
        cur.push(up);
    }
    if !cur.is_empty() {
        raw_groups.push((cur, cur_dist, cur_into));
    }

    // Merge back any trailing/intermediate conjunction-only or modifier-only fragment that lacks
    // a corner, feature, or finish anchor so we never emit orphan rows like `["Into"]`.
    let mut merged: Vec<(Vec<String>, Option<f64>, bool)> = Vec::with_capacity(raw_groups.len());
    for (group, dist, joined_by_into) in raw_groups {
        let has_anchor = group
            .iter()
            .any(|u| is_wrcg_corner_token(u) || is_wrcg_feature_token(u) || u == "FINISH");
        if has_anchor || merged.is_empty() {
            merged.push((group, dist, joined_by_into));
        } else if let Some(prev) = merged.last_mut() {
            for tok in group {
                if !matches!(tok.as_str(), "_INTO" | "INTO" | "_AND" | "AND") {
                    prev.0.push(tok);
                }
            }
            if dist.is_some() {
                prev.1 = dist;
            }
        }
    }

    merged
        .into_iter()
        .filter_map(|(group, trailing_dist_m, joined_by_into)| {
            let tokens = map_normalized_tokens(&group);
            if tokens.is_empty() {
                return None;
            }
            let kind = classify_element_kind(&tokens);
            let side = detect_element_side(&tokens);
            Some(SplitElement {
                tokens,
                kind,
                side,
                trailing_dist_m,
                joined_by_into,
            })
        })
        .collect()
}

/// Map raw WRCG `.PLM` pacenote tokens strictly onto verified ACR 0.7 `DT_PacenoteTokens_EA`
/// CamelCase tokens, ordered into canonical slots with inline `mXXX` distance tokens stripped.
pub fn map_wrcg_pacenote_tokens(raw_tokens: &[String]) -> Vec<String> {
    let normalized: Vec<String> = raw_tokens
        .iter()
        .map(|s| s.trim().to_ascii_uppercase())
        .filter(|up| {
            !up.is_empty()
                && !matches!(up.as_str(), "_FOR" | "FOR" | "MEDIUM" | "AAA_NONE" | "NONE")
                && parse_plm_distance_m(up).is_none()
        })
        .collect();
    let mapped = map_normalized_tokens(&normalized);
    if mapped.is_empty() {
        vec!["Caution".to_string()]
    } else {
        mapped
    }
}

/// Detect real geometric corners from the route centerline yaw-rate profile using
/// [`CORNER_MIN_RATE_DEG_PER_M`], [`CORNER_MIN_M`], and [`CORNER_FRAC`].
pub fn detect_route_corners(route: &[RoutePoint]) -> Vec<DetectedCorner> {
    if route.len() < 3 {
        return Vec::new();
    }
    let seg_yaws = compute_unwrapped_segment_yaws(route);
    let mut rates = Vec::with_capacity(route.len().saturating_sub(2));
    for i in 1..route.len() - 1 {
        let ds = f64::midpoint(
            route[i].s_m - route[i - 1].s_m,
            route[i + 1].s_m - route[i].s_m,
        );
        let rate = if ds > 1e-6 {
            (seg_yaws[i] - seg_yaws[i - 1]) / ds
        } else {
            0.0
        };
        rates.push((route[i].s_m, rate, seg_yaws[i - 1], seg_yaws[i]));
    }

    let route_end_s = route.last().map_or(0.0, |p| p.s_m);
    let mut corners = Vec::new();
    let mut i = 0usize;
    while i < rates.len() {
        let r0 = rates[i].1;
        if r0.abs() < CORNER_MIN_RATE_DEG_PER_M {
            i += 1;
            continue;
        }
        let is_left = r0 >= 0.0;
        let mut j = i;
        while j < rates.len()
            && rates[j].1.abs() >= CORNER_MIN_RATE_DEG_PER_M
            && (rates[j].1 >= 0.0) == is_left
        {
            j += 1;
        }
        split_same_sign_corner_run(&rates, i, j, route_end_s, &mut corners);
        i = j;
    }
    corners.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
    corners
}

fn split_same_sign_corner_run(
    rates: &[(f64, f64, f64, f64)],
    run_start: usize,
    run_end: usize,
    route_end_s: f64,
    out: &mut Vec<DetectedCorner>,
) {
    let mut stack = vec![(run_start, run_end)];
    while let Some((lo, hi)) = stack.pop() {
        if hi <= lo || rates[hi - 1].0 - rates[lo].0 < CORNER_MIN_M {
            continue;
        }
        let mut peak_idx = lo;
        let mut peak_abs = 0.0f64;
        for (k, item) in rates.iter().enumerate().take(hi).skip(lo) {
            if item.1.abs() > peak_abs {
                peak_abs = item.1.abs();
                peak_idx = k;
            }
        }
        let trim_thr = CORNER_MIN_RATE_DEG_PER_M.max(CORNER_FRAC * peak_abs);
        let mut a = peak_idx;
        while a > lo && rates[a - 1].1.abs() >= trim_thr {
            a -= 1;
        }
        let mut b = peak_idx;
        while b + 1 < hi && rates[b + 1].1.abs() >= trim_thr {
            b += 1;
        }
        // Cap single uniform arcs so sustained bends cannot swallow downstream hairpins.
        if rates[b].0 - rates[a].0 > CORNER_MAX_SPAN_M {
            let max_end_s = rates[a].0 + CORNER_MAX_SPAN_M;
            while b > a && rates[b].0 > max_end_s {
                b -= 1;
            }
        }
        let start_s = rates[a].0;
        let end_s = (rates[b].0 + 1.0).min(route_end_s);
        let total_deg = rates[b].3 - rates[a].2;
        if end_s - start_s >= CORNER_MIN_M || peak_abs >= CORNER_MIN_RATE_DEG_PER_M * 2.0 {
            out.push(DetectedCorner {
                start_s,
                end_s: end_s.max(start_s + MIN_ROW_LEN_M),
                peak_s: rates[peak_idx.clamp(a, b)].0,
                peak_rate_deg_per_m: rates[peak_idx.clamp(a, b)].1,
                total_deg,
                side: if total_deg >= 0.0 {
                    CornerSide::Left
                } else {
                    CornerSide::Right
                },
            });
        }
        if a > lo {
            stack.push((lo, a));
        }
        if b + 1 < hi {
            stack.push((b + 1, hi));
        }
    }
}

fn expand_notes_to_rows(notes: &[WrcgPacenote]) -> (Vec<PlannedRow>, Option<PlannedRow>) {
    let mut course_rows = Vec::new();
    let mut finish_row: Option<PlannedRow> = None;

    for (source_idx, pn) in notes.iter().enumerate() {
        let elements = split_elements(&pn.tokens);
        for (el_idx, el) in elements.into_iter().enumerate() {
            let sw = pn
                .switch_dist_m
                .get(el_idx)
                .copied()
                .map(f64::from)
                .filter(|v| *v > 0.0);
            let desc = format!("{}[{el_idx}]", pn.name);
            let default_len = DEFAULT_NON_CORNER_LEN_M;
            let start_m = pn.s_m + (el_idx as f64) * DEFAULT_FALLBACK_STEP_M;
            let row = PlannedRow {
                source_idx,
                el_idx,
                base_name: pn.name.clone(),
                description: desc,
                start_m,
                end_m: start_m + default_len,
                tokens: el.tokens,
                kind: el.kind,
                side: el.side,
                trailing_dist_m: el.trailing_dist_m,
                switch_dist_m: sw,
                raw_note_s_m: pn.s_m,
                overlap_clamped: false,
                link_to_next: false,
            };
            if row.kind == ElementKind::Finish {
                if finish_row.is_none() {
                    finish_row = Some(row);
                }
            } else {
                course_rows.push(row);
            }
        }
    }
    (course_rows, finish_row)
}

fn place_rows_on_corners(rows: &mut [PlannedRow], corners: &[DetectedCorner], route_len_m: f64) {
    let mut min_corner_idx = 0usize;
    let mut prev_start_s = -f64::INFINITY;
    let mut prev_end_s = 0.0f64;

    for i in 0..rows.len() {
        let next_note_s = rows[i + 1..]
            .iter()
            .find(|r| r.source_idx != rows[i].source_idx)
            .map(|r| r.raw_note_s_m);
        let min_start_s = if i == 0 {
            0.0
        } else {
            prev_end_s.max(prev_start_s + MIN_ENTRY_DS_M)
        };

        let row = &mut rows[i];
        if row.kind != ElementKind::Corner || corners.is_empty() {
            place_fallback_row(row, min_start_s, next_note_s, route_len_m);
            prev_start_s = row.start_m;
            prev_end_s = prev_end_s.max(row.end_m);
            while min_corner_idx < corners.len() && corners[min_corner_idx].start_s < prev_end_s {
                min_corner_idx += 1;
            }
            continue;
        }

        let matched = find_matching_corner(
            row,
            corners,
            min_corner_idx,
            prev_end_s.max(min_start_s),
            next_note_s,
            route_len_m,
        );
        if let Some(ci) = matched {
            let c = corners[ci];
            row.start_m = c.start_s;
            row.end_m = c.end_s;
            prev_start_s = row.start_m;
            prev_end_s = prev_end_s.max(c.end_s);
            min_corner_idx = ci + 1;
        } else {
            place_fallback_row(row, min_start_s, next_note_s, route_len_m);
            prev_start_s = row.start_m;
            prev_end_s = prev_end_s.max(row.end_m);
            while min_corner_idx < corners.len() && corners[min_corner_idx].start_s < prev_end_s {
                min_corner_idx += 1;
            }
        }
    }
}

/// Place a non-corner feature or unmatched-corner fallback using a bounded element length.
/// WRCG `switch_dist_m` is cumulative from `raw_note_s_m`, never an individual row's duration.
fn place_fallback_row(
    row: &mut PlannedRow,
    min_start_s: f64,
    next_note_s: Option<f64>,
    route_len_m: f64,
) {
    let len = DEFAULT_NON_CORNER_LEN_M;
    let max_end_s = next_note_s
        .map_or(route_len_m, |n| n.min(route_len_m))
        .max(min_start_s + MIN_ROW_LEN_M);
    let anchor_start_s = match row.switch_dist_m {
        Some(sw) => row.raw_note_s_m + sw - len,
        None => row.raw_note_s_m,
    };
    let max_start_s = (max_end_s - len).max(min_start_s);
    row.start_m = anchor_start_s.max(min_start_s).min(max_start_s);
    row.end_m = (row.start_m + len).min(max_end_s);
}

fn find_matching_corner(
    row: &PlannedRow,
    corners: &[DetectedCorner],
    min_corner_idx: usize,
    min_start_s: f64,
    next_note_s: Option<f64>,
    route_len_m: f64,
) -> Option<usize> {
    let min_deg = min_turn_deg_for_tokens(&row.tokens);
    let fallback_deg = (min_deg * 0.45).max(4.0);
    let is_chicane = row
        .tokens
        .iter()
        .any(|t| matches!(t.as_str(), "LeftChicane" | "RightChicane" | "Chicane"));

    let (expected_s, lo, hi, use_switch) = if let Some(sw) = row.switch_dist_m {
        let exp = row.raw_note_s_m + sw;
        (
            exp,
            (exp - CORNER_SNAP_WINDOW_M).max(min_start_s),
            exp + CORNER_SNAP_WINDOW_M,
            true,
        )
    } else {
        let lo = (row.raw_note_s_m - 10.0).max(min_start_s);
        let hi = next_note_s.map_or(route_len_m, |n| (n + 60.0).min(route_len_m));
        (row.raw_note_s_m, lo, hi, false)
    };

    for req_deg in [min_deg, fallback_deg] {
        let mut best: Option<(usize, f64)> = None;
        for (ci, c) in corners.iter().enumerate().skip(min_corner_idx) {
            if c.start_s < min_start_s {
                continue;
            }
            if let Some(side) = row.side
                && c.side != side
            {
                continue;
            }
            if c.total_deg.abs() < req_deg {
                continue;
            }
            if c.peak_s < lo || c.start_s > hi {
                continue;
            }
            let score = if use_switch {
                if is_chicane {
                    // Prefer the entry leg of a multi-bend chicane inside the match window.
                    c.start_s - lo
                } else {
                    (c.end_s - expected_s)
                        .abs()
                        .min((c.peak_s - expected_s).abs())
                }
            } else {
                (c.start_s - expected_s).abs()
            };
            if best.is_none_or(|(_, b)| score < b) {
                best = Some((ci, score));
            }
        }
        if let Some((ci, _)) = best {
            return Some(ci);
        }
    }
    None
}

fn resolve_row_overlaps(rows: &mut [PlannedRow], route_len_m: f64) {
    if let Some(first) = rows.first_mut() {
        let floor_s = if route_len_m >= MIN_FIRST_NOTE_S_M * 4.0 {
            MIN_FIRST_NOTE_S_M
        } else {
            0.0
        };
        if first.start_m < floor_s {
            let shift = floor_s - first.start_m;
            first.start_m += shift;
            first.end_m += shift;
        }
    }
    let min_ds = MIN_ENTRY_DS_M.max(MIN_ROW_LEN_M + ROW_GAP_M);
    for i in 0..rows.len().saturating_sub(1) {
        let min_next_start = rows[i].start_m + min_ds;
        if rows[i + 1].start_m < min_next_start {
            let shift = min_next_start - rows[i + 1].start_m;
            rows[i + 1].start_m += shift;
            rows[i + 1].end_m += shift;
        }
        let max_cur_end = rows[i + 1].start_m - ROW_GAP_M;
        if rows[i].end_m > max_cur_end {
            rows[i].end_m = max_cur_end.max(rows[i].start_m + MIN_ROW_LEN_M);
            rows[i].overlap_clamped = true;
        }
    }
    if !rows.is_empty() && route_len_m >= MIN_ROW_LEN_M {
        let mut max_end = route_len_m;
        for i in (0..rows.len()).rev() {
            if rows[i].end_m > max_end {
                rows[i].end_m = max_end;
                if rows[i].start_m > max_end - MIN_ROW_LEN_M {
                    rows[i].start_m = (max_end - MIN_ROW_LEN_M).max(0.0);
                }
                rows[i].overlap_clamped = true;
            }
            if i > 0 {
                max_end = route_len_m.min((rows[i].start_m - ROW_GAP_M).max(MIN_ROW_LEN_M));
            }
        }
    }
}

fn insert_distance_rows_and_links(
    course_rows: Vec<PlannedRow>,
    finish_row: Option<PlannedRow>,
    route_len_m: f64,
) -> Vec<PlannedRow> {
    let mut rows = course_rows;
    if let Some(mut fin) = finish_row {
        let min_start = rows.last().map_or(0.0, |last| {
            (last.end_m + ROW_GAP_M).max(last.start_m + MIN_ENTRY_DS_M)
        });
        fin.start_m = fin.raw_note_s_m.max(min_start);
        let fin_len = (route_len_m - fin.start_m).clamp(5.0, 20.0);
        fin.end_m = fin.start_m + fin_len;
        rows.push(fin);
    }

    let mut out: Vec<PlannedRow> = Vec::with_capacity(rows.len() * 2);
    let mut link_streak = 0usize;

    for i in 0..rows.len() {
        let mut cur = rows[i].clone();
        let next_opt = rows.get(i + 1);
        let Some(next) = next_opt else {
            cur.link_to_next = false;
            out.push(cur);
            continue;
        };

        let gap_m = next.start_m - cur.end_m;
        let emit_dist = if cur.trailing_dist_m.is_some() {
            gap_m >= MIN_DIST_ROW_GAP_M
        } else {
            gap_m >= UNLABELLED_DIST_ROW_GAP_M
        };

        if emit_dist {
            let raw_label = cur
                .trailing_dist_m
                .map_or_else(|| gap_m.round() as u32, |d| d.round() as u32);
            let dist_tok = distance_token_for_gap_m(gap_m);
            let dist_start = (cur.end_m + ROW_GAP_M).max(cur.start_m + MIN_ENTRY_DS_M);
            let dist_end = (next.start_m - ROW_GAP_M).max(dist_start + MIN_ROW_LEN_M);
            let dist_row = PlannedRow {
                source_idx: cur.source_idx,
                el_idx: cur.el_idx,
                base_name: cur.base_name.clone(),
                description: format!("{}:m{raw_label}", cur.base_name),
                start_m: dist_start,
                end_m: dist_end,
                tokens: vec![dist_tok.to_string()],
                kind: ElementKind::Feature,
                side: None,
                trailing_dist_m: None,
                switch_dist_m: None,
                raw_note_s_m: dist_start,
                overlap_clamped: false,
                link_to_next: false,
            };
            cur.link_to_next = !cur.overlap_clamped
                && cur.kind == ElementKind::Corner
                && link_streak == 0
                && gap_m < DIST_ROW_LINK_CAP_M;
            link_streak = 0;
            out.push(cur);
            out.push(dist_row);
            continue;
        }

        let same_note = cur.source_idx == next.source_idx;
        let chain_corners = !cur.overlap_clamped
            && cur.kind == ElementKind::Corner
            && next.kind == ElementKind::Corner
            && cur.length_m() <= MAX_CHAINED_CORNER_LEN_M
            && ((same_note && gap_m <= LINK_SAME_NOTE_MAX_GAP_M) || gap_m <= LINK_CORNER_MAX_GAP_M)
            && link_streak < MAX_LINK_CHAIN;
        cur.link_to_next = chain_corners;
        if chain_corners {
            link_streak += 1;
            if !has_leading_conjunction(&rows[i + 1].tokens) {
                rows[i + 1].tokens.insert(0, "Into".to_string());
            }
        } else {
            link_streak = 0;
        }
        out.push(cur);
    }

    move_finish_rows_last(&mut out);
    // Remove accidental link flags on final element.
    if let Some(last) = out.last_mut() {
        last.link_to_next = false;
    }
    out
}

fn move_finish_rows_last(out: &mut Vec<PlannedRow>) {
    // Ensure Finish rows are strictly last even if a malformed input carried extra metadata.
    let mut finish_tail = Vec::new();
    out.retain(|r| {
        if r.kind == ElementKind::Finish {
            finish_tail.push(r.clone());
            false
        } else {
            true
        }
    });
    for mut fin in finish_tail {
        if let Some(last) = out.last() {
            let min_s = (last.end_m + ROW_GAP_M).max(last.start_m + MIN_ENTRY_DS_M);
            if fin.start_m < min_s {
                let len = fin.length_m().max(MIN_ROW_LEN_M);
                fin.start_m = min_s;
                fin.end_m = min_s + len;
            }
        }
        fin.link_to_next = false;
        out.push(fin);
    }
}

fn has_leading_conjunction(tokens: &[String]) -> bool {
    tokens
        .first()
        .is_some_and(|t| matches!(t.as_str(), "And" | "Into" | "Over" | "After"))
}

fn compute_unwrapped_segment_yaws(route: &[RoutePoint]) -> Vec<f64> {
    let mut yaws = Vec::with_capacity(route.len().saturating_sub(1));
    let mut prev = 0.0f64;
    for w in route.windows(2) {
        let dx = w[1].pos.x - w[0].pos.x;
        let dy = w[1].pos.y - w[0].pos.y;
        let raw = if dx.abs() < 1e-9 && dy.abs() < 1e-9 {
            prev
        } else {
            dy.atan2(dx).to_degrees()
        };
        if let Some(&last) = yaws.last() {
            let mut delta = raw - last;
            while delta > 180.0 {
                delta -= 360.0;
            }
            while delta <= -180.0 {
                delta += 360.0;
            }
            prev = last + delta;
        } else {
            prev = raw;
        }
        yaws.push(prev);
    }
    yaws
}

fn sample_route_pos_at_s(route: &[RoutePoint], s_m: f64) -> Option<DVec3> {
    let first = route.first()?;
    if route.len() == 1 || s_m <= first.s_m {
        return Some(first.pos);
    }
    let last = route.last()?;
    if s_m >= last.s_m {
        return Some(last.pos);
    }
    for w in route.windows(2) {
        if s_m >= w[0].s_m && s_m <= w[1].s_m {
            let span = (w[1].s_m - w[0].s_m).max(1e-6);
            let t = ((s_m - w[0].s_m) / span).clamp(0.0, 1.0);
            return Some(w[0].pos.lerp(w[1].pos, t));
        }
    }
    Some(last.pos)
}

fn pop_leading_precorner_tokens(cur: &mut Vec<String>) -> Vec<String> {
    let mut carried = Vec::new();
    while let Some(last) = cur.last() {
        if matches!(
            last.as_str(),
            "CAUTION"
                | "CAUTION2"
                | "CARE"
                | "DANGER"
                | "DANGER2"
                | "BRAKE"
                | "HARD_BRAKE"
                | "HEAVY_BRAKE"
                | "HANDBRAKE"
        ) {
            if let Some(tok) = cur.pop() {
                carried.push(tok);
            }
        } else {
            break;
        }
    }
    carried.reverse();
    carried
}

fn parse_plm_distance_m(up: &str) -> Option<u32> {
    let digits = up.strip_prefix('M')?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse::<u32>().ok()
}

fn conjunction_priority(tok: &str) -> u8 {
    match tok {
        "Into" => 4,
        "After" => 3,
        "And" => 2,
        "Over" => 1,
        _ => 0,
    }
}

fn map_normalized_tokens(norm_tokens: &[String]) -> Vec<String> {
    let mut out = Vec::with_capacity(norm_tokens.len() + 1);
    for up in norm_tokens {
        let _ = map_wrcg_corner_token(up, &mut out) || map_wrcg_modifier_token(up, &mut out);
    }
    // Deduplicate identical tokens (e.g. `caution2` + `caution`) and collapse stacked slot-0
    // conjunctions (e.g. `Into` + `Over`) to one canonical conjunction before slot sorting.
    let mut best_conj: Option<String> = None;
    let mut seen = Vec::with_capacity(out.len());
    for tok in out {
        if !is_valid_acr07_token(&tok) {
            continue;
        }
        if token_slot(&tok) == 0 {
            let replace = best_conj
                .as_deref()
                .is_none_or(|prev| conjunction_priority(&tok) > conjunction_priority(prev));
            if replace {
                best_conj = Some(tok);
            }
            continue;
        }
        if !seen.contains(&tok) {
            seen.push(tok);
        }
    }
    if let Some(conj) = best_conj {
        seen.push(conj);
    }
    seen.sort_by_key(|t| token_slot(t));
    seen
}

fn classify_element_kind(tokens: &[String]) -> ElementKind {
    if tokens.iter().any(|t| t == "Finish") {
        return ElementKind::Finish;
    }
    if tokens.iter().any(|t| is_acr_corner(t)) {
        return ElementKind::Corner;
    }
    ElementKind::Feature
}

fn detect_element_side(tokens: &[String]) -> Option<CornerSide> {
    for tok in tokens {
        if tok.starts_with("Left") {
            return Some(CornerSide::Left);
        }
        if tok.starts_with("Right") {
            return Some(CornerSide::Right);
        }
    }
    None
}

fn min_turn_deg_for_tokens(tokens: &[String]) -> f64 {
    for tok in tokens {
        match tok.as_str() {
            "LeftAcuteHP" | "RightAcuteHP" | "LeftHP" | "RightHP" | "LeftOpenHP"
            | "RightOpenHP" | "LeftSquare" | "RightSquare" => return 35.0,
            "Left1" | "Right1" | "Left2" | "Right2" | "Left3" | "Right3" => return 15.0,
            "LeftChicane" | "RightChicane" | "Chicane" | "Kinks" => return 12.0,
            "Left4" | "Right4" | "Left5" | "Right5" => return 10.0,
            "Left6" | "Right6" | "LeftFlat" | "RightFlat" | "LeftKink" | "RightKink" => return 5.0,
            _ => {}
        }
    }
    10.0
}

fn is_acr_corner(tok: &str) -> bool {
    matches!(
        tok,
        "Left1"
            | "Left2"
            | "Left3"
            | "Left4"
            | "Left5"
            | "Left6"
            | "Right1"
            | "Right2"
            | "Right3"
            | "Right4"
            | "Right5"
            | "Right6"
            | "LeftFlat"
            | "RightFlat"
            | "LeftSquare"
            | "RightSquare"
            | "LeftHP"
            | "RightHP"
            | "LeftAcuteHP"
            | "RightAcuteHP"
            | "LeftOpenHP"
            | "RightOpenHP"
            | "LeftChicane"
            | "RightChicane"
            | "Chicane"
            | "Kinks"
            | "LeftKink"
            | "RightKink"
    )
}

fn is_acr_corner_or_finish(tok: &str) -> bool {
    tok == "Finish" || is_acr_corner(tok)
}

fn is_acr_modifier_or_keep(tok: &str) -> bool {
    matches!(
        tok,
        "Long"
            | "VeryLong"
            | "Short"
            | "Tightens"
            | "Tighten1"
            | "Tighten2"
            | "Tighten3"
            | "Tighten4"
            | "Tighten5"
            | "Opens"
            | "TightensLate"
            | "OpensLate"
            | "Narrows"
            | "NarrowsLeft"
            | "NarrowsRight"
            | "NarrowsInside"
            | "NarrowsOutside"
            | "Widens"
            | "WidensLeft"
            | "WidensRight"
            | "WidensInside"
            | "WidensOutside"
            | "KeepIn"
            | "KeepOut"
            | "KeepLeft"
            | "KeepRight"
            | "KeepMiddle"
    )
}

fn is_wrcg_corner_token(up: &str) -> bool {
    matches!(
        up,
        "LEFT_1"
            | "LEFT_2"
            | "LEFT_3"
            | "LEFT_4"
            | "LEFT_5"
            | "LEFT_6"
            | "LEFT_1_SHORT"
            | "LEFT_2_SHORT"
            | "LEFT_3_SHORT"
            | "LEFT_4_SHORT"
            | "LEFT_5_SHORT"
            | "LEFT_6_SHORT"
            | "RIGHT_1"
            | "RIGHT_2"
            | "RIGHT_3"
            | "RIGHT_4"
            | "RIGHT_5"
            | "RIGHT_6"
            | "RIGHT_1_SHORT"
            | "RIGHT_2_SHORT"
            | "RIGHT_3_SHORT"
            | "RIGHT_4_SHORT"
            | "RIGHT_5_SHORT"
            | "RIGHT_6_SHORT"
            | "FLAT_LEFT"
            | "LEFT_FLAT"
            | "FLAT_RIGHT"
            | "RIGHT_FLAT"
            | "SQUARE_LEFT"
            | "LEFT_SQUARE"
            | "SQUARE_RIGHT"
            | "RIGHT_SQUARE"
            | "HAIRPIN_LEFT"
            | "LEFT_HAIRPIN"
            | "HAIRPIN_RIGHT"
            | "RIGHT_HAIRPIN"
            | "ACUTE_HAIRPIN_LEFT"
            | "ACUTE_HAIRPIN_RIGHT"
            | "OPEN_HAIRPIN_LEFT"
            | "OPEN_HAIRPIN_RIGHT"
            | "CHICANE_LEFT"
            | "CHICANE_RIGHT"
            | "CHICANE"
            | "KINKS"
            | "LEFT_KINK"
            | "RIGHT_KINK"
            | "JUNCTION_LEFT"
            | "JUNCTION_RIGHT"
    )
}

fn is_wrcg_feature_token(up: &str) -> bool {
    matches!(
        up,
        "CREST"
            | "OVER_CREST"
            | "SMALL_CREST"
            | "BIG_CREST"
            | "JUMP"
            | "OVER_JUMP"
            | "SMALL_JUMP"
            | "BIG_JUMP"
            | "OVER_SMALL_JUMP"
            | "OVER_BIG_JUMP"
            | "BUMP"
            | "BUMPS"
            | "BUMPY"
            | "OVER_BUMP"
            | "OVER_BUMPS"
            | "DIP"
            | "OVER_DIP"
            | "WATER"
            | "BRIDGE"
            | "OVER_BRIDGE"
            | "TUNNEL"
            | "THROUGH_GATE"
    )
}

fn map_wrcg_corner_token(up: &str, out: &mut Vec<String>) -> bool {
    let mapped: Option<&[&str]> = match up {
        "LEFT_1" => Some(&["Left1"]),
        "LEFT_2" => Some(&["Left2"]),
        "LEFT_3" => Some(&["Left3"]),
        "LEFT_4" => Some(&["Left4"]),
        "LEFT_5" => Some(&["Left5"]),
        "LEFT_6" => Some(&["Left6"]),
        "LEFT_1_SHORT" => Some(&["Left1", "Short"]),
        "LEFT_2_SHORT" => Some(&["Left2", "Short"]),
        "LEFT_3_SHORT" => Some(&["Left3", "Short"]),
        "LEFT_4_SHORT" => Some(&["Left4", "Short"]),
        "LEFT_5_SHORT" => Some(&["Left5", "Short"]),
        "LEFT_6_SHORT" => Some(&["Left6", "Short"]),
        "RIGHT_1" => Some(&["Right1"]),
        "RIGHT_2" => Some(&["Right2"]),
        "RIGHT_3" => Some(&["Right3"]),
        "RIGHT_4" => Some(&["Right4"]),
        "RIGHT_5" => Some(&["Right5"]),
        "RIGHT_6" => Some(&["Right6"]),
        "RIGHT_1_SHORT" => Some(&["Right1", "Short"]),
        "RIGHT_2_SHORT" => Some(&["Right2", "Short"]),
        "RIGHT_3_SHORT" => Some(&["Right3", "Short"]),
        "RIGHT_4_SHORT" => Some(&["Right4", "Short"]),
        "RIGHT_5_SHORT" => Some(&["Right5", "Short"]),
        "RIGHT_6_SHORT" => Some(&["Right6", "Short"]),
        "FLAT_LEFT" | "LEFT_FLAT" => Some(&["LeftFlat"]),
        "FLAT_RIGHT" | "RIGHT_FLAT" => Some(&["RightFlat"]),
        "SQUARE_LEFT" | "LEFT_SQUARE" => Some(&["LeftSquare"]),
        "SQUARE_RIGHT" | "RIGHT_SQUARE" => Some(&["RightSquare"]),
        "HAIRPIN_LEFT" | "LEFT_HAIRPIN" => Some(&["LeftHP"]),
        "HAIRPIN_RIGHT" | "RIGHT_HAIRPIN" => Some(&["RightHP"]),
        "ACUTE_HAIRPIN_LEFT" => Some(&["LeftAcuteHP"]),
        "ACUTE_HAIRPIN_RIGHT" => Some(&["RightAcuteHP"]),
        "OPEN_HAIRPIN_LEFT" => Some(&["LeftOpenHP"]),
        "OPEN_HAIRPIN_RIGHT" => Some(&["RightOpenHP"]),
        "CHICANE_LEFT" => Some(&["LeftChicane"]),
        "CHICANE_RIGHT" => Some(&["RightChicane"]),
        "CHICANE" => Some(&["Chicane"]),
        "KINKS" => Some(&["Kinks"]),
        "LEFT_KINK" => Some(&["LeftKink"]),
        "RIGHT_KINK" => Some(&["RightKink"]),
        "JUNCTION_LEFT" => Some(&["Junction", "GoLeft"]),
        "JUNCTION_RIGHT" => Some(&["Junction", "GoRight"]),
        _ => None,
    };
    if let Some(tokens) = mapped {
        for &t in tokens {
            out.push(t.to_string());
        }
        true
    } else {
        false
    }
}

fn map_wrcg_modifier_token(up: &str, out: &mut Vec<String>) -> bool {
    let tok = match up {
        "_AND" | "AND" => "And",
        "_INTO" | "INTO" => "Into",
        "OVER" => "Over",
        "AFTER" => "After",
        "AT_JUNCTION" => "AtJunction",
        "AFTER_JUNCTION" => "AfterJunction",
        "JUNCTION" => "Junction",
        "DONT_CUT" | "DONTCUT" | "DEF_DONT_CUT" => "DontCut",
        "CUT" => "Cut",
        "SMALL_CUT" => "SmallCut",
        "BIG_CUT" => "BigCut",
        "BRAKE" => "Brake",
        "HARD_BRAKE" | "HEAVY_BRAKE" => "HeavyBrake",
        "HANDBRAKE" => "Handbrake",
        "CAUTION" | "CAUTION2" | "CARE" | "DANGER" | "DANGER2" => "Caution",
        "KEEP_IN" | "KEEP_INTO" => "KeepIn",
        "KEEP_OUT" => "KeepOut",
        "KEEP_LEFT" => "KeepLeft",
        "KEEP_RIGHT" => "KeepRight",
        "KEEP_MIDDLE" => "KeepMiddle",
        "TIGHTENS" => "Tightens",
        "TIGHTENS_1" => "Tighten1",
        "TIGHTENS_2" => "Tighten2",
        "TIGHTENS_3" => "Tighten3",
        "TIGHTENS_4" => "Tighten4",
        "TIGHTENS_5" => "Tighten5",
        "OPEN" | "OPENS" => "Opens",
        "LONG" => "Long",
        "VERY_LONG" => "VeryLong",
        "SHORT" => "Short",
        "CREST" => "Crest",
        "OVER_CREST" => "OverCrest",
        "SMALL_CREST" => "SmallCrest",
        "BIG_CREST" => "BigCrest",
        "JUMP" => "Jump",
        "OVER_JUMP" => "OverJump",
        "SMALL_JUMP" => "JumpSmall",
        "BIG_JUMP" => "JumpBig",
        "OVER_SMALL_JUMP" => "OverJumpSmall",
        "OVER_BIG_JUMP" => "OverBigJump",
        "BUMP" => "Bump",
        "BUMPS" | "BUMPY" => "Bumps",
        "OVER_BUMP" => "OverBump",
        "OVER_BUMPS" => "OverBumps",
        "DIP" => "Dip",
        "OVER_DIP" => "IntoDip",
        "NARROW" | "NARROWS" | "NARROWS2" | "VERY_NARROW" => "Narrows",
        "WIDENS" | "WIDENS2" | "WIDE" => "Widens",
        "OFF_CAMBER" | "BAD_CAMBER" => "BadCamber",
        "SLIPPY" | "SLIPPERY" => "Slippery",
        "UPHILL" | "UPHILL2" => "Up",
        "DOWNHILL" | "DOWNHILL2" => "Down",
        "TARMAC" | "ASPHALT" => "OnAsphalt",
        "GRAVEL" => "OnGravel",
        "CONCRETE" => "OnConcrete",
        "SNOW" => "OnSnow",
        "ICE" => "OnIce",
        "WATER" => "WaterSplash",
        "MUD" => "Mud",
        "WET" => "Wet",
        "THROUGH_GATE" => "ThroughGate",
        "BRIDGE" => "Bridge",
        "OVER_BRIDGE" => "OverBridge",
        "TUNNEL" => "Tunnel",
        "HOUSE_OUT" => "AtTheHouse",
        "ROCK_IN" => "RocksInside",
        "ROCK_OUT" => "RocksOutside",
        "TREE_IN" => "TreeInside",
        "TREE_OUT" => "TreeOutside",
        "LOGS_IN" => "LogsInside",
        "LOGS_OUT" => "LogsOutside",
        "FINISH" => "Finish",
        _ => return false,
    };
    out.push(tok.to_string());
    true
}

fn find_donor_pacenote_table(root: &Path) -> Option<PathBuf> {
    let acr = root.join("work").join("acr");
    for sub in ["acr07-donors", "native-compat"] {
        let dir = acr.join(sub);
        let direct =
            dir.join("acr/Content/Data/Pacenote/Tables/DT_PacenoteHafrenSouthForward.uasset");
        if direct.is_file() && direct.with_extension("uexp").is_file() {
            return Some(direct);
        }
        if let Ok(entries) = fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let cand = entry.path().join(
                    "legacy/acr/Content/Data/Pacenote/Tables/DT_PacenoteHafrenSouthForward.uasset",
                );
                if cand.is_file() && cand.with_extension("uexp").is_file() {
                    return Some(cand);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s_vec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    fn build_route_from_yaw_rates(segments: &[(f64, f64)]) -> Vec<RoutePoint> {
        let mut pts = Vec::new();
        let mut x = 0.0f64;
        let mut y = 0.0f64;
        let mut yaw_deg = 0.0f64;
        let mut s = 0.0f64;
        pts.push(RoutePoint {
            s_m: s,
            pos: DVec3::new(x, y, 0.0),
        });
        for &(len_m, rate_deg_per_m) in segments {
            let steps = len_m.round() as usize;
            for _ in 0..steps {
                yaw_deg += rate_deg_per_m;
                let rad = yaw_deg.to_radians();
                x += rad.cos();
                y += rad.sin();
                s += 1.0;
                pts.push(RoutePoint {
                    s_m: s,
                    pos: DVec3::new(x, y, 0.0),
                });
            }
        }
        pts
    }

    fn make_note(
        name: &str,
        s_m: f64,
        pos: DVec3,
        tokens: &[&str],
        switch_m: &[f32],
    ) -> WrcgPacenote {
        WrcgPacenote {
            name: name.to_string(),
            s_m,
            off_route_m: 0.0,
            world_pos: [pos.x as f32, pos.y as f32, pos.z as f32],
            rot_deg: [0.0, 0.0, 0.0],
            tokens: s_vec(tokens),
            additional: Vec::new(),
            additional_dist_m: Vec::new(),
            switch_dist_m: switch_m.to_vec(),
            layer_index: 0,
            show_distances: true,
        }
    }

    #[test]
    fn canonical_token_mapping_slot_orders_and_fixes_drift() {
        let cases: &[(&[&str], &[&str])] = &[
            (
                &[
                    "LEFT_3",
                    "small_cut",
                    "caution2",
                    "hard_brake",
                    "at_junction",
                ],
                &["Caution", "HeavyBrake", "Left3", "AtJunction", "SmallCut"],
            ),
            (
                &["RIGHT_3_SHORT", "at_junction", "rock_in"],
                &["Right3", "AtJunction", "RocksInside", "Short"],
            ),
            (
                &["RIGHT_6_SHORT", "dont_cut", "uphill2", "m500"],
                &["Right6", "Up", "Short", "DontCut"],
            ),
            (
                &["m30", "SQUARE_LEFT", "dont_cut"],
                &["LeftSquare", "DontCut"],
            ),
            (
                &["_into", "LEFT_5", "keep_in", "cut", "at_junction", "m40"],
                &["Into", "Left5", "AtJunction", "KeepIn", "Cut"],
            ),
            (
                &["_and", "CREST", "keep_middle", "m50"],
                &["And", "Crest", "KeepMiddle"],
            ),
        ];
        for (raw, expected) in cases {
            let mapped = map_wrcg_pacenote_tokens(&s_vec(raw));
            assert_eq!(mapped, s_vec(expected), "raw={raw:?}");
            for tok in &mapped {
                assert!(
                    is_valid_acr07_token(tok),
                    "token '{tok}' is not in DT_PacenoteTokens_EA"
                );
            }
        }
        assert_eq!(distance_token_for_gap_m(471.7), "Dist400");
        assert_eq!(distance_token_for_gap_m(181.7), "Dist170");
        assert_eq!(distance_token_for_gap_m(154.7), "Dist150");
        assert_eq!(distance_token_for_gap_m(139.7), "Dist130");
        assert_eq!(distance_token_for_gap_m(74.7), "Dist70");
        assert_eq!(distance_token_for_gap_m(75.3), "Dist80");
        assert_eq!(distance_token_for_gap_m(57.7), "Dist60");
    }

    #[test]
    fn split_elements_separates_compound_notes_and_drops_empty_conjunctions() {
        let compound = s_vec(&[
            "m30",
            "SQUARE_LEFT",
            "dont_cut",
            "_into",
            "SQUARE_LEFT",
            "cut",
        ]);
        let els = split_elements(&compound);
        assert_eq!(els.len(), 2);
        assert_eq!(els[0].tokens, s_vec(&["LeftSquare", "DontCut"]));
        assert_eq!(els[0].side, Some(CornerSide::Left));
        assert_eq!(els[0].trailing_dist_m, None);
        assert_eq!(els[1].tokens, s_vec(&["Into", "LeftSquare", "Cut"]));
        assert!(els[1].joined_by_into);

        // Trailing `_into` and modifier-only `_and tightens` must not create orphan rows.
        let mod_only = s_vec(&["LEFT_3", "_and", "tightens", "_into"]);
        let els2 = split_elements(&mod_only);
        assert_eq!(els2.len(), 1);
        assert_eq!(els2[0].tokens, s_vec(&["Left3", "Tightens"]));

        // Mid-note `m30` followed by `open` keeps `Opens` on the corner element and records dist.
        let open_after_dist = s_vec(&["brake", "_for", "SQUARE_LEFT", "small_cut", "m30", "open"]);
        let els3 = split_elements(&open_after_dist);
        assert_eq!(els3.len(), 1);
        assert_eq!(
            els3[0].tokens,
            s_vec(&["Brake", "LeftSquare", "Opens", "SmallCut"])
        );
        assert_eq!(els3[0].trailing_dist_m, Some(30.0));
    }

    fn assert_strictly_increasing_valid_entries(entries: &[PacenoteEntry]) {
        for w in entries.windows(2) {
            assert!(
                w[1].spline_distance_m > w[0].spline_distance_m,
                "non-increasing SplineDistanceM: {} ({}) -> {} ({})",
                w[0].description,
                w[0].spline_distance_m,
                w[1].description,
                w[1].spline_distance_m
            );
        }
        for e in entries {
            for tok in &e.tokens {
                assert!(
                    is_valid_acr07_token(tok),
                    "invalid ACR token '{tok}' in {}",
                    e.description
                );
            }
        }
    }

    fn load_panzerplatte_fixture() -> Option<(Vec<RoutePoint>, Vec<WrcgPacenote>)> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..");
        let route_csv = root.join("work/wrcg/panzerplatte/route_centerline_1m.csv");
        let notes_json = root.join("work/wrcg/panzerplatte/pacenotes.json");
        if !route_csv.is_file() || !notes_json.is_file() {
            return None;
        }
        let route = wrcg_formats::route::read_route_csv(&route_csv).unwrap();
        let data: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&notes_json).unwrap()).unwrap();
        let notes = data["notes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| {
                let pos = n["pos"].as_array().unwrap();
                let rot = n["rot_deg"].as_array().unwrap();
                WrcgPacenote {
                    name: n["name"].as_str().unwrap().to_string(),
                    s_m: n["s_m"].as_f64().unwrap(),
                    off_route_m: n["off_route_m"].as_f64().unwrap(),
                    world_pos: [
                        pos[0].as_f64().unwrap() as f32,
                        pos[1].as_f64().unwrap() as f32,
                        pos[2].as_f64().unwrap() as f32,
                    ],
                    rot_deg: [
                        rot[0].as_f64().unwrap() as f32,
                        rot[1].as_f64().unwrap() as f32,
                        rot[2].as_f64().unwrap() as f32,
                    ],
                    tokens: n["tokens"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| t.as_str().unwrap().to_string())
                        .collect(),
                    additional: Vec::new(),
                    additional_dist_m: Vec::new(),
                    switch_dist_m: n["switch_m"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                        .collect(),
                    layer_index: n["layer"].as_i64().unwrap() as i32,
                    show_distances: true,
                }
            })
            .collect();
        Some((route, notes))
    }

    #[test]
    fn synthetic_curved_route_aligns_corners_emits_gap_dists_and_keeps_finish_last() {
        let route = build_route_from_yaw_rates(&[
            (50.0, 0.0),
            (12.0, 8.0),
            (28.0, 0.0),
            (7.0, 13.0),
            (180.0, 0.0),
            (6.0, -13.0),
            (520.0, 0.0),
            (8.0, 10.0),
            (25.0, 0.0),
            (6.0, -12.0),
            (40.0, 0.0),
        ]);
        let corners = detect_route_corners(&route);
        assert_eq!(corners.len(), 5, "corners={corners:?}");
        assert!(corners[1].length_m() < 10.0);

        let pos = |s: f64| sample_route_pos_at_s(&route, s).unwrap();
        let notes = vec![
            make_note(
                "SYN_PN00",
                10.0,
                pos(10.0),
                &[
                    "m30",
                    "SQUARE_LEFT",
                    "dont_cut",
                    "_into",
                    "SQUARE_LEFT",
                    "cut",
                ],
                &[48.0, 85.0],
            ),
            make_note(
                "SYN_PN01",
                120.0,
                pos(120.0),
                &["RIGHT_2", "uphill2", "m500"],
                &[162.0],
            ),
            make_note(
                "SYN_PN02",
                600.0,
                pos(600.0),
                &["caution2", "SQUARE_LEFT", "small_cut"],
                &[208.0],
            ),
            make_note(
                "SYN_PN03",
                815.0,
                pos(815.0),
                &["SQUARE_RIGHT", "dont_cut"],
                &[24.0],
            ),
            // Raw FINISH placed before snapped corner exit (legacy PN21/PN20 trap).
            make_note("SYN_PN04", 837.0, pos(837.0), &["_for", "FINISH"], &[]),
        ];

        let entries = build_pacenote_entries(&notes, &route, [0.0, 0.0, 0.0]);
        assert_eq!(entries.len(), 8, "entries={entries:#?}");
        assert_strictly_increasing_valid_entries(&entries);
        assert!(entries.iter().all(|e| e.saved_location_cm.is_some()));

        assert!(entries[0].link_to_next);
        assert_eq!(entries[0].tokens, s_vec(&["LeftSquare", "DontCut"]));
        assert_eq!(entries[1].tokens, s_vec(&["Into", "LeftSquare", "Cut"]));
        assert!(entries[1].length_m < 10.0);
        assert_eq!(entries[2].tokens, s_vec(&["Dist170"]));
        assert!(entries[2].length_m > 150.0);
        assert_eq!(entries[3].tokens, s_vec(&["Right2", "Up"]));
        assert_eq!(entries[4].tokens, s_vec(&["Dist400"]));
        assert!(entries[4].length_m > 480.0);
        let delta_peak = (f64::from(entries[5].spline_distance_m) - corners[3].peak_s).abs();
        assert!(delta_peak <= 25.0, "delta_peak={delta_peak}");
        assert_eq!(
            entries[5].tokens,
            s_vec(&["Caution", "LeftSquare", "SmallCut"])
        );
        assert_eq!(
            entries[6].tokens,
            s_vec(&["Into", "RightSquare", "DontCut"])
        );
        assert_eq!(entries[7].tokens, s_vec(&["Finish"]));
    }

    #[test]
    fn filter_and_dedup_pacenotes_drops_sibling_stages_and_duplicates() {
        let route: Vec<RoutePoint> = (0..=20)
            .map(|i| RoutePoint {
                s_m: f64::from(i) * 20.0,
                pos: DVec3::new(f64::from(i) * 20.0, 0.0, 0.0),
            })
            .collect();
        let make_pn = |s_m: f64, y: f32, tok: &str| {
            make_note(
                &format!("PN_{tok}"),
                s_m,
                DVec3::new(s_m, f64::from(y), 0.0),
                &[tok],
                &[],
            )
        };
        let mut early_finish = make_pn(66.0, 1.0, "RIGHT_5");
        early_finish.tokens.push("FINISH".to_string());
        let raw = vec![
            make_pn(40.0, 2.0, "LEFT_3"),
            make_pn(41.0, 2.0, "LEFT_3"),
            early_finish,
            make_pn(120.0, 80.0, "RIGHT_1"),
            make_pn(200.0, -3.0, "RIGHT_4"),
            make_pn(380.0, 0.0, "FINISH"),
            make_pn(400.0, 0.0, "FINISH"),
        ];
        let out = filter_and_dedup_pacenotes(&raw, &route);
        assert_eq!(out.len(), 4);
        assert_eq!(out[0].s_m, 40.0);
        assert_eq!(out[1].s_m, 66.0);
        assert_eq!(out[1].tokens, s_vec(&["RIGHT_5"]));
        assert_eq!(out[2].s_m, 200.0);
        assert_eq!(out[3].s_m, 380.0);
        assert_eq!(out[3].tokens, s_vec(&["FINISH"]));
    }

    #[test]
    fn real_panzerplatte_parity_check() {
        let Some((route, raw_notes)) = load_panzerplatte_fixture() else {
            return;
        };
        let entries = build_pacenote_entries(&raw_notes, &route, [0.0, 0.0, 0.0]);
        assert!(
            (35..=42).contains(&entries.len()),
            "expected ~37 rows (35..=42), got {}:\n{entries:#?}",
            entries.len()
        );
        assert_strictly_increasing_valid_entries(&entries);

        // Compound notes split into distinct linked corner rows.
        assert_eq!(entries[0].description, "DE_SSS_PN00[0]");
        assert_eq!(entries[1].description, "DE_SSS_PN00[1]");
        assert!(entries[0].link_to_next);
        assert_eq!(entries[1].tokens, s_vec(&["Into", "LeftSquare", "Cut"]));
        assert!(entries.iter().any(|e| e.description == "DE_SSS_PN02[1]"));

        // Finish strictly last, after RightSquare (fixes legacy PN21/PN20 ordering bug).
        let last = entries.last().unwrap();
        assert_eq!(last.tokens, s_vec(&["Finish"]));
        let prev = &entries[entries.len() - 2];
        assert!(prev.tokens.iter().any(|t| t == "RightSquare"));

        // PN10 snaps near the real corner (~1572 m), NOT early at 1353 m.
        let pn10 = entries
            .iter()
            .find(|e| e.description == "DE_SSS_PN10[0]")
            .expect("DE_SSS_PN10[0] missing");
        assert!(
            (pn10.spline_distance_m - 1572.0).abs() <= 25.0,
            "PN10={}",
            pn10.spline_distance_m
        );
        assert!(pn10.length_m < 15.0, "PN10 len={}", pn10.length_m);

        // PN09 straight emits Dist400 with real > 400 m length; no UpHill/LongStraight drift.
        let pn09_dist = entries
            .iter()
            .find(|e| e.description.starts_with("DE_SSS_PN09:m"))
            .expect("DE_SSS_PN09 distance row missing");
        assert_eq!(pn09_dist.tokens, s_vec(&["Dist400"]));
        assert!(pn09_dist.length_m > 400.0);
        assert!(entries.iter().any(|e| e.tokens.iter().any(|t| t == "Up")));
        assert!(
            !entries
                .iter()
                .flat_map(|e| e.tokens.iter())
                .any(|t| t == "UpHill" || t == "LongStraight")
        );
    }

    #[test]
    fn dense_twisty_corners_cap_link_streak_and_split_long_same_sign_runs() {
        let mut segments = Vec::new();
        segments.push((40.0, 0.0));
        for i in 0..24 {
            let rate = if i % 2 == 0 { 8.0 } else { -8.0 };
            segments.push((8.0, rate));
            segments.push((12.0, 0.0));
        }
        segments.push((40.0, 0.0));
        let route = build_route_from_yaw_rates(&segments);
        let corners = detect_route_corners(&route);
        assert_eq!(corners.len(), 24, "corners={corners:?}");

        let notes: Vec<WrcgPacenote> = corners
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let tok = if c.side == CornerSide::Left {
                    "LEFT_3"
                } else {
                    "RIGHT_3"
                };
                let s = (c.start_s - 4.0).max(0.0);
                let pos = sample_route_pos_at_s(&route, s).unwrap();
                make_note(&format!("JP_PN{i:02}"), s, pos, &[tok], &[])
            })
            .collect();

        let entries = build_pacenote_entries(&notes, &route, [0.0, 0.0, 0.0]);
        assert_strictly_increasing_valid_entries(&entries);
        let mut cur_streak = 0usize;
        let mut max_streak = 0usize;
        for e in &entries {
            if e.link_to_next {
                cur_streak += 1;
                max_streak = max_streak.max(cur_streak);
            } else {
                cur_streak = 0;
            }
        }
        assert!(
            max_streak <= MAX_LINK_CHAIN,
            "link_to_next streak {max_streak} exceeded MAX_LINK_CHAIN ({MAX_LINK_CHAIN})"
        );
        assert_eq!(max_streak, MAX_LINK_CHAIN);
        assert!(entries[0].spline_distance_m >= MIN_FIRST_NOTE_S_M as f32);

        // Two same-direction hairpins connected by a gentle 0.7 deg/m arc must split into
        // distinct non-overlapping high-angle corners (never merging into a single giant span).
        let same_sign = build_route_from_yaw_rates(&[
            (30.0, 0.0),
            (8.0, 10.0),
            (25.0, 0.7),
            (8.0, 9.0),
            (30.0, 0.0),
        ]);
        let split_corners = detect_route_corners(&same_sign);
        let hairpins: Vec<&DetectedCorner> = split_corners
            .iter()
            .filter(|c| c.total_deg.abs() >= 50.0)
            .collect();
        assert_eq!(
            hairpins.len(),
            2,
            "expected 2 split hairpins, got {split_corners:?}"
        );
        assert!(hairpins[1].start_s > hairpins[0].end_s);
        assert!(hairpins[0].length_m() <= 15.0 && hairpins[1].length_m() <= 15.0);

        // Clamped overlapping giant corner must not force gap=0.3 chaining.
        let mut clamped = vec![
            PlannedRow {
                source_idx: 0,
                el_idx: 0,
                base_name: "PN0".into(),
                description: "PN0[0]".into(),
                start_m: 100.0,
                end_m: 260.0,
                tokens: s_vec(&["Left3"]),
                kind: ElementKind::Corner,
                side: Some(CornerSide::Left),
                trailing_dist_m: None,
                switch_dist_m: None,
                raw_note_s_m: 100.0,
                overlap_clamped: false,
                link_to_next: false,
            },
            PlannedRow {
                source_idx: 1,
                el_idx: 0,
                base_name: "PN1".into(),
                description: "PN1[0]".into(),
                start_m: 150.0,
                end_m: 170.0,
                tokens: s_vec(&["Right2"]),
                kind: ElementKind::Corner,
                side: Some(CornerSide::Right),
                trailing_dist_m: None,
                switch_dist_m: None,
                raw_note_s_m: 150.0,
                overlap_clamped: false,
                link_to_next: false,
            },
        ];
        resolve_row_overlaps(&mut clamped, 500.0);
        assert!(clamped[0].overlap_clamped);
        let linked = insert_distance_rows_and_links(clamped, None, 500.0);
        assert!(!linked[0].link_to_next);
    }

    #[test]
    fn pacenote_placement_preserves_monotonic_source_and_element_order() {
        let route = build_route_from_yaw_rates(&[
            (30.0, 0.0),
            (10.0, 6.0),
            (20.0, 0.0),
            (10.0, -6.0),
            (20.0, 0.0),
            (10.0, 6.0),
            (20.0, 0.0),
            (10.0, -6.0),
            (20.0, 0.0),
            (10.0, 6.0),
            (40.0, 0.0),
        ]);
        let pos = |s: f64| sample_route_pos_at_s(&route, s).unwrap();
        let notes = vec![
            make_note(
                "PN_026",
                25.0,
                pos(25.0),
                &["LEFT_3", "_into", "RIGHT_2"],
                &[],
            ),
            make_note(
                "PN_027",
                45.0,
                pos(45.0),
                &["CREST", "_into", "LEFT_4"],
                &[],
            ),
            make_note(
                "PN_028",
                85.0,
                pos(85.0),
                &["RIGHT_3", "_into", "LEFT_3"],
                &[],
            ),
        ];
        let entries = build_pacenote_entries(&notes, &route, [0.0, 0.0, 0.0]);
        assert_strictly_increasing_valid_entries(&entries);

        let order: Vec<(usize, usize)> = entries
            .iter()
            .filter_map(|e| {
                let (note, rest) = e.description.split_once('[')?;
                let el = rest.strip_suffix(']')?.parse::<usize>().ok()?;
                let src = match note {
                    "PN_026" => 26,
                    "PN_027" => 27,
                    "PN_028" => 28,
                    _ => return None,
                };
                Some((src, el))
            })
            .collect();
        assert_eq!(order.len(), 6, "entries={entries:#?}");
        for w in order.windows(2) {
            assert!(
                w[1] > w[0],
                "out-of-order pacenotes: {:?} -> {:?} in {order:?}",
                w[0],
                w[1]
            );
        }
    }

    #[test]
    fn conjunction_dedup_first_note_floor_and_finish_burst_spacing() {
        let mapped =
            map_wrcg_pacenote_tokens(&s_vec(&["_into", "OVER", "caution", "LEFT_3", "caution2"]));
        assert_eq!(mapped, s_vec(&["Into", "Caution", "Left3"]));
        let conj_count = mapped.iter().filter(|t| token_slot(t) == 0).count();
        assert_eq!(conj_count, 1);

        let route: Vec<RoutePoint> = (0..=400)
            .map(|i| RoutePoint {
                s_m: f64::from(i),
                pos: DVec3::new(f64::from(i), 0.0, 0.0),
            })
            .collect();
        let pos = |s: f64| DVec3::new(s, 0.0, 0.0);
        let notes = vec![
            make_note("START_BURST", 4.0, pos(4.0), &["LEFT_4"], &[]),
            make_note("FIN_0", 360.0, pos(360.0), &["LEFT_5"], &[]),
            make_note("FIN_1", 363.2, pos(363.2), &["RIGHT_5"], &[]),
            make_note("FIN_2", 366.5, pos(366.5), &["LEFT_6"], &[]),
            make_note("FIN_3", 369.8, pos(369.8), &["RIGHT_6"], &[]),
            make_note("FIN_4", 373.0, pos(373.0), &["FINISH"], &[]),
        ];
        let entries = build_pacenote_entries(&notes, &route, [0.0, 0.0, 0.0]);
        assert_strictly_increasing_valid_entries(&entries);
        assert!(
            entries[0].spline_distance_m >= MIN_FIRST_NOTE_S_M as f32,
            "first note started too early at {}",
            entries[0].spline_distance_m
        );
        for w in entries.windows(2) {
            let ds = w[1].spline_distance_m - w[0].spline_distance_m;
            assert!(
                ds >= MIN_ENTRY_DS_M as f32 - 1e-3,
                "burst ds={ds:.2} m between {} ({}) and {} ({})",
                w[0].description,
                w[0].spline_distance_m,
                w[1].description,
                w[1].spline_distance_m
            );
        }
        assert_eq!(entries.last().unwrap().tokens, s_vec(&["Finish"]));
    }

    #[test]
    fn cumulative_switch_dist_fallback_stays_bounded_and_preserves_downstream_snap() {
        let route = build_route_from_yaw_rates(&[
            (50.0, 0.0),
            (10.0, 8.0),
            (190.0, 0.0),
            (10.0, -8.0),
            (160.0, 0.0),
        ]);
        let route_len_m = route.last().unwrap().s_m;
        let corners = detect_route_corners(&route);
        assert_eq!(corners.len(), 2, "corners={corners:?}");

        let pos = |s: f64| sample_route_pos_at_s(&route, s).unwrap();
        let raw_s = 20.0;
        let notes = vec![
            make_note(
                "CUM_PN00",
                raw_s,
                pos(raw_s),
                &["LEFT_3", "_into", "RIGHT_6", "_into", "RIGHT_3"],
                &[40.0, 150.0, 235.0],
            ),
            make_note("CUM_FIN", 400.0, pos(400.0), &["FINISH"], &[]),
        ];

        let entries = build_pacenote_entries(&notes, &route, [0.0, 0.0, 0.0]);
        assert_strictly_increasing_valid_entries(&entries);

        let row1 = entries
            .iter()
            .find(|e| e.description == "CUM_PN00[1]")
            .expect("CUM_PN00[1] missing");
        let row2 = entries
            .iter()
            .find(|e| e.description == "CUM_PN00[2]")
            .expect("CUM_PN00[2] missing");
        assert!(
            row1.length_m <= 20.0,
            "missed fallback row[1] used cumulative switch_dist as length: {}",
            row1.length_m
        );
        assert!(
            (f64::from(row2.spline_distance_m) - corners[1].start_s).abs() <= 15.0
                && (f64::from(row2.spline_distance_m + row2.length_m) - (raw_s + 235.0)).abs()
                    <= 15.0,
            "row[2] did not snap near raw+235.0 ({}): {:?}",
            raw_s + 235.0,
            row2
        );
        assert!(
            entries
                .iter()
                .any(|e| e.tokens.iter().any(|t| t.starts_with("Dist"))),
            "expected a Dist* row in the gap after missed element: {entries:#?}"
        );
        let finish = entries.last().unwrap();
        assert_eq!(finish.tokens, s_vec(&["Finish"]));
        assert!(
            f64::from(finish.spline_distance_m) <= route_len_m,
            "Finish ({}) drifted past route_len_m ({route_len_m})",
            finish.spline_distance_m
        );

        let mapped = map_wrcg_pacenote_tokens(&s_vec(&[
            "widens2",
            "very_narrow",
            "after_junction",
            "LEFT_4",
        ]));
        assert!(mapped.contains(&"Widens".to_string()));
        assert!(mapped.contains(&"Narrows".to_string()));
        assert!(mapped.contains(&"AfterJunction".to_string()));
        for tok in &mapped {
            assert!(is_valid_acr07_token(tok), "invalid token '{tok}'");
        }
        assert_eq!(
            map_wrcg_pacenote_tokens(&s_vec(&["widens", "wide"])),
            s_vec(&["Widens"])
        );
    }
}
