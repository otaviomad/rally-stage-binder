//! Pure-Rust export progress reporting seam shared by CLI and GUI callers.
//!
//! Emits lock-free throttled [`ExportProgressEvent`] updates across the 13 pipeline phases
//! without any mutex contention across Rayon workers.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// Minimum interval (ms) between intermediate sub-step progress callbacks.
const PROGRESS_EMIT_INTERVAL_MS: u64 = 50;

/// Ordered pipeline phases emitted by `run_stage_export_with_progress`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExportPhase {
    Prepare,
    ExtractTerrain,
    Textures,
    Terrain,
    PrmAndProps,
    Foliage,
    BakedData,
    DmGiAndAssets,
    Level,
    Verify,
    PackRetoc,
    CompressIoStore,
    Deploy,
}

impl ExportPhase {
    /// Canonical execution order of all 13 export phases.
    pub const ALL: [Self; 13] = [
        Self::Prepare,
        Self::ExtractTerrain,
        Self::Textures,
        Self::Terrain,
        Self::PrmAndProps,
        Self::Foliage,
        Self::BakedData,
        Self::DmGiAndAssets,
        Self::Level,
        Self::Verify,
        Self::PackRetoc,
        Self::CompressIoStore,
        Self::Deploy,
    ];

    /// Short human-readable label for progress UIs and logs.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        match self {
            Self::Prepare => "Preparing workspace",
            Self::ExtractTerrain => "Extracting terrain & route",
            Self::Textures => "Cooking textures",
            Self::Terrain => "Baking terrain tiles",
            Self::PrmAndProps => "Cooking road & props",
            Self::Foliage => "Generating foliage",
            Self::BakedData => "Building collision data",
            Self::DmGiAndAssets => "Baking lighting & GI",
            Self::Level => "Composing stage level",
            Self::Verify => "Verifying packages",
            Self::PackRetoc => "Packing IoStore container",
            Self::CompressIoStore => "Compressing IoStore container",
            Self::Deploy => "Deploying to Assetto Corsa Rally",
        }
    }

    /// Raw progress weight (all 13 phases sum exactly to `1.0`).
    #[must_use]
    pub const fn weight(self) -> f32 {
        match self {
            Self::Prepare => 0.015,
            Self::ExtractTerrain => 0.025,
            Self::Textures => 0.060,
            Self::Terrain => 0.340,
            Self::PrmAndProps | Self::PackRetoc | Self::CompressIoStore => 0.100,
            Self::Foliage => 0.090,
            Self::BakedData => 0.045,
            Self::DmGiAndAssets => 0.070,
            Self::Level => 0.020,
            Self::Verify => 0.005,
            Self::Deploy => 0.030,
        }
    }

    /// Normalized `(start, end)` fraction range within `[0.0, 1.0]`.
    ///
    /// When `install` is `false`, `Deploy` is excluded and the preceding 12 phases are scaled
    /// cleanly by `1 / 0.97` so `CompressIoStore` finishes at `1.0`.
    #[must_use]
    pub fn range(self, install: bool) -> (f32, f32) {
        if !install && self == Self::Deploy {
            return (1.0, 1.0);
        }
        let norm = if install {
            1.0
        } else {
            1.0 - Self::Deploy.weight()
        };
        let mut start = 0.0f32;
        for phase in Self::ALL {
            if !install && phase == Self::Deploy {
                continue;
            }
            let w = phase.weight() / norm;
            if phase == self {
                return (start, (start + w).min(1.0));
            }
            start += w;
        }
        (1.0, 1.0)
    }

    /// Returns `true` for phases whose underlying operation has no smooth sub-step counter.
    #[must_use]
    pub const fn is_opaque(&self) -> bool {
        matches!(
            self,
            Self::Prepare
                | Self::ExtractTerrain
                | Self::PackRetoc
                | Self::DmGiAndAssets
                | Self::Deploy
        )
    }
}

/// Snapshot emitted during `run_stage_export_with_progress`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportProgressEvent {
    pub phase: ExportPhase,
    pub completed: usize,
    pub total: usize,
    pub overall_fraction: f32,
    pub phase_range: (f32, f32),
    pub detail: String,
    pub waiting_for_game: bool,
}

/// Lock-free progress emitter shared across Rayon workers.
///
/// Always emits phase transitions, `completed == total` completions, and `waiting_for_game`
/// state changes; intermediate sub-step updates are throttled to at most one event per 50 ms.
pub(crate) struct ProgressReporter<'a> {
    callback: &'a (dyn Fn(ExportProgressEvent) + Sync),
    install: bool,
    started_at: Instant,
    last_emit_ms: AtomicU64,
    last_phase_code: AtomicU64,
    last_waiting: AtomicBool,
}

impl<'a> ProgressReporter<'a> {
    pub(crate) fn new(callback: &'a (dyn Fn(ExportProgressEvent) + Sync), install: bool) -> Self {
        Self {
            callback,
            install,
            started_at: Instant::now(),
            last_emit_ms: AtomicU64::new(u64::MAX),
            last_phase_code: AtomicU64::new(u64::MAX),
            last_waiting: AtomicBool::new(false),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    fn phase_code(phase: ExportPhase) -> u64 {
        phase as u64
    }

    fn emit_event(
        &self,
        phase: ExportPhase,
        completed: usize,
        total: usize,
        detail: impl Into<String>,
        waiting_for_game: bool,
    ) {
        let now_ms = self.elapsed_ms();
        let code = Self::phase_code(phase);
        let prev_phase = self.last_phase_code.swap(code, Ordering::AcqRel);
        let prev_wait = self.last_waiting.swap(waiting_for_game, Ordering::AcqRel);
        let is_boundary = prev_phase != code
            || prev_wait != waiting_for_game
            || (total > 0 && completed >= total);

        if !is_boundary {
            let prev_ms = self.last_emit_ms.load(Ordering::Relaxed);
            if prev_ms != u64::MAX && now_ms.saturating_sub(prev_ms) < PROGRESS_EMIT_INTERVAL_MS {
                return;
            }
            if prev_ms != u64::MAX
                && self
                    .last_emit_ms
                    .compare_exchange(prev_ms, now_ms, Ordering::Relaxed, Ordering::Relaxed)
                    .is_err()
            {
                return;
            }
        }
        self.last_emit_ms.store(now_ms, Ordering::Relaxed);

        let range = phase.range(self.install);
        let sub = if total > 0 {
            (completed.min(total) as f32) / (total as f32)
        } else {
            0.0
        };
        let overall = (range.0 + (range.1 - range.0) * sub).clamp(0.0, 1.0);
        (self.callback)(ExportProgressEvent {
            phase,
            completed: completed.min(total),
            total,
            overall_fraction: overall,
            phase_range: range,
            detail: detail.into(),
            waiting_for_game,
        });
    }

    pub(crate) fn begin_phase(&self, phase: ExportPhase, total: usize, detail: impl Into<String>) {
        self.emit_event(phase, 0, total, detail, false);
    }

    pub(crate) fn step(&self, phase: ExportPhase, completed: usize, total: usize, detail: &str) {
        self.emit_event(phase, completed, total, detail, false);
    }

    pub(crate) fn finish_phase(&self, phase: ExportPhase, total: usize, detail: impl Into<String>) {
        let done = total.max(1);
        self.emit_event(phase, done, done, detail, false);
    }

    pub(crate) fn set_waiting_for_game(&self, waiting: bool) {
        let detail = if waiting {
            "Waiting for Assetto Corsa Rally to close..."
        } else {
            ExportPhase::Deploy.label()
        };
        self.emit_event(ExportPhase::Deploy, 0, 1, detail, waiting);
    }
}

/// Lightweight `Copy` sub-step handle safe to share across Rayon workers.
#[derive(Clone, Copy)]
pub(crate) struct PhaseCounter<'a> {
    reporter: &'a ProgressReporter<'a>,
    phase: ExportPhase,
    completed: &'a AtomicUsize,
    total: usize,
    detail: &'a str,
}

impl<'a> PhaseCounter<'a> {
    pub(crate) fn new(
        reporter: &'a ProgressReporter<'a>,
        phase: ExportPhase,
        completed: &'a AtomicUsize,
        total: usize,
        detail: &'a str,
    ) -> Self {
        Self {
            reporter,
            phase,
            completed,
            total,
            detail,
        }
    }

    pub(crate) fn tick(&self) {
        let done = self.completed.fetch_add(1, Ordering::Relaxed) + 1;
        self.reporter
            .step(self.phase, done, self.total, self.detail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn phase_weights_sum_to_one_and_ranges_are_monotonic() {
        let sum: f32 = ExportPhase::ALL.iter().map(|p| p.weight()).sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "expected weight sum 1.0, got {sum}"
        );

        for install in [true, false] {
            let mut prev_end = 0.0f32;
            for phase in ExportPhase::ALL {
                if !install && phase == ExportPhase::Deploy {
                    assert_eq!(phase.range(false), (1.0, 1.0));
                    continue;
                }
                let (s, e) = phase.range(install);
                assert!(
                    (s - prev_end).abs() < 1e-5,
                    "phase {phase:?} (install={install}) gap: {prev_end} -> {s}"
                );
                assert!(e > s, "phase {phase:?} must have positive span");
                prev_end = e;
            }
            assert!(
                (prev_end - 1.0).abs() < 1e-5,
                "install={install} must end at 1.0, got {prev_end}"
            );
        }
    }

    #[test]
    fn opaque_flag_matches_expected_phases() {
        let opaque: Vec<ExportPhase> = ExportPhase::ALL
            .into_iter()
            .filter(ExportPhase::is_opaque)
            .collect();
        assert_eq!(
            opaque,
            vec![
                ExportPhase::Prepare,
                ExportPhase::ExtractTerrain,
                ExportPhase::DmGiAndAssets,
                ExportPhase::PackRetoc,
                ExportPhase::Deploy,
            ]
        );
    }

    #[test]
    fn reporter_throttles_intermediate_steps_and_always_emits_boundaries() {
        let events: Mutex<Vec<ExportProgressEvent>> = Mutex::new(Vec::new());
        let cb = |ev: ExportProgressEvent| events.lock().unwrap().push(ev);
        let rep = ProgressReporter::new(&cb, true);

        rep.begin_phase(ExportPhase::Terrain, 100, "start");
        for i in 1..99 {
            rep.step(ExportPhase::Terrain, i, 100, "tick");
        }
        rep.finish_phase(ExportPhase::Terrain, 100, "done");
        rep.set_waiting_for_game(true);
        rep.set_waiting_for_game(false);

        thread::sleep(Duration::from_millis(60));
        rep.step(ExportPhase::Deploy, 1, 2, "post-sleep");

        let got = events.lock().unwrap();
        assert_eq!(got.first().unwrap().phase, ExportPhase::Terrain);
        assert_eq!(got.first().unwrap().completed, 0);
        // Tight loop of 98 intermediate steps must be throttled heavily.
        let terrain_events = got
            .iter()
            .filter(|e| e.phase == ExportPhase::Terrain)
            .count();
        assert!(
            terrain_events <= 4,
            "expected throttled terrain events <= 4, got {terrain_events}"
        );
        assert!(got.iter().any(|e| e.waiting_for_game));
        assert!(
            got.iter()
                .any(|e| !e.waiting_for_game && e.phase == ExportPhase::Deploy)
        );
        assert!(
            got.iter()
                .any(|e| e.phase == ExportPhase::Terrain && e.completed == 100)
        );
        assert_eq!(got.last().unwrap().detail, "post-sleep");
    }
}
