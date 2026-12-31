use crate::state::StageItem;
use acr_builder::{ExportPhase, ExportProgressEvent};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Direction {
    Forward,
    Reverse,
    Both,
}

impl Direction {
    pub(crate) const ALL: [Self; 3] = [Self::Forward, Self::Reverse, Self::Both];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Forward => "Forward",
            Self::Reverse => "Reverse",
            Self::Both => "Both",
        }
    }
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub(crate) enum Phase {
    #[default]
    Review,
    Running,
    Results,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Pending,
    Running,
    Success(String),
    Failed(String),
}

#[derive(Debug, Clone)]
pub(crate) struct VariantProgress {
    pub(crate) phase: ExportPhase,
    pub(crate) phase_label: &'static str,
    pub(crate) detail: String,
    pub(crate) completed: usize,
    pub(crate) total: usize,
    pub(crate) raw_pct: f32,
    pub(crate) target_pct: f32,
    pub(crate) displayed_pct: f32,
    pub(crate) phase_range: (f32, f32),
    pub(crate) phase_started: Instant,
    pub(crate) variant_started: Instant,
    pub(crate) last_event_at: Instant,
    pub(crate) waiting_for_game: bool,
}

impl VariantProgress {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            phase: ExportPhase::Prepare,
            phase_label: ExportPhase::Prepare.label(),
            detail: ExportPhase::Prepare.label().to_owned(),
            completed: 0,
            total: 0,
            raw_pct: 0.0,
            target_pct: 0.0,
            displayed_pct: 0.0,
            phase_range: (0.0, ExportPhase::Prepare.weight()),
            phase_started: now,
            variant_started: now,
            last_event_at: now,
            waiting_for_game: false,
        }
    }

    fn apply_event(&mut self, event: ExportProgressEvent, now: Instant) {
        if event.phase != self.phase {
            self.phase = event.phase;
            self.phase_label = event.phase.label();
            self.phase_range = event.phase_range;
            self.phase_started = now;
        }
        self.detail = event.detail;
        self.completed = event.completed;
        self.total = event.total;
        self.waiting_for_game = event.waiting_for_game;
        self.last_event_at = now;
        self.raw_pct = self.raw_pct.max(event.overall_fraction.clamp(0.0, 1.0));
        self.target_pct = self.target_pct.max(self.raw_pct);
    }

    fn tick(
        &mut self,
        now: Instant,
        dt_secs: f64,
        expected_total_secs: f64,
        reduce_motion: bool,
    ) -> bool {
        let prev_displayed = self.displayed_pct;
        if !self.waiting_for_game && !reduce_motion {
            let idle_secs = now.duration_since(self.last_event_at).as_secs_f64();
            if self.phase.is_opaque() || idle_secs > 0.5 {
                let (lo, hi) = self.phase_range;
                let span = (hi - lo).max(0.0);
                if span > 0.0 {
                    let phase_elapsed = now.duration_since(self.phase_started).as_secs_f64();
                    let expected_phase_secs = (expected_total_secs * f64::from(span)).max(1.0);
                    let trickle = f64::from(lo)
                        + f64::from(span)
                            * 0.90
                            * (1.0 - (-phase_elapsed / (expected_phase_secs * 0.65)).exp());
                    let ceiling = hi - span * 0.02;
                    let bounded = (trickle as f32).min(ceiling).clamp(0.0, 1.0);
                    self.target_pct = self.target_pct.max(bounded);
                }
            }
        }
        let next = if reduce_motion {
            self.target_pct
        } else {
            let dt = dt_secs.clamp(0.0, 1.0) as f32;
            self.displayed_pct + (self.target_pct - self.displayed_pct) * (1.0 - (-dt / 0.14).exp())
        };
        self.displayed_pct = next.max(self.displayed_pct).clamp(0.0, 1.0);
        (self.displayed_pct - prev_displayed).abs() > 1e-4
    }
}

/// Pure-Rust calibrated ETA estimator using length-scaled priors, raw progress rate blending,
/// cross-track EWMA scaling, and Reverse-after-Forward seeding.
#[derive(Debug, Clone)]
pub(crate) struct EtaEstimator {
    session_scale: f64,
    completed_count: usize,
    last_forward: Option<(String, f64)>,
    smoothed_variant_secs: Option<f64>,
    smoothed_total_secs: Option<f64>,
}

impl Default for EtaEstimator {
    fn default() -> Self {
        Self {
            session_scale: 1.0,
            completed_count: 0,
            last_forward: None,
            smoothed_variant_secs: None,
            smoothed_total_secs: None,
        }
    }
}

impl EtaEstimator {
    pub(crate) fn baseline_secs(length_km: Option<f64>) -> f64 {
        match length_km {
            Some(km) if km.is_finite() => (10.0 + 11.0 * km.clamp(1.0, 40.0)).max(20.0),
            _ => 90.0,
        }
    }

    pub(crate) fn prior_secs(&self, row_key: &str, reverse: bool, length_km: Option<f64>) -> f64 {
        if reverse
            && let Some((last_key, forward_secs)) = &self.last_forward
            && last_key == row_key
        {
            return (*forward_secs * 0.92).max(1.0);
        }
        Self::baseline_secs(length_km) * self.session_scale
    }

    pub(crate) fn on_job_begin(&mut self) {
        self.last_forward = None;
        self.smoothed_variant_secs = None;
        self.smoothed_total_secs = None;
    }

    pub(crate) fn on_variant_started(&mut self) {
        self.smoothed_variant_secs = None;
        self.smoothed_total_secs = None;
    }

    pub(crate) fn record_success(
        &mut self,
        row_key: &str,
        reverse: bool,
        length_km: Option<f64>,
        actual_secs: f64,
    ) {
        if !actual_secs.is_finite() || actual_secs <= 0.5 {
            return;
        }
        let ratio = (actual_secs / Self::baseline_secs(length_km)).clamp(0.35, 3.0);
        self.session_scale = if self.completed_count == 0 {
            ratio
        } else {
            (self.session_scale * 0.6 + ratio * 0.4).clamp(0.35, 3.0)
        };
        self.completed_count += 1;
        if !reverse {
            self.last_forward = Some((row_key.to_owned(), actual_secs));
        }
    }

    pub(crate) fn raw_variant_eta(
        &self,
        row_key: &str,
        reverse: bool,
        length_km: Option<f64>,
        elapsed_secs: f64,
        raw_pct: f32,
        waiting_for_game: bool,
    ) -> Option<f64> {
        if waiting_for_game || elapsed_secs < 4.0 || raw_pct < 0.05 {
            return None;
        }
        let prior = self.prior_secs(row_key, reverse, length_km);
        let pct = f64::from(raw_pct.max(0.05));
        let rate_est = elapsed_secs / pct;
        let alpha = ((pct - 0.05) / 0.45).clamp(0.0, 1.0);
        let est_total = (1.0 - alpha) * prior + alpha * rate_est;
        Some((est_total - elapsed_secs).max(1.0))
    }

    pub(crate) fn update(
        &mut self,
        raw_variant_secs: Option<f64>,
        queued_baseline_sum: f64,
    ) -> bool {
        let prev_v = self.smoothed_variant_secs.map(format_eta);
        let prev_t = self.smoothed_total_secs.map(format_eta);
        if let Some(raw_v) = raw_variant_secs {
            let v = self
                .smoothed_variant_secs
                .map_or(raw_v, |prev| prev + (raw_v - prev) * 0.15);
            let raw_t = raw_v + queued_baseline_sum * self.session_scale;
            let t = self
                .smoothed_total_secs
                .map_or(raw_t, |prev| prev + (raw_t - prev) * 0.15);
            self.smoothed_variant_secs = Some(v);
            self.smoothed_total_secs = Some(t);
        } else {
            self.smoothed_variant_secs = None;
            self.smoothed_total_secs = None;
        }
        prev_v != self.smoothed_variant_secs.map(format_eta)
            || prev_t != self.smoothed_total_secs.map(format_eta)
    }

    pub(crate) fn formatted_variant_eta(&self) -> Option<String> {
        self.smoothed_variant_secs.map(format_eta)
    }

    pub(crate) fn formatted_total_eta(&self) -> Option<String> {
        self.smoothed_total_secs.map(format_eta)
    }
}

pub(crate) fn format_eta(secs: f64) -> String {
    let clamped = secs.max(1.0);
    let rounded = if clamped > 30.0 {
        ((clamped / 5.0).round() * 5.0) as u64
    } else {
        clamped.round().max(1.0) as u64
    };
    if rounded >= 3600 {
        format!(
            "~{}:{:02}:{:02}",
            rounded / 3600,
            (rounded / 60) % 60,
            rounded % 60
        )
    } else {
        format!("~{:02}:{:02}", rounded / 60, rounded % 60)
    }
}

#[derive(Debug)]
pub(crate) struct Variant {
    pub(crate) slug: String,
    pub(crate) reverse: bool,
    pub(crate) outcome: Outcome,
    pub(crate) length_km: Option<f64>,
    pub(crate) progress: Option<VariantProgress>,
}

#[derive(Debug)]
pub(crate) struct Row {
    pub(crate) key: String,
    pub(crate) title: String,
    pub(crate) ss: String,
    pub(crate) fia: String,
    pub(crate) direction: Direction,
    pub(crate) paired: bool,
    pub(crate) variants: Vec<Variant>,
}

impl Row {
    pub(crate) fn new(stage: &StageItem, direction: Direction) -> Self {
        let mut row = Self {
            key: stage.base_key.clone(),
            title: stage.display_name.clone(),
            ss: stage.ss_code.clone(),
            fia: stage.fia_code.clone(),
            direction,
            paired: stage.partner_slug.is_some(),
            variants: Vec::with_capacity(2),
        };
        row.choose(direction, stage.partner_slug.as_deref());
        row
    }

    fn choose(&mut self, direction: Direction, partner: Option<&str>) {
        self.variants.clear();
        self.direction = if partner.is_none() {
            Direction::Forward
        } else {
            direction
        };
        if self.direction != Direction::Reverse {
            self.variants.push(Variant {
                slug: self.key.clone(),
                reverse: false,
                outcome: Outcome::Pending,
                length_km: None,
                progress: None,
            });
        }
        if self.direction != Direction::Forward
            && let Some(partner) = partner
        {
            self.variants.push(Variant {
                slug: partner.into(),
                reverse: true,
                outcome: Outcome::Pending,
                length_km: None,
                progress: None,
            });
        }
    }

    fn outstanding(&self) -> impl Iterator<Item = &Variant> {
        self.variants
            .iter()
            .filter(|v| !matches!(v.outcome, Outcome::Success(_)))
    }

    fn remaining_direction(&self) -> Option<Direction> {
        let mut variants = self.outstanding();
        let first = variants.next()?;
        Some(if variants.next().is_some() {
            Direction::Both
        } else if first.reverse {
            Direction::Reverse
        } else {
            Direction::Forward
        })
    }
}

#[derive(Default)]
pub(crate) struct Queue {
    pub(crate) phase: Phase,
    pub(crate) single: bool,
    pub(crate) install: bool,
    rows: Vec<Row>,
    eta: EtaEstimator,
}

impl Queue {
    pub(crate) fn rows(&self) -> &[Row] {
        &self.rows
    }

    pub(crate) fn len(&self) -> usize {
        if self.single && self.phase == Phase::Review {
            return 0;
        }
        self.rows
            .iter()
            .filter(|row| row.remaining_direction().is_some())
            .count()
    }

    pub(crate) fn direction(&self, key: &str) -> Option<Direction> {
        self.rows
            .iter()
            .find(|r| r.key == key)?
            .remaining_direction()
    }

    pub(crate) fn contains(&self, key: &str) -> bool {
        !(self.single && self.phase == Phase::Review) && self.direction(key).is_some()
    }

    pub(crate) fn variants(&self) -> impl Iterator<Item = &Variant> {
        self.rows.iter().flat_map(|r| &r.variants)
    }

    pub(crate) fn total(&self) -> usize {
        self.variants().count()
    }

    pub(crate) fn failed(&self) -> usize {
        self.variants()
            .filter(|v| matches!(v.outcome, Outcome::Failed(_)))
            .count()
    }

    pub(crate) fn completed(&self) -> usize {
        self.variants()
            .filter(|v| matches!(v.outcome, Outcome::Success(_) | Outcome::Failed(_)))
            .count()
    }

    pub(crate) fn set_direction(&mut self, stage: &StageItem, direction: Direction) {
        self.review();
        if let Some(row) = self.rows.iter_mut().find(|r| r.key == stage.base_key) {
            row.choose(direction, stage.partner_slug.as_deref());
        }
    }

    pub(crate) fn toggle(&mut self, stage: &StageItem, direction: Direction) {
        self.review();
        if let Some(index) = self.rows.iter().position(|row| row.key == stage.base_key) {
            self.rows.remove(index);
        } else {
            if self.rows.is_empty() {
                self.install = true;
            }
            self.rows.push(Row::new(stage, direction));
        }
    }

    pub(crate) fn single(&mut self, row: Row) {
        self.rows.clear();
        self.rows.push(row);
        self.install = true;
        self.single = true;
        self.phase = Phase::Review;
    }

    pub(crate) fn dismiss(&mut self) {
        if self.phase == Phase::Review && self.single {
            *self = Self::default();
        } else if self.phase == Phase::Results {
            self.review();
        }
    }

    // Keep the entire submitted batch on screen until results are acknowledged.
    // Only then remove successes, without re-adding the other direction of a pair.
    pub(crate) fn review(&mut self) {
        if self.phase != Phase::Results {
            return;
        }
        self.rows.retain_mut(|row| {
            let Some(direction) = row.remaining_direction() else {
                return false;
            };
            row.direction = direction;
            row.variants.retain_mut(|v| {
                if matches!(v.outcome, Outcome::Success(_)) {
                    return false;
                }
                v.outcome = Outcome::Pending;
                true
            });
            true
        });
        self.phase = Phase::Review;
        self.single = false;
    }

    pub(crate) fn set_variant_length(&mut self, slug: &str, length_km: Option<f64>) {
        if let Some(v) = self
            .rows
            .iter_mut()
            .flat_map(|r| &mut r.variants)
            .find(|v| v.slug == slug)
        {
            v.length_km = length_km;
        }
    }

    pub(crate) fn overall_progress(&self) -> f32 {
        let mut total_weight = 0.0f64;
        let mut done_weight = 0.0f64;
        for variant in self.variants() {
            let weight = EtaEstimator::baseline_secs(variant.length_km);
            total_weight += weight;
            match variant.outcome {
                Outcome::Success(_) | Outcome::Failed(_) => done_weight += weight,
                Outcome::Running => {
                    let pct = variant
                        .progress
                        .as_ref()
                        .map_or(0.0, |p| f64::from(p.displayed_pct.clamp(0.0, 1.0)));
                    done_weight += weight * pct;
                }
                Outcome::Pending => {}
            }
        }
        if total_weight <= 0.0 {
            return 0.0;
        }
        (done_weight / total_weight).clamp(0.0, 1.0) as f32
    }

    pub(crate) fn is_waiting_for_game(&self) -> bool {
        self.variants().any(|v| {
            matches!(v.outcome, Outcome::Running)
                && v.progress.as_ref().is_some_and(|p| p.waiting_for_game)
        })
    }

    pub(crate) fn formatted_variant_eta(&self) -> Option<String> {
        self.eta.formatted_variant_eta()
    }

    pub(crate) fn formatted_total_eta(&self) -> Option<String> {
        self.eta.formatted_total_eta()
    }

    pub(crate) fn begin(&mut self) {
        self.review();
        self.phase = Phase::Running;
        self.eta.on_job_begin();
    }

    pub(crate) fn update(&mut self, slug: &str, outcome: Outcome) {
        self.update_at(slug, outcome, Instant::now());
    }

    pub(crate) fn update_at(&mut self, slug: &str, outcome: Outcome, now: Instant) {
        let mut finished_record = None;
        let mut started_variant = false;
        for row in &mut self.rows {
            if let Some(v) = row.variants.iter_mut().find(|v| v.slug == slug) {
                match &outcome {
                    Outcome::Running => {
                        v.progress = Some(VariantProgress::new(now));
                        started_variant = true;
                    }
                    Outcome::Success(_) => {
                        if let Some(p) = v.progress.take() {
                            let actual = now.duration_since(p.variant_started).as_secs_f64();
                            finished_record =
                                Some((row.key.clone(), v.reverse, v.length_km, actual));
                        }
                    }
                    Outcome::Failed(_) | Outcome::Pending => {
                        v.progress = None;
                    }
                }
                v.outcome = outcome;
                break;
            }
        }
        if started_variant {
            self.eta.on_variant_started();
        }
        if let Some((row_key, reverse, length_km, actual)) = finished_record {
            self.eta
                .record_success(&row_key, reverse, length_km, actual);
        }
    }

    pub(crate) fn apply_progress(&mut self, slug: &str, event: ExportProgressEvent, now: Instant) {
        for row in &mut self.rows {
            if let Some(v) = row.variants.iter_mut().find(|v| v.slug == slug) {
                let progress = v.progress.get_or_insert_with(|| VariantProgress::new(now));
                progress.apply_event(event, now);
                break;
            }
        }
    }

    pub(crate) fn tick_progress(
        &mut self,
        now: Instant,
        dt_secs: f64,
        reduce_motion: bool,
    ) -> bool {
        let queued_baseline_sum: f64 = self
            .variants()
            .filter(|v| matches!(v.outcome, Outcome::Pending))
            .map(|v| EtaEstimator::baseline_secs(v.length_km))
            .sum();
        let mut bar_changed = false;
        let mut raw_variant_eta = None;
        let mut found_running = false;
        for row in &mut self.rows {
            for v in &mut row.variants {
                if !matches!(v.outcome, Outcome::Running) {
                    continue;
                }
                let expected = self.eta.prior_secs(&row.key, v.reverse, v.length_km);
                if let Some(p) = &mut v.progress {
                    found_running = true;
                    bar_changed |= p.tick(now, dt_secs, expected, reduce_motion);
                    let elapsed = now.duration_since(p.variant_started).as_secs_f64();
                    raw_variant_eta = self.eta.raw_variant_eta(
                        &row.key,
                        v.reverse,
                        v.length_km,
                        elapsed,
                        p.raw_pct,
                        p.waiting_for_game,
                    );
                }
            }
        }
        let eta_changed = if found_running {
            self.eta.update(raw_variant_eta, queued_baseline_sum)
        } else {
            self.eta.update(None, 0.0)
        };
        bar_changed || eta_changed
    }

    pub(crate) fn finish(&mut self, message: &str) {
        for variant in self.rows.iter_mut().flat_map(|r| &mut r.variants) {
            if matches!(variant.outcome, Outcome::Pending | Outcome::Running) {
                variant.outcome = Outcome::Failed(message.into());
            }
            variant.progress = None;
        }
        self.eta.update(None, 0.0);
        self.phase = Phase::Results;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> Row {
        let mut row = Row {
            key: "es_ss1".into(),
            title: "Riudecanyes".into(),
            ss: "SS 01".into(),
            fia: "ESP".into(),
            paired: true,
            direction: Direction::Forward,
            variants: vec![],
        };
        row.choose(Direction::Both, Some("es_ss1r"));
        row
    }

    #[test]
    fn retry_after_background_export_skips_completed_direction() {
        let mut queue = Queue::default();
        queue.single(pair());
        queue.install = false;
        queue.begin();
        queue.update("es_ss1", Outcome::Success("Built".into()));
        queue.update("es_ss1r", Outcome::Running);
        queue.dismiss();
        assert_eq!((queue.completed(), queue.total()), (1, 2));
        queue.finish("worker disconnected");
        assert_eq!(queue.failed(), 1);
        assert_eq!(queue.direction("es_ss1"), Some(Direction::Reverse));
        queue.begin();
        assert!(!queue.install, "retry must not install a build-only export");
        assert_eq!(
            queue
                .variants()
                .map(|v| v.slug.as_str())
                .collect::<Vec<_>>(),
            ["es_ss1r"]
        );
        queue.update("es_ss1r", Outcome::Success("Built".into()));
        queue.finish("done");
        queue.dismiss();
        assert_eq!(queue.len(), 0);
        queue.single(pair());
        assert!(
            queue.install,
            "a new conversion should not inherit build-only mode"
        );
    }

    #[test]
    fn cancel_single_review_does_not_create_a_batch() {
        let mut queue = Queue::default();
        queue.single(pair());
        assert_eq!(queue.len(), 0);
        assert!(!queue.contains("es_ss1"));
        assert_eq!(queue.total(), 2);
        queue.dismiss();
        assert_eq!(queue.direction("es_ss1"), None);
        let mut row = pair();
        row.choose(Direction::Both, None);
        assert_eq!(row.remaining_direction(), Some(Direction::Forward));
    }

    fn make_progress_event(
        phase: ExportPhase,
        fraction: f32,
        waiting: bool,
    ) -> ExportProgressEvent {
        ExportProgressEvent {
            phase,
            completed: 1,
            total: 2,
            overall_fraction: fraction,
            phase_range: phase.range(true),
            detail: phase.label().to_owned(),
            waiting_for_game: waiting,
        }
    }

    #[test]
    fn eta_estimator_scales_prior_blends_rate_and_seeds_reverse() {
        assert!((EtaEstimator::baseline_secs(None) - 90.0).abs() < 1e-9);
        assert!((EtaEstimator::baseline_secs(Some(0.2)) - 21.0).abs() < 1e-9);
        assert!((EtaEstimator::baseline_secs(Some(10.0)) - 120.0).abs() < 1e-9);
        assert!((EtaEstimator::baseline_secs(Some(60.0)) - 450.0).abs() < 1e-9);

        let mut est = EtaEstimator::default();
        // Before 4 s or 5% raw progress, ETA must stay hidden ("estimating...").
        assert_eq!(
            est.raw_variant_eta("es_ss1", false, Some(10.0), 3.9, 0.20, false),
            None
        );
        assert_eq!(
            est.raw_variant_eta("es_ss1", false, Some(10.0), 10.0, 0.04, false),
            None
        );
        // Paused while waiting for ACR to exit.
        assert_eq!(
            est.raw_variant_eta("es_ss1", false, Some(10.0), 30.0, 0.50, true),
            None
        );

        // At 5% raw_pct, alpha = 0 so est_total equals the 120 s prior -> 115 s left.
        let early = est
            .raw_variant_eta("es_ss1", false, Some(10.0), 5.0, 0.05, false)
            .unwrap();
        assert!((early - 115.0).abs() < 1e-6);

        // At 50% raw_pct, alpha = 1 so est_total equals elapsed / 0.50 -> 40 s left.
        let mid = est
            .raw_variant_eta("es_ss1", false, Some(10.0), 40.0, 0.50, false)
            .unwrap();
        assert!((mid - 40.0).abs() < 1e-6);

        // Cross-track calibration scales future priors, clamped to [0.35, 3.0].
        est.record_success("es_ss1", false, Some(10.0), 60.0); // ratio = 0.5
        assert!((est.prior_secs("fr_ss1", false, Some(10.0)) - 60.0).abs() < 1e-6);
        // Reverse immediately following Forward of the same stage uses 0.92x Forward actual.
        assert!((est.prior_secs("es_ss1", true, Some(10.0)) - 55.2).abs() < 1e-6);
        // Very fast outliers clamp at 0.35.
        let mut clamped = EtaEstimator::default();
        clamped.record_success("es_ss1", false, Some(10.0), 5.0);
        assert!((clamped.prior_secs("fr_ss1", false, Some(10.0)) - 42.0).abs() < 1e-6);

        assert_eq!(format_eta(12.4), "~00:12");
        assert_eq!(format_eta(83.0), "~01:25");
        assert_eq!(format_eta(3662.0), "~1:01:00");
    }

    #[test]
    fn continuous_overall_progress_weights_by_stage_length_and_stays_monotonic() {
        use std::time::Duration;

        let mut single = Queue::default();
        let mut one_row = pair();
        one_row.choose(Direction::Forward, None);
        single.single(one_row);
        single.set_variant_length("es_ss1", Some(10.0));
        let t0 = Instant::now();
        single.begin();
        assert!((single.overall_progress() - 0.0).abs() < 1e-6);
        single.update_at("es_ss1", Outcome::Running, t0);
        single.apply_progress(
            "es_ss1",
            make_progress_event(ExportPhase::Terrain, 0.40, false),
            t0,
        );
        // Reduce-motion snaps immediately without trickle.
        single.tick_progress(t0 + Duration::from_secs(5), 0.04, true);
        assert!((single.overall_progress() - 0.40).abs() < 1e-5);

        // Multi-variant queue: 5 km (65 s) + 25 km (285 s) -> total 350 s.
        let mut multi = Queue::default();
        multi.single(pair());
        multi.set_variant_length("es_ss1", Some(5.0));
        multi.set_variant_length("es_ss1r", Some(25.0));
        multi.begin();
        multi.update_at("es_ss1", Outcome::Running, t0);
        multi.update_at(
            "es_ss1",
            Outcome::Success("ok".into()),
            t0 + Duration::from_secs(30),
        );
        assert!((multi.overall_progress() - (65.0 / 350.0)).abs() < 1e-5);
        multi.update_at("es_ss1r", Outcome::Running, t0 + Duration::from_secs(30));
        multi.apply_progress(
            "es_ss1r",
            make_progress_event(ExportPhase::Terrain, 0.50, false),
            t0 + Duration::from_secs(31),
        );
        multi.tick_progress(t0 + Duration::from_secs(35), 0.04, true);
        let expected = (65.0 + 285.0 * 0.50) / 350.0;
        assert!((multi.overall_progress() - expected as f32).abs() < 1e-5);

        // Opaque phase trickle advances monotonically while staying strictly below phase hi.
        let mut trickled = Queue::default();
        let mut t_row = pair();
        t_row.choose(Direction::Forward, None);
        trickled.single(t_row);
        trickled.set_variant_length("es_ss1", Some(10.0));
        trickled.begin();
        trickled.update_at("es_ss1", Outcome::Running, t0);
        let (lo, hi) = ExportPhase::PackRetoc.range(true);
        trickled.apply_progress(
            "es_ss1",
            make_progress_event(ExportPhase::PackRetoc, lo, false),
            t0,
        );
        trickled.tick_progress(t0 + Duration::from_secs(120), 0.5, false);
        let pct = trickled.overall_progress();
        assert!(pct > lo && pct < hi);
    }
}
