use crate::state::StageItem;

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

#[derive(Debug)]
pub(crate) struct Variant {
    pub(crate) slug: String,
    pub(crate) reverse: bool,
    pub(crate) outcome: Outcome,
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
            });
        }
        if self.direction != Direction::Forward
            && let Some(partner) = partner
        {
            self.variants.push(Variant {
                slug: partner.into(),
                reverse: true,
                outcome: Outcome::Pending,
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

    pub(crate) fn begin(&mut self) {
        self.review();
        self.phase = Phase::Running;
    }

    pub(crate) fn update(&mut self, slug: &str, outcome: Outcome) {
        if let Some(v) = self
            .rows
            .iter_mut()
            .flat_map(|r| &mut r.variants)
            .find(|v| v.slug == slug)
        {
            v.outcome = outcome;
        }
    }

    pub(crate) fn finish(&mut self, message: &str) {
        for variant in self.rows.iter_mut().flat_map(|r| &mut r.variants) {
            if matches!(variant.outcome, Outcome::Pending | Outcome::Running) {
                variant.outcome = Outcome::Failed(message.into());
            }
        }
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
}
