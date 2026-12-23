use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct CrowdCandidate {
    pub representation_id: String,
    pub clothes: i32,
    pub skin: i32,
}

#[derive(Debug, Clone)]
pub struct CrowdPerson {
    pub actor_idx: usize,
    pub element_idx: usize,
    pub key: String,
    pub x: i64,
    pub y: i64,
    pub z: i64,
    pub choice: usize,
}

#[inline]
fn crowd_mix(mut value: u32) -> u32 {
    value = (value ^ (value >> 16)).wrapping_mul(0x7feb_352d);
    value = (value ^ (value >> 15)).wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

/// Exact deterministic port of `NativeSchemaMigration.cs:AssignCrowd` (`native-spatial-v1`):
/// Assigns spatially-varied `(RepresentationId, Clothes, Skin)` choices across crowd spawners
/// using a 600 cm spatial hash grid and deterministic `CrowdMix` tiebreaking.
pub fn assign_crowd_spatial(people: &mut [CrowdPerson], pool: &[CrowdCandidate]) {
    if people.is_empty() || pool.is_empty() {
        return;
    }

    // Order deterministically by (X, Y, Z, Key)
    let mut order: Vec<usize> = (0..people.len()).collect();
    order.sort_by(|&a, &b| {
        people[a]
            .x
            .cmp(&people[b].x)
            .then_with(|| people[a].y.cmp(&people[b].y))
            .then_with(|| people[a].z.cmp(&people[b].z))
            .then_with(|| people[a].key.cmp(&people[b].key))
    });

    let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut body_penalty: HashMap<&str, f64> = HashMap::new();
    let mut clothes_penalty: HashMap<i32, f64> = HashMap::new();
    let mut exact = vec![0.0f64; pool.len()];

    for idx in order {
        let px = people[idx].x;
        let py = people[idx].y;
        let pz = people[idx].z;
        let gx = (px as f64 / 600.0).floor() as i64;
        let gy = (py as f64 / 600.0).floor() as i64;

        body_penalty.clear();
        clothes_penalty.clear();
        exact.fill(0.0);

        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(neighbors) = cells.get(&(gx + dx, gy + dy)) {
                    for &n_idx in neighbors {
                        let ox = (px - people[n_idx].x) as f64;
                        let oy = (py - people[n_idx].y) as f64;
                        let oz = (pz - people[n_idx].z) as f64;
                        let d = (ox * ox + oy * oy + oz * oz).sqrt();
                        if d >= 600.0 {
                            continue;
                        }
                        let ch = people[n_idx].choice;
                        let cand = &pool[ch];
                        *body_penalty
                            .entry(cand.representation_id.as_str())
                            .or_insert(0.0) += (400.0 - d).max(0.0) * (24.0 / 400.0);
                        *clothes_penalty.entry(cand.clothes).or_insert(0.0) +=
                            (200.0 - d).max(0.0) * (8.0 / 200.0);
                        exact[ch] += (600.0 - d) * (1000.0 / 600.0);
                    }
                }
            }
        }

        let seed = crowd_mix((px as u32) ^ crowd_mix(py as u32) ^ crowd_mix(pz as u32));
        let mut best_score = f64::INFINITY;
        let mut best_choice = 0usize;

        for (choice, cand) in pool.iter().enumerate() {
            let bp = body_penalty
                .get(cand.representation_id.as_str())
                .copied()
                .unwrap_or(0.0);
            let cp = clothes_penalty.get(&cand.clothes).copied().unwrap_or(0.0);
            let jitter = (f64::from(crowd_mix(seed ^ (choice as u32))) / 4_294_967_296.0) * 0.2;
            let score = bp + cp + exact[choice] + jitter;
            if score < best_score {
                best_score = score;
                best_choice = choice;
            }
        }

        people[idx].choice = best_choice;
        cells.entry((gx, gy)).or_default().push(idx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_spectators_get_distinct_appearances() {
        let pool = vec![
            CrowdCandidate {
                representation_id: "BodyA".into(),
                clothes: 1,
                skin: 0,
            },
            CrowdCandidate {
                representation_id: "BodyB".into(),
                clothes: 2,
                skin: 1,
            },
            CrowdCandidate {
                representation_id: "BodyC".into(),
                clothes: 3,
                skin: 2,
            },
            CrowdCandidate {
                representation_id: "BodyD".into(),
                clothes: 4,
                skin: 0,
            },
        ];
        let mut people = vec![
            CrowdPerson {
                actor_idx: 0,
                element_idx: 0,
                key: "a".into(),
                x: 0,
                y: 0,
                z: 0,
                choice: 0,
            },
            CrowdPerson {
                actor_idx: 0,
                element_idx: 1,
                key: "b".into(),
                x: 80,
                y: 0,
                z: 0,
                choice: 0,
            },
            CrowdPerson {
                actor_idx: 0,
                element_idx: 2,
                key: "c".into(),
                x: 160,
                y: 0,
                z: 0,
                choice: 0,
            },
            CrowdPerson {
                actor_idx: 0,
                element_idx: 3,
                key: "d".into(),
                x: 240,
                y: 0,
                z: 0,
                choice: 0,
            },
        ];
        assign_crowd_spatial(&mut people, &pool);
        let chosen: std::collections::HashSet<usize> = people.iter().map(|p| p.choice).collect();
        assert_eq!(
            chosen.len(),
            4,
            "All 4 close spectators should get distinct bodies"
        );
    }
}
