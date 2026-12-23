---
name: rust-test-audit
description: Audit Rust tests in Stage Studio for test theater, weak assertions, and missing seam invariants; run targeted cargo-mutants workflows on pure leaf crates (stage-core, wrcg-formats, ue-asset, ue-iostore, acr-builder) and replace shallow tests with high-signal behavioral or round-trip tests.
---

# Rust Test Audit (Stage Studio)

Audit test suites with a strict **anti-test-theater** lens. Every test in `rust/crates/*` and `rust/stage-studio-ui` must defend a real behavioral invariant, binary format contract, or regression—not mirror the implementation or assert trivial defaults.

## Hard Guardrail

**Never weaken, delete, or loosen an existing assertion to make a failing test pass** unless the user explicitly confirms a contract change. Treat any failing existing test as a regression in the code under test.

## 5-Smell Test-Theater Rubric

| # | Smell | How to Spot It | Action |
| :--- | :--- | :--- | :--- |
| 1 | **Tautology / constant restatement** | Asserts `Default::default()` field values, enum variant counts, or re-asserts constants like `STAGE_PREFIX` / `KT_UV_SCALE` / `PHYSICS_ORDER.len()`. | `delete` |
| 2 | **Mirrored implementation** | Re-computes the exact production formula (`ue_from_wrcg_pos`, `compute_draw_distance_cm`, HISM bounds math) inside the test and compares to itself. | `replace` with independent geometric/algebraic invariant or reference oracle |
| 3 | **Change-detector on privates** | Inspects private struct fields, internal buffer capacity/layout, or exact incidental log/error wording instead of public behavior/typed outcomes. | `tighten` to public contract or `delete` |
| 4 | **Mock-only / weak postcondition** | Large fixture setup whose only assertion is `is_ok()`, `is_some()`, or `!out.is_empty()` without verifying decoded payload, SHA-256, or round-trip fidelity. | `tighten` to assert semantic postconditions |
| 5 | **Redundant fixture sprawl** | Copy-pasted binary fixtures or shallow helper tests left behind after deeper seam/round-trip tests land. | **Replace, don't layer** — delete obsolete shallow tests and consolidate shared minimal builders |

## Targeted `cargo-mutants` Workflow

Never run `cargo-mutants` blindly across `stage-studio` or `stage-studio-ui`. Target pure logic crates, touched files, or git diffs:

```powershell
# Pure leaf crates (fast, high-signal)
cargo mutants --manifest-path rust/Cargo.toml -p stage-core -f coords.rs
cargo mutants --manifest-path rust/Cargo.toml -p wrcg-formats -f route.rs
cargo mutants --manifest-path rust/Cargo.toml -p ue-asset -f properties.rs
cargo mutants --manifest-path rust/Cargo.toml -p acr-builder -f clearance.rs

# Diff-scoped mutation run against uncommitted changes
git diff HEAD > "$env:TEMP\stage-diff.patch"
cargo mutants --manifest-path rust/Cargo.toml --in-diff "$env:TEMP\stage-diff.patch"
```

Triage every **survived** mutant into exactly one bucket:
1. **Missing contract / boundary defect** — add one behavioral or property test killing the entire mutant family (e.g., sign flip, off-by-one stride, missing winding reversal).
2. **Dead or over-defensive production branch** — delete or simplify the unreachable production code instead of writing a synthetic test for it.
3. **Equivalent / non-behavioral mutant** (e.g., `Vec::with_capacity` sizing, log message wording) — mark equivalent and move on; never chase 100% mutation score with theater tests.

## Stage Studio Invariant & Property Replacement Patterns

Prefer these high-signal seam patterns (using unit tests or `proptest` where inputs are continuous/combinatorial):

- **Coordinate round-trips & orientation (`stage-core::coords`)**: `wrcg_from_ue_pos(ue_from_wrcg_pos(p, shift), shift) ≈ p`; `UeRotator::from_ue_matrix(r.to_ue_matrix())` preserves orthonormal basis; `straighten_sheared_matrix` yields `det > 0` and orthogonal columns; `flips_winding` matches `det < 0`.
- **Binary format round-trips (`ue-asset`, `ue-iostore`, `wrcg-formats`, `acr-builder`)**: serialize -> parse -> assert semantic equality for `read_unversioned_properties` / `write_unversioned_properties`, `StaticMeshAsset`, `Texture2DAsset`, `DataTableAsset`, `BakedDataUexp`, `NpyArray`, `compress_container` / `repair_bootstrap` payload SHA-256 identity.
- **Transactional involution (`acr-builder::maintenance`)**: `repair_installed` -> `rollback_repair` restores byte-identical original triplets and rejects tampered backup hashes.
- **Geometric / monotonic invariants (`acr-builder::{clearance, hism, visibility}`, `wrcg-formats::{route, groundcover}`)**: reverse route clearance mirrors forward corridor symmetrically; HISM parent `ClusterNode` bounds strictly enclose all child bounds; `edt_2d_exact` matches brute-force Euclidean distance on small grids (differential oracle).
- **Differential oracle**: compare fast/parallel/cached paths (e.g., Rayon terrain tile baker, LZ4/Zlib multi-threaded repack, HISM tree query) against a simple single-threaded reference on small deterministic inputs.

## Pragmatism Stop Rules

- Keep short, high-signal regression tests for real bugs (e.g., WinError 145 retry, malformed `.utoc` truncation, `BARRIER_CROWD` clearance corridor).
- Do **not** build test-only mock trait hierarchies or test DSLs just to unit-test thin glue.
- Focus mutation and audit effort on stateful, geometric, or binary-parsing modules (`coords`, `properties`, `static_mesh`, `bakeddata`, `hism`, `datatable`, `maintenance`, `clearance`, `pkg`, `prm`, `ptx`).

## Completion Report Format

Always end an audit with a concise findings table:

| File & Test | Smell / Mutant Bucket | Action (`keep`/`tighten`/`replace`/`delete`) | Verification |
| :--- | :--- | :--- | :--- |
