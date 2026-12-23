---
name: similarity-rs
description: Detect duplicate and near-duplicate Rust functions and structs using AST-based similarity-rs before adding shared helpers or during god-file refactoring sweeps in Stage Studio, distinguishing real copy-paste duplication from intentional domain separation.
---

# Duplicate & Structural Similarity Sweep (`similarity-rs`)

Use `similarity-rs` before introducing new shared helpers or before splitting Stage Studio's large modules (`stage-studio-ui/src/app.rs`, `ue-asset/src/static_mesh.rs`, `acr-builder/src/pipeline.rs`, `wrcg-formats/src/p3d.rs`, `acr-builder/src/bakeddata.rs`, `acr-builder/src/datatable.rs`).

## Standard Commands

```powershell
# Workspace-wide cross-file duplicate function sweep (moderate threshold, skip tiny glue)
similarity-rs rust/crates --threshold 0.85 --cross-file --min-lines 12

# Tighter sweep inside a single crate before refactoring a god-file
similarity-rs rust/crates/ue-asset/src --threshold 0.80 --cross-file --min-lines 10
similarity-rs rust/crates/wrcg-formats/src --threshold 0.80 --cross-file --min-lines 10
similarity-rs rust/crates/acr-builder/src --threshold 0.80 --cross-file --min-lines 10

# Desktop GUI sweep (catch duplicated modal/table/badge builders in app.rs)
similarity-rs rust/stage-studio-ui/src --threshold 0.82 --cross-file --min-lines 10
```

*(If `similarity-rs` is not installed yet, install with `cargo install similarity-rs` or `cargo binstall similarity-rs`.)*

## Triage Rules: True Duplication vs. Wrong Abstraction

Every reported cluster MUST be triaged into one of three buckets before editing code:

1. **Extract (Genuine copy-paste logic sharing one invariant)**
   - Identical binary reader/writer primitives (e.g., FString / little-endian cursor helpers repeated across `ue-asset` modules, or RIFF/chunk bounds checks across `wrcg-formats`).
   - Repeated Windows temp-dir / atomic-write / profile-path resolution logic (should route through `stage-core::fs_ops` or `stage-core::steam`).
   - Repeated GPUI badge/row/modal layout code in `stage-studio-ui/src/app.rs` that varies only by label/color/callback.
2. **Keep Separate (Intentional domain separation — avoid wrong abstractions)**
   - Structurally similar parsers for *different* external binary formats (e.g., WRCG `.prm` vs `.p3d` vs UE5 `.uasset` headers) that evolve independently. Forcing them behind a generic trait creates brittle coupling.
   - Independent test fixtures in separate crates where readability matters more than DRYness.
   - Thin CLI subcommand dispatch arms (`stage-studio/src/main.rs`) with distinct argument schemas.
3. **Delete (Dead or superseded clone)**
   - Legacy fallback path or duplicated helper left behind after porting a module from Python (`_internal/wr_*.py`). Delete the unused copy outright.

## Anti-Overengineering Rule

Never merge two functions if doing so requires adding boolean mode flags, 3+ generic parameters, or cross-crate dependencies that violate the `AGENTS.md` crate DAG. Prefer small, single-purpose pure helpers inside the owning crate.
