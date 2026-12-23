---
name: rust-build-perf
description: Measure-first Rust build-time, binary/monomorphization, dependency hygiene, and runtime CPU profiling playbook for Stage Studio (rust/Cargo.toml and standalone rust/stage-studio-ui/Cargo.toml on Windows GNU).
---

# Rust Build & Runtime Performance (Stage Studio)

## Measure-First Rule

**Never add caches, Cargo profile hacks, feature changes, or module splits without a recorded baseline number.** Every optimization starts with an exact command + measurement and ends by re-running the exact same command.

## Build & Dependency Diagnostics

Run from the repository root (`StageExporter-Portable`):

```powershell
# 1. Critical-path compile timings (writes rust/target/cargo-timings/cargo-timing.html)
cargo build --manifest-path rust/Cargo.toml --workspace --offline --timings
cargo test --manifest-path rust/Cargo.toml --no-run --workspace --offline --timings

# 2. Generic monomorphization & LLVM-IR hotspots (if cargo-llvm-lines is installed)
cargo llvm-lines --manifest-path rust/Cargo.toml -p acr-builder --offline | Select-Object -First 40
cargo llvm-lines --manifest-path rust/Cargo.toml -p ue-asset --offline | Select-Object -First 40

# 3. Module dependency graph & cycles (if cargo-modules is installed)
cargo modules dependencies --manifest-path rust/Cargo.toml --package acr-builder --no-externs

# 4. Unused dependencies (if cargo-machete is installed)
cargo machete rust
```

For the standalone `gpui-kit` desktop app (`rust/stage-studio-ui`), always set a space-free target dir (GNU `windres` splits paths containing spaces):

```powershell
$env:CARGO_TARGET_DIR = "$env:TEMP\stage-studio-ui-target"
cargo build --manifest-path rust/stage-studio-ui/Cargo.toml --offline --timings
```

## Pragmatic Build-Speed Knobs

- **Dev profile tiering (`rust/Cargo.toml`)**:
  - Keep `[profile.dev]` at `opt-level = 0`, `debug = "line-tables-only"` for fast workspace relinks.
  - Keep `[profile.dev.package."*"]` at `opt-level = 3` so third-party codecs/math (`flate2`, `ruzstd`, `nalgebra`, `rayon`, `serde_json`) run fast during tests.
  - Keep compute-heavy leaf crates (`wrcg-formats`, `ue-iostore`) at `opt-level = 2` when dev pipeline runs or tests decode large archives.
- **Pure leaf-crate loop**: iterate on `stage-core`, `wrcg-formats`, and `ue-asset` directly (`cargo test --manifest-path rust/Cargo.toml -p stage-core -p wrcg-formats -p ue-asset --offline`) for sub-second feedback without relinking `acr-builder` or `stage-studio-ui`.
- **Keep `stage-studio-ui` decoupled**: never merge `gpui-kit` into `rust/Cargo.toml` workspace members—its D3D/HLSL/GPUI dependency tree would slow every core crate check.
- **Feature & dep hygiene**: audit unused crate deps (e.g., `image`, `rstar`, `thiserror`, `regex`, `sha2`, `bytemuck`, `memmap2`, `png` where unused) and prefer `default-features = false` + explicit minimal features (`image = { default-features = false, features = ["png"] }`).
- **Monomorphization control**: outline large generic helper bodies into non-generic inner functions taking `&[u8]` / `&mut dyn Write`, and `Box` cold/large enum variants (`PropertyValue`, `P3dPhysShapeKind`) if stack size or LLVM IR bloats.

## Runtime CPU Profiling & Microbenchmarks

Always profile optimized builds with line symbols (`opt-level >= 2`, `debug = "line-tables-only"` or `debug = true`), never unoptimized debug builds:

```powershell
# Profiling build (override strip & debug temporarily or use a dedicated profile)
cargo build --manifest-path rust/Cargo.toml --release --offline
# On Windows: profile with Windows Performance Recorder (wpr) / Superluminal / Tracy,
# or samply where supported:
# samply record -- rust/target/release/stage-studio.exe export <slug>
```

- For microbenchmarks (`criterion` / `divan`), wrap inputs and outputs in `std::hint::black_box`, benchmark realistic stage data sizes (e.g., 2k×2k terrain tiles, multi-MB `.utoc` blocks, 10k+ HISM instances), and check per-iteration allocations on hot loops.

## Hot-Loop & Frame-Churn Anti-Patterns in Stage Studio

Watch for these stack-specific bottlenecks:
- **Pipeline / Binary Parsers (`wrcg-formats`, `ue-asset`, `acr-builder`)**:
  - Per-vertex or per-triangle `Vec` / `String` allocations inside inner mesh, collision (`bakeddata.rs`), or `.uexp` property loops instead of pre-sized `Vec::with_capacity` or slice borrows.
  - Unbuffered `File::read` / `File::write` loops instead of `BufReader` / `BufWriter` or contiguous byte buffers.
  - Cloning large `Usmap`, `NameMap`, `P3dModel`, or `PlmScene` structures across Rayon worker closures instead of sharing `&T` / `Arc<T>`.
  - Oversubscribing Rayon terrain workers past `WorkerBudget::terrain_workers`, causing paging thrash.
- **Desktop GUI (`stage-studio-ui` / `gpui-kit`)**:
  - Blocking the GPUI main thread on filesystem scans (`installed_stage_states`, `StageBuildConfig::load_all`), IoStore inspection, or export/maintenance jobs instead of dispatching to `jobs.rs`.
  - Cloning full `StudioCatalog` / stage vectors or re-sorting/re-filtering on every timer tick (`elapsed` footer tick) when only the progress/timer state changed.
  - Appending unbounded log lines into a single re-rendered string on every frame instead of throttling or capping rendered console lines.

## Pragmatism Stop Rule & Reporting Format

Stop once the bottleneck moves off the critical path or meets the interactive/export target. Report every change in this exact format:

1. **Baseline**: `<exact command>` -> `<measured number>`
2. **Root cause**: `<crate/function/dependency responsible>`
3. **Minimal change**: `<focused edit>`
4. **After**: `<same exact command>` -> `<measured number>` (`<delta>`)
