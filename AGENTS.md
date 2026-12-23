# AGENTS.md — Stage Studio Rust Engineering Guardrails

Single source of truth for agents and engineers working on the Rust rewrite of **Stage Studio** (WRC Generations -> Assetto Corsa Rally native stage exporter). Consult [`CONTEXT.md`](CONTEXT.md) for canonical domain terminology and [`docs/adr/0000-template.md`](docs/adr/0000-template.md) for architecture decisions.

## Workspace Overview

- **Core workspace**: [`rust/Cargo.toml`](rust/Cargo.toml) — 6 crates, **Rust edition 2024**, tested on `rustc 1.99.0` (`x86_64-pc-windows-gnu`).
- **Desktop GUI (standalone workspace)**: [`rust/stage-studio-ui/Cargo.toml`](rust/stage-studio-ui/Cargo.toml) — `gpui-kit = "=0.8.1"` (`gpui-pre =0.3.10`), uses `tools/fxc-shim.exe` (`GPUI_FXC_PATH`) for HLSL shaders without Visual Studio. Must use a space-free `CARGO_TARGET_DIR` (GNU `windres` splits unquoted spaces in `OUT_DIR`).
- **Windows GNU linker note**: Running `cargo test` / `cargo build` links via mingw64 `gcc`/ld; in sandboxed agent environments, linking binaries requires `BypassSandbox: true` while `cargo check`, `cargo clippy`, and `cargo fmt` run fine sandboxed.

## Crate DAG & Layering Rules

All dependency edges flow strictly downward. Lateral coupling between sibling format crates is forbidden.

```text
  stage-studio (CLI bin)         stage-studio-ui (standalone gpui-kit bin)
          \                                     /
           +------------+   +------------------+
                        v   v
               acr-builder (lib: pipeline, bakeddata, hism, datatable,
                            terrain, clearance, cameras, visibility, maintenance)
               /          |          |           \
              v           v          v            v
        ue-iostore    ue-asset   wrcg-formats   (stage-core)
              \           |          /
               +----------+---------+
                          v
                 stage-core (lib: config, coords, fs_ops, memory, places, steam)
```

- **`stage-core`**: Pure domain foundation (config, coordinate transforms, memory/worker budgeting, place metadata) plus the *only* Win32 OS wrappers (`windows-sys`). Zero UE5, WRCG, or GUI dependencies.
- **`ue-iostore`**, **`ue-asset`**, **`wrcg-formats`**: Independent format/engine leaf crates depending **only** on `stage-core`. Never couple them to each other or to `acr-builder`.
- **`acr-builder`**: End-to-end cooking, collision, HISM, terrain, menu-table merge, and journaled maintenance logic. Zero CLI arg parsing or GPUI code.
- **`stage-studio`** & **`stage-studio-ui`**: Thin presentation shells (CLI returning `ExitCode`; GPUI desktop app dispatching background jobs). Business logic belongs in library crates.
- **Programmatic boundaries (`rust/clippy.toml` & `rust/stage-studio-ui/clippy.toml`)**:
  - `std::process::exit` is disallowed — return `ExitCode` / `Result` so `PidLock::drop` and temp cleanup run.
  - `std::fs::remove_dir_all` is disallowed — use `stage_core::fs_ops::remove_dir_retry` for Windows lock retries (WinError 5/32/33/145).
  - `std::env::home_dir` is disallowed — use `stage_core::real_user_profile` for Steam ACR `Saved/Paks` resolution.

## Anti-Mud & Anti-Suppression

- Workspace lints enforce `unsafe_code = "deny"`, `clippy::all = "deny"`, `clippy::pedantic = "warn"`, `clippy::unwrap_used = "warn"`, `clippy::dbg_macro = "deny"`, `clippy::print_stdout = "warn"`.
- **No suppression spraying**: Never silence Clippy by adding `#[allow(dead_code)]`, `#[expect(clippy::too_many_lines)]`, `#[expect(clippy::too_many_arguments)]`, or `#[expect(clippy::struct_excessive_bools)]`. Delete dead code, split long functions along data boundaries, bundle argument clusters into structs, and replace bool clusters with enums.
- **Unsafe isolation**: Keep `unsafe` restricted to Win32 FFI (`stage-core`) and `OodleDecoder` FFI (`ue-iostore::oodle`), always paired with a narrow `#[expect(unsafe_code, reason = "...")]` and a `// SAFETY:` comment. Any other lint suppression requires explicit human sign-off and a concrete `reason = "..."`.

## Testing Discipline (Anti-Test-Theater)

- Treat any failing existing test as a regression in your change; never weaken, delete, or loosen an assertion to make failures pass unless the user confirms a contract change.
- Test behavioral invariants and boundary contracts at module seams: WRCG <-> UE5 <-> DM coordinate round-trips, binary parser/serializer round-trips (`.utoc`, `.usmap`, `.uasset`, `.prm`, `.p3d`, `.ptx`, `BakedDataUexp`), repair journal SHA-256 rollback, route clearance geometry, and differential checks against reference formulas.
- Reject test theater: no `Default::default()` tautologies, constant restatements, tests mirroring the production formula, mock-only `is_ok()` checks, or assertions coupled to private fields.
- **Replace, don't layer**: When extracting pure logic or deepening seam tests, delete obsolete shallow tests instead of stacking redundant suites on top.

## Pragmatism & Anti-Overengineering

- Every abstraction, helper, or fix must earn its keep in readability, correctness, or measured build/runtime performance.
- Accept reasonable, documented trade-offs instead of spending hundreds of lines chasing an edge case of an edge case.
- Use concrete types and direct control flow in binary crates (`stage-studio`, `stage-studio-ui`); reserve generic traits for real multi-caller seams in library crates.

## Project Skills

Reusable workflow skills live in `.agents/skills/` and are mirrored in `.claude/skills/`:

- [`rust-test-audit`](.agents/skills/rust-test-audit/SKILL.md) — 5-smell test-theater rubric, targeted `cargo-mutants` triage, and invariant/round-trip test patterns.
- [`rust-build-perf`](.agents/skills/rust-build-perf/SKILL.md) — measure-first build timing, LLVM-IR monomorphization, unused deps, and CPU profiling.
- [`rust-best-practices`](.agents/skills/rust-best-practices/SKILL.md) — idiomatic Rust 2024 ownership, enums/newtypes, error boundaries, and visibility hygiene.
- [`rust-review`](.agents/skills/rust-review/SKILL.md) — prioritized code review rubric (`Must-Fix` / `Should-Fix` / `Note`) with an anti-BS standard.
- [`similarity-rs`](.agents/skills/similarity-rs/SKILL.md) — AST-based duplicate detection before writing helpers or refactoring god-files.

## Fast Feedback Commands

```powershell
# Core workspace (run from repo root)
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo check --manifest-path rust/Cargo.toml --workspace --all-targets --offline
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets --offline -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --offline

# Sub-second pure leaf-crate test loop
cargo test --manifest-path rust/Cargo.toml -p stage-core -p wrcg-formats -p ue-asset --offline

# Standalone desktop GUI (requires space-free CARGO_TARGET_DIR for GNU windres)
$env:CARGO_TARGET_DIR = "$env:TEMP\stage-studio-ui-target"
cargo check --manifest-path rust/stage-studio-ui/Cargo.toml --all-targets --offline
cargo test --manifest-path rust/stage-studio-ui/Cargo.toml --offline
```
