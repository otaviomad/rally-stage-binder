---
name: rust-best-practices
description: Idiomatic Rust 2024 engineering standards for Stage Studio covering ownership/borrowing, type-driven state modeling, error boundaries, zero-unwrap production paths, visibility hygiene, and Win32/FFI safety.
---

# Rust Best Practices (Stage Studio — Edition 2024)

Concrete Rust 2024 coding standards for `rust/crates/*` (`stage-core`, `ue-iostore`, `ue-asset`, `wrcg-formats`, `acr-builder`, `stage-studio`) and `rust/stage-studio-ui`.

## 1. Ownership, Borrowing & Allocations

- Accept borrowed slices (`&Path`, `&str`, `&[u8]`) in parser and geometry entry points; only require owned `PathBuf` / `String` / `Vec<u8>` when storing or moving ownership into a struct or background thread.
- Use `std::io::Cursor<&[u8]>` or `&[u8]` slice cursors for binary readers (`.utoc`, `.usmap`, `.uasset`, `.prm`, `.p3d`, `.ptx`) to avoid intermediate copies.
- Pre-size buffers with `Vec::with_capacity` when headers declare element counts (guarding against untrusted/corrupted counts with sanity bounds before allocating).
- Leverage Rust 2024 ergonomics (let-chains, `#[expect(..., reason = "...")]`, RPIT lifetime capture rules) rather than fighting older borrow patterns.

## 2. Make Invalid States Unrepresentable

- Replace stringly-typed status fields and bool clusters with explicit enums:
  - Prefer `enum MaintenanceStatus { Verified, NeedsRepair, Applied, AttentionRequired, UnsupportedGame }` over raw `String` matching.
  - Replace 3+ booleans on options/configs with enums or dedicated option structs (never silence `clippy::struct_excessive_bools`).
- Distinguish coordinate spaces and units clearly in names and types: WRCG meters (`_m`), UE5 centimeters (`_cm`), and Kunos DM Y-up frames (`stage_core::coords`).
- Keep `StageBuildConfig` / `InstallsConfig` / `PackConfig` validation explicit (`validate()`) at config load boundaries.

## 3. Error Handling & Zero-Unwrap Production Paths

- **Production code**: zero `.unwrap()` (`clippy::unwrap_used = "warn"`). Propagate errors with `?` and `.with_context(|| format!(...))` naming the file path, chunk ID, or asset stem.
- **Tests**: `.unwrap()` is allowed in `#[cfg(test)]` via `rust/clippy.toml` (`allow-unwrap-in-tests = true`).
- **Library vs. Binary error design**:
  - Use `thiserror` typed error enums at library boundaries where callers programmatically match failure modes (e.g., incompatible ABI vs missing file vs corrupt checksum).
  - Use `anyhow::Result` for high-level pipeline orchestration (`acr-builder::pipeline`) and CLI/GUI shells (`stage-studio`, `stage-studio-ui`).
  - Do not keep `thiserror` in `Cargo.toml` for crates that only use `anyhow` (keep deps clean).
- Never call `std::process::exit` (disallowed in `clippy.toml`); return `ExitCode` or `Result` so `PidLock::drop` and temp cleanup execute.

## 4. Visibility, Module & Trait Hygiene

- Default to private items; use `pub(crate)` for intra-crate helpers and `pub` only for intentional crate API surfaces re-exported cleanly in `lib.rs` (`unreachable_pub = "warn"`).
- Keep `stage-studio` (CLI) and `stage-studio-ui` (GPUI) concrete—do **not** invent generic traits or dependency-injection wrappers for single-caller code.
- Reserve traits for genuine multi-caller polymorphism or external format abstractions in library crates.
- Split god-files (> 600–800 LOC, such as `app.rs`, `static_mesh.rs`, `pipeline.rs`, `p3d.rs`, `bakeddata.rs`) along natural data/phase boundaries rather than dumping unrelated helpers into one file.

## 5. Safety & Windows Platform Hygiene

- Workspace-wide `unsafe_code = "deny"`. Isolate all `unsafe` strictly to Win32 FFI (`stage-core`) and `OodleDecoder` FFI (`ue-iostore::oodle`).
- Every `unsafe` block or `unsafe impl` MUST have:
  1. A narrow `#[expect(unsafe_code, reason = "...")]` directly on the block/item.
  2. A `// SAFETY:` comment explaining the exact invariants upheld by the caller and FFI callee.
- Use `stage_core::fs_ops::{atomic_write_bytes, atomic_write_json, remove_dir_retry}` and `stage_core::real_user_profile` rather than raw `std::fs::remove_dir_all` or `std::env::home_dir` (enforced via `rust/clippy.toml`).
- Keep `println!` out of library crates (`clippy::print_stdout = "warn"`); return structured summaries/callbacks so both CLI and `stage-studio-ui` consume progress cleanly.
