---
name: rust-review
description: Prioritized Rust code review rubric (Must-Fix, Should-Fix, Note) for Stage Studio changes, verifying claims against compiler/Clippy/tests and enforcing an explicit Anti-BS / Anti-Bone-Picking standard.
---

# Rust Code Review Rubric (Stage Studio)

Review changes in `rust/crates/*` and `rust/stage-studio-ui` with rigor, verifiable evidence, and strict pragmatism.

## Mandatory Verification Before Reviewing

Never guess whether code compiles, passes Clippy, or passes tests—verify directly:

```powershell
cargo fmt --manifest-path rust/Cargo.toml --all -- --check
cargo check --manifest-path rust/Cargo.toml --workspace --all-targets --offline
cargo clippy --manifest-path rust/Cargo.toml --workspace --all-targets --offline -- -D warnings
cargo test --manifest-path rust/Cargo.toml --workspace --offline
```

For `stage-studio-ui` changes:

```powershell
$env:CARGO_TARGET_DIR = "$env:TEMP\stage-studio-ui-target"
cargo check --manifest-path rust/stage-studio-ui/Cargo.toml --all-targets --offline
cargo clippy --manifest-path rust/stage-studio-ui/Cargo.toml --all-targets --offline -- -D warnings
cargo test --manifest-path rust/stage-studio-ui/Cargo.toml --offline
```

## Severity Tiers

Every review comment MUST carry one of three tags, cite a concrete file/line + rule or failure mode, and propose a concrete minimal fix:

- **`Must-Fix`** — Correctness bug, data corruption/loss risk (e.g., non-atomic write to `installs.json`/`pack.json`/installed `.utoc`, missing `PidLock`, broken SHA-256 rollback, wrong WRCG/UE5/DM coordinate sign or triangle winding), unsound `unsafe` / missing `// SAFETY:`, new lint suppression (`#[allow(dead_code)]`, `#[expect(clippy::too_many_lines)]`, etc.), weakened/deleted existing test assertion, or crate DAG violation (lateral coupling between `ue-iostore`/`ue-asset`/`wrcg-formats` or GUI deps leaking into core).
- **`Should-Fix`** — Missing error context or `.unwrap()` on untrusted binary/filesystem input, `println!` added to a library crate, `std::fs::remove_dir_all` bypassing `remove_dir_retry`, obvious O(n²) or per-element allocation on a hot mesh/terrain/HISM loop, test theater (smells 1–5 from `rust-test-audit`), or unnecessary complexity/abstraction that obscures control flow.
- **`Note`** — Optional follow-up improvement, doc clarification, or pre-existing tech debt outside the diff's scope. Never block on `Note` items.

## Anti-BS / Anti-Bone-Picking Standard

- **No speculative edge-case rabbit holes**: Do not demand hundreds of lines of defensive machinery for hypothetical inputs that cannot occur in real WRCG/ACR data or are already cleanly rejected with an error.
- **No taste policing**: Do not argue over formatting (handled by `rustfmt`), variable naming aesthetics, or stylistic rewrites that do not improve correctness, clarity, or measured performance.
- **Verify every claim**: Before flagging a bug, integer overflow, borrow issue, or performance regression, trace the actual call path and confirm with code/tests. If a concern is unverified, label it clearly as a question—not a `Must-Fix`.
- **Respect scope**: Distinguish newly introduced issues in the diff from pre-existing baseline debt (e.g., existing god-files or legacy clippy warnings). Flag pre-existing debt as `Note` unless the change makes it materially worse.

## Review Output Structure

1. **Verdict**: `Approve` / `Approve with Notes` / `Changes Requested`
2. **Checks Run**: exact commands + pass/fail summary
3. **Findings**: grouped by `Must-Fix`, `Should-Fix`, `Note` with clickable `file://` line links and concrete fixes.
