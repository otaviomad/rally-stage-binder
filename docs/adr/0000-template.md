# ADR-0000: <Short Imperative Decision Title>

- **Status**: Proposed | Accepted | Superseded by ADR-XXXX
- **Date**: YYYY-MM-DD
- **Crates affected**: `stage-core`, `ue-iostore`, `ue-asset`, `wrcg-formats`, `acr-builder`, `stage-studio`, `stage-studio-ui`

## Context

What concrete problem, constraint, format/ABI invariant, or measured bottleneck forces a decision right now? Cite specific files, numbers, or upstream constraints (e.g., UE 5.6 `.utoc` v8 layout, Windows GNU `windres` path handling, `gpui-kit` pin).

## Decision

State the chosen architecture, crate boundary, or trade-off in concrete terms. Name exact modules, types, or Cargo/Clippy rules involved.

## Trade-offs & Consequences

- **Benefits**: What gets simpler, faster, safer, or easier to verify?
- **Costs / Accepted trade-offs**: What edge case or flexibility are we intentionally *not* building right now, and under what condition would we revisit?
- **Programmatic enforcement**: Does this require a `clippy.toml` rule, workspace lint, or regression test?

## Verification

Exact commands or invariant tests that prove this decision holds:

```powershell
cargo check --manifest-path rust/Cargo.toml --workspace --all-targets --offline
cargo test --manifest-path rust/Cargo.toml -p <crate> --offline
```
