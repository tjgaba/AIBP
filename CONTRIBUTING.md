# Contributing to AIBP

Thanks for your interest in AIBP! Contributions of every kind are welcome —
bug reports, feature requests, docs fixes, and code.

## Where to start

- **Bug reports & feature requests** — open a
  [GitHub issue](https://github.com/api7/aibp/issues). For bugs, include the
  gateway version (`aibp --version`), your config shape (redact secrets), and
  a minimal reproduction.
- **Questions & ideas** — ask on
  [Discord](https://discord.gg/dUmRZ7Rvf); rough ideas are welcome there
  before they harden into an issue.
- **Roadmap** — see [ROADMAP.md](ROADMAP.md) for where the project is headed.

## Development setup

Prerequisites: the Rust toolchain pinned in `rust-toolchain.toml` (rustup picks
it up automatically), plus Docker (for etcd).

```bash
cargo check --workspace
cargo fmt --check
cargo clippy --workspace -- -D warnings
cargo test --workspace

# Run locally (needs a reachable etcd + a config.yaml — see the docs quickstart)
cargo run -p aibp-server --bin aibp -- --config config.yaml
```

CI enforces `fmt`, `clippy -D warnings`, unit tests with a coverage gate, the
E2E suite, and two generated-artifact checks: the resource JSON Schemas in
`schemas/` must be regenerated (`cargo run -p aibp-core --bin dump-schema`)
and committed when the resource structs change — CI fails on drift — and the
Admin API OpenAPI document (generated at build time, not committed) must
still build and pass its structural checks
(`cargo run -p aibp-admin --bin dump-openapi`).

## Making changes

1. Fork and create a topic branch from `main`.
2. Keep PRs small and focused — one logical change per PR.
3. Add or update tests for what you change. E2E tests live in `tests/` and
   assert observable gateway behavior (wire-level requests and responses), not
   implementation details.
4. Make sure the checks above pass locally before pushing.
