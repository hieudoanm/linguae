# AGENTS.md — linguae

Local-first language identification: a character-level CNN trained from
scratch with Candle, shipped as a Rust CLI (`linguae`) plus a Next.js + Tauri
desktop app and a landing site. No pretrained models, external inference APIs,
or other ML frameworks. Detailed docs: `docs/architecture.md` (monorepo,
pipeline, entry points), `docs/reference.md` (env vars, stack),
`docs/operations.md` (CI, code style).

## Structure

- `crates/` — Cargo workspace: `linguae-core` (artifact loading,
  preprocessing, CharCNN), `linguae-cli` (`linguae` binary), `linguae-data`
  (dataset conversion + `data/`), `linguae-train` (training pipeline,
  `artifacts/`, `export/`)
- `packages/desktop/` — Next.js + Tauri app (`src/` UI, `src-tauri/` shell)
- `packages/landing/` — docs/blog/downloads site → GitHub Pages
  (`basePath: "/linguae"`)
- `scripts/` — `install.sh` / `install-local.sh` CLI installers
- `.github/workflows/ci.yaml` — CI + GitHub release

## Commands

```bash
# Data preparation
cd crates && cargo run --release -p linguae-data -- all

# Training and export
cargo run --release -p linguae-train -- train
cargo run --release -p linguae-train -- verify --device cpu

# Rust workspace
cd crates
cargo test --workspace
cargo build --release -p linguae
./target/release/linguae "Bonjour tout le monde"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings

# Desktop app
cd packages/desktop
pnpm install && pnpm run typecheck && pnpm run lint && pnpm run test:run
pnpm run tauri        # dev mode
pnpm run tauri:build  # production bundles

# Landing site
cd packages/landing
pnpm install && pnpm run typecheck && pnpm run lint && pnpm run build
```

## Conventions

- Rust 1.85+ for CLI/data/training; TypeScript/React for desktop + landing.
- Keep files under ~200 lines; minimal, focused implementation.
- `cargo fmt` + `cargo clippy -D warnings` (Rust); `prettier`/`eslint`
  (JS/TS).
- Env vars: `LINGUAE_DATA_DIR`, `LINGUAE_ARTIFACT_DIR`, `LINGUAE_DEVICE`
  (full list in `docs/reference.md`).

## Validation

`cargo test --workspace` + clippy/fmt clean; `pnpm typecheck`/`lint`/`test`
per package; landing `pnpm build` produces `out/`.
