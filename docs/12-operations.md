# 12 — Operations

- **Offline guarantee:** inference must never add network calls; model
  and data stay local.
- **Model artifacts:** trained weights are generated — rebuild via the
  training pipeline; don't hand-edit.
- **Dataset updates:** `data/` changes flow through the pipeline; keep
  dataset provenance documented.
- **Rollback:** releases are immutable; Pages redeploys from `master`.

---

## GitHub Actions (`.github/workflows/ci.yaml`)

CI workflow runs on push/PR to master:

1. **cli-quality**: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`
2. **cli-build**: `cargo build --release -p linguae` on Linux/macOS (arm64 + Intel)/Windows (skipped on PRs; binaries uploaded for the release job)
3. **desktop-quality**: `pnpm install --frozen-lockfile`, typecheck, lint, `vitest run` in `packages/desktop`
4. **desktop-build**: `pnpm run build` → `packages/desktop/out` artifact (non-PR only)
5. **desktop-tauri**: `tauri build` bundles (deb/rpm/AppImage, dmg/app, msi/nsis) per OS (non-PR only)
6. **model-build**: `uv run python export_models.py` in `crates/linguae-train/export` → model exports artifact
7. **landing-build / landing-deploy**: landing typecheck, lint, `next build` → `out/`; deployed to GitHub Pages on master

On push to master, the release job downloads the CLI binaries, desktop bundles,
and model exports, normalizes asset names, and creates/updates the `latest`
GitHub Release via `gh release` (old assets are deleted first).

## Code Style

- Rust 1.85+ for the CLI, data pipeline, and training
- TypeScript/React for the desktop app and landing site
- Keep files under ~200 lines
- Minimal, focused implementation
- Formatting via `cargo fmt` (Rust), `prettier`/`eslint` (JS/TS)
- Linting via `cargo clippy` (Rust), `eslint` (JS/TS)
