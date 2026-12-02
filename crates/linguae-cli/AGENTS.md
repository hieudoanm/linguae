# AGENTS.md — crates/linguae-cli (`linguae`)

The `linguae` binary: language detection over text/files/stdin, plus `mcp`
and `mcp_http` transports exposing detection as tools. Thin clap layer over
`linguae-core`; artifacts resolve via `crates/linguae-train/artifacts/linguae`
(or `--artifact` / `LINGUAE_ARTIFACT_DIR`).

## Commands

```bash
cargo run --release -p linguae -- --help
cargo run --release -p linguae -- detect "Bonjour le monde"
cargo test -p linguae
```

## Conventions

- Artifact path resolution order is contractual (flag → env → discovered
  `crates/linguae-train/artifacts/linguae` → `<root>/artifacts/linguae`) —
  do not reorder.
- JSON output must stay stable; the landing page and MCP clients parse it.

## Validation

`cargo test -p linguae`; release build smoke-run against the committed
artifact.
