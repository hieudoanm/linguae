# AGENTS.md — crates/linguae-cli (`linguae`)

The `linguae` binary: language detection over text/files/stdin, an HTTP API
(`serve`), and `mcp`/`mcp_http` transports exposing detection as tools. Thin
clap layer over `linguae-core`; artifacts resolve via `--artifact` /
`LINGUAE_ARTIFACT_DIR`, discovered `models/linguae.pt` / `artifacts/linguae`,
or the model embedded in the binary.

## Commands

```bash
cargo run --release -p linguae -- "Bonjour le monde"
cargo run --release -p linguae -- serve --addr 127.0.0.1:8080
cargo run --release -p linguae -- mcp
cargo test -p linguae
```

`serve` endpoints: `POST /api/detect` (`{"text": "..."}`), `GET /health`,
`/status`, `/info`, `/openapi`; optional bearer auth via `--token` /
`LINGUAE_SERVE_TOKEN`.

## Conventions

- Artifact path resolution order is contractual (flag → env → discovered
  `models/linguae.pt` → `artifacts/linguae` → embedded `linguae.pt`) —
  do not reorder.
- JSON output must stay stable; the landing page, MCP clients, and the
  serve API consumers parse it.

## Validation

`cargo test -p linguae`; smoke-run `serve` and `curl` the endpoints.
