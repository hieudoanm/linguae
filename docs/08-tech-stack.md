# 08 — Tech Stack

| Layer       | Technology                                  |
| ----------- | ------------------------------------------- |
| Language    | Rust (Cargo workspace `crates/*`)           |
| ML          | Candle (character-level CNN, from scratch)  |
| Data        | Tatoeba, WiLI-2018, per-language WiLI       |
| Desktop     | Tauri                                       |
| Landing     | Next.js 16 static export → GitHub Pages     |
| Infra       | docker-compose for data/services where used |
| CI          | GitHub Actions: build, test, release, Pages |
| Package mgr | cargo + pnpm                                |
