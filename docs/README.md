# linguae — Product Specification

Product strategy · Functional requirements · Architecture · Data model ·
Delivery roadmap

> This document is the product-strategy source. The normative implementation set
> is [`00`–`12`](#normative-documents). Where this document and the numbered
> documents disagree on implementation detail, the numbered documents govern.

## Normative documents

| #   | Document                                                 | Governs                                           |
| --- | -------------------------------------------------------- | ------------------------------------------------- |
| 00  | [`00-overview.md`](00-overview.md)                       | Product vision and scope                          |
| 01  | [`01-requirements.md`](01-requirements.md)               | Functional/non-functional requirements            |
| 02  | [`02-features.md`](02-features.md)                       | User-visible behaviour                            |
| 03  | [`03-user-stories.md`](03-user-stories.md)               | User goals and acceptance scenarios               |
| 04  | [`04-architecture.md`](04-architecture.md)               | Crate/app boundaries, training vs inference paths |
| 05  | [`05-data-model.md`](05-data-model.md)                   | Datasets, model artifacts, prediction output      |
| 06  | [`06-api-specification.md`](06-api-specification.md)     | CLI commands, desktop app, site routes            |
| 07  | [`07-ui-ux-design.md`](07-ui-ux-design.md)               | Desktop app + landing site UX                     |
| 08  | [`08-tech-stack.md`](08-tech-stack.md)                   | Allowed technologies and dependency policy        |
| 09  | [`09-testing-strategy.md`](09-testing-strategy.md)       | Test layers, fixtures, acceptance criteria        |
| 10  | [`10-implementation-plan.md`](10-implementation-plan.md) | Phased delivery plan                              |
| 11  | [`11-deployment.md`](11-deployment.md)                   | CI, releases, GitHub Pages                        |
| 12  | [`12-operations.md`](12-operations.md)                   | Operations: monitoring, security, rollback        |

---

## 1. Product vision

Local-first language identification: a character-level CNN trained from
scratch with Candle on Tatoeba/WiLI data, shipped as a standalone CLI plus
a Tauri desktop app and landing site — no cloud, no pretrained weights,
no network calls.

## 2. Target users

| Persona    | Primary need                 | Desired outcome                    |
| ---------- | ---------------------------- | ---------------------------------- |
| Developer  | Detect text language offline | `linguae` CLI / desktop app        |
| Researcher | Train/inspect the model      | Training pipeline + visualisations |

## 3. Scope and priorities

- **P0** — CLI prediction (exactly one language per input), Candle
  training pipeline, Tauri desktop app, landing site.
- **P1** — Training visualisations, additional datasets.

## 4. Functional requirements

See [`01-requirements.md`](01-requirements.md).

## 5. User journeys

### Journey A — Detect a language

1. `linguae "Bonjour le monde"` → predicted language.
2. Or paste text into the desktop app.

### Journey B — Train the model

1. Run the training pipeline over Tatoeba/WiLI datasets → model artifact.

## 6. Application surface

| Surface            | Purpose                                 |
| ------------------ | --------------------------------------- |
| `linguae` CLI      | Standalone prediction binary            |
| Desktop app        | Tauri app for interactive detection     |
| `packages/landing` | Next.js static site → GitHub Pages      |
| Training pipeline  | Candle-based CNN training from scratch  |
| `data/`            | Datasets (Tatoeba, WiLI-2018, per-lang) |

## 7. Technical architecture

See [`04-architecture.md`](04-architecture.md) and [`architecture.md`](architecture.md).

## 8. Current implementation status

CLI + training pipeline + Tauri app + landing implemented; CI builds,
tests, publishes releases and deploys Pages; demo GIF on the site.

## 9. Non-functional requirements

See [`01-requirements.md`](01-requirements.md).

## 10. Design and UX

See [`07-ui-ux-design.md`](07-ui-ux-design.md).

## 11. Testing strategy

See [`09-testing-strategy.md`](09-testing-strategy.md).

## 12. Deployment

See [`11-deployment.md`](11-deployment.md) and [`12-operations.md`](12-operations.md).

## 13. Contributing

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) and [`AGENTS.md`](../AGENTS.md).

## 14. License

See [LICENSE](../LICENSE) (MIT).
