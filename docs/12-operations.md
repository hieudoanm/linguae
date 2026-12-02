# 12 — Operations

See [`operations.md`](operations.md) for the runbook.

- **Offline guarantee:** inference must never add network calls; model
  and data stay local.
- **Model artifacts:** trained weights are generated — rebuild via the
  training pipeline; don't hand-edit.
- **Dataset updates:** `data/` changes flow through the pipeline; keep
  dataset provenance documented.
- **Rollback:** releases are immutable; Pages redeploys from `master`.
