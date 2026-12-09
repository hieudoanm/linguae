#!/usr/bin/env bash
set -euo pipefail

# Trigger the "Train Models" workflow (.github/workflows/train-models.yaml)
# on GitHub's runners — extracts MediaPipe landmarks from the sign-image
# dataset, trains the RandomForest, exports ONNX, and uploads
# sign.pt + sign.onnx as run artifacts.
# The dataset lives under packages/pipelines/data/sign/<dataset>.

REPO="hieudoanm/open.voice"
WORKFLOW="train-models.yaml"

JOB="all"
DATASET="us"
N_ESTIMATORS="200"
TEST_SIZE="0.2"
SEED="42"
XTTS_EPOCHS="0"
BRANCH="master"
WATCH=0

ts() { date '+%Y-%m-%dT%H:%M:%S%z'; }

log()   { printf '[%s] [INFO ] %s\n' "$(ts)" "$*"; }
warn()  { printf '[%s] [WARN ] %s\n' "$(ts)" "$*" >&2; }
error() { printf '[%s] [ERROR] %s\n' "$(ts)" "$*" >&2; }
die()   { error "$*"; exit 1; }

usage() {
  cat <<'EOF'
Usage: train.sh [options]

Dispatch the Train Models workflow on GitHub Actions.

Options:
  --job NAME          which job: all|sign|words|written|voice|voice-xtts (default: all)
  --xtts-epochs N     XTTS fine-tune epochs for voice-xtts (0 = zero-shot, default: 0)
  --dataset NAME      image dataset under packages/pipelines/data/sign (default: us)
  --n-estimators N    RandomForest trees (default: 200)
  --test-size F       validation split fraction (default: 0.2)
  --seed N            random seed (default: 42)
  --branch NAME       ref to dispatch on (default: master)
  --watch             follow the run with `gh run watch`
  -h, --help          show this help

Requires: gh CLI authenticated (`gh auth login`).
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --job)           JOB="$2"; shift 2 ;;
    --dataset)       DATASET="$2"; shift 2 ;;
    --n-estimators)  N_ESTIMATORS="$2"; shift 2 ;;
    --test-size)     TEST_SIZE="$2"; shift 2 ;;
    --seed)          SEED="$2"; shift 2 ;;
    --xtts-epochs)   XTTS_EPOCHS="$2"; shift 2 ;;
    --branch)        BRANCH="$2"; shift 2 ;;
    --watch)         WATCH=1; shift ;;
    -h|--help)       usage; exit 0 ;;
    *)               die "unknown option: $1 (try --help)" ;;
  esac
done

command -v gh >/dev/null 2>&1 || die "gh CLI not found — https://cli.github.com"
gh auth status >/dev/null 2>&1 || die "gh not authenticated — run: gh auth login"

[[ "$JOB" =~ ^(all|sign|words|written|voice|voice-xtts)$ ]] || die "--job must be one of: all sign words written voice voice-xtts"
[[ "$XTTS_EPOCHS" =~ ^[0-9]+$ ]] || die "--xtts-epochs must be a non-negative integer"
[[ "$DATASET" =~ ^[a-zA-Z0-9_-]+$ ]] || die "--dataset must be a simple directory name"

log "dispatching $WORKFLOW on $REPO@$BRANCH"
log "  job=$JOB dataset=$DATASET n-estimators=$N_ESTIMATORS test-size=$TEST_SIZE seed=$SEED xtts-epochs=$XTTS_EPOCHS"

gh workflow run "$WORKFLOW" \
  --repo "$REPO" \
  --ref "$BRANCH" \
  -f "job=$JOB" \
  -f "dataset=$DATASET" \
  -f "n-estimators=$N_ESTIMATORS" \
  -f "test-size=$TEST_SIZE" \
  -f "seed=$SEED" \
  -f "voice-xtts-finetune=$XTTS_EPOCHS"

# the run appears in the list within a few seconds — grab its id
RUN_ID=""
for _ in $(seq 1 15); do
  sleep 2
  RUN_ID=$(gh run list --repo "$REPO" --workflow "$WORKFLOW" \
    --branch "$BRANCH" --limit 1 --json databaseId \
    --jq '.[0].databaseId' 2>/dev/null || true)
  [ -n "$RUN_ID" ] && [ "$RUN_ID" != "null" ] && break
done

if [ -z "$RUN_ID" ] || [ "$RUN_ID" = "null" ]; then
  warn "could not detect the new run id — check:"
  warn "  gh run list --repo $REPO --workflow $WORKFLOW"
  exit 0
fi

URL="https://github.com/$REPO/actions/runs/$RUN_ID"
log "run started: $URL"

if [ "$WATCH" -eq 1 ]; then
  gh run watch "$RUN_ID" --repo "$REPO" --exit-status
else
  log "watch it with: gh run watch $RUN_ID --repo $REPO"
fi
