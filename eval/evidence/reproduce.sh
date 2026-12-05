#!/usr/bin/env bash
# Reproduce an evaluation run end to end and verify its evidence bundle.
#   eval/evidence/reproduce.sh                 # Whisper, WER/CER only (fast, no pacing)
#   MODE=timed eval/evidence/reproduce.sh      # real-time pacing: latency + flicker (~90 min)
#   ENGINE=voxtral eval/evidence/reproduce.sh  # needs the vLLM server (stt/engines/voxtral_wsl.sh)
# Needs: uv, an NVIDIA GPU for Whisper, network on first run (FLEURS and model download).
set -euo pipefail
cd "$(dirname "$0")/../.."

ENGINE=${ENGINE:-whisper}
MODE=${MODE:-fast}
RUN_ID=${RUN_ID:-$ENGINE-fleurs-$MODE-$(date -u +%Y%m%d)}
OUT=eval/evidence/runs/$RUN_ID
FLAGS=(--concurrency 2)
[ "$MODE" = fast ] && FLAGS+=(--fast)

uv sync --frozen
# pinned dataset revision + seed 13 + 30 min per language -> identical manifest every time
uv run python -m eval.public fleurs --minutes 30 --seed 13
uv run python -m eval.run eval/data/public/fleurs/manifest.jsonl --engine "$ENGINE" \
  "${FLAGS[@]}" --evidence "$OUT"
# recompute every number from utterances.jsonl and re-hash the audio
uv run python -m eval.evidence.bundle verify "$OUT" --audio-root eval/data/public/fleurs
echo "evidence: $OUT"
