#!/usr/bin/env bash
# Voxtral Realtime on vLLM inside WSL2 (vLLM is Linux-only). Bake-off use only (ADR 0002).
#   wsl -d Ubuntu -- bash stt/engines/voxtral_wsl.sh setup
#   wsl -d Ubuntu -- bash stt/engines/voxtral_wsl.sh serve
# FP8: the official card asks for >=16 GB GPU in BF16; the dev GPU has 12 GB, so weights are
# quantized to FP8 at load time. Results are labelled "voxtral-fp8".
set -euo pipefail
ENV_DIR="${VOXTRAL_ENV:-$HOME/wakeel-vllm}"
MODEL="${VOXTRAL_MODEL:-mistralai/Voxtral-Mini-4B-Realtime-2602}"
PORT="${VOXTRAL_PORT:-8011}"
export PATH="$HOME/.local/bin:$PATH"

case "${1:-}" in
  setup)
    # Triton / torch.compile build small C launchers at startup, even with --enforce-eager
    command -v gcc >/dev/null || { apt-get update -qq && apt-get install -y -qq build-essential; }
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    mkdir -p "$ENV_DIR" && cd "$ENV_DIR"
    [ -d .venv ] || uv venv -q --python 3.12 .venv
    . .venv/bin/activate
    uv pip install -q -U vllm soxr librosa soundfile "mistral-common[audio]" transformers
    python -c "import vllm, mistral_common, torch; print('vllm', vllm.__version__, '| mistral_common', mistral_common.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_capability())"
    ;;
  serve)
    . "$ENV_DIR/.venv/bin/activate"
    # shortcut: on 12 GB, KV cache after FP8 weights allows only ~3k tokens per session
    # (~4 min of audio at 80 ms/token). Fine for bake-off clips; a live 1 h meeting needs
    # 45000 tokens, i.e. a >=16 GB GPU (or session rollover) before Voxtral can go live.
    # --enforce-eager: CUDA-graph capture costs ~2.8 GiB, leaving too little KV cache on 12 GB.
    # Eager is slower, so Voxtral latency from this setup is an upper bound.
    exec vllm serve "$MODEL" \
      --quantization fp8_per_tensor --max-model-len "${VOXTRAL_MAX_LEN:-3072}" \
      --gpu-memory-utilization "${VOXTRAL_GPU_UTIL:-0.95}" \
      --enforce-eager \
      --host 127.0.0.1 --port "$PORT"
    ;;
  *) echo "usage: $0 setup|serve" >&2; exit 2 ;;
esac
