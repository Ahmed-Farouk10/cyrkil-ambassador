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
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    mkdir -p "$ENV_DIR" && cd "$ENV_DIR"
    [ -d .venv ] || uv venv -q --python 3.12 .venv
    . .venv/bin/activate
    uv pip install -q -U vllm soxr librosa soundfile "mistral-common[audio]" transformers
    python -c "import vllm, mistral_common, torch; print('vllm', vllm.__version__, '| mistral_common', mistral_common.__version__, '| torch', torch.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_capability())"
    ;;
  serve)
    . "$ENV_DIR/.venv/bin/activate"
    # --enforce-eager: torch.compile needs a C compiler that stock WSL Ubuntu lacks; eager is
    # slower, so Voxtral latency here is an upper bound. Upgrade: apt install build-essential.
    # 1 h of audio = 45000 tokens (80 ms/token); 2 streams fit in a 64k context budget
    exec vllm serve "$MODEL" \
      --quantization fp8_per_tensor --max-model-len 65536 --gpu-memory-utilization 0.85 \
      --enforce-eager \
      --host 127.0.0.1 --port "$PORT"
    ;;
  *) echo "usage: $0 setup|serve" >&2; exit 2 ;;
esac
