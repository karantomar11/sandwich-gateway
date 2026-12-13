#!/usr/bin/env bash
# Bare-metal Apple Silicon (Metal) MLX server launcher — Zero Ollama.
# Design B Dual-Model Hybrid:
#   - Hot fast model:    mlx-community/Qwen3-1.7B-4bit (~1.0 GB RAM, ~45-55 tok/s on M1)
#   - Woken on demand:   mlx-community/Qwen3-4B-4bit   (~2.3 GB RAM, ~20-25 tok/s on M1)
#
# `mlx_lm.server` natively supports per-request `"model"` switching on Metal with
# prompt KV-cache reuse, so Kev wakes Qwen3-4B-4bit only when heavy local reasoning
# or coding is needed and keeps routine tasks on Qwen3-1.7B-4bit.

set -euo pipefail

HOST="${MLX_HOST:-127.0.0.1}"
PORT="${MLX_PORT:-8080}"
FAST_MODEL="${LOCAL_FAST_MODEL:-mlx-community/Qwen3-1.7B-4bit}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! "$PYTHON_BIN" -c "import mlx_lm" >/dev/null 2>&1; then
  echo "mlx-lm is not installed in $PYTHON_BIN."
  echo "Install it once with:  pip install -U mlx-lm"
  exit 1
fi

echo "Starting Apple MLX Metal server on http://${HOST}:${PORT}/v1"
echo "  Hot fast model : ${FAST_MODEL}"
echo "  Reason model   : ${LOCAL_REASON_MODEL:-mlx-community/Qwen3-4B-4bit} (woken on demand by Kev)"
exec "$PYTHON_BIN" -m mlx_lm server \
  --model "$FAST_MODEL" \
  --host "$HOST" \
  --port "$PORT"
