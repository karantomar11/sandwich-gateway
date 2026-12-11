#!/usr/bin/env bash
# ==============================================================================
# AMD x86-64 Linux Setup Script for:
#   1. alesha-pro/llm.asm  (~14KB pure NASM x86-64 Qwen3-0.6B inference binary)
#   2. jaredpalmer/kev     (Single-forward-pass /v1/systemone decision router)
#
# Run from the root of `sandwich-gateway`:
#   chmod +x scripts/setup_engines.sh && ./scripts/setup_engines.sh
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENGINES_DIR="${ROOT_DIR}/engines"
mkdir -p "${ENGINES_DIR}"

echo "=== [1/2] Setting up alesha-pro/llm.asm (AMD x86-64 NASM AVX2) ==="
if [ ! -d "${ENGINES_DIR}/llm.asm" ]; then
  git clone https://github.com/alesha-pro/llm.asm.git "${ENGINES_DIR}/llm.asm"
fi

pushd "${ENGINES_DIR}/llm.asm" >/dev/null
if command -v nasm >/dev/null 2>&1 && command -v make >/dev/null 2>&1; then
  make inference FAST_Q8=1
  echo "Built binary: ${ENGINES_DIR}/llm.asm/build/asm-llm"
else
  echo "WARNING: 'nasm' or 'make' not installed. Install with: sudo apt install -y nasm binutils make"
fi

if [ ! -f "models/qwen3-0.6b-q8_0.asmbin" ]; then
  mkdir -p models
  echo "Downloading Qwen/Qwen3-0.6B and exporting to Q8_0 .asmbin..."
  if command -v hf >/dev/null 2>&1; then
    hf download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json --local-dir models/qwen3-0.6b-bf16
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download Qwen/Qwen3-0.6B config.json model.safetensors tokenizer.json --local-dir models/qwen3-0.6b-bf16
  else
    echo "Install huggingface_hub to download weights: pip install huggingface_hub numpy"
  fi
  if [ -f "models/qwen3-0.6b-bf16/model.safetensors" ]; then
    python3 scripts/export_weights.py \
      --model-dir models/qwen3-0.6b-bf16 \
      --out models/qwen3-0.6b-q8_0.asmbin \
      --scale-dtype fp16
  fi
fi
popd >/dev/null

echo ""
echo "=== [2/2] Setting up jaredpalmer/kev (System One Decision Router) ==="
if [ ! -d "${ENGINES_DIR}/kev" ]; then
  git clone https://github.com/jaredpalmer/kev.git "${ENGINES_DIR}/kev"
fi

echo ""
echo "=== Setup Complete ==="
echo "1) To start kev decision router on port 8009:"
echo "   cd ${ENGINES_DIR}/kev && uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009"
echo "   (CPU-only machine: use the lighter install steps in README, 'Decision model')"
echo ""
echo "2) To enable llm.asm in backend/.env:"
echo "   USE_LLM_ASM=true"
echo "   LLM_ASM_BIN=../engines/llm.asm/build/asm-llm"
echo "   LLM_ASM_MODEL_PATH=../engines/llm.asm/models/qwen3-0.6b-q8_0.asmbin"
echo "   KEV_URL=http://127.0.0.1:8009/v1/systemone"
