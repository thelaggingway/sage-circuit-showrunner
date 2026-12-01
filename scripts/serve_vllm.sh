#!/usr/bin/env bash
set -euo pipefail

# Serve thinkingmachines/Inkling-2-Mini + Sage & Circuit Showrunner v1.3 LoRA on a GPU.
# Requires NVIDIA Blackwell (B200/GB200/RTX 5090), Hopper (H100/H200), or DGX Spark (32GB+ VRAM).
# Run scripts/convert_tinker_to_peft.py first to produce ./peft_adapter.

ADAPTER_DIR="${1:-$(pwd)/peft_adapter}"
PORT="${PORT:-8000}"

if [ ! -d "$ADAPTER_DIR" ]; then
  echo "Adapter directory not found: $ADAPTER_DIR"
  echo "Run: python3 scripts/convert_tinker_to_peft.py --output-dir ./peft_adapter"
  exit 1
fi

docker run --gpus all --ipc=host -p "${PORT}:8000" \
  -v "${HOME}/.cache/huggingface:/root/.cache/huggingface" \
  -v "${ADAPTER_DIR}:/adapters/showrunner-v1-3:ro" \
  vllm/vllm-openai:inkling-2-mini thinkingmachines/Inkling-2-Mini \
  --enable-lora \
  --max-lora-rank 16 \
  --lora-modules showrunner-v1-3=/adapters/showrunner-v1-3 \
  --reasoning-parser inkling \
  --tool-call-parser inkling \
  --enable-auto-tool-choice
