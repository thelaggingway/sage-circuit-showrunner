#!/usr/bin/env python3
"""Remap Tinker external_weights LoRA keys to standard PEFT/vLLM format.

Tinker's external_weights export uses Tinker-internal module names.
`tinker_cookbook.weights.build_lora_adapter` reads only the base model config
(not its weights), so this runs quickly on CPU with minimal RAM.
"""
import argparse
from huggingface_hub import snapshot_download
from tinker_cookbook import weights


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hf-adapter",
        default="thelaggingway/sage-circuit-showrunner-v1-3",
        help="HF model repo containing Tinker external_weights export",
    )
    parser.add_argument(
        "--base-model",
        default="thinkingmachines/Inkling-2-Mini",
        help="Base model ID",
    )
    parser.add_argument(
        "--output-dir",
        default="./peft_adapter",
        help="Output directory for vLLM/PEFT-ready adapter (must not exist)",
    )
    args = parser.parse_args()

    raw_dir = snapshot_download(repo_id=args.hf_adapter)
    weights.build_lora_adapter(
        base_model=args.base_model,
        adapter_path=raw_dir,
        output_path=args.output_dir,
    )
    print(f"PEFT/vLLM-ready LoRA adapter written to: {args.output_dir}")


if __name__ == "__main__":
    main()
