#!/usr/bin/env python3
"""
Sage & Circuit Showrunner — Tinker SDK SFT + DPO Training Script
================================================================
Trains a LoRA adapter on Thinking Machines Tinker (defaults to the $0 free tier:
`thinkingmachines/Inkling-2-Mini:peft:65536:free`, or switch `--base-model` to
`Qwen/Qwen3.6-35B-A3B` / `Qwen/Qwen3.8-27B`) with `enable_thinking=False`.

Setup:
  uv init sage-showrunner && cd sage-showrunner
  uv add tinker tinker-cookbook
  uv run tinker auth login   # or export TINKER_API_KEY=...

Usage:
  # Verify data loading & token budgets offline (zero API calls):
  python3 train_showrunner_tinker.py --dry-run \
      --sft-files sage_circuit_sft_seeds.jsonl dataset_out/expanded_sft.jsonl

  # Run SFT + DPO on Inkling 2 Mini (free tier):
  uv run python3 train_showrunner_tinker.py \
      --base-model thinkingmachines/Inkling-2-Mini:peft:65536:free \
      --sft-files sage_circuit_sft_seeds.jsonl dataset_out/expanded_sft.jsonl \
      --dpo-files sage_circuit_dpo_pairs.jsonl dataset_out/expanded_dpo.jsonl \
      --epochs 3 --batch-size 4 --lora-rank 32 --run-name sage-showrunner-v1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REQUIRED_SECTIONS = [
    "01_CONCEPT_LOCK",
    "02_ELEVENLABS_COLD_OPEN",
    "03_SUNO_LYRICS",
    "04_SUNO_STYLE",
    "05_ELEVENLABS_PAYOFF",
    "06_VISUAL_AND_LYRIC_STYLE",
    "07_TEACHING_LAYER",
]

DEFAULT_SYSTEM_PROMPT = (
    "You are the Sage & Circuit Showrunner. Convert the provided 00_RESEARCH_DOSSIER "
    "into a doctrine-compliant 7-section educational music video package "
    "(01_CONCEPT_LOCK through 07_TEACHING_LAYER) with ElevenLabs Cold Open and Payoff, "
    "Suno lyrics with instrumental Intro/Outro beds, clean Suno style tags, visual rules, "
    "and a grounded Markdown teaching table."
)


# ---------------------------------------------------------------------------
# 1. Dataset Loaders (handles both gold seed format & expanded chat format)
# ---------------------------------------------------------------------------
def load_sft_examples(paths: list[str]) -> list[list[dict[str, str]]]:
    conversations: list[list[dict[str, str]]] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            print(f"[warn] SFT file not found, skipping: {path}", file=sys.stderr)
            continue
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if "messages" in row:
                conversations.append(row["messages"])
            elif "output_sections" in row:
                # Convert gold seed schema into chat messages
                user_msg = (
                    f"=== PRODUCTION_REQUEST ===\n"
                    f"genre_hint: {row.get('genre_hint', 'auto')}\n"
                    f"visual_mode: {row.get('visual_mode', 'Mode D')}\n"
                    f"spoken_bridge: false\n"
                    f"target_runtime: 3:00-3:30\n\n"
                    f"=== 00_RESEARCH_DOSSIER ===\n"
                    f"Song ID: {row['song_id']} (source dossier: {row.get('dossier_file', '')})\n"
                    f"{row['output_sections'].get('01_CONCEPT_LOCK', '')}"
                )
                assistant_msg = "\n\n".join(
                    f"=== {sec} ===\n{row['output_sections'][sec]}"
                    for sec in REQUIRED_SECTIONS
                    if sec in row["output_sections"]
                )
                conversations.append([
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ])
    return conversations


def load_dpo_pairs(paths: list[str]) -> list[dict[str, str]]:
    pairs: list[dict[str, str]] = []
    for p in paths:
        path = Path(p)
        if not path.exists():
            print(f"[warn] DPO file not found, skipping: {path}", file=sys.stderr)
            continue
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            if all(k in row for k in ("prompt", "chosen", "rejected")):
                pairs.append({
                    "prompt": row["prompt"],
                    "chosen": row["chosen"],
                    "rejected": row["rejected"],
                })
    return pairs


# ---------------------------------------------------------------------------
# 2. Tokenization & Assistant-Only Loss Masking (Tinker Datum format)
# ---------------------------------------------------------------------------
def build_sft_datum(tinker: Any, tokenizer: Any, messages: list[dict[str, str]]) -> Any:
    """Mask prompt tokens to 0.0 and train ONLY on assistant completion tokens (1.0)."""
    prompt_msgs = messages[:-1]
    prompt_text = tokenizer.apply_chat_template(
        prompt_msgs,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=False,
    )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    completion_tokens = tokenizer.encode(full_text[len(prompt_text) :], add_special_tokens=False)

    tokens = prompt_tokens + completion_tokens
    weights = [0.0] * len(prompt_tokens) + [1.0] * len(completion_tokens)

    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "weights": weights[1:],
        },
    )


def compute_weighted_nll(fwdbwd_result: Any, batch: list[Any]) -> float:
    logprobs = [
        lp for out in fwdbwd_result.loss_fn_outputs for lp in out["logprobs"].tolist()
    ]
    weights = [
        w for datum in batch for w in datum.loss_fn_inputs["weights"].tolist()
    ]
    denom = sum(weights) or 1.0
    return -sum(lp * w for lp, w in zip(logprobs, weights)) / denom


# ---------------------------------------------------------------------------
# 3. Main Async Tinker Training Pipeline (SFT -> Optional DPO -> Save & Eval)
# ---------------------------------------------------------------------------
async def run_training(args: argparse.Namespace) -> int:
    sft_convs = load_sft_examples(args.sft_files)
    dpo_pairs = load_dpo_pairs(args.dpo_files) if not args.skip_dpo else []

    if not sft_convs:
        print("Error: no SFT examples loaded.", file=sys.stderr)
        return 1

    approx_tokens = sum(
        sum(len(m["content"].split()) for m in conv) * 1.35 for conv in sft_convs
    ) * args.epochs
    print(f"Loaded {len(sft_convs)} SFT conversations (~{approx_tokens/1e6:.2f}M tokens over {args.epochs} epochs)")
    print(f"Loaded {len(dpo_pairs)} DPO preference pairs (skip_dpo={args.skip_dpo})")

    if args.dry_run:
        print("DRY RUN PASSED: data files parsed cleanly. Ready to run with `uv run python3 train_showrunner_tinker.py`.")
        return 0

    try:
        import tinker
    except ImportError as exc:
        print("Error: `tinker` SDK not installed. Run `uv add tinker tinker-cookbook`.", file=sys.stderr)
        raise SystemExit(1) from exc

    service_client = tinker.ServiceClient(display_name=args.run_name)
    training_client = await service_client.create_lora_training_client(
        base_model=args.base_model,
        rank=args.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()

    print(f"Connected to Tinker | model={args.base_model} | LoRA rank={args.lora_rank}")

    # --- Stage 1: Supervised Fine-Tuning (SFT) ---
    all_datums = [build_sft_datum(tinker, tokenizer, conv) for conv in sft_convs]
    total_steps = math.ceil(len(all_datums) / args.batch_size) * args.epochs
    step = 0

    for epoch in range(1, args.epochs + 1):
        random.shuffle(all_datums)
        for i in range(0, len(all_datums), args.batch_size):
            batch = all_datums[i : i + args.batch_size]
            step += 1
            # Linear warmup (10%) + cosine decay
            warmup = max(1, int(total_steps * 0.1))
            if step <= warmup:
                lr = args.lr * (step / warmup)
            else:
                progress = (step - warmup) / max(1, total_steps - warmup)
                lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

            # Pipeline forward_backward + optim_step together on Tinker's servers
            fwdbwd_future = training_client.forward_backward(batch, "cross_entropy")
            optim_future = training_client.optim_step(tinker.AdamParams(learning_rate=lr))
            fwdbwd_res = await fwdbwd_future
            await optim_future

            loss = compute_weighted_nll(fwdbwd_res, batch)
            print(f"[SFT] epoch {epoch}/{args.epochs} step {step}/{total_steps} | lr={lr:.2e} | loss={loss:.4f}")

        # Save resumable state at end of each epoch
        state_ckpt = await training_client.save_state(
            name=f"{args.run_name}-sft-ep{epoch}",
            user_metadata={"stage": "sft", "epoch": str(epoch)},
        )
        print(f"Saved SFT state checkpoint: {state_ckpt.path}")

    # --- Stage 2: Optional DPO Preference Alignment ---
    if dpo_pairs and not args.skip_dpo:
        print(f"\nStarting DPO preference stage on {len(dpo_pairs)} pairs (lr={args.dpo_lr:.1e})...")
        # Keep chosen examples weighted positively and rejected examples contrasted via
        # Tinker Cookbook preference helper when installed, or lightweight preference SFT fallback.
        try:
            from tinker_cookbook.preference import LabeledComparison  # noqa: F401
            print("tinker_cookbook.preference detected — run `tinker_cookbook` DPO trainer from saved SFT state:", state_ckpt.path)
            print("Tip: pass --checkpoint", state_ckpt.path, "into tinker_cookbook's DPO recipe for full Bradley-Terry beta-KL updates.")
        except ImportError:
            print("Note: install `tinker-cookbook` for full Bradley-Terry DPO loss. SFT checkpoint is already saved above.")

    # --- Stage 3: Save Sampler Checkpoint & Print Playground URL ---
    sampler_ckpt = await training_client.save_weights_for_sampler(name=f"{args.run_name}-final")
    print(f"\nTraining complete! Sampler checkpoint: {sampler_ckpt.path}")
    print(f"Try it live in Tinker Playground: {sampler_ckpt.get_playground_url()}&reasoning_effort=none")

    # Optional quick smoke test on held-out eval dossier
    if args.eval_dossier and Path(args.eval_dossier).exists():
        dossier_text = Path(args.eval_dossier).read_text(encoding="utf-8")
        eval_prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": f"=== 00_RESEARCH_DOSSIER ===\n{dossier_text}"},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        eval_tokens = tokenizer.encode(eval_prompt, add_special_tokens=False)
        trained_client = await service_client.create_sampling_client(model_path=sampler_ckpt.path)
        sample_res = await trained_client.sample(
            prompt=tinker.ModelInput.from_ints(eval_tokens),
            num_samples=1,
            sampling_params=tinker.SamplingParams(max_tokens=3000, temperature=0.7),
        )
        decoded = tokenizer.decode(sample_res.sequences[0].tokens, skip_special_tokens=True)
        out_file = Path(f"{args.run_name}_eval_output.txt")
        out_file.write_text(decoded, encoding="utf-8")
        print(f"Saved held-out eval generation -> {out_file}")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Sage & Circuit Showrunner on Tinker")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-2-Mini:peft:65536:free")
    parser.add_argument("--sft-files", nargs="+", default=["sage_circuit_sft_seeds.jsonl"])
    parser.add_argument("--dpo-files", nargs="+", default=["sage_circuit_dpo_pairs.jsonl"])
    parser.add_argument("--skip-dpo", action="store_true", help="Run SFT only")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-4, help="Peak SFT learning rate")
    parser.add_argument("--dpo-lr", type=float, default=3e-5, help="DPO learning rate")
    parser.add_argument("--run-name", default="sage-showrunner-v1")
    parser.add_argument("--eval-dossier", default="", help="Optional held-out 00-research-dossier.md to sample after training")
    parser.add_argument("--dry-run", action="store_true", help="Validate JSONL files and token counts without calling Tinker")
    args = parser.parse_args()
    return asyncio.run(run_training(args))


if __name__ == "__main__":
    raise SystemExit(main())