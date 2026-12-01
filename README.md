# Sage & Circuit Showrunner

Fine-tuning pipeline, anti-loop GRPO/PPO verifier, and GPU deployment guide for **Sage & Circuit Showrunner** (`thinkingmachines/Inkling-2-Mini`, LoRA rank-16) — a niche showrunner model built for the [Sage & Circuit](https://www.youtube.com/@sageandcircuit) educational music-video workflow ([`sage-circuit-productions`](https://github.com/thelaggingway/sage-circuit-productions)).

## Artifacts & Privacy Layout

| Asset | Location | Visibility |
|---|---|---|
| **LoRA Adapter Weights (v1.3)** | [`thelaggingway/sage-circuit-showrunner-v1-3`](https://huggingface.co/thelaggingway/sage-circuit-showrunner-v1-3) | Public |
| **Training & Eval Dataset** | `thelaggingway/sage-circuit-showrunner-dataset` (Hugging Face) | **Private** |
| **Code, Scorers & Serving Docs** | [`thelaggingway/sage-circuit-showrunner`](https://github.com/thelaggingway/sage-circuit-showrunner) | Public |
| **Paid Tinker Sampler URI** | `tinker://14105c0a-397c-5d2e-91f4-7ee8fe43717c:train:0/sampler_weights/sage-circuit-showrunner-v1-3` | Private (Tinker) |

---

## Quickstart: Load on Any Supported GPU (`Inkling-2-Mini` + v1.3 LoRA)

### 1. Hardware Requirements
- **Base model:** [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Apache 2.0) — 24-layer looped MoE (middle 12 layers run 3 passes → 48 effective layers, 48 per-pass KV caches), **26.4B total / 3.4B active (5.4B effective active)** parameters, distributed as a **~20 GB** mixed NVFP4 + MXFP8 checkpoint.
- **LoRA adapter:** ~742 MB (`r=16`, `lora_alpha=32`, `target_modules="all-linear"`).
- **Recommended GPU:** Any single **NVIDIA Blackwell (RTX 5090 32GB, B200, GB200)**, **Hopper (H100 80GB, H200)**, or **DGX Spark** with **32 GB+ VRAM** (20 GB base + 0.74 GB adapter + KV cache headroom).

### 2. Convert Tinker External Weights to PEFT/vLLM Format (One-Time, Runs on CPU)
Tinker's `external_weights` export uses Tinker-internal module names. Remap them to standard PEFT/vLLM names using [`tinker_cookbook.weights.build_lora_adapter`](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/lora-adapter/) (reads only the base config, not weights):

```bash
pip install -r requirements.txt
python3 scripts/convert_tinker_to_peft.py \
  --hf-adapter thelaggingway/sage-circuit-showrunner-v1-3 \
  --base-model thinkingmachines/Inkling-2-Mini \
  --output-dir ./peft_adapter
```

### 3. Serve with vLLM (Recommended for GPU)
Using the official [`vllm/vllm-openai:inkling-2-mini`](https://vllm.ai/blog/2026-11-20-inkling2-mini) Docker image:

```bash
./scripts/serve_vllm.sh ./peft_adapter
```

Or run Docker directly:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  -v $(pwd)/peft_adapter:/adapters/showrunner-v1-3:ro \
  vllm/vllm-openai:inkling-2-mini thinkingmachines/Inkling-2-Mini \
  --enable-lora --max-lora-rank 16 \
  --lora-modules showrunner-v1-3=/adapters/showrunner-v1-3 \
  --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice
```

### 4. Query the Running Server (or Tinker Serverless API)
This adapter was trained with **zero-thinking (`reasoning_effort="none"`)**:

```bash
# Local GPU (vLLM)
python3 scripts/infer.py --backend vllm --brief path/to/00_RESEARCH_BRIEF.md

# Or zero-GPU via paid Tinker API
export TINKER_API_KEY="your-key"
python3 scripts/infer.py --backend tinker --brief path/to/00_RESEARCH_BRIEF.md
```

### Optional: Merge Adapter into a Standalone Checkpoint
To avoid the ~20% runtime LoRA overhead (or export to GGUF / `transformers serve`), merge once on CPU using `AutoModelForImageTextToText` + `PeftModel.merge_and_unload()` or [`tinker_cookbook.weights.build_hf_model`](https://tinker-docs.thinkingmachines.ai/cookbook/deployment/export-hf/).

---

## Consolidated Learnings (Base → v1.3)

### Blind Held-Out Progression (`max_tokens=2200`, `temperature=0.6`, `seed=42`)

| Version | Tier / Stage | *The Arrow* (7-pt) | *Forty-Nine* (7-pt) | Strict Anti-Loop Mean | Key Lesson |
|---|---|---:|---:|---:|---|
| Base | `Inkling-2-Mini` | 0.143 (1/7) | 0.143 (1/7) | — | Does not know the 7-section showrunner schema |
| v1.0 | Free SFT (`r=32`, 6 gold) | 0.143 (1/7) | 0.571 (4/7) | — | Too few examples + high rank caused truncation |
| v1.1 | Free SFT (`r=16`, 24 raw) | 1.000 (7/7) | 0.857 (6/7) | — | 24 examples unlocked schema, but raw formatting caused Section 06 loop |
| v1.2 | Paid SFT (`r=16`, 24 norm) | 0.857 (6/7) | 1.000 (7/7) | 0.440 (0.35 / 0.53) | Normalized data gave clean stops, but left style-tag loops & 73w cold open |
| **v1.3** | **Paid GRPO + SFT Anchor** | **0.857 (6/7)** | **0.714 (5/7)** | **0.705 (0.73 / 0.68)** | **2 on-policy PPO steps + 1 SFT anchor eliminated all repetition loops** |

### Key Technical Takeaways
1. **Data normalization beats rank scaling:** Dropping LoRA rank from `r=32` to `r=16` while normalizing all 24 packs cleanly fixed truncation and stabilized CE loss (`1.2269 → 0.9307`).
2. **Short on-policy PPO/GRPO kills SFT loops:** Sampling real v1.2 rollouts at `temperature=0.75` exposed actual failure loops (Section 04 style loops, Section 07 pipe-header loops). Pairing those exact failures (`adv=-1.0`) against clean stops (`adv=+1.0`) for just 2 PPO steps (`lr=2.5e-5`) + 1 SFT anchor (`lr=4.0e-5`) stamped out every repetition loop and locked *The Arrow*'s cold open to 28 words.
3. **Tinker RL API specifics:** With `loss_fn="ppo"`, pass `target_tokens` (`int64`), `logprobs` (`float32`), and `advantages` (`float32`) — never `weights`. Compute exact per-token logprobs via `/api/v1/forward` (`cross_entropy`) rather than deprecated `/api/v1/asample`.
4. **Zero-thinking inference:** Always invoke with `reasoning_effort="none"` (or token prefix `[200001, 200004]`) to match training.
5. **Known v1.3 quirks to watch for:** Payoffs (14–17w) and *Forty-Nine*'s cold open (17w) can run slightly tighter than the 22w baseline floor; verify Section 06 doesn't echo Section 04 and that all 7 `[L1]–[L7]` rows appear in Section 07.
