#!/usr/bin/env python3
"""Run Sage & Circuit Showrunner v1.3 against either Tinker API or a local vLLM GPU server."""
import argparse
import os
from openai import OpenAI

SYSTEM_PROMPT = (
    "You are the Sage & Circuit Showrunner. Convert 00_RESEARCH_BRIEF into a complete "
    "production pack with all 7 required sections: 01_CONCEPT_LOCK, 02_ELEVENLABS_COLD_OPEN, "
    "03_SUNO_LYRICS, 04_SUNO_STYLE, 05_ELEVENLABS_PAYOFF, 06_VISUAL_AND_LYRIC_STYLE, "
    "07_TEACHING_LAYER. Produce all 7 sections cleanly with zero repetition loops."
)

TINKER_SAMPLER_URI = (
    "tinker://14105c0a-397c-5d2e-91f4-7ee8fe43717c:train:0/"
    "sampler_weights/sage-circuit-showrunner-v1-3"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--brief", required=True, help="Path to a 00_RESEARCH_BRIEF markdown/text file")
    parser.add_argument(
        "--backend",
        choices=["vllm", "tinker"],
        default="vllm",
        help="Target inference backend",
    )
    parser.add_argument("--base-url", default=None, help="Override OpenAI-compatible base URL")
    parser.add_argument("--model", default=None, help="Override model/adapter name")
    parser.add_argument("--max-tokens", type=int, default=2200)
    parser.add_argument("--temperature", type=float, default=0.6)
    args = parser.parse_args()

    with open(args.brief, "r", encoding="utf-8") as f:
        brief_text = f.read()

    if args.backend == "tinker":
        base_url = args.base_url or "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
        api_key = os.environ["TINKER_API_KEY"]
        model = args.model or TINKER_SAMPLER_URI
    else:
        base_url = args.base_url or "http://localhost:8000/v1"
        api_key = os.environ.get("VLLM_API_KEY", "dummy")
        model = args.model or "showrunner-v1-3"

    client = OpenAI(base_url=base_url, api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": brief_text},
        ],
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        extra_body={"reasoning_effort": "none"},
    )
    print(resp.choices[0].message.content)


if __name__ == "__main__":
    main()
