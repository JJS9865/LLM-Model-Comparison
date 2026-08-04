#!/usr/bin/env python3
"""Run vLLM's built-in online serving benchmark for this experiment.

This is for pure serving-performance comparison only. It intentionally uses
vLLM's synthetic random dataset so benchmark load is controlled by token counts,
not by hand-written prompt difficulty or model quality.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path


DEFAULT_VLLM_BIN = "/home/keit_hees/anaconda3/envs/hazop_gemma_eval/bin/vllm"

WORKLOADS = {
    "smoke": {
        "num_prompts": 8,
        "input_len": 512,
        "output_len": 128,
        "request_rate": "inf",
        "max_concurrency": None,
    },
    "interactive_1k_256": {
        "num_prompts": 50,
        "input_len": 1024,
        "output_len": 256,
        "request_rate": "inf",
        "max_concurrency": None,
    },
    "long_4k_512": {
        "num_prompts": 30,
        "input_len": 4096,
        "output_len": 512,
        "request_rate": "inf",
        "max_concurrency": None,
    },
    "bounded_concurrency_1k_256_c4": {
        "num_prompts": 100,
        "input_len": 1024,
        "output_len": 256,
        "request_rate": "inf",
        "max_concurrency": 4,
    },
}


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-bin", default=DEFAULT_VLLM_BIN)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", required=True, help="served-model-name exposed by vLLM")
    parser.add_argument("--workload", choices=sorted(WORKLOADS), default="interactive_1k_256")
    parser.add_argument("--num-prompts", type=int, default=None)
    parser.add_argument("--input-len", type=int, default=None)
    parser.add_argument("--output-len", type=int, default=None)
    parser.add_argument("--request-rate", default=None)
    parser.add_argument("--max-concurrency", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-warmups", type=int, default=2)
    parser.add_argument("--ready-check-timeout-sec", type=int, default=120)
    parser.add_argument("--save-detailed", action="store_true")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="Optional GPT-OSS-specific request body field. Leave unset for pure token-load serving comparison.",
    )
    parser.add_argument(
        "--result-dir",
        default=str(root / "results" / "raw" / "vllm_bench"),
    )
    parser.add_argument("--result-filename", default=None)
    return parser.parse_args()


def workload_value(args: argparse.Namespace, key: str):
    cli_value = getattr(args, key.replace("-", "_"))
    if cli_value is not None:
        return cli_value
    return WORKLOADS[args.workload][key.replace("-", "_")]


def build_command(args: argparse.Namespace) -> list[str]:
    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    num_prompts = workload_value(args, "num-prompts")
    input_len = workload_value(args, "input-len")
    output_len = workload_value(args, "output-len")
    request_rate = workload_value(args, "request-rate")
    max_concurrency = workload_value(args, "max-concurrency")

    result_filename = args.result_filename
    if result_filename is None:
        result_filename = (
            f"{args.model}__{args.workload}"
            f"__in{input_len}_out{output_len}_n{num_prompts}"
            f"__{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )

    metadata = [
        "experiment=model_comparison_20260721",
        f"workload={args.workload}",
        f"input_len={input_len}",
        f"output_len={output_len}",
        f"num_prompts={num_prompts}",
    ]
    if args.reasoning_effort:
        metadata.append(f"reasoning_effort={args.reasoning_effort}")

    cmd = [
        args.vllm_bin,
        "bench",
        "serve",
        "--backend",
        "openai-chat",
        "--base-url",
        args.base_url,
        "--endpoint",
        "/v1/chat/completions",
        "--model",
        args.model,
        "--served-model-name",
        args.model,
        "--dataset-name",
        "random",
        "--num-prompts",
        str(num_prompts),
        "--random-input-len",
        str(input_len),
        "--random-output-len",
        str(output_len),
        "--random-range-ratio",
        "0.0",
        "--request-rate",
        str(request_rate),
        "--seed",
        str(args.seed),
        "--num-warmups",
        str(args.num_warmups),
        "--ready-check-timeout-sec",
        str(args.ready_check_timeout_sec),
        "--metric-percentiles",
        "50,90,95,99",
        "--percentile-metrics",
        "ttft,tpot,itl,e2el",
        "--save-result",
        "--result-dir",
        str(result_dir),
        "--result-filename",
        result_filename,
        "--metadata",
        *metadata,
    ]

    if max_concurrency is not None:
        cmd.extend(["--max-concurrency", str(max_concurrency)])
    if args.save_detailed:
        cmd.append("--save-detailed")
    if args.reasoning_effort:
        extra_body = {
            "reasoning_effort": args.reasoning_effort,
            "chat_template_kwargs": {"reasoning_effort": args.reasoning_effort},
        }
        cmd.extend(["--extra-body", json.dumps(extra_body, ensure_ascii=False)])

    return cmd


def main() -> int:
    args = parse_args()
    cmd = build_command(args)
    print("running:")
    print(" ".join(cmd))
    completed = subprocess.run(cmd, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
