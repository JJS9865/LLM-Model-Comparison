#!/usr/bin/env python3
"""Preview natural-language responses from an OpenAI-compatible vLLM server.

This script is not the official serving benchmark. Use it when you want to
inspect actual model responses for a few fixed prompts, optionally with
GPT-OSS reasoning_effort. Timing and token counts are recorded only as
metadata for debugging.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You are a benchmark assistant. Follow the user instruction exactly. Do not add extra sections or explanations."""


PREVIEW_CASES = [
    {
        "id": "short_prompt",
        "description": "Short instruction for quick response-shape inspection.",
        "prompt": """Write exactly 120 words explaining why regular exercise is beneficial. Use plain English.""",
    },
    {
        "id": "medium_prompt",
        "description": "Medium instruction with several constraints for response-shape inspection.",
        "prompt": """Summarize the following meeting note in exactly 8 bullet points. Each bullet should be one sentence.

Meeting note:
The product team discussed the upcoming dashboard release. The main goals are to improve page load time, reduce confusing navigation, and make export workflows easier for users. Engineering reported that the API cache is working in staging but needs more load testing. Design reported that the filter panel has been simplified and that two labels still need review. Customer support shared that users often ask where downloaded reports are stored. The release manager proposed a staged rollout starting with internal users, then selected customers, then general availability. The team agreed to prepare a rollback plan, update documentation, and review analytics after the first week.""",
    },
    {
        "id": "long_context",
        "description": "Longer context with extraction and synthesis for response-shape inspection.",
        "prompt": """Read the context and produce exactly 10 concise bullet points. Focus on concrete actions, risks, and decisions.

Context:
A software team is preparing a migration from an old reporting service to a new analytics service. The old service uses batch jobs that run every night, while the new service supports near-real-time updates. The migration must preserve existing customer report formats for at least three months. Some customers rely on CSV exports with specific column names, and the support team warned that changing these columns without notice would create many tickets. The data platform team said the new event pipeline can handle the expected volume, but peak traffic during month-end closing has not been tested. Security asked the team to verify access control rules before enabling self-service dashboards. Finance wants an audit trail for report downloads. Product wants the beta to include ten internal users and five external customers. Engineering proposed feature flags so traffic can be shifted gradually. QA requested a synthetic dataset that includes missing values, duplicate records, and unusually large accounts. Documentation will need screenshots, migration notes, and a troubleshooting guide. The release manager said the launch should not happen on Friday because on-call coverage is weaker over the weekend. The team agreed to run load tests, validate permissions, keep the legacy service available during the beta, and define rollback criteria before expanding access.""",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preview natural-language model responses; not a latency benchmark.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument(
        "--omit-responses",
        action="store_true",
        help="Do not include full model response text in JSONL output. By default responses are saved.",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="Pass GPT-OSS reasoning effort through chat_template_kwargs for response preview runs.",
    )
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parents[1] / "results" / "raw" / "response_preview_results.jsonl"),
    )
    return parser.parse_args()


def chat_completions_url(base_url: str) -> str:
    return base_url.rstrip("/") + "/chat/completions"


def post_json(url: str, payload: dict[str, Any], api_key: str, timeout: float) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {error_body}") from exc
    return json.loads(body)


def build_payload(args: argparse.Namespace, case: dict[str, str]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": case.get("system_prompt") or SYSTEM_PROMPT},
            {"role": "user", "content": case["prompt"]},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.reasoning_effort:
        # vLLM ChatCompletionRequest exposes reasoning_effort as a top-level
        # OpenAI-compatible field and merges it into chat_template_kwargs.
        # Keeping both fields makes the request explicit for GPT-OSS templates
        # that read `reasoning_effort` directly.
        payload["reasoning_effort"] = args.reasoning_effort
        payload["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
    return payload


def preview_chat(args: argparse.Namespace, case: dict[str, str]) -> dict[str, Any]:
    payload = build_payload(args, case)
    started = time.perf_counter()
    response = post_json(chat_completions_url(args.base_url), payload, args.api_key, args.timeout)
    elapsed = time.perf_counter() - started

    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    usage = response.get("usage") or {}
    completion_tokens = usage.get("completion_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    total_tokens = usage.get("total_tokens")
    tokens_per_sec = completion_tokens / elapsed if completion_tokens else None

    row = {
        "model": args.model,
        "case_id": case["id"],
        "case_description": case["description"],
        "reasoning_effort": args.reasoning_effort,
        "reasoning_sent_in_payload": bool(args.reasoning_effort),
        "elapsed_sec": elapsed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_per_sec": tokens_per_sec,
        "chars": len(content),
    }
    if not args.omit_responses:
        row["response"] = content
    return row


def main() -> int:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with out_path.open("a", encoding="utf-8") as fh:
        for case in PREVIEW_CASES:
            for _ in range(args.repeats):
                row = preview_chat(args, case)
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    latencies = [row["elapsed_sec"] for row in rows]
    speeds = [row["tokens_per_sec"] for row in rows if row["tokens_per_sec"] is not None]
    print(f"wrote={out_path}")
    print(f"model={args.model}")
    print(f"reasoning_effort={args.reasoning_effort}")
    print(f"count={len(rows)}")
    print(f"elapsed_avg={statistics.mean(latencies):.3f}s")
    print(f"elapsed_p50={statistics.median(latencies):.3f}s")
    if speeds:
        print(f"debug_tokens_per_sec_avg={statistics.mean(speeds):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
