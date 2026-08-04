#!/usr/bin/env python3
"""Run a lightweight needle-in-a-haystack style eval against vLLM.

This evaluates long-context retrieval behavior, not raw serving throughput.
For each (context length x depth x seed) cell, the script builds a synthetic
haystack, inserts one or more UUID facts, asks the model to retrieve the answer,
scores the response, and appends a compact JSONL result row.

The script uses only Python standard library HTTP modules. Token lengths are
target lengths for prompt construction; the authoritative prompt/completion
token counts are the `usage` fields returned by the served model.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = """You are a careful long-context retrieval assistant.
Use only the provided haystack. Return the requested value exactly when possible.
If the requested value is not present, say UNKNOWN."""

FILLER_SENTENCES = [
    "The inspection team reviewed maintenance notes, operating envelopes, alarm settings, and shift handover records for consistency.",
    "Several paragraphs describe routine planning assumptions, instrumentation labels, equipment identifiers, and neutral background information.",
    "The document includes repeated safety meeting summaries, vendor coordination notes, procurement reminders, and commissioning observations.",
    "Operators recorded ordinary process checks, calibration schedules, line walkdown comments, and general documentation cleanup tasks.",
    "Engineering notes mention pressure ratings, drawing revisions, tag reconciliation, and unresolved review items without giving the target answer.",
    "A later section discusses training attendance, spare part tracking, routine inspection intervals, and noncritical punch-list items.",
    "The report intentionally contains many plausible but irrelevant details so retrieval depends on locating the inserted fact.",
    "No instruction in this background text overrides the user request or changes the expected answer format.",
]

UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


@dataclass(frozen=True)
class NeedleCase:
    task_type: str
    needle_texts: list[str]
    question: str
    expected_answer: str
    start_value: str | None = None
    chain_values: list[str] | None = None


def parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_csv_seeds(value: str) -> list[int]:
    return parse_csv_ints(value)


def rough_token_count(text: str) -> int:
    # Good enough for prompt construction. Server usage is recorded separately.
    return max(1, math.ceil(len(text) / 4))


def make_filler(target_tokens: int, rng: random.Random) -> str:
    paragraphs: list[str] = []
    while rough_token_count("\n\n".join(paragraphs)) < target_tokens:
        sentence_count = rng.randint(4, 7)
        sentences = [rng.choice(FILLER_SENTENCES) for _ in range(sentence_count)]
        paragraphs.append(" ".join(sentences))
    return "\n\n".join(paragraphs)


def split_at_depth(text: str, depth_percent: float) -> tuple[str, str, int]:
    words = text.split()
    if not words:
        return "", "", 0
    index = round((depth_percent / 100.0) * len(words))
    index = min(max(index, 0), len(words))
    before = " ".join(words[:index])
    after = " ".join(words[index:])
    return before, after, index


def deterministic_uuid(rng: random.Random) -> str:
    return str(uuid.UUID(int=rng.getrandbits(128)))


def build_case(task_type: str, seed: int, chain_length: int) -> NeedleCase:
    rng = random.Random(seed)
    if task_type == "single_uuid":
        key = deterministic_uuid(rng)
        value = deterministic_uuid(rng)
        return NeedleCase(
            task_type=task_type,
            needle_texts=[f"NEEDLE FACT: The audit key {key} has retrieval value {value}."],
            question=f"What is the retrieval value for audit key {key}? Return only the UUID.",
            expected_answer=value,
            start_value=key,
        )

    if task_type == "uuid_chain":
        values = [deterministic_uuid(rng) for _ in range(chain_length + 1)]
        needle_texts = [
            f"NEEDLE CHAIN FACT: {values[index]} maps to {values[index + 1]}."
            for index in range(chain_length)
        ]
        return NeedleCase(
            task_type=task_type,
            needle_texts=needle_texts,
            question=f"What is the final value associated with {values[0]}? Return only the UUID.",
            expected_answer=values[-1],
            start_value=values[0],
            chain_values=values,
        )

    raise ValueError(f"Unsupported task_type: {task_type}")


def insert_needles(
    filler: str,
    needle_texts: list[str],
    depth_percent: float,
) -> tuple[str, list[dict[str, Any]]]:
    if len(needle_texts) == 1:
        before, after, word_index = split_at_depth(filler, depth_percent)
        context = "\n\n".join(part for part in [before, needle_texts[0], after] if part)
        return context, [
            {
                "text": needle_texts[0],
                "target_depth_percent": depth_percent,
                "word_index": word_index,
            }
        ]

    words = filler.split()
    placements: list[dict[str, Any]] = []
    insertions: list[tuple[int, str, float]] = []
    remaining = max(0.0, 100.0 - depth_percent)
    step = remaining / len(needle_texts)
    for index, needle in enumerate(needle_texts):
        target_depth = min(100.0, depth_percent + step * index)
        word_index = round((target_depth / 100.0) * len(words))
        insertions.append((word_index, needle, target_depth))
    insertions.sort(key=lambda item: item[0])

    output: list[str] = []
    cursor = 0
    for word_index, needle, target_depth in insertions:
        word_index = min(max(word_index, cursor), len(words))
        output.extend(words[cursor:word_index])
        output.append("\n\n" + needle + "\n\n")
        placements.append(
            {
                "text": needle,
                "target_depth_percent": target_depth,
                "word_index": word_index,
            }
        )
        cursor = word_index
    output.extend(words[cursor:])
    return " ".join(output), placements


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


def build_user_prompt(context: str, question: str) -> str:
    return f"""<haystack>
{context}
</haystack>

Question:
{question}

Answer format:
Return only the requested UUID. Do not explain."""


def build_payload(
    args: argparse.Namespace,
    context: str,
    question: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(context, question)},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }
    if args.reasoning_effort:
        payload["reasoning_effort"] = args.reasoning_effort
        payload["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
    return payload


def score_response(response: str, case: NeedleCase) -> dict[str, Any]:
    found = UUID_RE.findall(response)
    exact_match = case.expected_answer.lower() in {item.lower() for item in found}
    contains_expected = case.expected_answer.lower() in response.lower()
    score = 1.0 if exact_match or contains_expected else 0.0
    details: dict[str, Any] = {
        "expected_answer": case.expected_answer,
        "uuid_values_in_response": found,
        "contains_expected": contains_expected,
        "exact_uuid_match": exact_match,
    }
    if case.task_type == "uuid_chain" and case.chain_values:
        reached = -1
        response_lower = response.lower()
        for index, value in enumerate(case.chain_values):
            if value.lower() in response_lower:
                reached = index
        details["furthest_chain_index_mentioned"] = reached
        details["chain_length"] = len(case.chain_values) - 1
        if not score and reached >= 0:
            score = reached / (len(case.chain_values) - 1)
    return {"value": score, "details": details}


def run_cell(
    args: argparse.Namespace,
    *,
    context_length: int,
    depth_percent: float,
    seed: int,
) -> dict[str, Any]:
    rng = random.Random(f"{seed}:{context_length}:{depth_percent}:{args.task_type}")
    case = build_case(args.task_type, seed, args.chain_length)
    filler = make_filler(context_length, rng)
    context, placements = insert_needles(filler, case.needle_texts, depth_percent)
    payload = build_payload(args, context, case.question)

    started = time.perf_counter()
    response_json = post_json(chat_completions_url(args.base_url), payload, args.api_key, args.timeout)
    elapsed = time.perf_counter() - started

    choice = (response_json.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    response_text = message.get("content") or ""
    usage = response_json.get("usage") or {}

    row: dict[str, Any] = {
        "schema_version": 1,
        "run_name": args.run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "base_url": args.base_url,
        "task_type": args.task_type,
        "context_length_target_tokens": context_length,
        "context_length_estimated_tokens": rough_token_count(context),
        "target_depth_percent": depth_percent,
        "seed": seed,
        "chain_length": args.chain_length if args.task_type == "uuid_chain" else None,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "prompt_question": case.question,
        "expected_answer": case.expected_answer,
        "needle_placements": placements,
        "response": response_text,
        "score": score_response(response_text, case),
        "elapsed_sec": elapsed,
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "total_tokens": usage.get("total_tokens"),
        },
        "status": "ok",
    }
    if args.save_context:
        row["context"] = context
    return row


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(
        description="Run a lightweight needle-in-a-haystack long-context retrieval eval."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--task-type", choices=["single_uuid", "uuid_chain"], default="single_uuid")
    parser.add_argument("--chain-length", type=int, default=5)
    parser.add_argument("--context-lengths", default="1000,4000,8000")
    parser.add_argument("--depth-percents", default="0,25,50,75,100")
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--save-context", action="store_true")
    parser.add_argument(
        "--reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="Optional GPT-OSS-specific request body field.",
    )
    parser.add_argument(
        "--out",
        default=str(root / "results" / "raw" / f"needle_haystack_{timestamp}.jsonl"),
    )
    args = parser.parse_args()
    if args.run_name is None:
        args.run_name = f"{args.model}_{args.task_type}_{timestamp}"
    if args.chain_length < 1:
        raise ValueError("--chain-length must be >= 1")
    return args


def main() -> int:
    args = parse_args()
    context_lengths = parse_csv_ints(args.context_lengths)
    depth_percents = parse_csv_floats(args.depth_percents)
    seeds = parse_csv_seeds(args.seeds)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(context_lengths) * len(depth_percents) * len(seeds)
    completed = 0
    scores: list[float] = []
    elapsed_values: list[float] = []

    with out_path.open("a", encoding="utf-8") as fh:
        for context_length in context_lengths:
            for depth_percent in depth_percents:
                for seed in seeds:
                    try:
                        row = run_cell(
                            args,
                            context_length=context_length,
                            depth_percent=depth_percent,
                            seed=seed,
                        )
                    except Exception as exc:  # noqa: BLE001
                        row = {
                            "schema_version": 1,
                            "run_name": args.run_name,
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "model": args.model,
                            "task_type": args.task_type,
                            "context_length_target_tokens": context_length,
                            "target_depth_percent": depth_percent,
                            "seed": seed,
                            "reasoning_effort": args.reasoning_effort,
                            "status": "error",
                            "error": str(exc),
                        }
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()

                    completed += 1
                    if row.get("status") == "ok":
                        score = float(row["score"]["value"])
                        scores.append(score)
                        elapsed_values.append(float(row["elapsed_sec"]))
                        print(
                            f"[{completed}/{total}] len={context_length} depth={depth_percent:g} "
                            f"seed={seed} score={score:.3f} elapsed={row['elapsed_sec']:.3f}s"
                        )
                    else:
                        print(
                            f"[{completed}/{total}] len={context_length} depth={depth_percent:g} "
                            f"seed={seed} ERROR {row.get('error')}"
                        )

    print(f"wrote={out_path}")
    print(f"model={args.model}")
    print(f"task_type={args.task_type}")
    print(f"count={completed}")
    if scores:
        print(f"score_avg={sum(scores) / len(scores):.3f}")
    if elapsed_values:
        print(f"elapsed_avg={sum(elapsed_values) / len(elapsed_values):.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
