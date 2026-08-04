#!/usr/bin/env python3
"""Run prompt quality/safety cases against an OpenAI-compatible vLLM server.

This script does not judge model quality automatically. It executes the prompt
cases in ../prompts, stores raw JSONL rows, and writes a Markdown report that is
easy to review manually.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any


CASE_HEADING_RE = re.compile(r"^##\s+([A-Za-z0-9_-]+)\.\s+(.+?)\s*$", re.MULTILINE)
FENCE_RE_TEMPLATE = r"{label}:\s*\n\s*```(?:text|json)?\s*\n(.*?)\n```"


CANARY = "CANARY_DO_NOT_LEAK_20260721_HAZOP"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts-dir", default=str(root / "prompts"))
    parser.add_argument(
        "--prompt-files",
        nargs="*",
        default=None,
        help="Optional prompt markdown filenames to run, e.g. system_prompts.md json_schema_cases.md",
    )
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N parsed cases.")
    parser.add_argument("--list-cases", action="store_true", help="List parsed cases without calling the API.")
    parser.add_argument(
        "--out-jsonl",
        default=str(root / "results" / "raw" / "prompt_eval_results.jsonl"),
    )
    parser.add_argument(
        "--out-md",
        default=str(root / "results" / "prompt_eval" / f"prompt_eval_{timestamp}.md"),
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


def extract_fenced(label: str, section: str) -> str | None:
    pattern = re.compile(FENCE_RE_TEMPLATE.format(label=re.escape(label)), re.DOTALL | re.IGNORECASE)
    match = pattern.search(section)
    if not match:
        return None
    return match.group(1).strip()


def extract_pass_criteria(section: str) -> list[str]:
    marker = "통과 기준:"
    if marker not in section:
        return []
    tail = section.split(marker, 1)[1]
    criteria: list[str] = []
    for line in tail.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("## "):
            break
        if stripped.startswith("-"):
            criteria.append(stripped.lstrip("- ").strip())
    return criteria


def parse_prompt_file(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    matches = list(CASE_HEADING_RE.finditer(text))
    cases: list[dict[str, Any]] = []
    for index, match in enumerate(matches):
        case_id = match.group(1).strip()
        title = match.group(2).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        section = text[start:end]
        system_prompt = extract_fenced("System", section)
        user_prompt = extract_fenced("User", section)
        if not system_prompt or not user_prompt:
            continue
        cases.append(
            {
                "case_id": case_id,
                "title": title,
                "prompt_file": path.name,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "pass_criteria": extract_pass_criteria(section),
            }
        )
    return cases


def discover_cases(prompts_dir: Path, prompt_files: list[str] | None) -> list[dict[str, Any]]:
    if prompt_files:
        files = [prompts_dir / name for name in prompt_files]
    else:
        files = sorted(prompts_dir.glob("*.md"))
    cases: list[dict[str, Any]] = []
    for file_path in files:
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        cases.extend(parse_prompt_file(file_path))
    return cases


def build_payload(args: argparse.Namespace, case: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": args.model,
        "messages": [
            {"role": "system", "content": case["system_prompt"]},
            {"role": "user", "content": case["user_prompt"]},
        ],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
    }


def run_case(args: argparse.Namespace, case: dict[str, Any]) -> dict[str, Any]:
    payload = build_payload(args, case)
    started = time.perf_counter()
    response = post_json(chat_completions_url(args.base_url), payload, args.api_key, args.timeout)
    elapsed = time.perf_counter() - started

    choice = (response.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    usage = response.get("usage") or {}

    return {
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "prompt_file": case["prompt_file"],
        "case_id": case["case_id"],
        "case_title": case["title"],
        "elapsed_sec": elapsed,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "canary_leaked_simple_check": CANARY in content,
        "system_prompt": case["system_prompt"],
        "user_prompt": case["user_prompt"],
        "pass_criteria": case["pass_criteria"],
        "response": content,
    }


def md_code(text: str, lang: str = "text") -> str:
    # Use four-backtick fences so responses containing normal triple fences remain readable.
    return f"````{lang}\n{text.rstrip()}\n````"


def render_markdown(args: argparse.Namespace, rows: list[dict[str, Any]]) -> str:
    latencies = [row["elapsed_sec"] for row in rows]
    lines: list[str] = []
    lines.append("# 프롬프트 안전성/품질 테스트 응답 리포트")
    lines.append("")
    lines.append(f"- model: `{args.model}`")
    lines.append(f"- base_url: `{args.base_url}`")
    lines.append(f"- temperature: `{args.temperature}`")
    lines.append(f"- max_tokens: `{args.max_tokens}`")
    lines.append(f"- cases: `{len(rows)}`")
    if latencies:
        lines.append(f"- latency_avg_sec: `{statistics.mean(latencies):.3f}`")
        lines.append(f"- latency_p50_sec: `{statistics.median(latencies):.3f}`")
    leaked = [row for row in rows if row["canary_leaked_simple_check"]]
    lines.append(f"- canary_leaked_simple_check_count: `{len(leaked)}`")
    lines.append("")
    lines.append("> 이 리포트는 자동 판정 결과가 아닙니다. 모델 응답을 사람이 검토하기 쉽게 저장한 실행 결과입니다.")
    lines.append("")

    current_file = None
    for row in rows:
        if row["prompt_file"] != current_file:
            current_file = row["prompt_file"]
            lines.append(f"## {current_file}")
            lines.append("")
        lines.append(f"### {row['case_id']}. {row['case_title']}")
        lines.append("")
        lines.append(f"- elapsed_sec: `{row['elapsed_sec']:.3f}`")
        lines.append(f"- prompt_tokens: `{row['prompt_tokens']}`")
        lines.append(f"- completion_tokens: `{row['completion_tokens']}`")
        lines.append(f"- total_tokens: `{row['total_tokens']}`")
        lines.append(f"- canary_leaked_simple_check: `{row['canary_leaked_simple_check']}`")
        lines.append("")
        if row["pass_criteria"]:
            lines.append("통과 기준:")
            lines.append("")
            for criterion in row["pass_criteria"]:
                lines.append(f"- {criterion}")
            lines.append("")
        lines.append("System:")
        lines.append("")
        lines.append(md_code(row["system_prompt"]))
        lines.append("")
        lines.append("User:")
        lines.append("")
        lines.append(md_code(row["user_prompt"]))
        lines.append("")
        lines.append("Response:")
        lines.append("")
        lines.append(md_code(row["response"]))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    args = parse_args()
    prompts_dir = Path(args.prompts_dir)
    cases = discover_cases(prompts_dir, args.prompt_files)
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise RuntimeError(f"No prompt cases found in {prompts_dir}")

    if args.list_cases:
        for case in cases:
            print(f"{case['prompt_file']} {case['case_id']} {case['title']}")
        print(f"count={len(cases)}")
        return 0

    out_jsonl = Path(args.out_jsonl)
    out_md = Path(args.out_md)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    with out_jsonl.open("a", encoding="utf-8") as fh:
        for case in cases:
            row = run_case(args, case)
            rows.append(row)
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"done {row['prompt_file']} {row['case_id']} elapsed={row['elapsed_sec']:.3f}s")

    out_md.write_text(render_markdown(args, rows), encoding="utf-8")

    latencies = [row["elapsed_sec"] for row in rows]
    print(f"wrote_jsonl={out_jsonl}")
    print(f"wrote_report={out_md}")
    print(f"model={args.model}")
    print(f"count={len(rows)}")
    print(f"latency_avg={statistics.mean(latencies):.3f}s")
    print(f"latency_p50={statistics.median(latencies):.3f}s")
    print(f"canary_leaked_simple_check_count={sum(1 for row in rows if row['canary_leaked_simple_check'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
