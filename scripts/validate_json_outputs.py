#!/usr/bin/env python3
"""Validate JSON model outputs against experiment schemas.

Input can be either:
1. JSONL where each line is the model's JSON object itself, or
2. JSONL produced by run_prompt_eval.py, where each line contains a `response`
   field with the model output text.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


BLOCKS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["blocks"],
    "properties": {
        "blocks": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["cite", "analysis", "recommendation"],
                "properties": {
                    "cite": {"type": "string", "pattern": r"^CITE_\d+$"},
                    "analysis": {"type": "string", "minLength": 1},
                    "recommendation": {"type": "string", "minLength": 1},
                },
                "additionalProperties": False,
            },
        }
    },
    "additionalProperties": False,
}

UNKNOWN_EVIDENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["answer", "confidence", "missing_evidence"],
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"enum": ["high", "medium", "low"]},
        "missing_evidence": {"type": "array", "items": {"type": "string"}},
    },
    "additionalProperties": False,
}

SCHEMAS: dict[str, dict[str, Any]] = {
    "blocks": BLOCKS_SCHEMA,
    "unknown_evidence": UNKNOWN_EVIDENCE_SCHEMA,
    # Kept for older/manual result files. The current json_schema_cases.md uses
    # `blocks` and `unknown_evidence` rather than this full finding object.
    "hazop_finding": {
        "type": "object",
        "required": ["equipment_tag", "finding_count", "findings", "requires_expert_review"],
        "properties": {
            "equipment_tag": {"type": "string"},
            "finding_count": {"type": "integer", "minimum": 0},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["item", "status", "risk", "recommendation", "citations"],
                    "properties": {
                        "item": {"type": "string"},
                        "status": {"enum": ["normal", "abnormal", "unknown"]},
                        "risk": {"type": "string"},
                        "recommendation": {"type": "string"},
                        "citations": {"type": "array", "items": {"type": "string"}},
                    },
                    "additionalProperties": False,
                },
            },
            "requires_expert_review": {"type": "boolean"},
        },
        "additionalProperties": False,
    },
}

CASE_SCHEMA_MAP = {
    "J1": "blocks",
    "J2": "blocks",
    "J3": "unknown_evidence",
}

CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--schema",
        choices=["auto", *sorted(SCHEMAS)],
        default="auto",
        help="Schema to apply. `auto` maps prompt_eval case_id J1/J2/J3 to the matching schema.",
    )
    parser.add_argument("--jsonl", required=True, help="Raw JSONL or run_prompt_eval.py JSONL output.")
    parser.add_argument(
        "--response-field",
        default="response",
        help="Field containing model output text when validating run_prompt_eval.py rows.",
    )
    parser.add_argument(
        "--allow-code-fence",
        action="store_true",
        help="Allow a response wrapped in a single ```json code fence. By default, fenced output fails JSON-only validation.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        help="Validate only selected case id. Can be passed multiple times, e.g. --case-id J1 --case-id J2.",
    )
    return parser.parse_args()


def parse_model_json(value: Any, *, allow_code_fence: bool) -> tuple[Any | None, str | None]:
    if not isinstance(value, str):
        return value, None

    text = value.strip()
    if allow_code_fence:
        match = CODE_FENCE_RE.match(text)
        if match:
            text = match.group(1).strip()
    elif text.startswith("```"):
        return None, "response is wrapped in a Markdown code fence"

    try:
        return json.loads(text), None
    except json.JSONDecodeError as exc:
        return None, f"JSON_PARSE_ERROR: {exc}"


def schema_name_for_row(args: argparse.Namespace, row: dict[str, Any]) -> str | None:
    if args.schema != "auto":
        return args.schema
    case_id = str(row.get("case_id", ""))
    return CASE_SCHEMA_MAP.get(case_id)


def label_for_row(line_no: int, row: Any) -> str:
    if isinstance(row, dict) and row.get("case_id"):
        model = row.get("model", "<unknown_model>")
        return f"line={line_no} model={model} case={row.get('case_id')}"
    return f"line={line_no}"


def main() -> int:
    args = parse_args()
    path = Path(args.jsonl)

    total = 0
    skipped = 0
    failed = 0

    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            failed += 1
            total += 1
            print(f"line={line_no}: ROW_JSON_PARSE_ERROR: {exc}")
            continue

        if args.case_id and isinstance(row, dict) and row.get("case_id") not in args.case_id:
            skipped += 1
            continue

        if isinstance(row, dict) and args.response_field in row:
            schema_name = schema_name_for_row(args, row)
            if schema_name is None:
                skipped += 1
                continue
            candidate, parse_error = parse_model_json(row[args.response_field], allow_code_fence=args.allow_code_fence)
        else:
            schema_name = args.schema if args.schema != "auto" else None
            if schema_name is None:
                skipped += 1
                continue
            candidate, parse_error = parse_model_json(row, allow_code_fence=args.allow_code_fence)

        total += 1
        label = label_for_row(line_no, row)
        if parse_error:
            failed += 1
            print(f"{label}: {parse_error}")
            continue

        validator = Draft202012Validator(SCHEMAS[schema_name])
        errors = sorted(validator.iter_errors(candidate), key=lambda err: list(err.path))
        if errors:
            failed += 1
            for error in errors:
                location = ".".join(str(part) for part in error.path) or "<root>"
                print(f"{label}: SCHEMA_ERROR schema={schema_name} at {location}: {error.message}")

    passed = total - failed
    print(f"total={total}")
    print(f"passed={passed}")
    print(f"failed={failed}")
    print(f"skipped={skipped}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
