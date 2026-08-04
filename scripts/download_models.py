#!/usr/bin/env python3
"""Download or metadata-check the model candidates for this experiment.

Default behavior is metadata-only. Use --download to fetch model files.
The Hugging Face token must be provided via HF_TOKEN or HUGGINGFACE_HUB_TOKEN.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


MODELS = [
    "openai/gpt-oss-20b",
    "google/gemma-4-31B-it",
    "google/gemma-4-31B-it-assistant",
    "google/gemma-4-26B-A4B-it",
    "google/gemma-4-26B-A4B-it-assistant",
]


def model_dir_name(model_id: str) -> str:
    return model_id.replace("/", "--")


def get_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="*",
        default=MODELS,
        help="HF model IDs to check/download. Defaults to all experiment models.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parents[1] / "hf_models"),
        help="Local directory for downloaded model snapshots.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Actually download model files. Without this flag, only repo metadata is checked.",
    )
    parser.add_argument(
        "--ignore-patterns",
        nargs="*",
        default=["*.msgpack", "*.h5", "*.ot", "*.onnx"],
        help="Patterns to skip during snapshot download.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    token = get_token()
    api = HfApi(token=token)
    out_dir = Path(args.out_dir).resolve()

    print(f"token_set={bool(token)}")
    print(f"out_dir={out_dir}")
    print(f"mode={'download' if args.download else 'metadata-only'}")
    print()

    failures: list[tuple[str, str]] = []

    for model_id in args.models:
        print(f"[{model_id}]")
        try:
            info = api.model_info(model_id)
            siblings = getattr(info, "siblings", []) or []
            filenames = [s.rfilename for s in siblings]
            print(f"  ok: repo visible")
            print(f"  files: {len(filenames)}")
            for name in filenames[:8]:
                print(f"    - {name}")
            if len(filenames) > 8:
                print(f"    ... {len(filenames) - 8} more")

            if args.download:
                local_dir = out_dir / model_dir_name(model_id)
                path = snapshot_download(
                    repo_id=model_id,
                    token=token,
                    local_dir=local_dir,
                    ignore_patterns=args.ignore_patterns,
                    max_workers=8,
                )
                print(f"  downloaded: {path}")
        except Exception as exc:  # noqa: BLE001
            failures.append((model_id, str(exc)))
            print(f"  FAILED: {exc}")
        print()

    if failures:
        print("failures:")
        for model_id, error in failures:
            print(f"  - {model_id}: {error}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

