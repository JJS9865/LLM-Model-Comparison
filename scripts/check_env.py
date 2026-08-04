#!/usr/bin/env python3
"""Print the local experiment environment without exposing secrets."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import subprocess
import sys


PACKAGES = [
    "torch",
    "vllm",
    "transformers",
    "accelerate",
    "huggingface_hub",
    "hf_transfer",
    "openai",
    "jsonschema",
]


def version(name: str) -> str:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return "NOT_INSTALLED"


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"


def main() -> int:
    print(f"python={sys.version.split()[0]}")
    print(f"executable={sys.executable}")
    print(f"platform={platform.platform()}")
    print(f"hf_token_set={bool(os.environ.get('HF_TOKEN') or os.environ.get('HUGGINGFACE_HUB_TOKEN'))}")
    print()

    for package in PACKAGES:
        print(f"{package}={version(package)}")

    print()
    print("nvidia-smi:")
    print(run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

