"""Apply Hugging Face Hub endpoint before transformers/huggingface_hub are imported."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Repo root: …/SliceTool (directory that contains main.py and hf_mirror.json)
REPO_ROOT = Path(__file__).resolve().parent.parent
MIRROR_URL = "https://hf-mirror.com"
CONFIG_NAME = "hf_mirror.json"


def repo_config_path() -> Path:
    return REPO_ROOT / CONFIG_NAME


def read_use_mirror_from_file() -> bool:
    p = repo_config_path()
    if not p.is_file():
        return True
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return bool(data.get("use_mirror", True))
    except Exception:
        return True


def write_use_mirror(use_mirror: bool) -> None:
    p = repo_config_path()
    p.write_text(
        json.dumps({"use_mirror": use_mirror}, indent=2),
        encoding="utf-8",
    )


def apply_hf_mirror_defaults() -> None:
    """
    If HF_ENDPOINT is not set, point Hub traffic to hf-mirror.com when allowed.
    Call once at process start (main.py / __main__.py) and again before first SAM load.

    Also sets longer Hugging Face Hub HTTP timeouts by default (overridable via env).
    huggingface_hub reads these when first imported — must run before transformers/hub import.
    """
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # Default hub uses 10s; slow links / SSL handshake often need more (ConnectTimeout).
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
    if os.environ.get("HF_ENDPOINT"):
        return
    if os.environ.get("SLICETOOL_USE_HF_MIRROR", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return
    if not read_use_mirror_from_file():
        return
    os.environ["HF_ENDPOINT"] = MIRROR_URL
