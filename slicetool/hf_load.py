"""
Faster Hugging Face model loads: skip Hub round-trips when files are already cached,
and optional low_cpu_mem_usage=False for quicker weight materialization on capable machines.
"""

from __future__ import annotations

import os
from typing import Any, Callable, TypeVar

T = TypeVar("T")

# Filenames that indicate weights are present in the local snapshot (single or sharded).
_WEIGHT_MARKER_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
    "flax_model.msgpack",
)


def hub_weights_look_cached(model_id: str) -> bool:
    """True if config + at least one weight index/file appears in the HF cache."""
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False

    def _ok(path: Any) -> bool:
        if path is None:
            return False
        s = str(path)
        if "no_exist" in s.lower() or s.endswith("NOT_FOUND"):
            return False
        return os.path.isfile(s)

    cfg = try_to_load_from_cache(repo_id=model_id, filename="config.json")
    if not _ok(cfg):
        return False
    for name in _WEIGHT_MARKER_FILES:
        p = try_to_load_from_cache(repo_id=model_id, filename=name)
        if _ok(p):
            return True
    return False


def extra_pretrained_kwargs(model_id: str, *, force_online: bool = False) -> dict[str, Any]:
    """
    Extra kwargs for ``*.from_pretrained`` / ``pipeline(..., model_kwargs=…)``.

    - ``local_files_only=True`` when cache looks complete (or SLICETOOL_HF_LOCAL_ONLY=1),
      avoiding slow / failing Hub HEAD requests on startup.
    - ``low_cpu_mem_usage=False`` by default (SLICETOOL_FAST_MODEL_LOAD=0 to restore HF default).

    SLICETOOL_HF_ALWAYS_ONLINE=1 — never set local_files_only (always hit Hub metadata).
    """
    out: dict[str, Any] = {}
    if not force_online:
        always_online = os.environ.get(
            "SLICETOOL_HF_ALWAYS_ONLINE", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        env_local_only = os.environ.get(
            "SLICETOOL_HF_LOCAL_ONLY", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        if not always_online and (env_local_only or hub_weights_look_cached(model_id)):
            out["local_files_only"] = True

    fast = os.environ.get("SLICETOOL_FAST_MODEL_LOAD", "1").strip().lower()
    if fast not in ("0", "false", "no", "off"):
        out["low_cpu_mem_usage"] = False

    return out


def from_pretrained_resilient(
    load_fn: Callable[..., T],
    model_id: str,
    **extra_kw: Any,
) -> T:
    """
    Call ``load_fn(model_id, **merged_kw)``; if ``local_files_only`` was used and
    load fails (e.g. incomplete cache), retry once without it.
    """
    base = extra_pretrained_kwargs(model_id)
    merged: dict[str, Any] = {**base, **extra_kw}
    try:
        return load_fn(model_id, **merged)
    except Exception:
        if merged.pop("local_files_only", None) is True:
            retry_kw = {**extra_pretrained_kwargs(model_id, force_online=True), **extra_kw}
            return load_fn(model_id, **retry_kw)
        raise
