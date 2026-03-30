"""Zero-shot object category hints for cropped regions (Chinese CLIP)."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from slicetool.segment import ElementRegion

DEFAULT_MODEL_ID = "OFA-Sys/chinese-clip-vit-base-patch16"

# 零样本候选：越贴近你的素材越好；可按项目改成「剑」「技能图标」等
DEFAULT_CANDIDATE_LABELS_ZH: List[str] = [
    "人物或角色",
    "动物",
    "植物或花草",
    "建筑或房屋",
    "交通工具",
    "武器或手持道具",
    "食物",
    "家具",
    "电子设备",
    "衣服或饰品",
    "游戏技能图标或按钮",
    "文字或数字",
    "光效或魔法特效",
    "地形或石块",
    "天空云朵或背景",
    "其他物品",
]

_clip_model = None
_clip_processor = None
_clip_model_id: Optional[str] = None
_clip_device = None


def clip_dependencies_message() -> str:
    return (
        "图元识别需要 PyTorch 与 transformers（与 SAM 相同依赖）。请执行：\n"
        "  pip install -r requirements-sam.txt\n"
        "首次会从 Hugging Face 下载中文 CLIP 模型（约数百 MB）。"
    )


def default_candidate_labels_zh() -> List[str]:
    return list(DEFAULT_CANDIDATE_LABELS_ZH)


def peek_clip_loaded(model_id: Optional[str] = None) -> bool:
    if _clip_model is None or _clip_processor is None:
        return False
    if model_id is None:
        return True
    return _clip_model_id == model_id


def instantiate_clip() -> Tuple[Any, Any, Any, str]:
    """
    Load Chinese CLIP weights; does not assign module cache.
    Returns (model, processor, torch.device, model_id).
    """
    from slicetool.hf_env import apply_hf_mirror_defaults
    from slicetool.sam_predict import _patch_torch_load_for_hub_checkpoints

    apply_hf_mirror_defaults()
    try:
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor
    except ImportError as e:
        raise ImportError(clip_dependencies_message()) from e

    _patch_torch_load_for_hub_checkpoints()
    mid = os.environ.get("SLICETOOL_CLIP_MODEL", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    dev_s = os.environ.get("SLICETOOL_CLIP_DEVICE", "").strip().lower()
    if dev_s in ("cpu", "cuda", "cuda:0"):
        device = torch.device(dev_s)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    from slicetool.hf_load import from_pretrained_resilient

    try:
        proc = from_pretrained_resilient(ChineseCLIPProcessor.from_pretrained, mid)
        model = from_pretrained_resilient(ChineseCLIPModel.from_pretrained, mid).to(
            device
        )
    except Exception as e:
        raise RuntimeError(
            f"加载中文 CLIP 失败（模型 {mid}）。请检查网络与 HF 镜像设置。\n{e}"
        ) from e

    model.eval()
    return model, proc, device, mid


def install_clip(model: Any, processor: Any, device: Any, model_id: str) -> None:
    global _clip_model, _clip_processor, _clip_model_id, _clip_device
    _clip_model = model
    _clip_processor = processor
    _clip_model_id = model_id
    _clip_device = device


def region_to_pil_for_clip(image_bgr: np.ndarray, reg: "ElementRegion") -> Image.Image:
    """Masked crop composited on neutral gray (helps CLIP see object shape)."""
    h_img, w_img = image_bgr.shape[:2]
    x, y, w, h = reg.x, reg.y, reg.w, reg.h
    x = max(0, min(x, w_img - 1))
    y = max(0, min(y, h_img - 1))
    w = max(1, min(w, w_img - x))
    h = max(1, min(h, h_img - y))
    crop = image_bgr[y : y + h, x : x + w].copy()
    m = reg.mask
    if m.shape[0] != h or m.shape[1] != w:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = (np.clip(m.astype(np.float32), 0, 255) / 255.0)[..., np.newaxis]
    gray = np.full_like(crop, 128, dtype=np.uint8)
    comp = (crop.astype(np.float32) * alpha + gray.astype(np.float32) * (1.0 - alpha))
    comp = np.clip(comp + 0.5, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(comp, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _get_clip():
    mid = os.environ.get("SLICETOOL_CLIP_MODEL", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID
    if peek_clip_loaded(mid) and _clip_device is not None:
        return _clip_model, _clip_processor, _clip_device

    model, proc, device, resolved = instantiate_clip()
    install_clip(model, proc, device, resolved)
    return model, proc, device


def _parse_labels(lines: Sequence[str]) -> List[str]:
    out: List[str] = []
    for line in lines:
        s = line.strip()
        if s and s not in out:
            out.append(s)
    return out


def recognize_regions(
    image_bgr: np.ndarray,
    regions: Sequence["ElementRegion"],
    candidate_labels: Sequence[str],
    *,
    batch_size: int = 8,
) -> List[Tuple[str, float]]:
    """
    Fill each region's ``label`` / ``label_score`` with the best-matching candidate (zero-shot).
    Returns parallel list of (label, score) for each region (same order).
    """
    labels = _parse_labels(candidate_labels)
    if not labels:
        labels = default_candidate_labels_zh()
    if not regions:
        return []

    model, processor, device = _get_clip()
    import torch

    bs = max(1, int(batch_size))
    try:
        bs = int(os.environ.get("SLICETOOL_CLIP_BATCH", str(bs)))
    except ValueError:
        pass
    bs = max(1, min(bs, 32))

    pils = [region_to_pil_for_clip(image_bgr, r) for r in regions]
    results: List[Tuple[str, float]] = []

    with torch.no_grad():
        t_inputs = processor(
            text=labels,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        t_inputs = {k: v.to(device) for k, v in t_inputs.items()}
        text_feat = model.get_text_features(**t_inputs)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()

        for start in range(0, len(pils), bs):
            batch_pils = pils[start : start + bs]
            img_inputs = processor(images=batch_pils, return_tensors="pt")
            img_inputs = {k: v.to(device) for k, v in img_inputs.items()}
            img_feat = model.get_image_features(**img_inputs)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            logits = logit_scale * (img_feat @ text_feat.T)
            probs = logits.softmax(dim=-1)

            for row in range(probs.shape[0]):
                pr = probs[row]
                j = int(torch.argmax(pr).item())
                score = float(pr[j].item())
                lab = labels[j]
                results.append((lab, score))
                ri = start + row
                if ri < len(regions):
                    r = regions[ri]
                    r.label = lab
                    r.label_score = score

    return results


def reset_clip_cache() -> None:
    global _clip_model, _clip_processor, _clip_model_id, _clip_device
    _clip_model = None
    _clip_processor = None
    _clip_model_id = None
    _clip_device = None
