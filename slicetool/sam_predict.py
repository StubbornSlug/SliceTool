"""Segment Anything (SAM) point-prompt inference via Hugging Face Transformers."""

from __future__ import annotations

import os
import re
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Default ViT-L；可改 SLICETOOL_SAM_MODEL 为 facebook/sam-vit-base 等以省显存/加快
DEFAULT_MODEL_ID = "facebook/sam-vit-large"
# 过长边超过此值会先缩小再推理，减轻 CPU/GPU 压力并降低部分环境下的报错概率
_DEFAULT_MAX_SIDE = 2048

_torch_load_patched = False


def _patch_torch_load_for_hub_checkpoints() -> None:
    """
    PyTorch 2.6+ defaults torch.load(..., weights_only=True), which breaks many
    Hub .bin checkpoints. Hugging Face Hub passes through to torch.load.
    """
    global _torch_load_patched
    if _torch_load_patched:
        return
    try:
        import torch
    except ImportError:
        return
    m = re.match(r"^(\d+)\.(\d+)", torch.__version__)
    if not m:
        return
    major, minor = int(m.group(1)), int(m.group(2))
    if (major, minor) < (2, 6):
        return
    _orig = torch.load

    def _load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig(*args, **kwargs)

    torch.load = _load  # type: ignore[method-assign]
    _torch_load_patched = True


def sam_dependencies_message() -> str:
    return (
        "未安装 SAM 依赖。请在项目目录执行：\n"
        "  pip install -r requirements-sam.txt\n"
        "首次运行会从 Hugging Face 下载模型（约数百 MB），请保持网络畅通。"
    )


def mask_bool_to_element_region(
    mask_bool: np.ndarray,
    *,
    edge_sigma: Optional[float] = 0.9,
):
    """
    Tight bbox + crop mask from full-image boolean mask.
    edge_sigma > 0: Gaussian-softened alpha at boundaries (smoother PNG edges). None or 0: hard 0/255.
    """
    from slicetool.segment import ElementRegion, antialiased_alpha_u8

    if mask_bool.ndim != 2:
        raise ValueError("mask must be 2D")
    if edge_sigma is not None and float(edge_sigma) > 0:
        alpha_full = antialiased_alpha_u8(mask_bool, sigma=float(edge_sigma))
    else:
        alpha_full = (mask_bool.astype(np.uint8)) * 255
    ys, xs = np.where(alpha_full > 0)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    crop = alpha_full[y0 : y0 + h, x0 : x0 + w].copy()
    return ElementRegion(x=x0, y=y0, w=w, h=h, mask=crop)


def _load_error_hints(exc: BaseException, model_id: str) -> str:
    t = f"{type(exc).__name__}: {exc}"
    hints: List[str] = []
    low = t.lower()
    if "weights_only" in low or "unpickling" in low or "unsafe" in low:
        hints.append(
            "疑似 PyTorch 2.6+ 与旧版加载逻辑冲突：请执行\n"
            "  pip install -U \"transformers>=4.46\" \"huggingface_hub>=0.26\"\n"
            "本工具已尝试自动放宽 torch.load；若仍失败请升级上述库。"
        )
    if (
        "connection" in low
        or "timeout" in low
        or "handshake" in low
        or "ssl" in low
        or "443" in t
        or "network" in low
    ):
        hints.append(
            "本程序默认在未设置 HF_ENDPOINT 时使用 hf-mirror.com；启动时还会把 Hub 超时调到"
            " ETAG=120s、下载=300s（可用 HF_HUB_ETAG_TIMEOUT / HF_HUB_DOWNLOAD_TIMEOUT 覆盖）。若仍超时：\n"
            "1) 完全退出后重新启动（确保在打开软件前未手动设错 HF_ENDPOINT）\n"
            "2) 或在 PowerShell 中显式设置：$env:HF_ENDPOINT=\"https://hf-mirror.com\"\n"
            "3) 关闭镜像改用官方：在项目目录创建 hf_mirror.json，内容为 {\"use_mirror\": false}\n"
            "   并设置 $env:HF_ENDPOINT=\"https://huggingface.co\"\n"
            "4) 再放宽：$env:HF_HUB_DOWNLOAD_TIMEOUT=\"600\""
        )
    if "401" in t or "403" in t or "gated" in low:
        hints.append("若模型需登录，请先: huggingface-cli login")
    if not hints:
        hints.append(
            f"模型 ID：{model_id}\n"
            "请确认已执行 pip install -r requirements-sam.txt，且磁盘与网络正常。"
        )
    return t + "\n\n" + "\n\n".join(hints)


def inference_error_hints(exc: BaseException) -> str:
    t = f"{type(exc).__name__}: {exc}"
    low = t.lower()
    hints: List[str] = []
    if "cuda" in low or "out of memory" in low:
        hints.append(
            "显存不足：可关闭其它占 GPU 的程序，或设置环境变量仅用 CPU：\n"
            "  $env:CUDA_VISIBLE_DEVICES=\"\""
        )
    if "mps" in low:
        hints.append("若 Mac MPS 报错，可尝试强制 CPU：$env:PYTORCH_ENABLE_MPS_FALLBACK=1")
    if "shape" in low or "size" in low or "dimension" in low:
        hints.append("张量维度不匹配，请执行：pip install -U \"transformers>=4.46\"")
    if "half" in low or "bfloat16" in low or "dtype" in low:
        hints.append("数值类型不兼容，可尝试升级 PyTorch / transformers。")
    if not hints:
        hints.append("请把完整 Traceback 发给开发者或在 README 中查看 SAM 排查说明。")
    return t + "\n\n" + "\n\n".join(hints)


class SAMRunner:
    """Loads SAM once; predicts binary mask from point prompts (image pixel coords)."""

    def __init__(self, model_id: Optional[str] = None) -> None:
        from slicetool.hf_env import apply_hf_mirror_defaults

        apply_hf_mirror_defaults()
        try:
            import torch
            from transformers import SamModel, SamProcessor
        except ImportError as e:
            raise ImportError(sam_dependencies_message()) from e

        _patch_torch_load_for_hub_checkpoints()

        mid = model_id or os.environ.get("SLICETOOL_SAM_MODEL", DEFAULT_MODEL_ID)
        self._model_id = mid
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        from slicetool.hf_load import from_pretrained_resilient

        try:
            self._processor = from_pretrained_resilient(SamProcessor.from_pretrained, mid)
            self._model = from_pretrained_resilient(
                SamModel.from_pretrained, mid
            ).to(self._device)
        except Exception as e:
            raise RuntimeError(_load_error_hints(e, mid)) from e

        self._model.eval()
        self._torch = torch

    def predict_mask(
        self,
        image_bgr: np.ndarray,
        points_xy: Sequence[Tuple[int, int]],
        labels: Sequence[int],
        multimask_output: bool = True,
        *,
        mask_area_ratio: Optional[float] = None,
        mask_pick_mode: Optional[str] = None,
    ) -> np.ndarray:
        """
        Returns bool array (H,W). True = foreground from SAM.
        points_xy / labels: same length; label 1 = positive, 0 = negative.
        Coordinates are in full-image pixel space; optional downscale is applied internally.
        mask_area_ratio: 多 mask 时「最小候选面积」的放宽倍数（越小越紧、少带邻接物；None 用环境变量或默认）。
        mask_pick_mode: ``smallest`` / ``largest`` / None（None=带宽策略，仍可读 SLICETOOL_SAM_MASK_PICK）。
        """
        from PIL import Image

        if len(points_xy) != len(labels) or not points_xy:
            raise ValueError("points_xy and labels must be non-empty and same length")

        h0, w0 = image_bgr.shape[:2]
        max_side = int(os.environ.get("SLICETOOL_SAM_MAX_SIDE", str(_DEFAULT_MAX_SIDE)))
        max_side = max(512, min(max_side, 4096))
        scale = 1.0
        if max(h0, w0) > max_side:
            scale = max_side / float(max(h0, w0))
        w = max(1, int(round(w0 * scale)))
        h = max(1, int(round(h0 * scale)))
        if scale < 1.0:
            work_bgr = cv2.resize(image_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            work_bgr = image_bgr
        pts: List[List[int]] = []
        for px, py in points_xy:
            sx = int(round(px * scale))
            sy = int(round(py * scale))
            sx = max(0, min(w - 1, sx))
            sy = max(0, min(h - 1, sy))
            pts.append([sx, sy])
        lbl: List[int] = [int(x) for x in labels]

        rgb = np.ascontiguousarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))
        pil = Image.fromarray(rgb)

        inputs = self._processor(
            pil,
            input_points=[pts],
            input_labels=[lbl],
            return_tensors="pt",
        )
        torch = self._torch
        keep_cpu = {"original_sizes", "reshaped_input_sizes"}
        model_inputs = {}
        for k, v in inputs.items():
            if k in keep_cpu:
                model_inputs[k] = v
            elif hasattr(v, "to"):
                model_inputs[k] = v.to(self._device)
            else:
                model_inputs[k] = v

        def _forward(mm: bool):
            with torch.no_grad():
                return self._model(**model_inputs, multimask_output=mm)

        try:
            outputs = _forward(multimask_output)
            mm_out = multimask_output
        except Exception as first:
            if multimask_output:
                try:
                    outputs = _forward(False)
                    mm_out = False
                except Exception:
                    raise RuntimeError(inference_error_hints(first)) from first
            else:
                raise RuntimeError(inference_error_hints(first)) from first

        orig_sz = model_inputs["original_sizes"]
        resh_sz = model_inputs["reshaped_input_sizes"]
        if hasattr(orig_sz, "cpu"):
            orig_sz = orig_sz.cpu()
        if hasattr(resh_sz, "cpu"):
            resh_sz = resh_sz.cpu()

        pm = outputs.pred_masks.detach().cpu()
        if pm.dtype in (torch.bfloat16, torch.float16):
            pm = pm.float()

        try:
            processed = self._processor.image_processor.post_process_masks(
                pm, orig_sz, resh_sz
            )
        except Exception as e:
            raise RuntimeError(inference_error_hints(e)) from e

        batch0 = processed[0]
        if hasattr(batch0, "float"):
            batch0 = batch0.float()
        # post_process_masks 可能返回 (num, H, W)、(1, num, H, W)、(num, 1, H, W) 等
        while batch0.dim() > 3:
            if batch0.shape[0] == 1:
                batch0 = batch0.squeeze(0)
            elif batch0.shape[1] == 1:
                batch0 = batch0.squeeze(1)
            else:
                break
        if batch0.dim() != 3:
            raise RuntimeError(f"Unexpected SAM mask tensor shape {tuple(batch0.shape)}")
        masks_2d = batch0

        nm = int(masks_2d.shape[0])
        ref_sx, ref_sy = int(pts[0][0]), int(pts[0][1])
        for pi, lb in enumerate(lbl):
            if int(lb) == 1 and pi < len(pts):
                ref_sx = int(max(0, min(w - 1, pts[pi][0])))
                ref_sy = int(max(0, min(h - 1, pts[pi][1])))
                break

        best = 0
        if mm_out and nm > 1:
            min_px = max(25, int(h * w * 0.00005))
            pick_from: List[Tuple[int, int]] = []
            for thresh in (0.5, 0.38, 0.28):
                pick_from = []
                for i in range(nm):
                    t = masks_2d[i].detach().float().cpu().numpy()
                    bi = t > thresh
                    if ref_sy >= bi.shape[0] or ref_sx >= bi.shape[1]:
                        continue
                    if bi[ref_sy, ref_sx]:
                        pick_from.append((i, int(bi.sum())))
                if pick_from:
                    break
            substantial = [(i, a) for i, a in pick_from if a >= min_px]
            use = substantial if substantial else pick_from
            if use:
                # 默认「带宽内取最大」：以包含点击点的最小 mask 面积为基准，只在面积不超过
                # a_min * ratio（且不超过整图一定比例）的候选里选最大的——
                # 比纯 largest 不易圈进灶台/桌面，比纯 smallest 仍能包住木柄等同色差不连续部分。
                max_px = int(h * w * 0.82)
                pick_mode = (mask_pick_mode or "").strip().lower() or os.environ.get(
                    "SLICETOOL_SAM_MASK_PICK", ""
                ).strip().lower()
                if pick_mode in ("smallest", "min", "s"):
                    pool = sorted(use, key=lambda x: x[1])
                    best = pool[0][0]
                elif pick_mode in ("largest", "max", "l"):
                    big = [(i, a) for i, a in use if a <= max_px]
                    pool = sorted(big if big else use, key=lambda x: -x[1])
                    best = pool[0][0]
                else:
                    if mask_area_ratio is not None:
                        ratio = float(mask_area_ratio)
                    else:
                        try:
                            ratio = float(
                                os.environ.get(
                                    "SLICETOOL_SAM_MASK_AREA_RATIO", "6"
                                ).strip()
                            )
                        except ValueError:
                            ratio = 6.0
                    ratio = max(2.0, min(ratio, 24.0))
                    a_min = min(a for _, a in use)
                    a_cap = min(int(a_min * ratio), max_px)
                    band = [(i, a) for i, a in use if a <= a_cap]
                    if (
                        len(band) == 1
                        and band[0][1] == a_min
                        and len(use) > 1
                    ):
                        a_cap = min(int(a_min * ratio * 2), max_px)
                        band = [(i, a) for i, a in use if a <= a_cap]
                    if not band:
                        band = list(use)
                    band.sort(key=lambda x: -x[1])
                    best = band[0][0]
            else:
                scores = outputs.iou_scores
                if scores is not None:
                    sc = scores.detach().float().cpu().reshape(-1)
                    n = min(int(sc.numel()), nm)
                    best = int(torch.argmax(sc[:n]).item()) if n > 0 else 0
        best = max(0, min(best, nm - 1))
        m = masks_2d[best]
        probs = m.detach().float().cpu().numpy()
        if probs.shape[0] != h0 or probs.shape[1] != w0:
            probs = cv2.resize(probs, (w0, h0), interpolation=cv2.INTER_LINEAR)
        mask_np = (probs > 0.5).astype(bool)
        fg = int(mask_np.sum())
        min_fg = max(16, (h0 * w0) // 500_000)
        if fg < min_fg:
            m2 = (probs > 0.35).astype(bool)
            if int(m2.sum()) >= min_fg:
                mask_np = m2
        return mask_np


_mask_pipeline = None
_mask_pipeline_model_id: Optional[str] = None

_runner: Optional[SAMRunner] = None


def peek_sam_runner() -> Optional[SAMRunner]:
    return _runner


def set_sam_runner(runner: Optional[SAMRunner]) -> None:
    global _runner
    _runner = runner


def reset_mask_generation_pipeline() -> None:
    """Drop cached mask-generation pipeline (frees duplicate model weights in RAM/VRAM)."""
    global _mask_pipeline, _mask_pipeline_model_id
    _mask_pipeline = None
    _mask_pipeline_model_id = None


def reset_sam_runner() -> None:
    """Drop cached runner (e.g. after failed load or to free VRAM)."""
    set_sam_runner(None)
    reset_mask_generation_pipeline()


def _scores_to_list(raw) -> List[float]:
    if raw is None:
        return []
    if hasattr(raw, "detach"):
        raw = raw.detach().float().cpu().numpy()
    arr = np.asarray(raw).reshape(-1)
    return [float(x) for x in arr]


def _tensor_to_bool_2d(m) -> np.ndarray:
    if hasattr(m, "detach"):
        m = m.detach()
    if hasattr(m, "float"):
        m = m.float()
    if hasattr(m, "cpu"):
        m = m.cpu()
    if hasattr(m, "numpy"):
        m = m.numpy()
    m = np.asarray(m)
    if m.ndim > 2:
        m = np.squeeze(m)
    if m.ndim > 2:
        m = m[0]
    return m > 0.5


def _normalize_pipeline_masks_scores(out) -> Tuple[List[np.ndarray], List[float]]:
    if isinstance(out, (list, tuple)) and len(out) > 0:
        first = out[0]
        if isinstance(first, dict):
            out = first
    if not isinstance(out, dict):
        raise TypeError(f"mask-generation 流水线返回了非 dict：{type(out)}")
    raw_masks = out.get("masks")
    if raw_masks is None:
        raw_masks = out.get("predicted_masks")
    raw_scores = out.get("scores")
    if raw_scores is None:
        raw_scores = out.get("iou_scores")
    if raw_masks is None:
        return [], []
    masks: List[np.ndarray] = []
    if hasattr(raw_masks, "shape") and len(raw_masks.shape) == 3:
        for i in range(int(raw_masks.shape[0])):
            masks.append(_tensor_to_bool_2d(raw_masks[i]))
    elif isinstance(raw_masks, (list, tuple)):
        for m in raw_masks:
            masks.append(_tensor_to_bool_2d(m))
    else:
        masks.append(_tensor_to_bool_2d(raw_masks))
    scores = _scores_to_list(raw_scores)
    while len(scores) < len(masks):
        scores.append(1.0)
    return masks, scores[: len(masks)]


def _nms_mask_indices(
    masks: List[np.ndarray], scores: List[float], iou_thresh: float
) -> List[int]:
    n = len(masks)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: scores[i], reverse=True)
    keep: List[int] = []
    for i in order:
        mi = masks[i]
        dup = False
        for j in keep:
            mj = masks[j]
            inter = int(np.logical_and(mi, mj).sum())
            if inter == 0:
                continue
            union = int(np.logical_or(mi, mj).sum())
            if union > 0 and inter / union >= iou_thresh:
                dup = True
                break
        if not dup:
            keep.append(i)
    return keep


def _ensure_torchvision_batched_nms() -> None:
    """
    HF SAM `post_process_for_mask_generation` calls torchvision.ops.batched_nms.
    If torchvision was missing when `image_processing_sam` was first imported,
    `batched_nms` is never defined → NameError at runtime.
    """
    try:
        import torchvision  # noqa: F401
        from torchvision.ops.boxes import batched_nms
    except ImportError as e:
        raise ImportError(
            "SAM 全图自动分割需要 torchvision（提供 batched_nms）。请执行：\n"
            "  pip install torchvision\n"
            "请与当前 PyTorch 版本配套安装（官方 https://pytorch.org 选同一 CUDA/CPU 组合）。\n"
            f"原始错误：{e}"
        ) from e
    import transformers.models.sam.image_processing_sam as sam_ip

    if getattr(sam_ip, "batched_nms", None) is None:
        sam_ip.batched_nms = batched_nms


def peek_mask_pipeline(model_id: Optional[str] = None) -> Optional[Any]:
    mid = model_id or os.environ.get("SLICETOOL_SAM_MODEL", DEFAULT_MODEL_ID)
    if _mask_pipeline is not None and _mask_pipeline_model_id == mid:
        return _mask_pipeline
    return None


def install_mask_pipeline(pipe: Any, model_id: str) -> None:
    global _mask_pipeline, _mask_pipeline_model_id
    _mask_pipeline = pipe
    _mask_pipeline_model_id = model_id


def create_mask_generation_pipeline(
    model_id: Optional[str] = None,
) -> Tuple[Any, str]:
    """
    Build HF ``mask-generation`` pipeline (download + load). Does not update module cache.
    Returns (pipeline, resolved_model_id).
    """
    from slicetool.hf_env import apply_hf_mirror_defaults

    apply_hf_mirror_defaults()
    mid = model_id or os.environ.get("SLICETOOL_SAM_MODEL", DEFAULT_MODEL_ID)
    _patch_torch_load_for_hub_checkpoints()
    try:
        import torch
        from transformers import pipeline
    except ImportError as e:
        raise ImportError(sam_dependencies_message()) from e
    _ensure_torchvision_batched_nms()
    device = 0 if torch.cuda.is_available() else -1
    from slicetool.hf_load import extra_pretrained_kwargs

    mkw = dict(extra_pretrained_kwargs(mid))
    try:
        pipe = pipeline(
            task="mask-generation",
            model=mid,
            device=device,
            model_kwargs=mkw,
        )
    except Exception as first:
        if not mkw.get("local_files_only"):
            raise RuntimeError(
                "无法创建 mask-generation 流水线（全图自动分割）。"
                "请确认已安装：pip install -r requirements-sam.txt\n"
                + str(first)
            ) from first
        mkw2 = dict(extra_pretrained_kwargs(mid, force_online=True))
        try:
            pipe = pipeline(
                task="mask-generation",
                model=mid,
                device=device,
                model_kwargs=mkw2,
            )
        except Exception as e:
            raise RuntimeError(
                "无法创建 mask-generation 流水线（全图自动分割）。"
                "请确认已安装：pip install -r requirements-sam.txt\n"
                + str(e)
            ) from e
    return pipe, mid


def get_mask_generation_pipeline(model_id: Optional[str] = None):
    """Lazy HF transformers `mask-generation` pipeline (segment-everything)."""
    cached = peek_mask_pipeline(model_id)
    if cached is not None:
        return cached
    pipe, mid = create_mask_generation_pipeline(model_id)
    install_mask_pipeline(pipe, mid)
    return pipe


def sam_auto_segment_regions(
    image_bgr: np.ndarray,
    *,
    pred_iou_thresh: float = 0.78,
    stability_score_thresh: float = 0.88,
    points_per_batch: int = 64,
    min_area: int = 100,
    nms_iou: float = 0.72,
    max_side: Optional[int] = None,
    model_id: Optional[str] = None,
):
    """
    Segment-everything: grid of prompts via HF mask-generation pipeline.
    Returns ElementRegion list in full image coordinates.
    """
    from PIL import Image

    if image_bgr is None or image_bgr.size == 0:
        return []
    h0, w0 = image_bgr.shape[:2]
    env_ms = os.environ.get("SLICETOOL_SAM_AUTO_MAX_SIDE", "1024").strip()
    try:
        ms = int(env_ms) if max_side is None else int(max_side)
    except ValueError:
        ms = 1024
    ms = max(512, min(ms, 2048))
    scale = 1.0
    if max(h0, w0) > ms:
        scale = ms / float(max(h0, w0))
    nw = max(1, int(round(w0 * scale)))
    nh = max(1, int(round(h0 * scale)))
    if scale < 1.0 - 1e-6:
        work_bgr = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    else:
        work_bgr = image_bgr
    rgb = np.ascontiguousarray(cv2.cvtColor(work_bgr, cv2.COLOR_BGR2RGB))
    pil = Image.fromarray(rgb)
    pipe = get_mask_generation_pipeline(model_id=model_id)
    try:
        env_stab = os.environ.get("SLICETOOL_SAM_AUTO_STABILITY", "").strip()
        stab = float(env_stab) if env_stab else float(stability_score_thresh)
    except ValueError:
        stab = float(stability_score_thresh)
    stab = max(0.5, min(stab, 0.99))
    try:
        env_piou = os.environ.get("SLICETOOL_SAM_AUTO_PRED_IOU", "").strip()
        piou = float(env_piou) if env_piou else float(pred_iou_thresh)
    except ValueError:
        piou = float(pred_iou_thresh)
    piou = max(0.5, min(piou, 0.99))
    try:
        out = pipe(
            pil,
            points_per_batch=int(points_per_batch),
            pred_iou_thresh=piou,
            stability_score_thresh=stab,
        )
    except TypeError:
        try:
            out = pipe(
                pil,
                points_per_batch=int(points_per_batch),
                pred_iou_thresh=piou,
            )
        except TypeError:
            out = pipe(pil)
    masks_work, scores = _normalize_pipeline_masks_scores(out)
    masks_full: List[np.ndarray] = []
    scores_f: List[float] = []
    for mb, sc in zip(masks_work, scores):
        if mb.shape[0] != h0 or mb.shape[1] != w0:
            f = mb.astype(np.float32)
            f = cv2.resize(f, (w0, h0), interpolation=cv2.INTER_LINEAR)
            mb = f >= 0.5
        area = int(mb.sum())
        if area < int(min_area):
            continue
        masks_full.append(mb)
        scores_f.append(sc)
    keep = _nms_mask_indices(masks_full, scores_f, float(nms_iou))
    regions: List = []
    for ki in keep:
        reg = mask_bool_to_element_region(masks_full[ki])
        if reg is not None:
            regions.append(reg)
    return regions


def get_sam_runner(model_id: Optional[str] = None) -> SAMRunner:
    global _runner
    from slicetool.hf_env import apply_hf_mirror_defaults

    apply_hf_mirror_defaults()
    if _runner is None:
        _runner = SAMRunner(model_id=model_id)
    elif model_id is not None and _runner._model_id != model_id:
        _runner = SAMRunner(model_id=model_id)
    return _runner
