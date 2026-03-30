"""Element regions (masks), SAM merge helpers, inpaint mask, and edge softening."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class ElementRegion:
    """Axis-aligned bbox with per-pixel mask (255 = element, 0 = transparent)."""

    x: int
    y: int
    w: int
    h: int
    mask: np.ndarray  # uint8, shape (h, w); 0–255 alpha (SAM may use soft edges)
    # 可选：零样本 CLIP 类别（见「识别图元类别」）
    label: Optional[str] = None
    label_score: Optional[float] = None


def _ensure_odd(n: int) -> int:
    n = max(1, int(n))
    return n if n % 2 == 1 else n + 1


def element_union_mask_from_regions(
    regions: Sequence[ElementRegion],
    shape: Tuple[int, int],
    dilate: int,
) -> np.ndarray:
    """Full-image mask from irregular region masks (for inpaint). shape=(h,w)."""
    h, w = shape
    m = np.zeros((h, w), dtype=np.uint8)
    for r in regions:
        m[r.y : r.y + r.h, r.x : r.x + r.w] = cv2.bitwise_or(
            m[r.y : r.y + r.h, r.x : r.x + r.w], r.mask
        )
    if dilate > 0:
        k = _ensure_odd(dilate * 2 + 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.dilate(m, ker)
    return m


def inpaint_background(
    image_bgr: np.ndarray,
    element_mask: np.ndarray,
    inpaint_radius: int = 5,
) -> np.ndarray:
    """Remove masked regions via telea inpaint (mask non-zero = inpaint)."""
    return cv2.inpaint(image_bgr, element_mask, inpaint_radius, cv2.INPAINT_TELEA)


def element_to_full_mask(r: ElementRegion, h: int, w: int) -> np.ndarray:
    """Rasterize region to full-image boolean mask."""
    m = np.zeros((h, w), dtype=bool)
    x0 = max(0, r.x)
    y0 = max(0, r.y)
    x1 = min(w, r.x + r.w)
    y1 = min(h, r.y + r.h)
    if x0 >= x1 or y0 >= y1:
        return m
    mh = y1 - y0
    mw = x1 - x0
    sub = r.mask[(y0 - r.y) : (y0 - r.y) + mh, (x0 - r.x) : (x0 - r.x) + mw]
    if sub.shape[0] != mh or sub.shape[1] != mw:
        return m
    m[y0:y1, x0:x1] = sub > 0
    return m


def region_from_bool_mask(mask_bool: np.ndarray) -> Optional[ElementRegion]:
    """Tight ElementRegion from a full-image boolean mask."""
    if mask_bool.ndim != 2:
        raise ValueError("mask must be 2D")
    ys, xs = np.where(mask_bool)
    if ys.size == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    w, h = x1 - x0 + 1, y1 - y0 + 1
    crop = (mask_bool[y0 : y0 + h, x0 : x0 + w].astype(np.uint8)) * 255
    return ElementRegion(x=x0, y=y0, w=w, h=h, mask=crop)


def merge_two_element_regions(
    a: ElementRegion, b: ElementRegion, h: int, w: int
) -> Optional[ElementRegion]:
    """OR-combine two regions in full-image space."""
    combined = np.logical_or(element_to_full_mask(a, h, w), element_to_full_mask(b, h, w))
    return region_from_bool_mask(combined)


def region_centroid(r: ElementRegion) -> Tuple[int, int]:
    ys, xs = np.where(r.mask > 0)
    if ys.size == 0:
        return r.x + r.w // 2, r.y + r.h // 2
    return int(round(r.x + float(xs.mean()))), int(round(r.y + float(ys.mean())))


def find_region_index_at_point(
    regions: Sequence[ElementRegion], ix: int, iy: int
) -> int:
    """Topmost (last in list) region whose mask contains (ix, iy)."""
    for i in range(len(regions) - 1, -1, -1):
        r = regions[i]
        if not (r.x <= ix < r.x + r.w and r.y <= iy < r.y + r.h):
            continue
        ly, lx = iy - r.y, ix - r.x
        if r.mask[ly, lx] > 0:
            return i
    return -1


def merge_sam_region(
    regions: Sequence[ElementRegion],
    new: ElementRegion,
    h: int,
    w: int,
    iou_thr: float = 0.12,
    old_covered_thr: float = 0.48,
) -> List[ElementRegion]:
    """
    Append `new`, dropping old regions that overlap strongly (IoU or most of old area inside new).
    """
    new_m = element_to_full_mask(new, h, w)
    kept: List[ElementRegion] = []
    for r in regions:
        old_m = element_to_full_mask(r, h, w)
        inter = int(np.logical_and(new_m, old_m).sum())
        union = int(np.logical_or(new_m, old_m).sum())
        iou = inter / max(union, 1)
        old_area = int(old_m.sum())
        if old_area > 0 and (iou >= iou_thr or inter / old_area >= old_covered_thr):
            continue
        kept.append(r)
    kept.append(new)
    return kept


def refine_mask_morph_close(mask_bool: np.ndarray, level: int) -> np.ndarray:
    """level 1..5 → increasing elliptical closing to bridge small gaps."""
    lv = max(0, min(int(level), 6))
    if lv <= 0:
        return mask_bool
    k = 1 + 2 * lv
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    u8 = mask_bool.astype(np.uint8) * 255
    u8 = cv2.morphologyEx(u8, cv2.MORPH_CLOSE, ker)
    return u8.astype(bool)


def antialiased_alpha_u8(mask_bool: np.ndarray, sigma: float = 0.85) -> np.ndarray:
    """
    Convert a boolean mask to uint8 alpha with a softened boundary (reduces stair-stepping
    when compositing PNG / atlas). Interior of large regions stays near 255.
    """
    if sigma <= 0:
        return (mask_bool.astype(np.uint8)) * 255
    f = mask_bool.astype(np.float32)
    blurred = cv2.GaussianBlur(f, (0, 0), float(sigma))
    return np.clip(blurred * 255.0 + 0.5, 0, 255).astype(np.uint8)
