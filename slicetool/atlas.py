"""Pack element crops into atlas PNG + JSON; save individual PNGs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    from slicetool.segment import ElementRegion

from slicetool.segment import antialiased_alpha_u8


def _write_rgba_png(path: Path, bgra: np.ndarray) -> None:
    """
    Save BGRA image as PNG. Uses Pillow so paths with non-ASCII characters work on Windows;
    cv2.imwrite often returns False and writes nothing there.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba = np.ascontiguousarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA))
    Image.fromarray(rgba, "RGBA").save(str(path))


def _shelf_pack(
    sizes: Sequence[Tuple[int, int]],
    padding: int,
    max_width: int,
) -> Tuple[int, int, List[Tuple[int, int, int, int]]]:
    """
    Greedy shelf packing. sizes: (w,h) per sprite.
    Returns (atlas_w, atlas_h, list of (x,y,w,h) placements same order as sizes).
    """
    pad = max(0, padding)
    placements: List[Tuple[int, int, int, int]] = []
    if not sizes:
        return 1, 1, placements

    line_h = 0
    x = pad
    y = pad
    atlas_w = pad * 2
    atlas_h = pad * 2

    for sw, sh in sizes:
        cw = sw + pad * 2
        ch = sh + pad * 2
        if x + cw > max_width and x > pad:
            x = pad
            y += line_h + pad
            line_h = 0
        if line_h < ch:
            line_h = ch
        placements.append((x + pad, y + pad, sw, sh))
        atlas_w = max(atlas_w, x + cw + pad)
        atlas_h = max(atlas_h, y + ch + pad)
        x += cw + pad

    return atlas_w, atlas_h, placements


def export_atlas(
    image_bgr: np.ndarray,
    regions: Sequence["ElementRegion"],
    out_dir: Path,
    padding: int = 2,
    max_atlas_width: int = 4096,
    save_individual: bool = True,
) -> Tuple[Path, Path]:
    """
    Write atlas.png, atlas.json; optionally elements/elem_NNN.png.
    Each region uses a pixel mask for RGBA alpha (irregular shapes).
    Returns paths (atlas_png, atlas_json).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    elems_dir = out_dir / "elements"
    if save_individual:
        elems_dir.mkdir(parents=True, exist_ok=True)

    h_img, w_img = image_bgr.shape[:2]
    crops_bgra: List[np.ndarray] = []
    meta_boxes: List[dict] = []
    sizes: List[Tuple[int, int]] = []

    for i, reg in enumerate(regions):
        x, y, w, h = reg.x, reg.y, reg.w, reg.h
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = max(1, min(w, w_img - x))
        h = max(1, min(h, h_img - y))
        crop = image_bgr[y : y + h, x : x + w].copy()
        bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
        m = reg.mask
        if m.shape[0] != h or m.shape[1] != w:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        if m.dtype == np.uint8:
            vals = {int(x) for x in np.unique(m).flat}
            if vals <= {0, 255} and 255 in vals:
                m = antialiased_alpha_u8(m >= 128, sigma=0.75)
        bgra[:, :, 3] = m
        crops_bgra.append(bgra)
        sizes.append((w, h))
        name = f"elem_{i:03d}"
        entry: dict = {
            "id": name,
            "source": {"x": x, "y": y, "w": w, "h": h},
            "masked": True,
        }
        if getattr(reg, "label", None):
            entry["label"] = reg.label
            if getattr(reg, "label_score", None) is not None:
                entry["label_score"] = round(float(reg.label_score), 4)
        meta_boxes.append(entry)
        if save_individual:
            _write_rgba_png(elems_dir / f"{name}.png", bgra)

    atlas_w, atlas_h, placements = _shelf_pack(sizes, padding, max_atlas_width)
    atlas_bgra = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)

    for i, ((px, py, _, _), bgra) in enumerate(zip(placements, crops_bgra)):
        ch, cw = bgra.shape[:2]
        atlas_bgra[py : py + ch, px : px + cw] = bgra
        meta_boxes[i]["atlas"] = {"x": px, "y": py, "w": cw, "h": ch}

    atlas_path = out_dir / "atlas.png"
    Image.fromarray(cv2.cvtColor(atlas_bgra, cv2.COLOR_BGRA2RGBA), "RGBA").save(
        atlas_path
    )

    payload = {
        "version": 2,
        "image_size": {"w": w_img, "h": h_img},
        "atlas_size": {"w": atlas_w, "h": atlas_h},
        "padding": padding,
        "frames": meta_boxes,
    }
    json_path = out_dir / "atlas.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return atlas_path, json_path


def _load_bgra_png(path: Path) -> np.ndarray:
    """Load PNG as BGRA uint8."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取 {path}")
    if img.ndim == 2:
        bgra = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
        bgra[:, :, 3] = 255
    elif img.shape[2] == 3:
        bgra = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
        bgra[:, :, 3] = 255
    else:
        bgra = img
    return np.ascontiguousarray(bgra)


def rebuild_atlas_from_directory(
    root: Path,
    padding: int = 2,
    max_atlas_width: int = 4096,
) -> Tuple[Path, Path]:
    """
    Read atlas.json + ``elements/elem_*.png``（小图），重新装箱写入 atlas.png / atlas.json。
    若旧目录仅有 ``small/``（历史版本重复导出），仍会尝试读取。写回时只更新 ``elements/``。
    """
    root = Path(root)
    json_path = root / "atlas.json"
    if not json_path.is_file():
        raise FileNotFoundError(f"未找到 {json_path.name}，请选择一次完整导出后的目录。")

    data = json.loads(json_path.read_text(encoding="utf-8"))
    frames_in = data.get("frames", [])
    if not frames_in:
        raise ValueError("atlas.json 中没有 frames")

    elems_dir = root / "elements"
    legacy_small_dir = root / "small"

    def _paths_for_id(name: str) -> List[Path]:
        # 当前约定：小图即 elements/；旧版曾额外写 small/，作兼容回退
        return [elems_dir / f"{name}.png", legacy_small_dir / f"{name}.png"]

    crops_bgra: List[np.ndarray] = []
    meta_boxes: List[dict] = []
    sizes: List[Tuple[int, int]] = []
    missing: List[str] = []

    for fr in frames_in:
        name = fr.get("id")
        if not name:
            continue
        path_found: Path | None = None
        for p in _paths_for_id(str(name)):
            if p.is_file():
                path_found = p
                break
        if path_found is None:
            missing.append(str(name))
            continue
        bgra = _load_bgra_png(path_found)
        ch, cw = bgra.shape[:2]
        crops_bgra.append(bgra)
        sizes.append((cw, ch))
        new_fr = {
            "id": name,
            "source": dict(fr.get("source", {"x": 0, "y": 0, "w": cw, "h": ch})),
            "masked": fr.get("masked", True),
        }
        if "label" in fr:
            new_fr["label"] = fr["label"]
        if "label_score" in fr:
            new_fr["label_score"] = fr["label_score"]
        meta_boxes.append(new_fr)

    if missing:
        raise FileNotFoundError(
            "缺少 elements/ 下小图（已兼容查找旧版 small/）：\n"
            + "\n".join(missing[:20])
            + ("\n…" if len(missing) > 20 else "")
        )
    if not crops_bgra:
        raise ValueError("没有加载到任何图元 PNG")

    atlas_w, atlas_h, placements = _shelf_pack(sizes, padding, max_atlas_width)
    atlas_bgra = np.zeros((atlas_h, atlas_w, 4), dtype=np.uint8)

    for i, ((px, py, _, _), bgra) in enumerate(zip(placements, crops_bgra)):
        ch, cw = bgra.shape[:2]
        atlas_bgra[py : py + ch, px : px + cw] = bgra
        meta_boxes[i]["atlas"] = {"x": px, "y": py, "w": cw, "h": ch}

    atlas_path = root / "atlas.png"
    Image.fromarray(cv2.cvtColor(atlas_bgra, cv2.COLOR_BGRA2RGBA), "RGBA").save(
        atlas_path
    )

    payload = {
        "version": data.get("version", 2),
        "image_size": dict(data.get("image_size", {"w": 0, "h": 0})),
        "atlas_size": {"w": atlas_w, "h": atlas_h},
        "padding": padding,
        "frames": meta_boxes,
        "rebuilt_from": "elements PNG",
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    elems_dir.mkdir(parents=True, exist_ok=True)
    for bgra, fr in zip(crops_bgra, meta_boxes):
        name = fr["id"]
        _write_rgba_png(elems_dir / f"{name}.png", bgra)

    return atlas_path, json_path


def save_background(background_bgr: np.ndarray, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.ascontiguousarray(cv2.cvtColor(background_bgr, cv2.COLOR_BGR2RGB))
    Image.fromarray(rgb, "RGB").save(str(out_path))
    return out_path
