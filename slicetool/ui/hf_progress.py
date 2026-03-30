"""Show Qt busy progress while Hugging Face models download/load in a worker thread."""

from __future__ import annotations

import os
import traceback
from typing import Callable, Optional, TypeVar

from PySide6.QtCore import QEventLoop, QThread, Qt, Signal
from PySide6.QtWidgets import QApplication, QProgressDialog, QWidget

T = TypeVar("T")


class _FnThread(QThread):
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], object], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._fn = fn

    def run(self) -> None:
        try:
            out = self._fn()
            self.finished_ok.emit(out)
        except BaseException:
            self.failed.emit(traceback.format_exc())


def run_heavy_with_progress(
    parent: Optional[QWidget],
    message: str,
    factory: Callable[[], T],
    *,
    window_title: str = "请稍候",
) -> T:
    """Run ``factory()`` in a worker thread while showing an indeterminate progress dialog."""
    dlg = QProgressDialog(message, None, 0, 0, parent)
    dlg.setWindowTitle(window_title)
    dlg.setWindowModality(Qt.WindowModality.WindowModal)
    dlg.setMinimumDuration(0)
    dlg.setCancelButton(None)
    dlg.setRange(0, 0)
    dlg.show()
    QApplication.processEvents()

    th = _FnThread(factory, parent)
    loop = QEventLoop()
    result: list = []
    err: list = []

    th.finished_ok.connect(lambda o: result.append(o))
    th.failed.connect(lambda tb: err.append(tb))
    th.finished.connect(loop.quit)
    th.start()
    loop.exec()
    th.wait(600_000)
    dlg.close()
    dlg.deleteLater()
    QApplication.processEvents()
    if err:
        raise RuntimeError(err[0])
    if not result:
        raise RuntimeError("加载未完成")
    return result[0]


def load_sam_runner_modal(
    parent: Optional[QWidget], model_id: Optional[str] = None
):
    from slicetool.sam_predict import (
        DEFAULT_MODEL_ID,
        SAMRunner,
        peek_sam_runner,
        set_sam_runner,
    )

    mid = model_id or os.environ.get("SLICETOOL_SAM_MODEL", DEFAULT_MODEL_ID)
    r = peek_sam_runner()
    if r is not None and r._model_id == mid:
        return r
    short = mid.split("/")[-1]
    runner = run_heavy_with_progress(
        parent,
        f"正在下载或加载 SAM 模型：{short}\n首次运行时间较长，请稍候…",
        lambda: SAMRunner(model_id=model_id),
        window_title="加载 SAM",
    )
    set_sam_runner(runner)
    return runner


def load_mask_pipeline_modal(
    parent: Optional[QWidget], model_id: Optional[str] = None
):
    from slicetool import sam_predict as sp

    mid = model_id or os.environ.get("SLICETOOL_SAM_MODEL", sp.DEFAULT_MODEL_ID)
    if sp.peek_mask_pipeline(mid) is not None:
        return sp.peek_mask_pipeline(mid)
    short = mid.split("/")[-1]

    def _factory():
        return sp.create_mask_generation_pipeline(model_id)

    pack = run_heavy_with_progress(
        parent,
        f"正在下载或加载自动分割模型：{short}\n（可能与点选各加载一份权重，请耐心等待）",
        _factory,
        window_title="加载自动分割",
    )
    pipe, mid_res = pack
    sp.install_mask_pipeline(pipe, mid_res)
    return pipe


def load_clip_modal(parent: Optional[QWidget]) -> None:
    from slicetool import crop_label as cl

    mid = os.environ.get("SLICETOOL_CLIP_MODEL", cl.DEFAULT_MODEL_ID).strip() or cl.DEFAULT_MODEL_ID
    if cl.peek_clip_loaded(mid):
        return
    tup = run_heavy_with_progress(
        parent,
        "正在下载或加载中文 CLIP 模型…\n首次运行时间较长，请稍候。",
        cl.instantiate_clip,
        window_title="加载 CLIP",
    )
    model, proc, device, mid_res = tup
    cl.install_clip(model, proc, device, mid_res)
