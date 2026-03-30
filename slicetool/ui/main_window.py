"""Main window: SAM matting canvas, export."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QAction, QImage, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from slicetool import atlas as atlas_mod
from slicetool.crop_label import (
    clip_dependencies_message,
    default_candidate_labels_zh,
    recognize_regions,
)
from slicetool.hf_env import read_use_mirror_from_file, write_use_mirror
from slicetool.segment import (
    ElementRegion,
    antialiased_alpha_u8,
    element_union_mask_from_regions,
    find_region_index_at_point,
    inpaint_background,
    merge_sam_region,
    merge_two_element_regions,
    refine_mask_morph_close,
    region_centroid,
)


def _bgr_to_qimage(bgr: np.ndarray) -> QImage:
    bgr = np.ascontiguousarray(bgr)
    h, w = bgr.shape[:2]
    return QImage(bgr.data, w, h, bgr.strides[0], QImage.Format.Format_BGR888).copy()


class ImageCanvas(QWidget):
    """Displays BGR image; emits canvas clicks in image coordinates."""

    canvas_pointer = Signal(int, int, int, bool, bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._bgr: Optional[np.ndarray] = None
        self._qimg: Optional[QImage] = None
        self._boxes: List[Tuple[int, int, int, int]] = []
        self._merge_anchor_idx: Optional[int] = None
        self._preview_mask: Optional[np.ndarray] = None
        self._sam_markers: List[Tuple[int, int, int]] = []
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)

    def set_image(self, bgr: np.ndarray) -> None:
        self._bgr = bgr
        self._qimg = _bgr_to_qimage(bgr)
        self._boxes.clear()
        self._merge_anchor_idx = None
        self._preview_mask = None
        self._sam_markers.clear()
        self.update()

    def set_boxes(self, boxes: List[Tuple[int, int, int, int]]) -> None:
        self._boxes = list(boxes)
        self.update()

    def set_merge_anchor(self, idx: Optional[int]) -> None:
        """Highlight box index for Shift-merge first pick; None clears."""
        self._merge_anchor_idx = idx
        self.update()

    def set_preview_mask(self, mask: Optional[np.ndarray]) -> None:
        """Optional uint8 mask HxW (0/255) drawn as green translucent overlay."""
        self._preview_mask = mask
        self.update()

    def set_sam_markers(self, markers: List[Tuple[int, int, int]]) -> None:
        """(x, y, label) label 1=positive 0=negative."""
        self._sam_markers = list(markers)
        self.update()

    def clear_overlay(self) -> None:
        self._boxes.clear()
        self.update()

    def image_size(self) -> Optional[Tuple[int, int]]:
        if self._bgr is None:
            return None
        h, w = self._bgr.shape[:2]
        return w, h

    def _display_geom(self) -> Tuple[float, float, float, float]:
        """scale, offset_x, offset_y, draw_w, draw_h — actually return scale, ox, oy."""
        if self._qimg is None:
            return 1.0, 0.0, 0.0
        iw, ih = self._qimg.width(), self._qimg.height()
        cw, ch = self.width(), self.height()
        if iw <= 0 or ih <= 0:
            return 1.0, 0.0, 0.0
        scale = min(cw / iw, ch / ih)
        dw, dh = iw * scale, ih * scale
        ox = (cw - dw) / 2.0
        oy = (ch - dh) / 2.0
        return scale, ox, oy, dw, dh

    def paintEvent(self, event) -> None:
        del event
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(40, 40, 40))
        if self._qimg is None:
            return
        scale, ox, oy, _, _ = self._display_geom()
        p.translate(ox, oy)
        p.scale(scale, scale)
        p.drawImage(0, 0, self._qimg)
        iw, ih = self._qimg.width(), self._qimg.height()

        pen_box = QPen(QColor(255, 180, 0))
        pen_box.setWidth(max(1, int(2 / scale)))
        p.setPen(pen_box)
        for x, y, w, h in self._boxes:
            p.drawRect(x, y, w, h)

        if self._merge_anchor_idx is not None:
            ai = self._merge_anchor_idx
            if 0 <= ai < len(self._boxes):
                x, y, w, h = self._boxes[ai]
                pen_m = QPen(QColor(0, 220, 255))
                pen_m.setWidth(max(2, int(4 / scale)))
                p.setPen(pen_m)
                p.drawRect(x, y, w, h)

        if self._preview_mask is not None and self._preview_mask.shape[:2] == (ih, iw):
            pm = self._preview_mask
            rgba = np.zeros((ih, iw, 4), dtype=np.uint8)
            rgba[:, :, 1] = pm
            rgba[:, :, 3] = np.minimum(
                110, (pm.astype(np.int32) * 110) // 255
            ).astype(np.uint8)
            rgba = np.ascontiguousarray(rgba)
            qprev = QImage(
                rgba.data, iw, ih, iw * 4, QImage.Format.Format_RGBA8888
            ).copy()
            p.drawImage(0, 0, qprev)

        for mx, my, lab in self._sam_markers:
            col = QColor(80, 255, 120) if lab == 1 else QColor(255, 80, 80)
            p.setPen(QPen(col))
            p.setBrush(col)
            r = max(2, int(5 / scale))
            p.drawEllipse(QPoint(mx, my), r, r)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def mousePressEvent(self, event) -> None:
        if self._bgr is None or self._qimg is None:
            return
        btn = event.button()
        if btn not in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            return
        scale, ox, oy, _, _ = self._display_geom()
        lx = (event.position().x() - ox) / scale
        ly = (event.position().y() - oy) / scale
        iw, ih = self._qimg.width(), self._qimg.height()
        if 0 <= lx < iw and 0 <= ly < ih:
            ix, iy = int(lx), int(ly)
            mods = event.modifiers()
            ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            self.canvas_pointer.emit(ix, iy, event.button().value, ctrl, shift)
            self.update()

    def widget_to_image(self, wx: float, wy: float) -> Optional[Tuple[int, int]]:
        if self._qimg is None:
            return None
        scale, ox, oy, _, _ = self._display_geom()
        lx = (wx - ox) / scale
        ly = (wy - oy) / scale
        iw, ih = self._qimg.width(), self._qimg.height()
        if 0 <= lx < iw and 0 <= ly < ih:
            return int(lx), int(ly)
        return None


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SliceTool — 界面效果图抠图元")
        self.resize(1100, 700)

        self._image_bgr: Optional[np.ndarray] = None
        self._boxes: List[Tuple[int, int, int, int]] = []
        self._regions: List[ElementRegion] = []
        self._sam_point_buf: List[Tuple[int, int, int]] = []
        self._sam_cell_clicks: dict[Tuple[int, int], int] = {}
        self._merge_anchor_idx: Optional[int] = None
        self._SAM_GRID = 72

        self._canvas = ImageCanvas()
        self._canvas.canvas_pointer.connect(self._on_canvas_pointer)

        scroll = QScrollArea()
        scroll.setWidget(self._canvas)
        scroll.setWidgetResizable(True)

        self._spin_min_area = QSpinBox()
        self._spin_min_area.setRange(20, 500_000)
        self._spin_min_area.setValue(100)
        self._spin_mdilate = QSpinBox()
        self._spin_mdilate.setRange(0, 64)
        self._spin_mdilate.setValue(4)
        self._spin_inpaint = QSpinBox()
        self._spin_inpaint.setRange(1, 30)
        self._spin_inpaint.setValue(5)

        self._combo_mask_pick = QComboBox()
        self._combo_mask_pick.addItem("智能（推荐）", "")
        self._combo_mask_pick.addItem("尽量紧（少圈邻接物）", "smallest")
        self._combo_mask_pick.addItem("尽量大（易夹杂物）", "largest")
        self._combo_mask_pick.setToolTip(
            "锅铲只圈到金属头时：用「智能」并把下面倍数略调大；"
            "灶台案板被一起圈进时：用「尽量紧」或把倍数调小，或多点模式右键去掉不要的区域。"
        )
        self._spin_mask_ratio = QSpinBox()
        self._spin_mask_ratio.setRange(2, 24)
        self._spin_mask_ratio.setValue(6)
        self._spin_mask_ratio.setToolTip(
            "仅「智能」策略生效：在「最小包含点击」的若干倍面积内取最大。"
            "数字越小越不容易带上灶台/桌面；木柄丢了可调到 8～12。"
        )

        self._lbl_workflow = QLabel(
            "<b>用途：</b>打开一张界面/游戏效果图，把上面的<strong>图元</strong>（按钮、面板、图标、立绘等）"
            "抠成独立透明 PNG，并导出图集。<br><br>"
            "<b>推荐流程：</b><br>"
            "1）<b>打开图片</b>（整张效果图）<br>"
            "2）<b>游戏/UI 效果图</b>优先点<b>自动分割（UI 小件）</b>，再 <b>Ctrl+左键</b>删掉背景灯笼、墙面等装饰块；"
            "或<b>自动分割全图</b> / 单点抠图逐个取<br>"
            "3）<b>导出图集与背景</b> 得到 elements/ 小图与 atlas"
        )
        self._lbl_workflow.setWordWrap(True)
        self._lbl_workflow.setTextFormat(Qt.TextFormat.RichText)
        self._lbl_workflow.setOpenExternalLinks(False)

        self._grp_sam = QGroupBox("抠图方式（需 requirements-sam.txt）")
        sam_lay = QVBoxLayout(self._grp_sam)
        self._btn_sam_preload = QPushButton("预加载 SAM 模型…")
        self._btn_sam_preload.clicked.connect(self._preload_sam)
        self._btn_sam_auto = QPushButton("自动分割全图（无需点击）")
        self._btn_sam_auto.clicked.connect(self._sam_auto_run)
        self._btn_sam_auto_ui = QPushButton("自动分割（UI / 游戏小件）")
        self._btn_sam_auto_ui.setToolTip(
            "更小最小面积 + 长边 1536 推理，易拆出顶栏按钮、+号、食材格等小图块；"
            "仍会带上部分背景，需手动删。"
        )
        self._btn_sam_auto_ui.clicked.connect(self._sam_auto_ui_run)
        self._chk_hf_mirror = QCheckBox(
            "使用 hf-mirror 下载模型（国内推荐，修改后需重启程序）"
        )
        self._chk_hf_mirror.setChecked(read_use_mirror_from_file())
        self._chk_hf_mirror.toggled.connect(self._on_hf_mirror_toggled)
        self._chk_sam_single = QCheckBox("单点立即抠图")
        self._chk_sam_single.setChecked(True)
        self._chk_sam_single.toggled.connect(self._update_sam_multi_ui)
        self._lbl_sam_hint = QLabel(
            "多点模式：左键=要保留的区域（可在头、柄各点一下），右键=要挖掉的区域，最后点「执行多点抠图」。"
        )
        self._lbl_sam_hint.setWordWrap(True)
        self._lbl_sam_smart = QLabel(
            "单点：在<strong>要导出的图元</strong>上左键。"
            "若仍连带旁边物体：用<strong>多点模式</strong>在物体上左键、在<strong>不要的区域右键</strong>（负样本），再执行多点抠图。"
            "金属+木柄可两点正样本。"
            "Ctrl+左键删图元，Shift+左键合并。"
        )
        self._lbl_sam_smart.setWordWrap(True)
        self._lbl_sam_auto = QLabel(
            "「自动分割全图」偏通用；「UI / 游戏小件」更利于顶栏、小按钮、格子图标（更慢、显存更高）。"
            "两者都会拆出背景装饰，用 Ctrl+左键删掉不要块即可。长边分辨率可调环境变量 SLICETOOL_SAM_AUTO_MAX_SIDE。"
        )
        self._lbl_sam_auto.setWordWrap(True)
        self._btn_sam_multi = QPushButton("执行多点抠图")
        self._btn_sam_multi.clicked.connect(self._sam_multi_run)
        self._btn_sam_clear_pts = QPushButton("清除提示点")
        self._btn_sam_clear_pts.clicked.connect(self._sam_clear_points)
        sam_lay.addWidget(self._btn_sam_preload)
        sam_lay.addWidget(self._btn_sam_auto_ui)
        sam_lay.addWidget(self._btn_sam_auto)
        sam_lay.addWidget(self._lbl_sam_auto)
        sam_lay.addWidget(self._chk_hf_mirror)
        sam_lay.addWidget(self._chk_sam_single)
        sam_lay.addWidget(self._lbl_sam_smart)
        sam_lay.addWidget(self._lbl_sam_hint)
        sam_lay.addWidget(self._btn_sam_multi)
        sam_lay.addWidget(self._btn_sam_clear_pts)

        grp_params = QGroupBox("参数")
        form = QFormLayout(grp_params)
        form.addRow("点选策略（多 mask）", self._combo_mask_pick)
        form.addRow("智能时·选区放宽倍数", self._spin_mask_ratio)
        form.addRow("自动分割·最小区域面积", self._spin_min_area)
        form.addRow("背景修复 mask 膨胀", self._spin_mdilate)
        form.addRow("Inpaint 半径", self._spin_inpaint)

        btn_open = QPushButton("打开图片…")
        btn_open.clicked.connect(self._open_image)
        btn_clear_regions = QPushButton("清空元素列表")
        btn_clear_regions.clicked.connect(self._clear_regions)

        self._list_regions = QListWidget()
        self._list_regions.setMaximumHeight(140)
        self._clip_labels_edit = QPlainTextEdit()
        self._clip_labels_edit.setPlaceholderText("每行一个类别，用于与图块做零样本匹配…")
        self._clip_labels_edit.setPlainText("\n".join(default_candidate_labels_zh()))
        self._clip_labels_edit.setMaximumHeight(100)
        self._btn_recognize = QPushButton("识别图元类别（中文 CLIP）…")
        self._btn_recognize.clicked.connect(self._recognize_region_labels)

        btn_export = QPushButton("导出图集与背景…")
        btn_export.clicked.connect(self._export)
        btn_rebuild_atlas = QPushButton("从 elements 更新图集…")
        btn_rebuild_atlas.clicked.connect(self._rebuild_atlas_from_pngs)

        side = QVBoxLayout()
        side.addWidget(self._lbl_workflow)
        side.addWidget(self._grp_sam)
        side.addWidget(btn_open)
        side.addWidget(grp_params)
        side.addWidget(btn_clear_regions)
        side.addWidget(QLabel("图元列表（识别后显示类别）"))
        side.addWidget(self._list_regions)
        side.addWidget(QLabel("识别候选类别（可改，每行一类）"))
        side.addWidget(self._clip_labels_edit)
        side.addWidget(self._btn_recognize)
        side.addWidget(btn_export)
        side.addWidget(btn_rebuild_atlas)
        side.addStretch()

        side_w = QWidget()
        side_w.setLayout(side)
        side_w.setFixedWidth(320)

        self._update_sam_multi_ui()

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.addWidget(scroll, stretch=1)
        lay.addWidget(side_w)
        self.setCentralWidget(central)

        act_quit = QAction("退出", self)
        act_quit.triggered.connect(self.close)
        self.menuBar().addMenu("文件").addAction(act_quit)

    def _sam_predict_kw(self) -> dict:
        raw = self._combo_mask_pick.currentData()
        s = str(raw).strip() if raw is not None else ""
        return {
            "mask_area_ratio": float(self._spin_mask_ratio.value()),
            "mask_pick_mode": s if s else None,
        }

    def _clear_merge_anchor(self) -> None:
        self._merge_anchor_idx = None
        self._canvas.set_merge_anchor(None)

    def _sync_boxes_from_regions(self) -> None:
        self._boxes = [(r.x, r.y, r.w, r.h) for r in self._regions]
        if self._merge_anchor_idx is not None and self._merge_anchor_idx >= len(
            self._regions
        ):
            self._merge_anchor_idx = None
        self._canvas.set_boxes(self._boxes)
        self._canvas.set_merge_anchor(self._merge_anchor_idx)
        self._refresh_region_list()

    def _refresh_region_list(self) -> None:
        self._list_regions.clear()
        for i, r in enumerate(self._regions):
            if r.label:
                sc = r.label_score if r.label_score is not None else 0.0
                self._list_regions.addItem(
                    f"{i}  {r.w}×{r.h}  {r.label}  ({sc:.2f})"
                )
            else:
                self._list_regions.addItem(f"{i}  {r.w}×{r.h}  （未识别）")

    def _recognize_region_labels(self) -> None:
        if self._image_bgr is None:
            QMessageBox.information(self, "提示", "请先打开图片并完成抠图")
            return
        if not self._regions:
            QMessageBox.information(self, "提示", "当前没有图元，请先抠图或自动分割")
            return
        lines = self._clip_labels_edit.toPlainText().splitlines()
        try:
            from slicetool.ui.hf_progress import load_clip_modal

            load_clip_modal(self)
        except RuntimeError as e:
            box = QMessageBox(self)
            box.setWindowTitle("CLIP 加载失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("中文 CLIP 模型下载或加载失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            recognize_regions(self._image_bgr, self._regions, lines)
            self._refresh_region_list()
            self.statusBar().showMessage(
                f"已识别 {len(self._regions)} 个图元（在候选中各选最相似一类）"
            )
        except ImportError as e:
            QMessageBox.warning(
                self,
                "识别",
                str(e) if str(e) else clip_dependencies_message(),
            )
        except Exception as e:
            box = QMessageBox(self)
            box.setWindowTitle("识别失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("中文 CLIP 识别失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
        finally:
            QApplication.restoreOverrideCursor()

    def _adjust_merge_anchor_after_delete(self, deleted_idx: int) -> None:
        if self._merge_anchor_idx is None:
            return
        if self._merge_anchor_idx == deleted_idx:
            self._merge_anchor_idx = None
        elif self._merge_anchor_idx > deleted_idx:
            self._merge_anchor_idx -= 1

    def _merge_regions_at_indices(self, hit: int) -> None:
        if self._image_bgr is None:
            return
        h0, w0 = self._image_bgr.shape[:2]
        if self._merge_anchor_idx is None:
            self._merge_anchor_idx = hit
            self._canvas.set_merge_anchor(hit)
            self.statusBar().showMessage(
                "合并：已选第一个图元（青框），Shift+点击另一图元完成合并；"
                "Shift+点空白或再点同一图元可取消"
            )
            return
        if hit == self._merge_anchor_idx:
            self._clear_merge_anchor()
            self.statusBar().showMessage("已取消合并选区")
            return
        i, j = self._merge_anchor_idx, hit
        if i > j:
            i, j = j, i
        a, b = self._regions[i], self._regions[j]
        merged = merge_two_element_regions(a, b, h0, w0)
        if merged is None:
            self._clear_merge_anchor()
            QMessageBox.warning(self, "合并", "无法合并这两个图元（结果为空）")
            return
        for idx in sorted((i, j), reverse=True):
            del self._regions[idx]
        self._regions.append(merged)
        self._clear_merge_anchor()
        self._sync_boxes_from_regions()
        self._canvas.set_preview_mask(None)
        self.statusBar().showMessage(
            f"已合并为 1 个图元，当前共 {len(self._regions)} 个"
        )

    def _update_sam_multi_ui(self, *_args) -> None:
        multi = not self._chk_sam_single.isChecked()
        self._btn_sam_multi.setVisible(multi)
        self._btn_sam_clear_pts.setVisible(multi)
        self._lbl_sam_hint.setVisible(multi)
        if not multi:
            self._sam_point_buf.clear()
            self._canvas.set_sam_markers([])

    def _on_canvas_pointer(
        self, ix: int, iy: int, btn: int, ctrl: bool, shift: bool
    ) -> None:
        left = btn == Qt.MouseButton.LeftButton.value

        if left and self._regions and self._image_bgr is not None:
            hit = find_region_index_at_point(self._regions, ix, iy)
            if ctrl and hit >= 0:
                del self._regions[hit]
                self._adjust_merge_anchor_after_delete(hit)
                self._sync_boxes_from_regions()
                self._canvas.set_preview_mask(None)
                self.statusBar().showMessage(f"已删除图元，剩余 {len(self._regions)} 个")
                return
            if shift:
                if hit >= 0:
                    self._merge_regions_at_indices(hit)
                else:
                    self._clear_merge_anchor()
                    self.statusBar().showMessage("已取消合并选区")
                return

        if self._chk_sam_single.isChecked():
            if btn == Qt.MouseButton.LeftButton.value:
                self._sam_single(ix, iy)
        else:
            if btn == Qt.MouseButton.LeftButton.value:
                self._sam_point_buf.append((ix, iy, 1))
            elif btn == Qt.MouseButton.RightButton.value:
                self._sam_point_buf.append((ix, iy, 0))
            self._canvas.set_sam_markers(self._sam_point_buf)

    def _on_hf_mirror_toggled(self, checked: bool) -> None:
        write_use_mirror(bool(checked))
        QMessageBox.information(
            self,
            "设置已保存",
            "请完全退出 SliceTool 后重新打开，镜像开关才会对模型下载生效。",
        )

    def _preload_sam(self) -> None:
        try:
            from slicetool.sam_predict import reset_sam_runner
            from slicetool.ui.hf_progress import load_sam_runner_modal

            reset_sam_runner()
            load_sam_runner_modal(self)
        except ImportError as e:
            msg = str(e) if str(e) else "请执行：pip install -r requirements-sam.txt"
            box = QMessageBox(self)
            box.setWindowTitle("SAM 预加载失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("缺少依赖或无法导入 SAM 模块。")
            box.setInformativeText(msg)
            box.setDetailedText(traceback.format_exc())
            box.exec()
        except Exception as e:
            msg = str(e)
            box = QMessageBox(self)
            box.setWindowTitle("SAM 预加载失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("模型下载或加载失败。")
            box.setInformativeText(msg)
            box.setDetailedText(traceback.format_exc())
            box.exec()
        else:
            self.statusBar().showMessage("SAM 模型已加载（CPU/GPU 视环境而定）")

    def _sam_auto_run(self) -> None:
        self._sam_auto_common(ui_preset=False)

    def _sam_auto_ui_run(self) -> None:
        self._sam_auto_common(ui_preset=True)

    def _sam_auto_common(self, *, ui_preset: bool) -> None:
        if self._image_bgr is None:
            QMessageBox.information(self, "提示", "请先打开图片")
            return
        if ui_preset:
            r = QMessageBox.question(
                self,
                "UI / 游戏界面自动分割",
                "将按「小图块 + 较高分辨率」自动拆图，并替换当前元素列表。\n"
                "顶栏、按钮、格子等更容易单独成块；灯笼、墙面等背景也常会被拆出来——"
                "请用 Ctrl+左键 删掉不需要的块。\n\n是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
        else:
            r = QMessageBox.question(
                self,
                "SAM 自动分割",
                "将使用 SAM 全图自动分割并替换当前元素列表（现有图元不保留）。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
        if r != QMessageBox.StandardButton.Yes:
            return
        try:
            from slicetool.ui.hf_progress import load_mask_pipeline_modal

            load_mask_pipeline_modal(self)
        except RuntimeError as e:
            box = QMessageBox(self)
            box.setWindowTitle("自动分割模型加载失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("自动分割用模型下载或加载失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            from slicetool.sam_predict import sam_auto_segment_regions

            if ui_preset:
                base = max(20, int(self._spin_min_area.value()))
                min_a = max(18, min(85, base // 2 + 15))
                regs = sam_auto_segment_regions(
                    self._image_bgr,
                    min_area=min_a,
                    max_side=1536,
                    pred_iou_thresh=0.74,
                    stability_score_thresh=0.86,
                    nms_iou=0.68,
                    points_per_batch=64,
                )
                mode = "UI 小件"
            else:
                min_a = max(20, int(self._spin_min_area.value()))
                regs = sam_auto_segment_regions(
                    self._image_bgr,
                    min_area=min_a,
                    points_per_batch=64,
                )
                mode = "全图"
            self._regions = regs
            self._sam_cell_clicks.clear()
            self._sam_clear_points()
            self._clear_merge_anchor()
            self._sync_boxes_from_regions()
            self._canvas.set_preview_mask(None)
            self.statusBar().showMessage(f"SAM 自动分割（{mode}）：共 {len(self._regions)} 个图元")
            if not self._regions:
                QMessageBox.information(
                    self,
                    "SAM",
                    "未得到任何图元。可尝试：\n"
                    "• 调低「自动分割·最小区域面积」\n"
                    "• 增大推理分辨率：环境变量 SLICETOOL_SAM_AUTO_MAX_SIDE=1536 后重启\n"
                    "• 略放宽过滤：SLICETOOL_SAM_AUTO_PRED_IOU=0.72 或 "
                    "SLICETOOL_SAM_AUTO_STABILITY=0.85\n"
                    "• 或改用画布上左键「单点抠图」逐个选取物体",
                )
        except ImportError as e:
            QMessageBox.warning(
                self,
                "SAM",
                str(e) if str(e) else "请安装：pip install -r requirements-sam.txt",
            )
        except Exception as e:
            box = QMessageBox(self)
            box.setWindowTitle("SAM 自动分割失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("SAM 自动分割失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
        finally:
            QApplication.restoreOverrideCursor()

    def _sam_clear_points(self) -> None:
        self._sam_point_buf.clear()
        self._canvas.set_sam_markers([])

    def _sam_single(self, ix: int, iy: int) -> None:
        if self._image_bgr is None:
            return
        self._canvas.set_preview_mask(None)
        h0, w0 = self._image_bgr.shape[:2]
        g = self._SAM_GRID
        ck = (iy // g, ix // g)
        self._sam_cell_clicks[ck] = self._sam_cell_clicks.get(ck, 0) + 1
        n_cell = self._sam_cell_clicks[ck]

        working = list(self._regions)
        hit = find_region_index_at_point(working, ix, iy)
        pts: List[Tuple[int, int]] = [(ix, iy)]
        lbl: List[int] = [1]
        if hit >= 0:
            r0 = working.pop(hit)
            cx, cy = region_centroid(r0)
            cx = max(0, min(w0 - 1, cx))
            cy = max(0, min(h0 - 1, cy))
            pts = [(cx, cy), (ix, iy)]
            lbl = [1, 1]
        elif n_cell >= 2:
            spread = 10 + min(n_cell, 6) * 8
            for dx, dy in ((spread, 0), (-spread, 0), (0, spread), (0, -spread)):
                pts.append(
                    (max(0, min(w0 - 1, ix + dx)), max(0, min(h0 - 1, iy + dy)))
                )
                lbl.append(1)

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from slicetool.sam_predict import mask_bool_to_element_region
            from slicetool.ui.hf_progress import load_sam_runner_modal

            runner = load_sam_runner_modal(self)
            mask = runner.predict_mask(
                self._image_bgr,
                pts,
                lbl,
                multimask_output=True,
                **self._sam_predict_kw(),
            )
            if hit >= 0:
                morph_lv = max(0, min(n_cell - 1, 5))
            elif n_cell >= 2:
                morph_lv = max(0, min(n_cell - 2, 5))
            else:
                morph_lv = 0
            if morph_lv > 0:
                mask = refine_mask_morph_close(mask, morph_lv)
            reg = mask_bool_to_element_region(mask)
            if reg is None:
                QMessageBox.information(self, "SAM", "未得到有效掩码，请换一点再试")
                return
            self._regions = merge_sam_region(working, reg, h0, w0)
            self._sync_boxes_from_regions()
            self._canvas.set_preview_mask(antialiased_alpha_u8(mask, sigma=0.9))
            self.statusBar().showMessage(
                f"SAM：当前共 {len(self._regions)} 个图元（重叠已合并、旧图元已按需移除）"
            )
        except ImportError as e:
            QMessageBox.warning(
                self,
                "SAM",
                str(e) if str(e) else "请安装：pip install -r requirements-sam.txt",
            )
        except Exception as e:
            box = QMessageBox(self)
            box.setWindowTitle("SAM 推理失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("SAM 推理失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
        finally:
            QApplication.restoreOverrideCursor()

    def _sam_multi_run(self) -> None:
        if self._image_bgr is None or not self._sam_point_buf:
            QMessageBox.information(self, "提示", "请先左/右键标记提示点")
            return
        pts = [(x, y) for x, y, _ in self._sam_point_buf]
        labels = [l for _, _, l in self._sam_point_buf]
        self._canvas.set_preview_mask(None)
        h0, w0 = self._image_bgr.shape[:2]
        working = list(self._regions)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from slicetool.sam_predict import mask_bool_to_element_region
            from slicetool.ui.hf_progress import load_sam_runner_modal

            runner = load_sam_runner_modal(self)
            mask = runner.predict_mask(
                self._image_bgr,
                pts,
                labels,
                multimask_output=True,
                **self._sam_predict_kw(),
            )
            reg = mask_bool_to_element_region(mask)
            if reg is None:
                QMessageBox.information(self, "SAM", "未得到有效掩码")
                return
            self._regions = merge_sam_region(working, reg, h0, w0)
            self._sync_boxes_from_regions()
            self._sam_clear_points()
            self._canvas.set_preview_mask(antialiased_alpha_u8(mask, sigma=0.9))
            self.statusBar().showMessage(
                f"SAM：当前共 {len(self._regions)} 个图元（重叠已合并）"
            )
        except ImportError as e:
            QMessageBox.warning(
                self,
                "SAM",
                str(e) if str(e) else "请安装：pip install -r requirements-sam.txt",
            )
        except Exception as e:
            box = QMessageBox(self)
            box.setWindowTitle("SAM 推理失败")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("SAM 推理失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
        finally:
            QApplication.restoreOverrideCursor()

    def _clear_regions(self) -> None:
        self._regions.clear()
        self._boxes.clear()
        self._sam_cell_clicks.clear()
        self._clear_merge_anchor()
        self._canvas.set_boxes([])
        self._canvas.set_preview_mask(None)
        self._refresh_region_list()
        self.statusBar().showMessage("已清空元素列表")

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开界面效果图（整张切图素材）",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.webp);;All (*.*)",
        )
        if not path:
            return
        p = Path(path)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            data = np.fromfile(p, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            QMessageBox.warning(self, "错误", "无法读取图片")
            return
        self._image_bgr = img
        self._boxes.clear()
        self._regions.clear()
        self._sam_point_buf.clear()
        self._sam_cell_clicks.clear()
        self._clear_merge_anchor()
        self._canvas.set_image(img)
        self._canvas.set_boxes([])
        self._refresh_region_list()
        self.statusBar().showMessage(Path(path).name)

    def _export(self) -> None:
        if self._image_bgr is None:
            QMessageBox.information(self, "提示", "请先打开图片")
            return
        if not self._regions:
            QMessageBox.information(
                self,
                "提示",
                "请先点击抠图或「自动分割全图」得到图元后再导出",
            )
            return
        out = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if not out:
            return
        out_path = Path(out)
        mask = element_union_mask_from_regions(
            self._regions,
            self._image_bgr.shape[:2],
            dilate=self._spin_mdilate.value(),
        )
        bg = inpaint_background(
            self._image_bgr,
            mask,
            inpaint_radius=self._spin_inpaint.value(),
        )
        atlas_mod.save_background(bg, out_path / "background.png")
        atlas_mod.export_atlas(
            self._image_bgr,
            self._regions,
            out_path,
            padding=2,
            max_atlas_width=4096,
            save_individual=True,
        )
        need = len(self._regions)
        got_el = len(list((out_path / "elements").glob("elem_*.png")))
        msg_done = (
            f"已导出到：\n{out_path}\n"
            "• atlas.png / atlas.json（RGBA；若已识别类别会写入 label / label_score）\n"
            f"• elements/（小图，{need} 张 elem_XXX.png）\n"
            "• background.png"
        )
        if need > 0 and got_el != need:
            QMessageBox.warning(
                self,
                "elements 数量异常",
                f"elements/ 下 elem_*.png 为 {got_el} 张，预期 {need} 张。\n"
                "请尝试将导出目录换为仅含英文的路径后重试。",
            )
        QMessageBox.information(self, "完成", msg_done)

    def _rebuild_atlas_from_pngs(self) -> None:
        root = QFileDialog.getExistingDirectory(
            self,
            "选择导出目录（需含 atlas.json 与 elements/elem_*.png 小图）",
        )
        if not root:
            return
        try:
            atlas_mod.rebuild_atlas_from_directory(Path(root))
        except FileNotFoundError as e:
            QMessageBox.warning(self, "从 elements 更新图集", str(e))
        except ValueError as e:
            QMessageBox.warning(self, "从 elements 更新图集", str(e))
        except Exception as e:
            box = QMessageBox(self)
            box.setWindowTitle("从 elements 更新图集")
            box.setIcon(QMessageBox.Icon.Warning)
            box.setText("更新失败")
            box.setInformativeText(str(e))
            box.setDetailedText(traceback.format_exc())
            box.exec()
        else:
            QMessageBox.information(
                self,
                "完成",
                "已根据 elements/ 小图重建 atlas.png / atlas.json，并已写回 elements/。\n\n"
                "（若目录来自旧版且仅有 small/，仍会读取 small/ 作兼容。）\n"
                f"目录：{root}",
            )


def main() -> None:
    import sys

    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
