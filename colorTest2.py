import sys
import os
import json
import time
import threading
import queue
import re
from pathlib import Path
import cv2
import torch
import numpy as np

from PyQt6.QtGui import QFont  # QFont ကို import လုပ်ရန်
from PyQt6.QtMultimedia import QSoundEffect
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QSlider, QSizePolicy, QFileDialog,
    QMessageBox, QPlainTextEdit,
    QGraphicsDropShadowEffect, QAbstractButton, QTableWidget, QTableWidgetItem, QHeaderView, QScrollArea,QDialog, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, QGridLayout
)
from PyQt6.QtGui import (
    QPainter, QColor, QPen, QPixmap, QImage,QFont, QIcon,
    QLinearGradient, QRadialGradient, QPainterPath
)
from PyQt6.QtCore import (
    Qt, QRectF, QPointF, QSize, QTimer,
    QPropertyAnimation, QEasingCurve, pyqtProperty, QUrl
)

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import winsound
except ImportError:
    winsound = None
def clean_plate_number(raw_value):
    text = str(raw_value or "").strip()
    if not text:
        return "Unknown"
    match = re.search(r"plate=['\"]([^'\"]+)['\"]", text)
    if match:
        text = match.group(1).strip()

    if text.lower() in ("unknown", "n/a", "none", "null", "waiting ......"):
        return "Unknown" if text.lower() == "unknown" else text

    # Alphabet (A-Z, a-z) နောက်မှာ space/dash မပါဘဲ character ဆက်နေရင် " - " ထည့်ခြင်း
    text = re.sub(r"([A-Za-z]+)(?!\s*-\s*)(\S)", r"\1 - \2", text)
    return text.strip()
# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

CONFIDENCE = 0.40
IMGSZ = 640
FRAME_BUFFER_SIZE = 2
PREVIEW_QUEUE_SIZE = 1
ALERT_COOLDOWN = 2.0

BG_BASE = "#e8f1f5"
TEXT_DARK = "#0f172a"


# ============================================================
# 2. GPU SETUP
# ============================================================

def setup_gpu():
    if not torch.cuda.is_available():
        return "cpu", False, "CPU"

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.empty_cache()

    return 0, True, torch.cuda.get_device_name(0)


DEVICE, USE_HALF, DEVICE_NAME = setup_gpu()


# ============================================================
# 3. KAGGLE BRIDGE
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

try:
    from kaggle_bridge.kaggle_runner2 import (
        DEFAULT_MODEL_DATASET,
        KaggleRunner,
    )
    from kaggle_bridge.result_cache import (
        entry_result as cache_entry_result,
        find as cache_find,
        get_by_key as cache_get_by_key,
        latest_result,
        sha256_file,
    )
except ImportError:
    DEFAULT_MODEL_DATASET = "maymemezaw/red-light-traffic-violation"
    KaggleRunner = None

    def latest_result():
        return None

    def cache_entry_result(*args, **kwargs):
        return None

    def cache_find(*args, **kwargs):
        return None

    def cache_get_by_key(*args, **kwargs):
        return None

    def sha256_file(*args, **kwargs):
        return ""


# ============================================================
# 4. CUSTOM WIDGETS
# ============================================================

class ViolationDetailsDialog(QDialog):
    def __init__(self, event_data, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Violation Details")
        self.resize(540, 480)
        self.setMinimumSize(540, 460)

        # 👇 အရောင်များကို လိုသလို ပြောင်းနိုင်ပါတယ် 👇
        self.dialog_bg = "#4452539C"      # Dialog အောက်ခံအရောင်
        self.text_color = "#ffffff"     # Font အရောင်
        self.box_bg = "#3b5d80"         # Plate / Violation image box အောက်ခံအရောင်
        self.box_border = "#93b5d6"     # Box border အရောင်

        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(16, 14, 16, 14)
        self.main_layout.setSpacing(10)

        # 3-Column Grid Layout (Col 0: Label, Col 1: ":", Col 2: Value)
        self.grid_layout = QGridLayout()
        self.grid_layout.setHorizontalSpacing(20)
        self.grid_layout.setVerticalSpacing(6)
        self.grid_layout.setColumnStretch(0, 0)
        self.grid_layout.setColumnStretch(1, 0)
        self.grid_layout.setColumnStretch(2, 1)

        self.field_labels = []
        self.colon_labels = []
        self.value_labels = []

        def add_row(row_idx, label_text, value_widget_or_text, word_wrap=False):
            lbl = QLabel(f"<b>{label_text}</b>")
            lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            lbl.setWordWrap(False)

            colon = QLabel("<b>:</b>")
            colon.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
            colon.setAlignment(Qt.AlignmentFlag.AlignCenter)

            self.grid_layout.addWidget(lbl, row_idx, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            self.grid_layout.addWidget(colon, row_idx, 1, Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter)

            self.field_labels.append(lbl)
            self.colon_labels.append(colon)

            if isinstance(value_widget_or_text, QWidget):
                self.grid_layout.addWidget(value_widget_or_text, row_idx, 2, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
            else:
                val_lbl = QLabel(str(value_widget_or_text))
                val_lbl.setWordWrap(word_wrap)
                val_lbl.setSizePolicy(
                    QSizePolicy.Policy.Expanding,
                    QSizePolicy.Policy.Preferred if word_wrap else QSizePolicy.Policy.Fixed,
                )
                self.grid_layout.addWidget(val_lbl, row_idx, 2, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                self.value_labels.append(val_lbl)

        for r_idx in range(4):
            self.grid_layout.setRowStretch(r_idx, 1)

        # 1. Frame ID
        frame_id = event_data.get("frame_no") or event_data.get("frame") if event_data else "Waiting ......"
        add_row(0, "Frame ID", str(frame_id))

        # 2. License Plate (Cropped Plate Image)
        self.plate_image_label = QLabel("No Plate Image")
        self.plate_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.plate_image_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.plate_image_label.setStyleSheet(
            f"background-color: {self.box_bg}; color: {self.text_color}; "
            f"border: 1px solid {self.box_border}; border-radius: 6px; padding: 3px 8px;"
        )
        add_row(1, "LICENSE Plate", self.plate_image_label)

        # 3. License Number
        raw_lic_num = (
            event_data.get("license_number")
            or event_data.get("plate_text")
            or "Unknown"
        ) if event_data else "Unknown"
        lic_num = clean_plate_number(raw_lic_num)
        add_row(2, "License Number", str(lic_num))

        # 4. Rule Broken
        #if not event_data or str(frame_id).strip() == "Waiting ......":
           # rule_text = "Waiting ......"
        #else:
           # rule_text = (
               # event_data.get("violation_type")
               # or event_data.get("rule")
               # or event_data.get("description")
                #or "Crossed line while red light"
           # )
        #add_row(3, "Rule Broken", str(rule_text), word_wrap=False)
        #self.rule_value_label = self.value_labels[-1]
        #self.rule_value_label.setMinimumWidth(self.#rule_value_label.sizeHint().width() + 12)

        #self.main_layout.addLayout(self.grid_layout)
        # 4. Rule Broken (Violation event ရှိရင် "Crossed line while red light"၊ မရှိသေးရင် "Unknown")
        raw_frame_str = str(frame_id).strip() if frame_id is not None else ""
        has_valid_frame = raw_frame_str not in ("", "N/A", "None", "null", "Waiting ......")

        if not event_data or not has_valid_frame:
            rule_text = "Unknown"
        else:
            raw_rule = (
                event_data.get("violation_type")
                or event_data.get("rule")
                or event_data.get("description")
                or ""
            ).strip()
            if raw_rule and raw_rule.lower() not in ("unknown", "none", "n/a", "null", "waiting ......"):
                rule_text = raw_rule
            else:
                rule_text = "Crossed line while red light"

        add_row(3, "Rule Broken", str(rule_text), word_wrap=False)
        self.rule_value_label = self.value_labels[-1]
        self.rule_value_label.setMinimumWidth(self.rule_value_label.sizeHint().width() + 12)

        self.main_layout.addLayout(self.grid_layout)

        # 5. Violation Image Section
        image_section_layout = QVBoxLayout()
        image_section_layout.setSpacing(5)

        self.img_title_label = QLabel("<b>Violation Image :</b>")
        image_section_layout.addWidget(self.img_title_label)

        self.image_label = QLabel("No Image Available")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.image_label.setStyleSheet(
            f"background-color: {self.box_bg}; color: {self.text_color}; "
            f"border: 1px solid {self.box_border}; border-radius: 6px; padding: 4px;"
        )
        # 5. Violation Image Section (Violation Image + Car Bounding Box Crop side-by-side)
        image_section_layout = QVBoxLayout()
        image_section_layout.setSpacing(5)

        header_row_layout = QHBoxLayout()
        self.img_title_label = QLabel("<b>Violation Image :</b>")
        header_row_layout.addWidget(self.img_title_label, 1)
        image_section_layout.addLayout(header_row_layout)

        images_row_layout = QHBoxLayout()
        images_row_layout.setSpacing(10)

        self.image_label = QLabel("No Image Available")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.image_label.setStyleSheet(
            f"background-color: {self.box_bg}; color: {self.text_color}; "
            f"border: 1px solid {self.box_border}; border-radius: 6px; padding: 4px;"
        )

        self.car_image_label = QLabel("No Vehicle Crop")
        self.car_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.car_image_label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
        self.car_image_label.setStyleSheet(
            f"background-color: {self.box_bg}; color: {self.text_color}; "
            f"border: 1px solid {self.box_border}; border-radius: 6px; padding: 4px;"
        )

        images_row_layout.addWidget(self.image_label, 1, Qt.AlignmentFlag.AlignCenter)
        images_row_layout.addWidget(self.car_image_label, 1, Qt.AlignmentFlag.AlignCenter)

        image_section_layout.addLayout(images_row_layout)
        self.main_layout.addLayout(image_section_layout, 1)

        self._violation_img_path = event_data.get("image_path") if event_data else None
        self._car_img_path = (
            event_data.get("car_image_path")
            or event_data.get("vehicle_image_path")
            or event_data.get("crop_image_path")
            if event_data else None
        )
        self._car_bbox = event_data.get("car_bbox") or event_data.get("bbox") if event_data else None

        #self.main_layout.addLayout(image_section_layout, 1)

        self._violation_img_path = event_data.get("image_path") if event_data else None
        self._plate_img_path = event_data.get("plate_image_path") if event_data else None

        # 6. Close Button
        button_layout = QHBoxLayout()
        button_layout.addStretch(1)

        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.accept)
        button_layout.addWidget(self.close_btn)

        self.main_layout.addLayout(button_layout)

        self._apply_responsive_sizes()

    def _apply_responsive_sizes(self):
        if getattr(self, "_in_responsive_update", False):
            return
        self._in_responsive_update = True

        try:
            MIN_LABEL_PX, MAX_LABEL_PX = 14, 22
            MIN_VALUE_PX, MAX_VALUE_PX = 14, 22
            MIN_BTN_PX, MAX_BTN_PX = 12, 18

            curr_w = max(540, self.width())
            curr_h = max(460, self.height())
            scale = min(curr_w / 560.0, curr_h / 480.0)

            label_px = max(MIN_LABEL_PX, min(MAX_LABEL_PX, int(round(16 * scale))))
            value_px = max(MIN_VALUE_PX, min(MAX_VALUE_PX, int(round(16 * scale))))
            btn_px = max(MIN_BTN_PX, min(MAX_BTN_PX, int(round(13 * scale))))

            self.setStyleSheet(f"""
                QDialog {{
                    background-color: {self.dialog_bg};
                }}
                QPushButton {{
                    background-color: #addff9;
                    color: #000000;
                    border: 1px solid #444444;
                    border-radius: 4px;
                    padding: {max(5, int(round(6 * scale)))}px {max(12, int(round(16 * scale)))}px;
                    font-weight: bold;
                    font-size: {btn_px}px;
                }}
                QPushButton:hover {{
                    background-color: #a22937;
                    color: #ffffff;
                }}
            """)

            label_style = f"color: {self.text_color}; font-size: {label_px}px;"
            value_style = f"color: {self.text_color}; font-size: {value_px}px;"

            for lbl in self.field_labels:
                lbl.setStyleSheet(label_style)
                lbl.setWordWrap(False)
                lbl.setMinimumWidth(0)

            for col in self.colon_labels:
                col.setStyleSheet(label_style)
                col.setMinimumWidth(14)

            for val in self.value_labels:
                val.setStyleSheet(value_style)
                val.setWordWrap(False)
                val.setMinimumWidth(val.sizeHint().width() + 8)

            self.img_title_label.setStyleSheet(label_style)

            # Label rows ကြား vertical spacing ကို အညီအမျှ ထားခြင်း
            row_gap = max(8, min(24, int(round(10 * scale))))
            self.grid_layout.setVerticalSpacing(row_gap)
            row_min_h = max(26, int(round(label_px + 10)))
            for r_idx in range(4):
                self.grid_layout.setRowMinimumHeight(r_idx, row_min_h)

            # Label ↔ : ↔ Value ကြား space ကို dialog width အလိုက် အညီအမျှ responsive ဖြစ်စေခြင်း
            gap_px = max(18, min(70, int(round(24 + (curr_w - 540) * 0.08))))
            self.grid_layout.setHorizontalSpacing(gap_px)

            btn_w = max(90, min(160, int(round(100 * scale))))
            self.close_btn.setFixedWidth(btn_w)

            self._update_violation_image(scale=scale)
        finally:
            self._in_responsive_update = False
    def _get_car_pixmap(self):
        # ၁) သီးသန့် car crop image path ရှိရင် အရင်သုံးမယ်
        if self._car_img_path and os.path.isfile(self._car_img_path):
            pm = QPixmap(self._car_img_path)
            if not pm.isNull():
                return pm

        # ၂) Path မရှိဘဲ event_data ထဲမှာ (x1, y1, x2, y2) bbox ပါလာရင် violation image ထဲကနေ crop လုပ်မယ်
        if self._violation_img_path and os.path.isfile(self._violation_img_path) and self._car_bbox:
            src_pm = QPixmap(self._violation_img_path)
            if not src_pm.isNull() and len(self._car_bbox) == 4:
                x1, y1, x2, y2 = [int(v) for v in self._car_bbox]
                x1 = max(0, min(src_pm.width() - 1, x1))
                y1 = max(0, min(src_pm.height() - 1, y1))
                x2 = max(x1 + 1, min(src_pm.width(), x2))
                y2 = max(y1 + 1, min(src_pm.height(), y2))
                cropped = src_pm.copy(x1, y1, x2 - x1, y2 - y1)
                if not cropped.isNull():
                    return cropped

        return QPixmap()

    def _update_violation_image(self, scale=1.0):

        # 👇 ဒီနေရာ (reserved_h မတိုင်မီ အစဆုံးမှာ) ထည့်ပါ 👇
        plate_max_w = max(120, int(round(180 * max(1.0, float(scale)))))
        plate_max_h = max(42, int(round(64 * max(1.0, float(scale)))))
        plate_inner_w = max(100, plate_max_w - 16)
        plate_inner_h = max(30, plate_max_h - 6)
        plate_path = self._plate_img_path
        if plate_path and os.path.isfile(plate_path):
            plate_pm = QPixmap(plate_path)
            if not plate_pm.isNull():
                scaled_p = plate_pm.scaled(
                    plate_inner_w,
                    plate_inner_h,
                    Qt.AspectRatioMode.IgnoreAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                self.plate_image_label.setPixmap(scaled_p)
                self.plate_image_label.setText("")
                #self.plate_image_label.setFixedSize(scaled_p.size() + QSize(12, 6))
                self.plate_image_label.setFixedSize(plate_max_w, plate_max_h)
            else:
                self.plate_image_label.setPixmap(QPixmap())
                self.plate_image_label.setText("No Plate Image")
                self.plate_image_label.setMinimumSize(0, 0)
                self.plate_image_label.setMaximumSize(16777215, 16777215)
        else:
            self.plate_image_label.setPixmap(QPixmap())
            self.plate_image_label.setText("No Plate Image")
            self.plate_image_label.setMinimumSize(0, 0)
            self.plate_image_label.setMaximumSize(16777215, 16777215)
        # 👆 ဒီအထိ ထည့်ပြီး အောက်က reserved_h ကို ဆက်ထားပါ 👆
       # 1) Violation Image & Car Image ကို Size တူညီအောင် သတ်မှတ်ခြင်း
        reserved_h = int(280 * max(1.0, float(scale)))
        total_w = max(340, self.width() - 52)
        same_w = max(150, (total_w - 16) // 2)
        same_h = max(120,self.height() - reserved_h)
        inner_w = max(110, same_w - 8)
        inner_h = max(90, same_h - 8)

        # 1) Vehicle Bounding Box Crop Image ကို အရင်တွက်မယ်
        car_pixmap = self._get_car_pixmap()
        target_car_size = None
        if not car_pixmap.isNull():
            scaled_c = car_pixmap.scaled(
                inner_w,
                inner_h,
                Qt.AspectRatioMode.IgnoreAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.car_image_label.setPixmap(scaled_c)
            #self.car_image_label.setFixedSize(scaled_c.size() + QSize(8, 8))
            self.car_image_label.setText("")
            target_car_size = scaled_c.size()
        else:
            self.car_image_label.setPixmap(QPixmap())
            self.car_image_label.setText("No Vehicle Crop")
            self.car_image_label.setMinimumSize(0, 0)
            self.car_image_label.setMaximumSize(16777215, 16777215)
        self.car_image_label.setFixedSize(same_w, same_h)
        # 2) Violation Image ကို Vehicle Crop size အတိုင်း ညှိမယ်
        img_path = self._violation_img_path
        if img_path and os.path.isfile(img_path):
            pixmap = QPixmap(img_path)
            if not pixmap.isNull():
                if target_car_size is not None:
                    # Vehicle Crop size အတိုင်း တိကျစွာ ညှိချင်ရင်
                    scaled_v = pixmap.scaled(
                        #target_car_size.width(),
                        #target_car_size.height(),
                        inner_w,
                        inner_h,  
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                else:
                    scaled_v = pixmap.scaled(
                        inner_w,
                        inner_h,
                        Qt.AspectRatioMode.IgnoreAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                self.image_label.setPixmap(scaled_v)
                #self.image_label.setFixedSize(scaled_v.size() + QSize(8, 8))
                self.image_label.setText("")
            else:
                self.image_label.setPixmap(QPixmap())
                self.image_label.setText("No Image Available")
        else:
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("No Image Available")
        self.image_label.setFixedSize(same_w, same_h)
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_responsive_sizes()

    def showEvent(self, event):
        super().showEvent(event)
        QTimer.singleShot(0, self._apply_responsive_sizes)
class TrafficLight(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(36, 72)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor(30, 41, 59))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(0, 0, 36, 72, 10, 10)

        colors = [
            QColor(239, 68, 68),
            QColor(250, 204, 21),
            QColor(34, 197, 94),
        ]
        size = 18
        gap = (72 - size * 3) / 4

        for i, color in enumerate(colors):
            y = int(gap + i * (size + gap))
            painter.setBrush(color)
            painter.drawEllipse(9, y, size, size)


class ResponsivePreviewLabel(QLabel):
    """Fully responsive video/image preview label that scales smoothly up and down with window resizing."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding
        )
        self.on_resized = None

    def sizeHint(self):
        return QSize(640, 420)

    def minimumSizeHint(self):
        return QSize(200, 150)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if callable(self.on_resized):
            self.on_resized()


class ThemePillSwitch(QAbstractButton):
    """Custom Day/Night Pill Toggle Switch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(False)
        self.setFixedSize(116, 54)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("")

        self._thumb_pos = 0.0
        self._anim = QPropertyAnimation(self, b"thumb_pos", self)
        self._anim.setDuration(260)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.toggled.connect(self._start_anim)

    @pyqtProperty(float)
    def thumb_pos(self):
        return self._thumb_pos

    @thumb_pos.setter
    def thumb_pos(self, val):
        self._thumb_pos = val
        self.update()

    def _start_anim(self, checked):
        self._anim.stop()
        self._anim.setStartValue(self._thumb_pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        is_night = self.isChecked()

        outer_rect = QRectF(1, 1, w - 2, h - 2)
        painter.setPen(QPen(QColor("#334155") if is_night else QColor("#ffffff"), 2))
        painter.setBrush(QColor("#1e293b") if is_night else QColor("#f4f7ff"))
        painter.drawRoundedRect(outer_rect, h / 2, h / 2)

        pad = 5
        track_rect = QRectF(pad, pad, w - pad * 2, h - pad * 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0f172a") if is_night else QColor("#dfe7fd"))
        painter.drawRoundedRect(track_rect, (h - pad * 2) / 2, (h - pad * 2) / 2)

        thumb_w = (w - pad * 2) * 0.54
        thumb_h = h - pad * 2 - 4
        max_x = w - pad - 2 - thumb_w
        min_x = pad + 2
        curr_x = min_x + (max_x - min_x) * self._thumb_pos
        thumb_rect = QRectF(curr_x, pad + 2, thumb_w, thumb_h)

        grad = QLinearGradient(thumb_rect.topLeft(), thumb_rect.bottomLeft())
        grad.setColorAt(0.0, QColor("#091e8c"))
        grad.setColorAt(0.55, QColor("#1146d4"))
        grad.setColorAt(1.0, QColor("#2986ff"))

        painter.setBrush(grad)
        painter.setPen(QPen(QColor("#3b82f6"), 1.5))
        painter.drawRoundedRect(thumb_rect, thumb_h / 2, thumb_h / 2)

        glow_grad = QRadialGradient(
            QPointF(thumb_rect.center().x(), thumb_rect.bottom() - 4),
            thumb_w * 0.5
        )
        glow_grad.setColorAt(0.0, QColor(96, 165, 250, 150))
        glow_grad.setColorAt(1.0, QColor(96, 165, 250, 0))
        painter.setBrush(glow_grad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(thumb_rect, thumb_h / 2, thumb_h / 2)

        # Sun Icon
        left_center = QPointF(min_x + thumb_w / 2, h / 2)
        sun_active = self._thumb_pos < 0.5
        sun_color = QColor("#ffffff") if sun_active else QColor("#64748b")
        painter.setBrush(sun_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(left_center, 5.2, 5.2)

        for i in range(8):
            angle = np.deg2rad(i * 45)
            dx = np.cos(angle) * 8.8
            dy = np.sin(angle) * 8.8
            painter.drawEllipse(QPointF(left_center.x() + dx, left_center.y() + dy), 1.3, 1.3)

        # Moon + Waves Icon
        right_center = QPointF(max_x + thumb_w / 2, h / 2)
        moon_active = self._thumb_pos >= 0.5
        moon_color = QColor("#ffffff") if moon_active else QColor("#6c7fa3")

        moon_path = QPainterPath()
        moon_path.addEllipse(QPointF(right_center.x() - 1, right_center.y() - 3), 6.5, 6.5)
        cut_path = QPainterPath()
        cut_path.addEllipse(QPointF(right_center.x() + 2.5, right_center.y() - 5.5), 5.5, 5.5)
        crescent = moon_path.subtracted(cut_path)

        painter.setBrush(moon_color)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPath(crescent)

        wave_pen = QPen(moon_color, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(wave_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for y_off in [2.5, 5.5]:
            wave = QPainterPath()
            wx = right_center.x() - 7
            wy = right_center.y() + y_off
            wave.moveTo(wx, wy)
            wave.quadTo(wx + 3.5, wy - 2, wx + 7, wy)
            wave.quadTo(wx + 10.5, wy + 2, wx + 14, wy)
            painter.drawPath(wave)


class MutePillButton(QAbstractButton):
    """Icon-only Pill Button matching Day/Night switch size & border radius."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(False)
        self.setFixedSize(116, 54)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("")
        self.night_mode = False

    def set_night_mode(self, is_night: bool):
        self.night_mode = is_night
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        muted = self.isChecked()

        outer_rect = QRectF(1, 1, w - 2, h - 2)
        painter.setPen(QPen(QColor("#334155") if self.night_mode else QColor("#ffffff"), 2))
        painter.setBrush(QColor("#1e293b") if self.night_mode else QColor("#f4f7ff"))
        painter.drawRoundedRect(outer_rect, h / 2, h / 2)

        pad = 5
        inner_rect = QRectF(pad, pad, w - pad * 2, h - pad * 2)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0f172a") if self.night_mode else QColor("#dfe7fd"))
        painter.drawRoundedRect(inner_rect, (h - pad * 2) / 2, (h - pad * 2) / 2)

        thumb_w = (w - pad * 2) * 0.54
        thumb_h = h - pad * 2 - 4
        
        curr_x = (w - pad - 2 - thumb_w) if muted else (pad + 2)
        thumb_rect = QRectF(curr_x, pad + 2, thumb_w, thumb_h)

        grad = QLinearGradient(thumb_rect.topLeft(), thumb_rect.bottomLeft())
        if muted:
            grad.setColorAt(0.0, QColor("#7f1d1d"))
            grad.setColorAt(0.5, QColor("#dc2626"))
            grad.setColorAt(1.0, QColor("#f87171"))
            border_col = QColor("#ef4444")
        else:
            grad.setColorAt(0.0, QColor("#091e8c"))
            grad.setColorAt(0.55, QColor("#1146d4"))
            grad.setColorAt(1.0, QColor("#2986ff"))
            border_col = QColor("#3b82f6")

        painter.setBrush(grad)
        painter.setPen(QPen(border_col, 1.5))
        painter.drawRoundedRect(thumb_rect, thumb_h / 2, thumb_h / 2)

        glow_grad = QRadialGradient(
            QPointF(thumb_rect.center().x(), thumb_rect.bottom() - 4),
            thumb_w * 0.5
        )
        glow_grad.setColorAt(0.0, QColor(96, 165, 250, 150))
        glow_grad.setColorAt(1.0, QColor(96, 165, 250, 0))
        painter.setBrush(glow_grad)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(thumb_rect, thumb_h / 2, thumb_h / 2)

        cx, cy = thumb_rect.center().x() - 2, thumb_rect.center().y()
        painter.setBrush(QColor("#ffffff"))
        painter.setPen(Qt.PenStyle.NoPen)

        speaker = QPainterPath()
        speaker.moveTo(cx - 6, cy - 3)
        speaker.lineTo(cx - 2.5, cy - 3)
        speaker.lineTo(cx + 1.5, cy - 7)
        speaker.lineTo(cx + 1.5, cy + 7)
        speaker.lineTo(cx - 2.5, cy + 3)
        speaker.lineTo(cx - 6, cy + 3)
        speaker.closeSubpath()
        painter.drawPath(speaker)

        pen = QPen(QColor("#ffffff"), 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        if muted:
            painter.drawLine(QPointF(cx + 4, cy - 3), QPointF(cx + 9, cy + 3))
            painter.drawLine(QPointF(cx + 9, cy - 3), QPointF(cx + 4, cy + 3))
        else:
            arc1 = QRectF(cx + 2.5, cy - 4, 5, 8)
            painter.drawArc(arc1, -50 * 16, 100 * 16)


class CustomSlider(QSlider):
    def __init__(self, orientation, parent=None):
        super().__init__(orientation, parent)
        self.setRange(10, 95)
        self.setValue(40)
        self.setMinimumHeight(26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet("""
            QSlider::groove:horizontal {
                border: none; height: 7px;
                background: #cbd5e1; border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background: #0f172a; border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background: #0f172a; border: 2px solid #ffffff;
                width: 18px; height: 18px;
                margin: -6px 0; border-radius: 10px;
            }
        """)


class ConfidenceScoreSection(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        layout.setSpacing(8)

        top_row = QHBoxLayout()
        self.title_label = QLabel("🎯 CONFIDENCE SCORE", objectName="PanelTitle")
        self.value_label = QLabel("0.40")
        self.value_label.setStyleSheet("font-size: 20px; font-weight: 800; color: #0F172A;")

        top_row.addWidget(self.title_label)
        top_row.addStretch()
        top_row.addWidget(self.value_label)

        self.slider = CustomSlider(Qt.Orientation.Horizontal)
        self.slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.slider.valueChanged.connect(self.update_value)

        layout.addLayout(top_row)
        layout.addWidget(self.slider)

    def update_value(self, value):
        global CONFIDENCE
        CONFIDENCE = value / 100.0
        self.value_label.setText(f"{CONFIDENCE:.2f}")


# ============================================================
# 5. MAIN APPLICATION
# ============================================================

class TrafficDashboard(QMainWindow):
    COLUMN_VALUE_FONT_SIZES = {
        0: 18,  # No.
        1: 18,  # Vehicle Type
        2: 18,  # Violation Records
        3: 18,  # Timestamp
        4: 16,  # Violation Type
    }
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Traffic Red Light Violation Detection System")
        self.resize(1500, 880)
        self.setMinimumSize(980, 680)
        self.theme_mode = "day"

        self.alert_sound = QSoundEffect()
        sound_path = os.path.abspath(r"D:\YOLO_KAGGLE_DESKTOP\warning.wav")
        if os.path.isfile(sound_path):
            self.alert_sound.setSource(QUrl.fromLocalFile(sound_path))
            self.alert_sound.setVolume(1.0)
        else:
            print(f"Warning: warning.wav not found at {sound_path}")
        # 👇 ဤနေရာတွင် self.alert_stop_timer ကို အသစ်ထည့်ပေးပါ 👇
        self.alert_stop_timer = QTimer(self)
        self.alert_stop_timer.setSingleShot(True)
        self.alert_stop_timer.timeout.connect(self.alert_sound.stop)
        # 👇 ဤနေရာတွင် ထည့်ပေးပါ (Frame gap ကို မှတ်သားရန်) 👇
        self.last_alert_frame_number = -999
        self.model = None
        self.model_lock = threading.Lock()
        self.model_path = MODEL_PATH

        self.running = False
        self.paused = False
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.pause_event.set()

        self.media_type = None
        self.media_path = None
        self.photo_path = None
        self.cap = None

        self.frame_queue = queue.Queue(maxsize=PREVIEW_QUEUE_SIZE)
        self._ui_queue = queue.Queue()

        self.mode = "video"
        self.cloud_result = None
        self._cloud_stop = threading.Event()
        self._cloud_thread = None
        self._cache_entry = None
        self._cache_check_id = 0

        self._cache_debounce = QTimer()
        self._cache_debounce.setSingleShot(True)
        self._cache_debounce.setInterval(450)
        self._cache_debounce.timeout.connect(self._refresh_cache_hint)

        self.playback_timer = QTimer(self)
        #self.alert_stop_timer.setSingleShot(True)
        #self.alert_stop_timer.timeout.connect(self.alert_sound.stop)
        self.playback_timer.timeout.connect(self._play_next_frame_via_timer)

        self.roi_line = None
        self.roi_normalized_line = None
        self.roi_drawing = False
        self.roi_points = []
        self.roi_temp = None

        self.alert_muted = False
        self.last_alert_time = 0.0

        self.display_image_size = (0, 0)
        self.current_display_frame = None
        self.last_raw_frame = None

        self.fps = 0.0
        self.infer_ms = 0.0
        self._fps_counter = 0
        self._fps_t0 = time.time()

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        root_layout = QVBoxLayout(self.central_widget)
        root_layout.setContentsMargins(0, 0, 0, 0)

        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setStyleSheet("QScrollArea { border: none; }")

        self.scroll_content = QWidget()
        self.scroll_content.setObjectName("ScrollContent") # <--- အမည် (Object Name) အသစ်တစ်ခု ထည့်ပေးပါ
        self.main_layout = QVBoxLayout(self.scroll_content)
        self.main_layout.setContentsMargins(16, 10, 16, 12)
        self.main_layout.setSpacing(10)

        self.build_ui()

        self.scroll_area.setWidget(self.scroll_content)
        root_layout.addWidget(self.scroll_area)

        self._apply_theme()
        self._update_cache_buttons()

        self.ui_timer = QTimer(self)
        self.ui_timer.timeout.connect(self._process_ui_updates)
        self.ui_timer.start(15)

    def _on_preview_resized(self):
        if self.last_raw_frame is not None:
            self.show_frame(self.last_raw_frame, store_raw=False)

    def create_tool_button(self, icon_text, title, subtitle="", callback=None):
        card = QPushButton()
        card.setObjectName("ActionCard")
        card.setCursor(Qt.CursorShape.PointingHandCursor)
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        card.setMinimumHeight(74)
        card.setToolTip("")

        if not hasattr(self, "action_cards"):
            self.action_cards = []
        if callback:
            card.clicked.connect(callback)

        layout = QHBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(12)

        icon = QLabel(icon_text)
        icon.setFixedSize(44, 44)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(2)
        title_label = QLabel(title)
        title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        subtitle_label = QLabel(subtitle)
        subtitle_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        text_layout.addWidget(title_label)
        text_layout.addWidget(subtitle_label)

        layout.addWidget(icon)
        layout.addLayout(text_layout, 1)

        shadow_effect = QGraphicsDropShadowEffect(card)
        shadow_effect.setBlurRadius(6)
        shadow_effect.setOffset(0, 2)
        shadow_effect.setColor(QColor(43, 75, 112, 45))
        card.setGraphicsEffect(shadow_effect)

        card._icon_widget = icon
        card._title_label = title_label
        card._subtitle_label = subtitle_label
        card._shadow_effect = shadow_effect
        self.action_cards.append(card)
        return card

    def build_ui(self):
        # 1. HEADER
        header = QFrame()
        self.header_frame = header
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(2, 0, 2, 0)
        header_layout.setSpacing(12)

        title_layout = QHBoxLayout()
        title_layout.setSpacing(12)
        title_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        title_layout.addWidget(TrafficLight())

        title_text = QVBoxLayout()
        title_text.setSpacing(0)

        title1 = QLabel("TRAFFIC RED LIGHT VIOLATION DETECTION SYSTEM")
        self.header_title_labels = (title1,)
        title_text.addWidget(title1)
        title1.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        title_layout.addLayout(title_text)
        header_layout.addLayout(title_layout)
        header_layout.addStretch()

        self.alert_text_lbl = QLabel("ALERT", objectName="HeaderAlertLbl")
        self.alert_text_lbl.setStyleSheet("font-size: 18px; font-weight: 800;")
        header_layout.addWidget(self.alert_text_lbl)

        self.mute_btn = MutePillButton()
        self.mute_btn.toggled.connect(self.toggle_mute)
        header_layout.addWidget(self.mute_btn)

        self.theme_switch = ThemePillSwitch()
        self.theme_switch.toggled.connect(self.toggle_theme)
        header_layout.addWidget(self.theme_switch)

        self.main_layout.addWidget(header)

        # 2. ACTION TOOLS ROW
        tools_container = QWidget()
        tools_layout = QHBoxLayout(tools_container)
        tools_layout.setContentsMargins(0, 0, 0, 0)
        tools_layout.setSpacing(10)

        model_card = self.create_tool_button("🧠", "MODEL", "Load .pt file", self.upload_model)
        photo_card = self.create_tool_button("▧", "PHOTO", "Inspect image", self.upload_photo)
        video_card = self.create_tool_button("▶", "VIDEO", "Upload video", self.upload_video)
        self.cloud_card = self.create_tool_button("☁", "CLOUD MODE", "Kaggle GPU", self.toggle_cloud_mode)
        self.view_cache_btn = self.create_tool_button("↻", "LAST RESULT", "No saved result", self._view_last_result)

        for card in (model_card, photo_card, video_card, self.cloud_card, self.view_cache_btn):
            tools_layout.addWidget(card, 1)

        self.main_layout.addWidget(tools_container)

        # 3. MAIN CONTENT AREA
        content = QHBoxLayout()
        content.setSpacing(15)

        video_card_frame = QFrame()
        video_card_frame.setObjectName("Card")
        video_card_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        video_layout = QVBoxLayout(video_card_frame)
        video_layout.setContentsMargins(15, 10, 15, 15)
        video_layout.setSpacing(10)

        video_header = QHBoxLayout()
        self.v_title_lbl = QLabel("🎥 VIDEO / IMAGE MONITORING VIEW")
        video_header.addWidget(self.v_title_lbl)
        video_header.addStretch()

        self.roi_buttons = []
        for text, color, hover, callback in [
            ("ROI", "#3b82f6", "#2563eb", self.start_draw_roi),
            ("SAVE", "#16a34a", "#16a34a", self.save_roi),
            ("CANCEL", "#dc2626", "#dc2626", self.cancel_roi),
        ]:
            button = QPushButton(text)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(callback)
            video_header.addWidget(button)
            button._action_name = text
            self.roi_buttons.append(button)

        video_layout.addLayout(video_header)

        self.preview = ResponsivePreviewLabel("UPLOAD PHOTO / VIDEO TO START")
        self.preview.setStyleSheet("""
            background:#0f172a; border-radius:8px;
            color:#94a3b8; font-size:14px; font-weight:bold;
        """)
        self.preview.on_resized = self._on_preview_resized
        self.preview.mousePressEvent = self.roi_click
        video_layout.addWidget(self.preview, 1)

        content.addWidget(video_card_frame, stretch=7)

        sidebar = QVBoxLayout()
        sidebar.setSpacing(10)

        self.conf_section = ConfidenceScoreSection()
        self.slider = self.conf_section.slider
        sidebar.addWidget(self.conf_section)

        control_card = QFrame()
        control_card.setObjectName("Card")
        control_layout = QVBoxLayout(control_card)
        control_layout.setContentsMargins(18, 14, 18, 16)
        control_layout.setSpacing(10)

        control_layout.addWidget(QLabel("🎛️ CONTROL PANEL", objectName="PanelTitle"))

        self.btn_start = QPushButton("▶ START DETECTION")
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.clicked.connect(self.start_detection)

        self.btn_pause = QPushButton("⏸ PAUSE / RESUME")
        self.btn_pause.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_pause.clicked.connect(self.pause_detection)

        self.btn_stop = QPushButton("⏹ STOP DETECTION")
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.clicked.connect(self.stop_detection)

        control_layout.addWidget(self.btn_start)
        control_layout.addWidget(self.btn_pause)
        control_layout.addWidget(self.btn_stop)

        sidebar.addWidget(control_card)

        metrics_panel = QFrame()
        self.metrics_panel = metrics_panel
        metrics_panel.setObjectName("Card")
        metrics_layout = QHBoxLayout(metrics_panel)
        metrics_layout.setContentsMargins(14, 10, 14, 10)
        metrics_layout.setSpacing(20)

        def make_metric_widget(title, value, attribute_name):
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(2)
            title_label = QLabel(title)
            value_label = QLabel(value)
            layout.addWidget(title_label)
            layout.addWidget(value_label)
            if not hasattr(self, "metric_tiles"):
                self.metric_tiles = []
            self.metric_tiles.append((widget, title_label, value_label))
            setattr(self, attribute_name, value_label)
            return widget

        fps_widget = make_metric_widget("FPS", "Upload video", "fps_header_lbl")
        divider_line = QFrame()
        divider_line.setObjectName("MetricDivider")
        divider_line.setFrameShape(QFrame.Shape.VLine)
        divider_line.setFixedWidth(2)
        latency_widget = make_metric_widget("LATENCY", "Waiting", "latency_header_lbl")

        metrics_layout.addWidget(fps_widget, 1, Qt.AlignmentFlag.AlignCenter)
        metrics_layout.addWidget(divider_line)
        metrics_layout.addWidget(latency_widget, 1, Qt.AlignmentFlag.AlignCenter)

        sidebar.addWidget(metrics_panel)

        status_card = QFrame()
        status_card.setObjectName("Card")
        status_layout = QVBoxLayout(status_card)
        status_layout.setContentsMargins(15, 12, 15, 12)
        status_layout.setSpacing(8)
        status_layout.addWidget(QLabel("STATUS", objectName="PanelTitle"))

        self.status_current_lbl = QLabel("● SYSTEM READY")
        self.status_current_lbl.setWordWrap(True)
        status_layout.addWidget(self.status_current_lbl)

        self.status_history = QPlainTextEdit()
        self.status_history.setReadOnly(True)
        self.status_history.setMaximumBlockCount(8)
        self.status_history.setMinimumHeight(80)
        self.status_history.setPlaceholderText("Status messages will appear here.")
        status_layout.addWidget(self.status_history, 1)
        sidebar.addWidget(status_card, 1)

        sidebar_widget = QWidget()
        sidebar_widget.setLayout(sidebar)
        sidebar_widget.setMinimumWidth(330)
        sidebar_widget.setMaximumWidth(450)
        content.addWidget(sidebar_widget, stretch=3)

        self.main_layout.addLayout(content, stretch=1)

        # 4. VIOLATION EVENTS TABLE & SCREENSHOT PREVIEW
        self.table_title_label = QLabel("🚨 Traffic Violation Logs & Events")
        self.table_title_label.setStyleSheet("font-size: 25px; font-weight: bold;color: palette(text);       /* Day mode တွင် အမည်း/အမှောင်၊ Night mode တွင် ဖြူရောင်ဖြစ်သွားမည် */margin-top: 5px;")
        self.main_layout.addWidget(self.table_title_label)

        self.violation_table = QTableWidget()
        self.violation_table.setColumnCount(5) # Column အရေအတွက်ကို 5 ခုသို့ ပြောင်းရန်
        self.violation_table.setHorizontalHeaderLabels([
            "No.", "Vehicle Type", "Violation Records", "Timestamp", "Violation Type"
        ])
        self.violation_table.setMinimumHeight(500)
        self.violation_table.setMaximumHeight(700)
        # No. ရဲ့ ဘယ်ဘက်အစွန်ဆုံးက row numbers (vertical header) ကို ဖြုတ်ရန်
        self.violation_table.verticalHeader().setVisible(False)

        header = self.violation_table.horizontalHeader()
        # Column တစ်ခုချင်းစီရဲ့ width / resizing ကို ညီညာစေရန် သို့မဟုတ် Interactive ဖြစ်စေရန်
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents) # No.
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)         # Vehicle Type
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)         # Violation Records
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)         # Timestamp
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)

        # Image ပြနိုင်ရန် row ၏ အမြင့်ကို ချဲ့ပေးခြင်း
        self.violation_table.setIconSize(QSize(90, 50))

        self.violation_table.setStyleSheet("""
            QTableWidget {
                background-color: #1e1e1e;
                color: #ffffff;
                gridline-color: #444444;
                border: 1px solid #333333;
                border-radius: 6px;
            }
            QHeaderView::section {
                background-color: #2d2d2d;
                color: #00d2ff;
                padding: 4px;
                border: none;
                font-weight: bold;
                font-size: 20px;
            }
            QTableWidget::item:selected {
                background-color: #007acc;
                color: white;
            }
        """)

        self.violation_table.cellClicked.connect(self.on_violation_row_clicked)
        # 1. Table တွင် Row တစ်ခုသတ်မှတ်ပြီး အမြင့်ကို ချိန်ညှိပါ
        self.violation_table.setRowCount(1)
        self.violation_table.setRowHeight(0, 50)
        
        # 2. Column တစ်ခုချင်းစီအတွက် QTableWidgetItem တည်ဆောက်ပြီး အလယ်သို့ တည့်မတ်ပါ (Center Alignment)
        item_no = QTableWidgetItem("-")
        item_no.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        
        item_type = QTableWidgetItem("Waiting ......")
        item_type.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        
        item_rec = QTableWidgetItem("Waiting ......")
        item_rec.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        
        item_time = QTableWidgetItem("Waiting ......")
        item_time.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        
        item_vtype = QTableWidgetItem("Waiting ......")
        item_vtype.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # 3. Table ထဲသို့ ထည့်သွင်းခြင်း
        self.violation_table.setItem(0, 0, item_no)
        self.violation_table.setItem(0, 1, item_type)
        self.violation_table.setItem(0, 2, item_rec)
        self.violation_table.setItem(0, 3, item_time)
        self.violation_table.setItem(0, 4, item_vtype)
        self.apply_column_value_fonts()   # <--- ဒီတစ်ကြောင်း ထည့်ပါ
        # 4. Main Layout ထဲသို့ Table ကို ထည့်သွင်းခြင်း
        self.main_layout.addWidget(self.violation_table)
    def apply_column_value_fonts(self):
        for row_idx in range(self.violation_table.rowCount()):
            for col_idx, px_size in self.COLUMN_VALUE_FONT_SIZES.items():
                item = self.violation_table.item(row_idx, col_idx)
                if item is not None:
                    font = QFont(item.font())
                    font.setPixelSize(px_size)
                    item.setFont(font)
    def load_violation_events(self, events_source, source_fps=30.0):
        events_data = []
        if isinstance(events_source, list):
            events_data = events_source
        elif isinstance(events_source, str) and os.path.exists(events_source):
            try:
                with open(events_source, 'r', encoding='utf-8') as f:
                    events_data = json.load(f)
            except Exception as e:
                print(f"Error reading events.json: {e}")
                return

        # ဤနေရာတွင် events_data ကို သန့်စင်ပြီး သိမ်းဆည်းပေးပါ (Popup Details အတွက် လိုအပ်ပါသည်)
        cleaned_events = []
        for ev in events_data:
            if isinstance(ev, dict):
                ev_copy = dict(ev)
                raw_plate = ev_copy.get("license_number") or ev_copy.get("plate_text")
                if raw_plate:
                    cleaned = clean_plate_number(raw_plate)
                    ev_copy["license_number"] = cleaned
                    ev_copy["plate_text"] = cleaned
                cleaned_events.append(ev_copy)
            else:
                cleaned_events.append(ev)

        self.current_events_data = cleaned_events
        self.violation_table.setRowCount(0)

        for row_idx, event in enumerate(cleaned_events):
            if not isinstance(event, dict):
                continue
            self.violation_table.insertRow(row_idx)
            self.violation_table.setRowHeight(row_idx, 60)

            no_str = str(row_idx + 1)

            raw_type = (
                event.get("vehicle_type")
                or event.get("class_name")
                or event.get("vehicle_class")
                or event.get("label")
                or event.get("name")
                or "vehicle"
            )
            vehicle_type = str(raw_type).strip().lower()

            frame_no = int(event.get("frame_no") or event.get("frame") or event.get("frame_id") or 0)
            fps = source_fps if source_fps > 0 else 25.0
            timestamp_sec = round(frame_no / fps, 2)
            timestamp_str = f"{timestamp_sec:.2f} s"

            violation_desc = str(event.get("description") or "Red Light & ROI Violation")

            item_no = QTableWidgetItem(no_str)
            item_no.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            item_type = QTableWidgetItem(vehicle_type)
            item_type.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            image_item = QTableWidgetItem(f"Frame {frame_no}")
            image_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            #if hasattr(self, 'current_output_dir') and self.current_output_dir:
               # img_path = os.path.join(self.current_output_dir, "event_images", f"frame_{frame_no}.jpg")
               # if os.path.exists(img_path):
                    #pixmap = QPixmap(img_path)
                   # if not pixmap.isNull():
                       # icon = QIcon(
                           # pixmap.scaled(
                              #  90, 50,
                              #  Qt.AspectRatioMode.KeepAspectRatio,
                              #  Qt.TransformationMode.SmoothTransformation,
                         #   )
                      #  )
                       # image_item = QTableWidgetItem(icon, f"  Frame {frame_no}")
                       # image_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            item_time = QTableWidgetItem(timestamp_str)
            item_time.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            item_desc = QTableWidgetItem(violation_desc)
            item_desc.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.violation_table.setItem(row_idx, 0, item_no)
            self.violation_table.setItem(row_idx, 1, item_type)
            self.violation_table.setItem(row_idx, 2, image_item)
            self.violation_table.setItem(row_idx, 3, item_time)
            self.violation_table.setItem(row_idx, 4, item_desc)
        self.apply_column_value_fonts()   # <--- loop အပြင်ဘက် ဒီနေရာမှာ ထည့်ပါ
            # 2. Frame No နှင့် Timestamp များကို ယူရန်
            #frame_no = int(event.get("frame_no") or event.get("frame") or event.get("frame_id") or 0)
            
            # ဗီဒီယိုထဲက တစ်ခုချင်းစီရဲ့ တိကျသော timestamp (စက္ကန့်) ကို တွက်ချက်ခြင်း
            #fps = source_fps if source_fps > 0 else 25.0
            #timestamp_sec = round(frame_no / fps, 2)
            #timestamp_str = f"{timestamp_sec:.2f} s"
            
            #violation_desc = str(event.get("description") or "Red Light & ROI Violation")

            # Table cells များကို ထည့်သွင်းခြင်း
            #self.violation_table.setItem(row_idx, 0, #QTableWidgetItem(no_str))
            #self.violation_table.setItem(row_idx, 1, #QTableWidgetItem(vehicle_type))
            
            # 3. Violation Records column ထဲတွင် frame ၏ image ကို thumbnail အနေဖြင့် ထည့်ရန်
            #image_item = QTableWidgetItem(f"Frame {frame_no}")
            #if hasattr(self, 'current_output_dir') and self.#current_output_dir:
                #img_path = os.path.join(self.current_output_dir, "event_images", f"frame_{frame_no}.jpg")
                #if os.path.exists(img_path):
                   # pixmap = QPixmap(img_path)
                   # icon = QIcon(pixmap.scaled(90, 50, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
                    #image_item = QTableWidgetItem(icon, f"  Frame {frame_no}")
            
            #self.violation_table.setItem(row_idx, 2, image_item)
            
            # 4. Timestamp column
            #self.violation_table.setItem(row_idx, 3, #QTableWidgetItem(timestamp_str))
            #self.violation_table.setItem(row_idx, 4, #QTableWidgetItem(violation_desc))

    def append_status_line(self, text):
        if hasattr(self, "status_history"):
            self.status_history.appendPlainText(str(text))

    def set_status(self, text, color="#16a34a"):
        if self.theme_mode == "night":
            color = {
                "#16a34a": "#86efac",
                "#f59e0b": "#fcd34d",
                "#ef4444": "#fca5a5",
            }.get(color, color)
            status_bg = "#263446"
            status_border = "#344255"
        else:
            status_bg = "#e0f2fe"
            status_border = "#bae6fd"
        self.status_current_lbl.setText(text)
        self.status_current_lbl.setStyleSheet(
            f"color:{color}; background:{status_bg};"
            f"border:1px solid {status_border}; border-radius:7px;"
            "padding:8px; font-size:13px; font-weight:700;"
        )
        self.append_status_line(text)

    def _stop_alert_audio(self):
      if winsound is not None:
        try:
          winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
          pass
      if hasattr(self, "alert_sound") and self.alert_sound is not None:
        try:
          self.alert_sound.stop()
        except Exception:
          pass

    def _reset_alert_sound_effect(self):
        self._stop_alert_audio()
        sound_path = os.path.abspath(r"D:\YOLO_KAGGLE_DESKTOP\warning.wav")
        return os.path.isfile(sound_path)
    def toggle_mute(self, checked):
      self.alert_muted = bool(checked)
      if self.alert_muted:
        self.alert_stop_timer.stop()
        self._stop_alert_audio()
      self.append_status_line(
          "Alert sound: MUTED" if self.alert_muted else "Alert sound: UNMUTED"
      )

    def play_alert_sound(self):
      if self.alert_muted:
        return

      sound_path = os.path.abspath(r"D:\YOLO_KAGGLE_DESKTOP\warning.wav")
      try:
        self.alert_stop_timer.stop()
        if winsound is not None and os.path.isfile(sound_path):
          winsound.PlaySound(None, winsound.SND_PURGE)
          winsound.PlaySound(
              sound_path,
              winsound.SND_FILENAME
              | winsound.SND_ASYNC
              | winsound.SND_NODEFAULT,
          )
          try:
            self.alert_stop_timer.timeout.disconnect()
          except Exception:
            pass
          self.alert_stop_timer.timeout.connect(self._stop_alert_audio)
          self.alert_stop_timer.start(2500)
        elif hasattr(self, "alert_sound") and self.alert_sound is not None:
          self.alert_sound.stop()
          self.alert_sound.play()
          self.alert_stop_timer.start(2500)
      except Exception as e:
        print(f"Audio error: {e}")

      self.last_alert_time = time.time()

    @staticmethod
    def get_model_names(model):
        names = model.names
        if isinstance(names, dict):
            return {int(k): str(v).strip().lower() for k, v in names.items()}
        return {i: str(v).strip().lower() for i, v in enumerate(names)}

    def get_red_class_ids(self, model):
        names = self.get_model_names(model)
        red_names = {"red", "red_light", "traffic_light_red"}
        ids = [class_id for class_id, name in names.items() if name in red_names]

        if not ids and len(names) == 1:
            ids = [next(iter(names.keys()))]

        if not ids:
            raise ValueError(
                "The selected model does not contain a recognized red "
                "traffic-light class. Model classes: "
                + ", ".join(names.values())
            )
        return ids

    def load_model(self):
        if self.model is not None:
            return True

        if YOLO is None:
            QMessageBox.critical(self, "Missing Package", "Ultralytics is not installed.")
            return False

        if not os.path.isfile(self.model_path):
            QMessageBox.critical(self, "Model Not Found", f"Cannot find model:\n{self.model_path}")
            return False

        try:
            self.set_status("● LOADING MODEL", "#f59e0b")
            QApplication.processEvents()

            candidate = YOLO(self.model_path)
            self.get_red_class_ids(candidate)

            if DEVICE != "cpu":
                candidate.to(f"cuda:{DEVICE}")

            with self.model_lock:
                self.model = candidate

            self.set_status("● SYSTEM READY")
            return True

        except Exception as exc:
            self.set_status("● MODEL ERROR", "#ef4444")
            QMessageBox.critical(self, "Model Error", str(exc))
            return False

    def upload_model(self):
        if self.running:
            QMessageBox.warning(self, "Detection Running", "Stop detection before changing model.")
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "Select YOLO Model (.pt)", BASE_DIR,
            "PyTorch Model (*.pt);;All Files (*.*)"
        )
        if not path:
            return

        try:
            candidate = YOLO(path)
            self.get_red_class_ids(candidate)

            if DEVICE != "cpu":
                candidate.to(f"cuda:{DEVICE}")

            with self.model_lock:
                self.model = candidate
                self.model_path = path

            self.set_status("● MODEL LOADED")
            QMessageBox.information(self, "Model Loaded", f"Loaded: {os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Model Error", f"Could not load this model:\n{exc}")

    def upload_photo(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", BASE_DIR,
            "Image Files (*.jpg *.jpeg *.png *.bmp)"
        )
        if not path:
            return

        self.photo_path = path
        self.media_path = path
        self.media_type = "PHOTO"
        self._clear_roi()

        image = cv2.imread(path)
        if image is None:
            QMessageBox.warning(self, "Image Error", "Cannot read this image.")
            return

        self.show_frame(image)
        self.set_status("● PHOTO UPLOADED - READY")

    def upload_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video", r"D:\mayme\short_vd",
            "Video Files (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return

        self.media_path = path
        self.photo_path = None
        self.media_type = "VIDEO"
        self._clear_roi()

        file_name = os.path.basename(path)
        matched_output_dir = None
        output_root_path = Path(r"D:\YOLO_KAGGLE_DESKTOP\output_videos")
        if output_root_path.exists():
            for sub_dir in output_root_path.iterdir():
                if sub_dir.is_dir() and (file_name in sub_dir.name or sub_dir.name.startswith(Path(file_name).stem)):
                    if (sub_dir / "result.mp4").exists() and (sub_dir / "events.json").exists():
                        matched_output_dir = sub_dir
                        break

        if matched_output_dir:
            self.append_status_line(f"Found existing result for {file_name}. Skipping re-detection!")
            result_dict = {
                "output_dir": str(matched_output_dir),
                "video": str(matched_output_dir / "result.mp4"),
                "events": str(matched_output_dir / "events.json"),
                "summary": str(matched_output_dir / "summary.json")
            }
            self._play_cloud_result(result_dict)
            return

        temp_cap = cv2.VideoCapture(path)
        source_fps = float(temp_cap.get(cv2.CAP_PROP_FPS) or 0.0)
        ok, frame = temp_cap.read()
        temp_cap.release()

        if not ok or frame is None:
            QMessageBox.warning(self, "Video Error", "Cannot read the selected video.")
            return

        self.show_frame(frame)
        if not (1 <= source_fps <= 240):
            source_fps = 0.0
        self.fps = source_fps
        self.infer_ms = 0.0
        self.fps_header_lbl.setText(f"{source_fps:.1f}" if source_fps else "N/A")
        self.latency_header_lbl.setText("Measuring..." if self.model is not None else "Start detection")
        self.set_status("● VIDEO UPLOADED - READY")

        if self.mode == "cloud":
            self._schedule_cache_hint(0)

    def _clear_roi(self):
        self.roi_line = None
        self.roi_normalized_line = None
        self.roi_drawing = False
        self.roi_points = []
        self.roi_temp = None

    def start_draw_roi(self):
        if self.current_display_frame is None:
            QMessageBox.warning(self, "No Frame", "Upload a photo or video before drawing ROI.")
            return

        self.roi_drawing = True
        self.roi_points = []
        self.roi_temp = None
        self.set_status("● CLICK ROI POINT 1", "#f59e0b")
        self._refresh_preview()

    def _label_offset(self):
        if self.current_display_frame is None:
            return 0, 0
        image_w, image_h = self.display_image_size
        return (
            max(0, (self.preview.width() - image_w) // 2),
            max(0, (self.preview.height() - image_h) // 2),
        )

    def roi_click(self, event):
        if not self.roi_drawing or self.current_display_frame is None:
            return

        offset_x, offset_y = self._label_offset()
        image_w, image_h = self.display_image_size

        x = event.pos().x() - offset_x
        y = event.pos().y() - offset_y

        if not (0 <= x < image_w and 0 <= y < image_h):
            return

        self.roi_points.append((x, y))

        if len(self.roi_points) == 1:
            self.set_status("● CLICK ROI POINT 2", "#f59e0b")
        elif len(self.roi_points) == 2:
            p1, p2 = self.roi_points
            self.roi_temp = (p1[0], p1[1], p2[0], p2[1])
            self.set_status("● ROI READY - PRESS SAVE", "#16a34a")

        self._refresh_preview()

    def save_roi(self):
        if self.roi_temp is None:
            QMessageBox.warning(self, "No ROI", "Draw a line by clicking exactly 2 points first.")
            return

        x1, y1, x2, y2 = self.roi_temp
        image_w, image_h = self.display_image_size

        if image_w <= 0 or image_h <= 0:
            return

        self.roi_line = (x1, y1, x2, y2)
        self.roi_normalized_line = [
            [float(x1 / image_w), float(y1 / image_h)],
            [float(x2 / image_w), float(y2 / image_h)],
        ]

        self.roi_drawing = False
        self.roi_points = []
        self.roi_temp = None
        self.set_status("● ROI SAVED - SYSTEM READY")
        self._refresh_preview()
        QMessageBox.information(self, "ROI Saved", "ROI line saved successfully.")

    def cancel_roi(self):
        self._clear_roi()
        self.set_status("● ROI CLEARED - SYSTEM READY")
        self._refresh_preview()

    def _roi_to_frame_coords(self, frame_w, frame_h):
        if self.roi_line is None:
            return None, None, None, None

        display_w, display_h = self.display_image_size
        if display_w <= 0 or display_h <= 0:
            return None, None, None, None

        x1, y1, x2, y2 = self.roi_line
        return (
            int(x1 * frame_w / display_w),
            int(y1 * frame_h / display_h),
            int(x2 * frame_w / display_w),
            int(y2 * frame_h / display_h),
        )

    def _draw_roi_on_frame(self, frame):
        height, width = frame.shape[:2]
        coords = self._roi_to_frame_coords(width, height)
        if coords[0] is not None:
            x1, y1, x2, y2 = coords
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)

    def start_detection(self):
        if self.running:
            return

        if self.mode == "cloud":
            self._start_cloud()
            return

        if self.media_type not in ("PHOTO", "VIDEO"):
            QMessageBox.warning(self, "Select Media", "Upload a photo or video first.")
            return

        if not self.load_model():
            return

        self.running = True
        self.paused = False
        self.stop_event.clear()
        self.pause_event.set()
        self._fps_counter = 0
        self._fps_t0 = time.time()

        self.set_status("● RUNNING")
        threading.Thread(target=self.processing_worker, daemon=True).start()

    def processing_worker(self):
        try:
            if self.media_type == "PHOTO":
                self.process_photo()
            else:
                self.process_video()
        except Exception as exc:
            self.frame_queue.put(("error", str(exc)))
        finally:
            self.running = False
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.frame_queue.put(("finished", None))

    def _predict_red(self, frame):
        red_ids = self.get_red_class_ids(self.model)
        started = time.time()

        with self.model_lock:
            with torch.inference_mode():
                results = self.model.predict(
                    frame, classes=red_ids, conf=CONFIDENCE,
                    imgsz=IMGSZ, device=DEVICE, half=USE_HALF, verbose=False,
                )

        self.infer_ms = (time.time() - started) * 1000
        self._ui_queue.put(("latency", self.infer_ms))
        return results[0]

    def process_photo(self):
        image = cv2.imread(self.photo_path)
        if image is None:
            raise ValueError("Cannot read image.")
        result = self._predict_red(image)
        annotated = result.plot()
        self._draw_roi_on_frame(annotated)
        self.put_frame(annotated)

    def process_video(self):
        self.cap = cv2.VideoCapture(self.media_path)
        if not self.cap.isOpened():
            raise ValueError("Cannot open video.")

        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, FRAME_BUFFER_SIZE)
        video_fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not (1 <= video_fps <= 240):
            video_fps = 25.0
        frame_delay = 1.0 / video_fps

        while not self.stop_event.is_set():
            if not self.pause_event.is_set():
                time.sleep(0.05)
                continue

            loop_start = time.time()
            ok, frame = self.cap.read()
            if not ok:
                break

            result = self._predict_red(frame)
            annotated = result.plot()
            self._draw_roi_on_frame(annotated)

            self._fps_counter += 1
            elapsed = time.time() - self._fps_t0
            if elapsed >= 1.0:
                self.fps = self._fps_counter / elapsed
                self._fps_counter = 0
                self._fps_t0 = time.time()
                self.frame_queue.put(("fps", (self.fps, self.infer_ms)))

            self.put_frame(annotated)

            elapsed_frame = time.time() - loop_start
            if elapsed_frame < frame_delay:
                time.sleep(frame_delay - elapsed_frame)

    def put_frame(self, frame):
        item = ("frame", frame.copy())
        try:
            self.frame_queue.put_nowait(item)
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.frame_queue.put_nowait(item)
            except queue.Full:
                pass

    def show_frame(self, frame, store_raw=True):
        if store_raw:
            self.last_raw_frame = frame.copy()

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape

        q_image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888).copy()
        target_size = self.preview.size()
        if target_size.width() <= 10 or target_size.height() <= 10:
            return

        pixmap = QPixmap.fromImage(q_image)
        scaled = pixmap.scaled(
            target_size, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.display_image_size = (scaled.width(), scaled.height())
        self.current_display_frame = scaled
        self._refresh_preview()

    def _refresh_preview(self):
        if self.current_display_frame is None:
            return

        pixmap = QPixmap(self.current_display_frame)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self.roi_drawing:
            painter.setPen(QPen(QColor("white"), 2))
            painter.setBrush(QColor("red"))
            for x, y in self.roi_points:
                painter.drawEllipse(int(x - 5), int(y - 5), 10, 10)

            if self.roi_temp is not None:
                x1, y1, x2, y2 = self.roi_temp
                painter.setPen(QPen(QColor("cyan"), 3))
                painter.drawLine(int(x1), int(y1), int(x2), int(y2))

        elif self.roi_line is not None:
            x1, y1, x2, y2 = self.roi_line
            painter.setPen(QPen(QColor("yellow"), 3))
            painter.drawLine(int(x1), int(y1), int(x2), int(y2))
            painter.setBrush(QColor("yellow"))
            painter.setPen(QPen(QColor("black"), 1))
            painter.drawEllipse(int(x1 - 4), int(y1 - 4), 8, 8)
            painter.drawEllipse(int(x2 - 4), int(y2 - 4), 8, 8)

        painter.end()
        self.preview.setPixmap(pixmap)

    def _process_ui_updates(self):
        try:
            while True:
                kind, data = self.frame_queue.get_nowait()
                if kind == "frame":
                    self.show_frame(data)
                elif kind == "fps":
                    fps, latency = data
                    self.fps_header_lbl.setText(f"{fps:.1f}")
                    self.latency_header_lbl.setText(f"{latency:.0f}ms")
                elif kind == "error":
                    QMessageBox.critical(self, "Processing Error", str(data))
                elif kind == "finished":
                    if self.mode != "cloud":
                        self.set_status("● SYSTEM READY")
                        self.btn_start.setEnabled(True)
                        self.btn_stop.setEnabled(False)
        except queue.Empty:
            pass

        try:
            while True:
                kind, data = self._ui_queue.get_nowait()
                if kind == "cloud_log":
                    self.set_status(f"● {data}", "#f59e0b")
                elif kind == "cloud_progress":
                    percent = data[0] if isinstance(data, (tuple, list)) else data
                    if percent is not None:
                        self.set_status(f"● KAGGLE PROGRESS: {int(percent)}%", "#f59e0b")
                elif kind == "latency":
                    self.latency_header_lbl.setText(f"{float(data):.0f}ms")
                elif kind == "cloud_done":
                    if self.mode == "cloud":
                        self._play_cloud_result(data)
                        QTimer.singleShot(600, self._refresh_cache_hint)
                    else:
                        self._finish_cloud()
                elif kind == "cloud_error":
                    self._finish_cloud()
                    QMessageBox.critical(self, "Kaggle Error", str(data))
                elif kind == "cloud_cancelled":
                    self._finish_cloud()
                    self.set_status("● KAGGLE CANCELLED", "#f59e0b")
                elif kind == "cache_hint":
                    token, entry = data
                    if token == self._cache_check_id:
                        self._cache_entry = entry
                        self._update_cache_buttons()
                elif kind == "alert":
                    self.append_status_line(str(data))
        except queue.Empty:
            pass

    def toggle_cloud_mode(self):
        if self.running:
            self.stop_detection()

        if self.mode == "cloud":
            self.mode = "video"
            self.cloud_card.setProperty("modeActive", False)
            self.cloud_card.style().unpolish(self.cloud_card)
            self.cloud_card.style().polish(self.cloud_card)
            self.v_title_lbl.setText("🎥 VIDEO / IMAGE MONITORING VIEW")
            self.btn_start.setText("▶ START DETECTION")
            self._update_cache_buttons()
            QMessageBox.information(self, "Mode Changed", "Switched back to Local Mode.")
        else:
            self.mode = "cloud"
            self.cloud_card.setProperty("modeActive", True)
            self.cloud_card.style().unpolish(self.cloud_card)
            self.cloud_card.style().polish(self.cloud_card)
            self.v_title_lbl.setText("☁️ KAGGLE CLOUD MONITORING VIEW (Tesla T4)")
            self.btn_start.setText("☁️ RUN ON KAGGLE")
            self._update_cache_buttons()
            QMessageBox.information(self, "Cloud Mode", "Switched to Kaggle Cloud GPU Mode.")

    def _start_cloud(self, force=False):
        if self._cloud_thread and self._cloud_thread.is_alive():
            QMessageBox.warning(self, "In Progress", "A Kaggle run is already in progress.")
            return

        if self.media_type != "VIDEO" or not self.media_path:
            QMessageBox.warning(self, "No Video", "Please upload a video first.")
            return

        if not force and os.path.isfile(self.media_path):
            try:
                digest = sha256_file(self.media_path)
                cached_entry = cache_find(digest, DEFAULT_MODEL_DATASET, CONFIDENCE, 1)
                if cached_entry:
                    res = cache_entry_result(cached_entry)
                    if res and res.get("video") and os.path.isfile(res.get("video")):
                        self.set_status("● LOADED FROM CACHE")
                        QMessageBox.information(self, "Cache Hit", "Playing previous result instantly from cache.")
                        self._play_cloud_result(res)
                        return
            except Exception as e:
                print(f"Cache check error: {e}")

        if KaggleRunner is None:
            QMessageBox.critical(self, "Kaggle Bridge Missing", "Could not import kaggle_bridge.")
            return

        self.cloud_result = None
        self._cloud_stop.clear()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        roi_line = None
        if self.roi_normalized_line is not None:
            roi_line = [
                [float(point[0]), float(point[1])]
                for point in self.roi_normalized_line
            ]

        self.set_status("● STARTING KAGGLE PIPELINE", "#f59e0b")
        is_new_video = "output_videos" not in str(self.media_path)
        run_red_detection = is_new_video

        self._cloud_thread = threading.Thread(
            target=self._cloud_worker,
            args=(
                self.media_path, DEFAULT_MODEL_DATASET, CONFIDENCE,
                force, roi_line, run_red_detection,
            ),
            daemon=True,
        )
        self._cloud_thread.start()

    def _cloud_worker(
        self, video_path, model_dataset, confidence,
        force=False, roi_line=None, run_red_detection=True
    ):
        try:
            runner = KaggleRunner(
                video_path,
                model_dataset=model_dataset,
                conf=confidence,
                start_id=1,
                use_cache=not force,
                roi_line=roi_line,
                run_red_detection=run_red_detection,
                on_log=lambda message: self._ui_queue.put(("cloud_log", message)),
                on_progress=lambda percent, message: self._ui_queue.put(("cloud_progress", (percent, message))),
                should_stop=self._cloud_stop.is_set,
            )
            result = runner.run()
            self._ui_queue.put(("cloud_done", result))
        except Exception as exc:
            if self._cloud_stop.is_set():
                self._ui_queue.put(("cloud_cancelled", None))
            else:
                self._ui_queue.put(("cloud_error", str(exc)))

    def _schedule_cache_hint(self, delay=450):
        if self.mode == "cloud":
            self._cache_debounce.start(int(delay))

    def _refresh_cache_hint(self):
        if self.mode != "cloud" or not self.media_path or not os.path.isfile(self.media_path):
            self._cache_entry = None
            self._update_cache_buttons()
            return

        self._cache_check_id += 1
        token = self._cache_check_id
        path = self.media_path
        confidence = CONFIDENCE

        def work():
            try:
                digest = sha256_file(path)
                entry = cache_find(digest, DEFAULT_MODEL_DATASET, confidence, 1)
            except Exception:
                entry = None
            self._ui_queue.put(("cache_hint", (token, entry)))

        threading.Thread(target=work, daemon=True).start()

    def _update_cache_buttons(self):
        has_any = bool(latest_result())
        self.view_cache_btn.setEnabled(has_any)
        self.view_cache_btn._subtitle_label.setText(
            "Open latest video" if has_any else "No saved result"
        )

    def _view_last_result(self):
        if self._cloud_thread and self._cloud_thread.is_alive():
            QMessageBox.warning(self, "Busy", "A Kaggle run is in progress.")
            return

        entry = latest_result()
        if not entry:
            QMessageBox.warning(self, "No Cache", "No cached result available.")
            return

        if self.mode != "cloud":
            self.mode = "cloud"
            self.cloud_card.setProperty("modeActive", True)
            self.cloud_card.style().unpolish(self.cloud_card)
            self.cloud_card.style().polish(self.cloud_card)
            self.v_title_lbl.setText("☁️ KAGGLE CLOUD MONITORING VIEW (Tesla T4)")
            self.btn_start.setText("☁️ RUN ON KAGGLE")

        video_path = entry.get("video_path") or ""
        if video_path and os.path.isfile(video_path):
            self.media_path = video_path
            self.media_type = "VIDEO"

        self._cache_entry = entry
        self._update_cache_buttons()
        self._play_cloud_result(cache_entry_result(entry))

    def _play_cloud_result(self, result):
        if not isinstance(result, dict):
            QMessageBox.critical(self, "Kaggle Error", "Invalid Kaggle result.")
            self._finish_cloud()
            return

        video_path = result.get("video") or ""
        summary_value = result.get("summary") or {}
        events_value = result.get("events") or []

        if not video_path or not os.path.isfile(video_path):
            QMessageBox.critical(self, "Missing Result Video", f"Could not find:\n{video_path}")
            self._finish_cloud()
            return

        summary = {}
        if isinstance(summary_value, dict):
            summary = summary_value
        elif isinstance(summary_value, str) and os.path.isfile(summary_value):
            try:
                with open(summary_value, "r", encoding="utf-8") as file:
                    summary = json.load(file)
            except Exception:
                pass

        events = []
        if isinstance(events_value, list):
            events = events_value
        elif isinstance(events_value, str) and os.path.isfile(events_value):
            try:
                with open(events_value, "r", encoding="utf-8") as file:
                    events = json.load(file)
            except Exception:
                pass
        self.events = events
        self.current_output_dir = result.get("output_dir")
        fps = float(summary.get("source_fps", 25) or 25)
        self.load_violation_events(events_value if isinstance(events_value, str) else events, fps)

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            QMessageBox.critical(self, "Video Error", "Could not open Kaggle result video.")
            self._finish_cloud()
            return

        self.cloud_result = result
        self.running = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self.set_status("● PLAYING KAGGLE RESULT")
        

        QMessageBox.information(
            self, "Kaggle Processing Complete",
            "Processing completed.\n\n"
            f"Frames Processed: {summary.get('frames_processed', 'N/A')}\n"
            f"Events in result: {len(events)}\n"
            f"Processing FPS: {summary.get('processing_fps', 'N/A')}"
        )

        self._start_timer_playback(fps)

    #def load_violation_events(self, events_source, source_fps=30.0):
          #  events_data = []
         #   if isinstance(events_source, list):
           #     events_data = events_source
           # elif isinstance(events_source, str) and os.path.exists(events_source):
             #   try:
             #       with open(events_source, 'r', #encoding='utf-8') as f:
             #           events_data = json.load(f)
             #   except Exception as e:
             #       print(f"Error reading events.json: {e}")
              #      return

           # self.violation_table.setRowCount(0)

           # for row_idx, event in enumerate(events_data):
            #    self.violation_table.insertRow(row_idx)

                # အချက်အလက်များကို ယူဆောင်ခြင်း
             #   no_str = str(row_idx + 1)
             #   vehicle_type = str(event.get("vehicle_type") or event.get("class_name") or "Vehicle")
             #   frame_no = str(event.get("frame_no") or event.get("frame") or event.get("frame_id") or "")
             #   timestamp_sec = round(float(frame_no) / source_fps, 2) if source_fps > 0 and frame_no.isdigit() else 0.0
             #   timestamp_str = f"{timestamp_sec} s"
              #  violation_desc = str(event.get("description") or "Red Light & ROI Violation")

                # Column 5 ခုအတွက် TableWidgetItem များကို ထည့်သွင်းခြင်း
              #  self.violation_table.setItem(row_idx, 0, QTableWidgetItem(no_str))
               # self.violation_table.setItem(row_idx, 1, QTableWidgetItem(vehicle_type))
              #  self.violation_table.setItem(row_idx, 2, QTableWidgetItem(f"Frame {frame_no}"))
              #  self.violation_table.setItem(row_idx, 3, QTableWidgetItem(timestamp_str))
              #  self.violation_table.setItem(row_idx, 4, QTableWidgetItem(violation_desc))

    def on_violation_row_clicked(self, row, column):
        frame_no_val = None
        # လက်ရှိ clilck ထفိတ်ထားသော row မှ data များကို ယူရန်
        # events_data စာရင်းထဲမှ သက်ဆိုင်ရာ row index ကို ရယူခြင်း
        if hasattr(self, 'current_events_data') and self.current_events_data and row < len(self.current_events_data):
            event_data = self.current_events_data[row]
            frame_no_val = event_data.get("frame_no") or event_data.get("frame") or event_data.get("frame_id")
        else:
            # Fallback အနေဖြင့် table cell ထဲက အချက်အလက်များကို ယူခြင်း
            frame_item = self.violation_table.item(row, 2)
            frame_text = frame_item.text().strip() if frame_item else ""
            digits = "".join(ch for ch in frame_text if ch.isdigit())
            frame_no_val = int(digits) if digits else None
            event_data = {
                "frame_no": frame_no_val or "N/A",
                "description": "Crossed line while red light",
            }
            #event_data = {
               # "frame_no": frame_text.replace("Frame", "").strip(),
              #  "description": "Crossed line while red light",
               # "image_path": getattr(self, #'current_output_dir', '') + f"/event_images/frame_#{frame_text.replace('Frame', '').strip()}.jpg"
           # }
        output_dir = getattr(self, "current_output_dir", "") or ""
        rel_img = event_data.get("image_path")
        resolved_path = ""

        if rel_img and os.path.isabs(str(rel_img)):
            resolved_path = str(rel_img)
        elif rel_img and output_dir:
            resolved_path = os.path.join(output_dir, str(rel_img))
        elif output_dir and frame_no_val is not None:
            resolved_path = os.path.join(output_dir, "event_images", f"frame_{frame_no_val}.jpg")

        event_data["image_path"] = resolved_path
        # Popup Dialog ကို ပြသခြင်း
        # 👇 ဒီနေရာမှာ ထည့်ပါ 👇
        rel_plate_img = event_data.get("plate_image_path")
        resolved_plate_path = ""

        if rel_plate_img and os.path.isabs(str(rel_plate_img)):
            resolved_plate_path = str(rel_plate_img)
        elif rel_plate_img and output_dir:
            resolved_plate_path = os.path.join(output_dir, str(rel_plate_img))
        elif output_dir and frame_no_val is not None:
            candidate_plate = os.path.join(output_dir, "event_images", f"plate_{frame_no_val}.jpg")
            if os.path.isfile(candidate_plate):
                resolved_plate_path = candidate_plate

        event_data["plate_image_path"] = resolved_plate_path
        # 👇 ဒီနေရာမှာ car_image_path ကို resolve လုပ်တဲ့ code ကို ထည့်ပါ 👇
        rel_car_img = (
            event_data.get("car_image_path")
            or event_data.get("vehicle_image_path")
            or event_data.get("crop_image_path")
        )
        resolved_car_path = ""

        if rel_car_img and os.path.isabs(str(rel_car_img)):
            resolved_car_path = str(rel_car_img)
        elif rel_car_img and output_dir:
            resolved_car_path = os.path.join(output_dir, str(rel_car_img))
        elif output_dir and frame_no_val is not None:
            candidate_car = os.path.join(output_dir, "event_images", f"car_{frame_no_val}.jpg")
            if os.path.isfile(candidate_car):
                resolved_car_path = candidate_car

        event_data["car_image_path"] = resolved_car_path
        # 👆 ဒီအထိ ထည့်ပါ 👆
        dialog = ViolationDetailsDialog(event_data, self)
        dialog.exec()

    def _start_timer_playback(self, fps):
        self.playback_fps = float(fps or 25)
        self.frame_delay_ms = int(1000 / self.playback_fps)
        self.current_frame_number = 0
        # 👇 ဗီဒီယိုအစတွင် ဤနေရာ၌လည်း Reset ပြန်ချပေးပါ 👇
        self.last_alert_frame_number = -999
        #self.alert_sound.stop()        # <--- အရင်ကကျန်နေသေးသော အသံများကို ရှင်းလင်းရန်
        self._reset_alert_sound_effect()
        self.alert_stop_timer.stop()

        events = getattr(self, "events", [])
        if not events and self.media_path:
            dir_path = os.path.dirname(self.media_path)
            events_path = os.path.join(dir_path, "events.json")
            if os.path.exists(events_path):
                try:
                    with open(events_path, "r", encoding="utf-8") as f:
                        events = json.load(f)
                except Exception:
                    pass
        # Frame နံပါတ်တစ်ခုချင်းစီအတွက် event အချက်အလက်များ (Track ID အပါအဝင်) ကို map လုပ်ခြင်း
        self.violation_event_map = {}
        for e in events:
            if isinstance(e, dict):
                f_no = e.get("frame_no") or e.get("frame") or e.get("frame_id")
                if f_no is not None:
                    self.violation_event_map[int(f_no)] = e
        self.violation_frames_set = {
            int(e.get("frame_no") or e.get("frame") or e.get("frame_id"))
            for e in events if isinstance(e, dict)
            and (e.get("frame_no") is not None or e.get("frame") is not None or e.get("frame_id") is not None)
        }

        self.playback_timer.start(self.frame_delay_ms)

    def _play_next_frame_via_timer(self):
        if not self.running or self.cap is None or not self.cap.isOpened():
            self.playback_timer.stop()
            return

        ok, frame = self.cap.read()
        if not ok:
            self.playback_timer.stop()
            self._finish_cloud()
            return

        self.current_frame_number += 1
        self.show_frame(frame)

        # လက်ရှိ frame သည် violation ဖြစ်ပွားသော frame စာရင်းထဲတွင် ရှိမရှိ စစ်ဆေးခြင်း
        if self.current_frame_number in self.violation_event_map:
            
            # ဗီဒီယို၏ FPS ကို အခြေခံ၍ ၂ စက္ကန့်စာ frame ပမာဏကို တွက်ချက်ခြင်း (ဥပမာ - 25 FPS ဆိုလျှင် 50 frames)
            current_fps = getattr(self, "playback_fps", 25.0)
            cooldown_frames = int(2.0 * current_fps)  # ၂ စက္ကန့်စာ window
            
            # ယခင်အသံမြည်ခဲ့သော frame နှင့် လက်ရှိ frame အကွာအဝေးသည် ၂ စက္ကန့်စာ (cooldown_frames) ထက် ကျော်လွန်မှသာ
            if (self.current_frame_number - self.last_alert_frame_number) > cooldown_frames:
                self.play_alert_sound()
                self.last_alert_frame_number = self.current_frame_number
                self.append_status_line(f"⚠️ Red light violation detected at frame {self.current_frame_number} (2-sec window started)!")
            #else:
                # ဤ ၂ စက္ကန့်အတွင်း ပါဝင်နေသော ကျန် frames များအတွက် အသံထပ်မမြည်တော့ပါ။
                #pass
        #if self.current_frame_number in self.violation_frames_set:
            #self.play_alert_sound()
            #self.append_status_line(f"⚠️ Red light violation detected at frame {self.current_frame_number}!")

    def _finish_cloud(self):
        self.playback_timer.stop()
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.running = False

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self._update_cache_buttons()
        self.set_status("● SYSTEM READY")

    def pause_detection(self):
        if not self.running or self.mode == "cloud":
            return

        self.paused = not self.paused
        if self.paused:
            self.pause_event.clear()
            self.set_status("● PAUSED", "#f59e0b")
        else:
            self.pause_event.set()
            self.set_status("● RUNNING")

    def stop_detection(self):
        self.running = False
        self.playback_timer.stop()
        self.stop_event.set()
        self.pause_event.set()
        self._cloud_stop.set()

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._update_cache_buttons()
        self.set_status("● STOPPED", "#f59e0b")

    def closeEvent(self, event):
        self.running = False
        self.playback_timer.stop()
        self.stop_event.set()
        self.pause_event.set()
        self._cloud_stop.set()

        if self.cap is not None:
            self.cap.release()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        event.accept()

    def toggle_theme(self, checked):
        self.theme_mode = "night" if checked else "day"
        self.mute_btn.set_night_mode(checked)
        self._apply_theme()

    def _apply_theme(self):
            night = self.theme_mode == "night"
            palette = {
                "bg": "#243551" if night else "#f2f5f7",   # Ocean blue light background for day mode
                "panel": "#202a38" if night else "#ffffff",
                "text": "#e5eaf1" if night else "#0f172a",
                "muted": "#a3afbf" if night else "#64748b",
                "border": "#344255" if night else "#cce3ed",
                "soft": "#263446" if night else "#f0f6fa",
                "icon_bg": "#2a3b51" if night else "#e0f0f5",
                "blue": "#60a5fa" if night else "#2563eb",
            }
    
            self.setStyleSheet(self.get_stylesheet())
            self.header_frame.setStyleSheet(
                f"background:{palette['bg']}; border:none;"
            )
            for label in self.header_title_labels:
                label.setStyleSheet(
                    f"font-size:35px; font-weight:800; color:{palette['text']};"
                )
    
            self.alert_text_lbl.setStyleSheet(
                f"font-size:15px; font-weight:800; color:{palette['text']};"
            )
    
            for card in self.action_cards:
                card._shadow_effect.setColor(
                    QColor(15, 23, 42, 110) if night
                    else QColor(45, 80, 125, 45)
                )
                card._icon_widget.setStyleSheet(
                    f"color:{palette['blue']}; font-size:24px;"
                    f"background:{palette['icon_bg']};"
                    f"border:1px solid {palette['border']}; border-radius:22px;"
                )
                card._title_label.setStyleSheet(
                    f"font-size:17px; font-weight:800; color:{palette['text']};"
                )
                card._subtitle_label.setStyleSheet(
                    f"font-size:14px; color:{palette['muted']}; font-weight:600;"
                )
    
            roi_colors = {
                "ROI": ("#89b7e8", "#719fd0"),
                "SAVE": ("#82b69b", "#6b9e84"),
                "CANCEL": ("#c58b94", "#ae747d"),
            }
            for button in self.roi_buttons:
                color, hover_color = roi_colors[button._action_name]
                if not night:
                    color = {
                        "ROI": "#3b82f6",
                        "SAVE": "#16a34a",
                        "CANCEL": "#dc2626",
                    }[button._action_name]
                    hover_color = color
                button.setStyleSheet(f"""
                    QPushButton {{ color:{color}; border:1.5px solid {color};
                        border-radius:14px; min-width:64px; min-height:28px;
                        font-size:13px; font-weight:bold; background:transparent; }}
                    QPushButton:hover {{ background:{hover_color}; color:white; }}
                """)
    
            self.conf_section.title_label.setStyleSheet(
                f"font-size:17px; font-weight:800; color:{palette['text']};"
            )
            self.conf_section.value_label.setStyleSheet(
                f"font-size:20px; font-weight:800; color:{palette['text']};"
            )
            bar_black = "#000000" if night else "#0f172a"
            groove_bg = "#3a4b60" if night else "#cbd5e1"
            self.conf_section.slider.setStyleSheet(f"""
                QSlider::groove:horizontal {{
                    border:none; height:7px;
                    background:{groove_bg};
                    border-radius:3px;
                }}
                QSlider::sub-page:horizontal {{
                    background:{bar_black};
                    border-radius:3px;
                }}
                QSlider::handle:horizontal {{
                    background:{bar_black};
                    border:2px solid {'#e5eaf1' if night else '#ffffff'};
                    width:18px; height:18px; margin:-6px 0; border-radius:10px;
                }}
            """)
    
            self.v_title_lbl.setStyleSheet(
                f"font-weight:700; font-size:15px; color:{palette['text']};"
            )
            status_text = self.status_current_lbl.text().upper()
            if "ERROR" in status_text:
                status_color = "#fca5a5" if night else "#ef4444"
            elif any(word in status_text for word in ("PAUSED", "STOPPED", "LOADING", "CANCELLED")):
                status_color = "#fcd34d" if night else "#d97706"
            else:
                status_color = "#86efac" if night else "#16a34a"
            self.status_current_lbl.setStyleSheet(
                f"color:{status_color};"
                f"background:{palette['soft']}; border:1px solid {palette['border']};"
                "border-radius:7px; padding:8px; font-size:13px; font-weight:700;"
            )
            self.status_history.setStyleSheet(
                "QPlainTextEdit {"
                f"color:{palette['text']}; background:{palette['soft']};"
                f"border:1px solid {palette['border']};"
                "border-radius:7px; padding:5px; font-size:12px; }"
            )
    
            for _, title_label, value_label in self.metric_tiles:
                title_label.setStyleSheet(
                    f"font-size:15px; font-weight:800; color:{palette['text']};"
                    "letter-spacing:0.8px;"
                )
                value_label.setStyleSheet(
                    f"font-size:13px; font-weight:600; color:{palette['muted']};"
                )
    
            self.metrics_panel.setStyleSheet(
                f"QFrame#Card {{ background-color:{palette['panel']}; border-radius:12px; border:1px solid {palette['border']}; }}"
                f"QFrame#MetricDivider {{ background:{palette['border']}; }}"
            )
    
            self.btn_start.setStyleSheet(
                "background:#3b82f6; color:white; padding:11px;"
                "border-radius:8px; font-weight:bold; font-size:14px;"
            )
            self.btn_pause.setStyleSheet(
                f"background:{'#806b30' if night else '#facc15'};"
                f"color:{'#fff1c2' if night else '#854d0e'}; padding:11px;"
                "border-radius:8px; font-weight:bold; font-size:14px;"
            )
            self.btn_stop.setStyleSheet(
                f"background:{'#7f3842' if night else '#ef4444'}; color:white;"
                "padding:11px; border-radius:8px; font-weight:bold; font-size:14px;"
            )

            # Table Title အတွက် တိုက်ရိုက်ချိတ်ဆက်ခြင်း
            if hasattr(self, 'table_title_label'):
                text_color = "#ffffff" if night else "#000000"
                self.table_title_label.setStyleSheet(f"""
                    font-size: 28px;
                    font-weight: bold;
                    color: {text_color};
                    margin-top: 5px;
                """)

    def get_stylesheet(self):
            night = self.theme_mode == "night"
            bg = "#243551" if night else "#ecf2f4"
            panel = "#202a38" if night else "#ffffff"
            text = "#e5eaf1" if night else "#0f172a"
            muted = "#a3afbf" if night else "#64748b"
            border = "#344255" if night else "#cce3ed"
            soft = "#263446" if night else "#f0f6fa"
            action_bg = "#202a38" if night else "#ffffff"
            action_hover = "#2d435c" if night else "#e3eff5"
            action_border = "#344255" if night else "#cce3ed"
            action_press = "#354d68" if night else "#d4e6ef"
    
            msg_box_style = """
                QMessageBox { background-color: #202a38; color: #e5eaf1; }
                QMessageBox QLabel { color: #e5eaf1; font-size: 14px; }
                QMessageBox QPushButton { background-color: #263446; color: #e5eaf1; border: 1px solid #344255; padding: 6px 16px; border-radius: 6px; font-weight: bold; }
                QMessageBox QPushButton:hover { background-color: #3b82f6; color: white; }
            """ if night else ""
    
            return f"""
                QMainWindow {{ background-color:{bg}; }}
                
                /* Scroll Area နှင့် အထဲက content ဧရိယာပါ bg အရောင်သို့ ပြောင်းစေရန် */
                QScrollArea {{ background-color:{bg}; border:none; }}
                QWidget#qt_scrollarea_viewport {{ background-color:{bg}; }}
                QWidget#ScrollContent {{ background-color:{bg}; }}
                
                QWidget {{ color:{text}; }}
                {msg_box_style}
                QFrame#Card {{
                    background-color:{panel}; border-radius:12px;
                    border:1px solid {border};
                }}
                QLabel {{ font-family:'Segoe UI', Arial, sans-serif; }}
                QLabel#PanelTitle {{
                    font-size:17px; font-weight:800;
                    color:{text};
                }}
                QPushButton {{ font-family:'Segoe UI', Arial, sans-serif; }}
                QPushButton#ActionCard {{
                    text-align:left; background:{action_bg}; color:{text};
                    border:1px solid {action_border}; border-radius:14px;
                    padding:2px;
                }}
                QPushButton#ActionCard:hover {{
                    background:{action_hover}; border:1.5px solid #3b82f6;
                }}
                QPushButton#ActionCard:pressed {{
                    background:{action_press}; border:1.5px solid #2563eb;
                }}
                QPushButton#ActionCard:disabled {{
                    background:{soft}; color:{muted};
                    border:1.5px dashed {border};
                }}
                QPushButton#ActionCard[modeActive="true"] {{
                    background:{action_hover}; border:2px solid #3b82f6;
                }}
            """

# ============================================================
# 6. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TrafficDashboard()
    window.show()
    sys.exit(app.exec())