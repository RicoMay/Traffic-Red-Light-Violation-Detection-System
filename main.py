"""
Kaggle T4 batch runner for the Traffic Red Light Violation Detection System.

Current models:
    Custom best.pt - red traffic light class.
    vehicle_yolo11n.pt - vehicle detection class.
"""

import json
import os
import subprocess
import sys
import time
import re
from pathlib import Path
from collections import Counter

import cv2
import numpy as np

# -----------------------------------------------------
# VEHICLE CLASS SETTINGS (COCO)
# -----------------------------------------------------

VEHICLE_CLASSES = [2, 3, 5, 7]

VEHICLE_CLASS_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# =========================================================
# LOGGING
# =========================================================

def log(message):
    print(f"[traffic] {message}", flush=True)


# =========================================================
# ULTRALYTICS
# =========================================================

try:
    from ultralytics import YOLO

except ModuleNotFoundError:
    log("Installing ultralytics...")

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "ultralytics>=8.3",
    ])

    from ultralytics import YOLO

try:
    from fast_plate_ocr import LicensePlateRecognizer
except ModuleNotFoundError:
    log("Installing fast-plate-ocr[onnx-gpu]...")
    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "fast-plate-ocr[onnx-gpu]",
    ])
    from fast_plate_ocr import LicensePlateRecognizer


# =========================================================
# PATH CONFIGURATION
# =========================================================

INPUT_ROOT = Path(
    os.environ.get("TRAFFIC_INPUT_DIR", "/kaggle/input")
)

OUTPUT_ROOT = Path(
    os.environ.get("TRAFFIC_OUTPUT_DIR", "/kaggle/working")
)

VIDEO_EXTS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".m4v",
    ".webm",
}


# =========================================================
# DEFAULT CONFIGURATION
# =========================================================

DEFAULT_CONFIG = {
    "conf": 0.40,
    "video_name": None,

    # Optional normalized line:
    # [[x1, y1], [x2, y2]]
    # Values range from 0.0 to 1.0.
    "roi_line": None,
    "roi_normalized": True,

    "roi_line_thickness_px": 3,
}


# =========================================================
# INPUT DISCOVERY
# =========================================================

def load_config():
    cfg = dict(DEFAULT_CONFIG)

    config_paths = sorted(INPUT_ROOT.rglob("config.json"))

    # Prefer the desktop-uploaded video dataset.
    config_paths.sort(
        key=lambda path: (
            "traffic-video-inbox" not in str(path).lower()
        )
    )

    for config_path in config_paths:
        try:
            with open(config_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            if isinstance(data, dict):
                cfg.update({
                    key: value
                    for key, value in data.items()
                    if value is not None
                })

                log(f"Config loaded: {config_path}")
                break

        except Exception as exc:
            log(f"Could not read config {config_path}: {exc}")

    return cfg


def find_models():
    candidates_red = sorted(INPUT_ROOT.rglob("best.pt"))
    candidates_vehicle = sorted(INPUT_ROOT.rglob("vehicle_yolo11n.pt"))
    candidates_plate = sorted(INPUT_ROOT.rglob("plate_best (3).pt"))
    
    if not candidates_red:
        raise FileNotFoundError(
            "best.pt not found in attached Kaggle datasets."
        )
    if not candidates_vehicle:
        raise FileNotFoundError(
            "vehicle_yolo11n.pt not found in attached Kaggle datasets."
        )
    if not candidates_plate:
        raise FileNotFoundError(
            "plate_best(3).pt not found in attached Kaggle datasets."
        )

    traffic_models = [
        path
        for path in candidates_red
        if "traffic" in str(path).lower()
    ]

    red_model_path = traffic_models[0] if traffic_models else candidates_red[0]
    vehicle_model_path = candidates_vehicle[0]
    plate_model_path = candidates_plate[0]

    log(f"Using red traffic model: {red_model_path}")
    log(f"Using vehicle model: {vehicle_model_path}")
    log(f"Using plate model: {plate_model_path}")
    
    return red_model_path, vehicle_model_path, plate_model_path


def find_video(cfg):
    videos = [
        path
        for path in INPUT_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTS
    ]

    if not videos:
        raise FileNotFoundError("Input video not found.")

    inbox_videos = [
        path
        for path in videos
        if "traffic-video-inbox" in str(path).lower()
    ]

    video_pool = inbox_videos or videos
    wanted_name = cfg.get("video_name")

    if wanted_name:
        for video_path in video_pool + videos:
            if video_path.name == wanted_name:
                return video_path

        raise FileNotFoundError(
            f"Configured video not found: {wanted_name}"
        )

    return sorted(video_pool)[0]


# =========================================================
# OPTIONAL ROI LINE
# =========================================================

def get_roi_line(cfg, width, height):
    roi_data = cfg.get("roi_line")

    if roi_data is None:
        log("No ROI line supplied. Continuing without ROI.")
        return None

    points = np.asarray(roi_data, dtype=np.float32)

    if points.shape != (2, 2):
        raise ValueError(
            "Invalid ROI Line. Expected exactly two points: "
            "[[x1, y1], [x2, y2]]."
        )

    if not np.isfinite(points).all():
        raise ValueError("ROI coordinates must be finite numbers.")

    if cfg.get("roi_normalized", True):
        if np.any(points < 0) or np.any(points > 1):
            raise ValueError(
                "Normalized ROI coordinates must be between 0 and 1."
            )

        points[:, 0] *= max(width - 1, 1)
        points[:, 1] *= max(height - 1, 1)

    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)

    roi_line = points.astype(np.int32)

    log(f"Optional ROI line: {roi_line.tolist()}")
    return roi_line

def check_roi_crossing(box, roi_line):
    """
    ယာဉ်၏ Bounding Box သည် ROI Line ကို ဖြတ်ကျော်ခြင်း ရှိမရှိ စစ်ဆေးခြင်း
    """
    if roi_line is None:
        return False
        
    x1, y1, x2, y2 = box
    cx = int((x1 + x2) / 2)
    cy = int(y2)  # ယာဉ်၏ အောက်ခြေအလယ်ဗဟို အနေအထား
    
    ax, ay = roi_line[0]
    bx, by = roi_line[1]
    
    min_x, max_x = min(ax, bx), max(ax, bx)
    min_y, max_y = min(ay, by), max(ay, by)
    
    if min_x <= cx <= max_x and min_y <= cy <= max_y:
        return True
        
    return False

# =========================================================
# RED TRAFFIC LIGHT CLASS
# =========================================================

def get_red_class_ids(model):
    names = model.names

    if isinstance(names, dict):
        class_items = names.items()
    else:
        class_items = enumerate(names)

    red_ids = [
        int(class_id)
        for class_id, class_name in class_items
        if str(class_name).strip().lower() in {
            "red",
            "red_light",
            "traffic_light_red",
        }
    ]

    if not red_ids and len(names) == 1:
        red_ids = [0]

    if not red_ids:
        raise ValueError(
            f"Could not find a red class in model.names: {names}"
        )

    return red_ids


# =========================================================
# YOLO DETECTIONS
# =========================================================

def detect_red_signal(model, frame, confidence, device, red_class_ids):
    results = model.predict(
        source=frame,
        conf=confidence,
        imgsz=640,
        device=device,
        verbose=False,
    )

    result = results[0]
    red_boxes = []

    if result.boxes is None:
        return red_boxes

    for box in result.boxes:
        class_id = int(box.cls[0].item())

        if class_id not in red_class_ids:
            continue

        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0].tolist()
        )

        score = float(box.conf[0].item())

        red_boxes.append({
            "box": (x1, y1, x2, y2),
            "confidence": score,
        })

    return red_boxes


# =========================================================
# DRAWING RESULTS
# =========================================================

def draw_results(frame, roi_line, red_boxes, vehicle_boxes, red_detected, plate_boxes=None):
    annotated = frame.copy()

    # Draw the optional ROI line
    if roi_line is not None:
        point1 = tuple(map(int, roi_line[0]))
        point2 = tuple(map(int, roi_line[1]))

        cv2.line(
            annotated,
            point1,
            point2,
            (0, 255, 255),
            3,
        )

        cv2.putText(
            annotated,
            "OPTIONAL ROI LINE",
            (point1[0], max(point1[1] - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    # Draw Vehicle Detections (Blue color)
    for item in vehicle_boxes:
        x1, y1, x2, y2 = item["box"]
        score = item["confidence"]

        class_name = item.get("class_name", "vehicle")
        label = f"{class_name} {score:.2f}"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (255, 0, 0),
            2,
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2,
        )

    # Draw Red Traffic Light Detections (Red color)
    for item in red_boxes:
        x1, y1, x2, y2 = item["box"]
        score = item["confidence"]

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 0, 255),
            2,
        )

        cv2.putText(
            annotated,
            f"RED {score:.2f}",
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    # Draw License Plate Detections (Green color)
    for item in (plate_boxes or []):
        x1, y1, x2, y2 = item["box"]
        score = item.get("confidence", 0.0)
        p_text = item.get("text", "")
        label = f"PLATE {p_text} {score:.2f}".strip() if p_text else f"PLATE {score:.2f}"

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            label,
            (x1, max(y1 - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            2,
        )

    if red_detected:
        status_text = "RED TRAFFIC LIGHT DETECTED"
        status_color = (0, 0, 255)
    else:
        status_text = "RED TRAFFIC LIGHT NOT DETECTED"
        status_color = (0, 200, 0)

    cv2.putText(
        annotated,
        status_text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
    )

    return annotated

def read_license_plate(plate_model, ocr_model, frame, confidence, device, run_ocr=True):
    results = plate_model.predict(
        source=frame,
        conf=confidence,
        imgsz=640,
        device=device,
        verbose=False,
    )
    if not results or results[0].boxes is None:
        return "Unknown", None, []

    best_text = "Unknown"
    best_crop = None
    best_conf = -1.0
    plate_boxes = []

    for box in results[0].boxes:
        score = float(box.conf[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            continue

        plate_crop = frame[y1:y2, x1:x2]
        text = ""

        if run_ocr and ocr_model is not None:
            try:
                ocr_out = ocr_model.run(plate_crop)
                item = ocr_out[0] if isinstance(ocr_out, list) and ocr_out else ocr_out
                if hasattr(item, "plate"):
                    text = str(item.plate or "").strip()
                else:
                    text = str(item or "").strip()
            except Exception as exc:
                log(f"Plate OCR warning: {exc}")

        plate_boxes.append({
            "box": (x1, y1, x2, y2),
            "confidence": score,
            "text": text,
        })

        if score >= best_conf:
            if run_ocr and text:
                best_text = text
                best_crop = plate_crop
                best_conf = score
            elif best_crop is None:
                best_crop = plate_crop
                if not run_ocr:
                    best_conf = score

    return best_text, best_crop, plate_boxes
def match_plate_to_vehicle(plate_box, vehicle_boxes):
    """
    Plate box နှင့် အကိုက်ညီဆုံး vehicle box ကို ရှာပြီး track_id ပြန်ပေးသည်။
    """
    px1, py1, px2, py2 = plate_box
    pcx = (px1 + px2) / 2.0
    pcy = (py1 + py2) / 2.0

    best_track_id = None
    best_dist = float("inf")

    for v in vehicle_boxes:
        vx1, vy1, vx2, vy2 = v["box"]
        # Plate center သည် vehicle box ထဲ (သို့မဟုတ် အောက်ခြေအနီး) ရှိမရှိ စစ်ခြင်း
        pad_x = (vx2 - vx1) * 0.15
        pad_y = (vy2 - vy1) * 0.15
        if (vx1 - pad_x) <= pcx <= (vx2 + pad_x) and (vy1 - pad_y) <= pcy <= (vy2 + pad_y):
            vcx = (vx1 + vx2) / 2.0
            vcy = (vy1 + vy2) / 2.0
            dist = ((pcx - vcx) ** 2 + (pcy - vcy) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_track_id = v.get("track_id")

    return best_track_id
def normalize_plate_candidate(raw_text):
    text = str(raw_text or "").strip().upper()
    if not text or text in {"UNKNOWN", "NONE", "NULL"}:
        return ""
    # အလွန်တိုလွန်းတဲ့ noise တွေကို ဖယ်ထုတ်ခြင်း (လိုအပ်ပါက length ကို ချိန်ညှိနိုင်သည်)
    if len(text) < 3:
        return ""
    return text


def get_stabilized_plate(track_id, candidate_text, plate_history, locked_plates, min_lock_votes=2):
    """
    track_id တစ်ခုချင်းစီအတွက် OCR reading များကို သိမ်းဆည်းပြီး
    majority vote ဖြင့် အတည်ပြုနံပါတ် ရွေးချယ်ကာ lock ချပေးသည်။
    """
    if track_id is None:
        clean = normalize_plate_candidate(candidate_text)
        return clean or "Unknown"

    if track_id in locked_plates:
        return locked_plates[track_id]

    clean_cand = normalize_plate_candidate(candidate_text)
    if clean_cand:
        plate_history[track_id].append(clean_cand)

    votes = plate_history.get(track_id, [])
    if not votes:
        return clean_cand or "Unknown"

    counts = Counter(votes)
    best_plate, best_count = counts.most_common(1)[0]

    # အကြိမ်ရေ လုံလောက်လာရင် (သို့မဟုတ် အရမ်းရှင်းလင်းတဲ့ reading ရရင်) lock ချမည်
    if best_count >= min_lock_votes:
        locked_plates[track_id] = best_plate
        return best_plate

    return best_plate
def compute_plate_sharpness(plate_crop):
    """
    Plate crop ပုံ၏ ပြတ်သားမှု (Laplacian variance) ကို တွက်ချက်သည်။
    ပိုကြည်လင်ပြတ်သားလေ score ပိုမြင့်သည်။
    """
    if plate_crop is None or plate_crop.size == 0:
        return 0.0
    h, w = plate_crop.shape[:2]
    if h < 12 or w < 24:
        return 0.0
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY) if len(plate_crop.shape) == 3 else plate_crop
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    area_bonus = min((w * h) / 2500.0, 2.0)  # အရွယ်အစား အနည်းငယ် ပိုကြီးတာကို အထောက်အကူပြုရန်
    return lap_var * area_bonus


def record_and_get_best_plate(
    track_id,
    candidate_text,
    plate_crop,
    plate_conf,
    plate_records,
    locked_plates,
    min_sharpness=30.0,
):
    clean_text = normalize_plate_candidate(candidate_text)
    sharpness = compute_plate_sharpness(plate_crop)

    if track_id is None:
        return clean_text or "Unknown", plate_crop

    has_valid_crop = plate_crop is not None and plate_crop.size > 0

    # အရည်အသွေးရှိသော reading / crop ကို မှတ်တမ်းထဲ ထည့်သိမ်းခြင်း
    if has_valid_crop and (clean_text or sharpness >= min_sharpness):
        text_bonus = 2.0 if clean_text else 0.5
        quality_score = max(sharpness, 1.0) * text_bonus * (0.5 + float(plate_conf or 0.0))
        plate_records.setdefault(track_id, []).append({
            "text": clean_text,
            "sharpness": sharpness,
            "quality": quality_score,
            "crop": plate_crop.copy(),
        })

    records = plate_records.get(track_id, [])
    if not records:
        prev = locked_plates.get(track_id)
        if prev:
            return prev.get("text") or clean_text or "Unknown", prev.get("crop", plate_crop)
        return clean_text or "Unknown", plate_crop

    # Track တစ်လျှောက် အကြည်လင်ဆုံး / အပြတ်သားဆုံး record ကို ယူခြင်း
    best_rec = max(records, key=lambda r: r["quality"])

    # Text ရှိပြီးသား record ရှိနေလျှင် text မရှိတဲ့ crop ကြောင့် text ပျောက်မသွားအောင် ထိန်းခြင်း
    best_text = best_rec["text"]
    if not best_text:
        text_records = [r for r in records if r["text"]]
        if text_records:
            best_text = max(text_records, key=lambda r: r["quality"])["text"]
        else:
            best_text = "Unknown"

    best_crop = best_rec["crop"] if best_rec["crop"] is not None else plate_crop

    locked_plates[track_id] = {
        "text": best_text,
        "crop": best_crop,
        "quality": best_rec["quality"],
    }
    return best_text, best_crop

# =========================================================
# MAIN PROCESSING
# =========================================================

def main():
    started_at = time.time()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    event_image_dir = OUTPUT_ROOT / "event_images"
    event_image_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    run_red = cfg.get("run_red_detection", True)  # <--- UI / config မှ ပို့လာသော Flag ကို ဖတ်ခြင်း[cite: 1]

    red_model_path, vehicle_model_path, plate_model_path = find_models()
    video_path = find_video(cfg)

    log(f"Red Model: {red_model_path}")
    log(f"Vehicle Model: {vehicle_model_path}")
    log(f"Video: {video_path}")

    # -----------------------------------------------------
    # GPU CHECK
    # -----------------------------------------------------

    try:
        import torch

        if torch.cuda.is_available():
            device = 0
            log(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            log("WARNING: CUDA unavailable; using CPU.")

    except Exception as exc:
        device = "cpu"
        log(f"GPU check failed: {exc}")

    # -----------------------------------------------------
    # LOAD MODELS
    # -----------------------------------------------------

    log("Loading detection models...")

    # Red Model
    red_model = None
    red_class_ids = []

    if run_red:
        log("Loading Red Light Model...")

        red_model = YOLO(str(red_model_path))

        if device != "cpu":
            red_model.to(device)

        red_class_ids = get_red_class_ids(red_model)

        log(f"Red Model classes: {red_model.names}")
        log(f"Red class IDs: {red_class_ids}")
        

    else:
        log("Red Light Detection SKIPPED.")

    # Vehicle Model (Always Load)
    log("Loading Vehicle Model...")

    vehicle_model = YOLO(str(vehicle_model_path))

    if device != "cpu":
        vehicle_model.to(device)

    log(f"Vehicle Model classes: {vehicle_model.names}")
    log(f"Vehicle detection classes: {VEHICLE_CLASSES}")

    # Plate Model
    log("Loading License Plate Model...")
    plate_model = YOLO(str(plate_model_path))
    if device != "cpu":
        plate_model.to(device)
    log(f"Plate Model classes: {plate_model.names}")

    # OCR Model (Kaggle GPU ပေါ်မှာ run ချိန် install + load)
    log("Loading fast-plate-ocr Model...")
    ocr_model = LicensePlateRecognizer("cct-s-v2-global-model")
    # -----------------------------------------------------
    # OPEN VIDEO
    # -----------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not source_fps or not (1 <= source_fps <= 240):
        source_fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video dimensions.")

    # -----------------------------------------------------
    # OPTIONAL ROI
    # -----------------------------------------------------

    roi_line = get_roi_line(cfg, width, height)

    # -----------------------------------------------------
    # VIDEO WRITER
    # -----------------------------------------------------

    output_video = OUTPUT_ROOT / "result.mp4"

    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    # -----------------------------------------------------
    # DETECTION SETTINGS
    # -----------------------------------------------------

    confidence = float(cfg.get("conf", 0.40))
    confidence = max(0.01, min(confidence, 0.99))

    frame_no = 0
    last_progress_log = time.time()
    first_frame_plate_text = None
    first_frame_plate_crop = None
    events = []
    plate_history = {}   # {track_id: [cand1, cand2, ...]}
    plate_records = {}   # {track_id: [{"text": ..., "sharpness": ..., "quality": ..., "crop": ...}]}
    locked_plates = {}   # {track_id: "L441A"}

    # # -----------------------------------------------------
    # FRAME LOOP
    # -----------------------------------------------------

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break
            
            frame_no += 1

            # -------------------------------------------------
            # 1. RED LIGHT DETECTION
            # -------------------------------------------------
            red_boxes = []
            if run_red and red_model is not None:
                red_boxes = detect_red_signal(
                    model=red_model,
                    frame=frame,
                    confidence=confidence,
                    device=device,
                    red_class_ids=red_class_ids,
                )

            red_detected = len(red_boxes) > 0

            # 2. Vehicle Detection & Tracking (YOLO11n + ByteTrack)
            try:
                vehicle_results = vehicle_model.track(
                    source=frame,
                    conf=confidence,
                    imgsz=640,
                    device=device,
                    classes=VEHICLE_CLASSES,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
            except Exception:
                vehicle_results = vehicle_model.predict(
                    source=frame,
                    conf=confidence,
                    imgsz=640,
                    device=device,
                    classes=VEHICLE_CLASSES,
                    verbose=False,
                )

            vehicle_boxes = []
            is_violation_in_frame = False
            violating_vehicle_type = None
            violating_track_id = None
            violating_vehicle_box = None

            if vehicle_results and vehicle_results[0].boxes is not None:
                boxes_obj = vehicle_results[0].boxes
                has_ids = boxes_obj.id is not None

                for idx, box in enumerate(boxes_obj):
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    score = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    cls_name = VEHICLE_CLASS_NAMES.get(cls_id, "vehicle")
                    track_id = int(boxes_obj.id[idx].item()) if has_ids else None

                    if track_id is not None and track_id not in plate_history:
                        plate_history[track_id] = []

                    vehicle_boxes.append({
                        "box": (x1, y1, x2, y2),
                        "confidence": score,
                        "class_id": cls_id,
                        "class_name": cls_name,
                        "track_id": track_id,
                    })

                    # --- [ROI Line ဖြတ်ကျော်မှု နှင့် မီးနီချိန် ကိုက်ညီမှု စစ်ဆေးခြင်း] ---
                    if roi_line is not None and red_detected:
                        if check_roi_crossing((x1, y1, x2, y2), roi_line):
                            is_violation_in_frame = True
                            violating_vehicle_type = cls_name
                            violating_track_id = track_id
                            violating_vehicle_box = (x1, y1, x2, y2)
                    # ---------------------------------------------------------------
                    # ---------------------------------------------------------------
            # 3. Frame တိုင်းအတွက် Plate Bounding Box ရှာခြင်း
            _, _, plate_boxes = read_license_plate(
                plate_model=plate_model,
                ocr_model=None,
                frame=frame,
                confidence=confidence,
                device=device,
                run_ocr=False,
            )

            # Plate တွေ့သည့် frame များတွင် track_id နှင့် ချိတ်ဆက်ပြီး OCR + sharpness မှတ်တမ်း သိမ်းခြင်း
            for p_item in plate_boxes:
                matched_tid = match_plate_to_vehicle(p_item["box"], vehicle_boxes)
                p_item["track_id"] = matched_tid

                px1, py1, px2, py2 = p_item["box"]
                crop_candidate = frame[py1:py2, px1:px2]

                # Track ID ရှိပြီး အလွန်ကြည်လင်နေပြီ (သို့မဟုတ် မှတ်တမ်း မရှိသေးရင်) OCR ဖတ်မည်
                if matched_tid is not None and crop_candidate.size > 0:
                    cand_sharp = compute_plate_sharpness(crop_candidate)
                    existing_best_q = max(
                        (r["quality"] for r in plate_records.get(matched_tid, [])),
                        default=0.0,
                    )
                    # အရင်မှတ်ထားတာထက် ပိုကြည်လင်နိုင်တဲ့ ပုံတွေ့မှ (သို့မဟုတ် မှတ်တမ်း မရှိသေးမှ) OCR ထပ်ခေါ်မည်
                    if not plate_records.get(matched_tid) or cand_sharp > existing_best_q * 0.8:
                        ocr_text, _, _ = read_license_plate(
                            plate_model=plate_model,
                            ocr_model=ocr_model,
                            frame=crop_candidate,
                            confidence=confidence,
                            device=device,
                            run_ocr=True,
                        )
                        best_txt, _ = record_and_get_best_plate(
                            track_id=matched_tid,
                            candidate_text=ocr_text,
                            plate_crop=crop_candidate,
                            plate_conf=p_item.get("confidence", 0.0),
                            plate_records=plate_records,
                            locked_plates=locked_plates,
                        )
                        p_item["text"] = best_txt
                    elif matched_tid in locked_plates:
                        p_item["text"] = locked_plates[matched_tid]["text"]

            annotated = draw_results(
                frame=frame,
                roi_line=roi_line,
                red_boxes=red_boxes,
                vehicle_boxes=vehicle_boxes,
                red_detected=red_detected,
                plate_boxes=plate_boxes,
            )
            if frame_no == 1:
                init_text, init_crop, init_boxes = read_license_plate(
                    plate_model=plate_model,
                    ocr_model=ocr_model,
                    frame=frame,
                    confidence=confidence,
                    device=device,
                    run_ocr=True,
                )
                clean_init = normalize_plate_candidate(init_text)
                if clean_init:
                    first_frame_plate_text = clean_init
                if init_crop is not None and init_crop.size > 0:
                    first_frame_plate_crop = init_crop.copy()
                elif init_boxes:
                    bx1, by1, bx2, by2 = init_boxes[0]["box"]
                    c_img = frame[by1:by2, bx1:bx2]
                    if c_img.size > 0:
                        first_frame_plate_crop = c_img.copy()

          # 4. Violation ဖြစ်မှ အကြည်လင်ဆုံး plate ကို ယူပြီး ပုံသိမ်းကာ events ထဲ ထည့်ပါ
            if is_violation_in_frame:
                raw_plate_text, frame_plate_crop, ocr_plate_boxes = read_license_plate(
                    plate_model=plate_model,
                    ocr_model=ocr_model,
                    frame=frame,
                    confidence=confidence,
                    device=device,
                    run_ocr=True,
                )

                target_track_id = violating_track_id
                chosen_raw_text = raw_plate_text
                chosen_crop = frame_plate_crop
                chosen_conf = confidence

                if ocr_plate_boxes:
                    for p_item in ocr_plate_boxes:
                        matched_tid = match_plate_to_vehicle(p_item["box"], vehicle_boxes)
                        p_item["track_id"] = matched_tid
                        if target_track_id is None and matched_tid is not None:
                            target_track_id = matched_tid
                        if p_item.get("text"):
                            chosen_raw_text = p_item["text"]
                            chosen_conf = p_item.get("confidence", chosen_conf)
                            bx1, by1, bx2, by2 = p_item["box"]
                            c_img = frame[by1:by2, bx1:bx2]
                            if c_img.size > 0:
                                chosen_crop = c_img

                final_plate_text, best_plate_crop = record_and_get_best_plate(
                    track_id=target_track_id,
                    candidate_text=chosen_raw_text,
                    plate_crop=chosen_crop,
                    plate_conf=chosen_conf,
                    plate_records=plate_records,
                    locked_plates=locked_plates,
                )

                plate_crop_to_save = best_plate_crop if (best_plate_crop is not None and best_plate_crop.size > 0) else chosen_crop

                if ocr_plate_boxes:
                    for p_item in ocr_plate_boxes:
                        p_item["text"] = final_plate_text

                    annotated = draw_results(
                        frame=frame,
                        roi_line=roi_line,
                        red_boxes=red_boxes,
                        vehicle_boxes=vehicle_boxes,
                        red_detected=red_detected,
                        plate_boxes=ocr_plate_boxes,
                    )

                img_filename = f"frame_{frame_no}.jpg"
                img_save_path = event_image_dir / img_filename
                if not img_save_path.exists():
                    cv2.imwrite(str(img_save_path), annotated)

                # Vehicle Bounding Box Crop ပုံသိမ်းခြင်း
                car_rel_path = ""
                car_bbox_list = None
                target_car_box = violating_vehicle_box

                if target_car_box is None and target_track_id is not None:
                    for v_item in vehicle_boxes:
                        if v_item.get("track_id") == target_track_id:
                            target_car_box = v_item.get("box")
                            break
                if target_car_box is None and vehicle_boxes:
                    target_car_box = vehicle_boxes[0].get("box")

                if target_car_box is not None and len(target_car_box) == 4:
                    fh, fw = frame.shape[:2]
                    vx1, vy1, vx2, vy2 = map(int, target_car_box)
                    vx1 = max(0, min(fw - 1, vx1))
                    vy1 = max(0, min(fh - 1, vy1))
                    vx2 = max(vx1 + 1, min(fw, vx2))
                    vy2 = max(vy1 + 1, min(fh, vy2))
                    car_bbox_list = [vx1, vy1, vx2, vy2]
                    car_crop = frame[vy1:vy2, vx1:vx2]
                    if car_crop is not None and car_crop.size > 0:
                        car_img_filename = f"car_{frame_no}.jpg"
                        car_img_save_path = event_image_dir / car_img_filename
                        cv2.imwrite(str(car_img_save_path), car_crop)
                        car_rel_path = f"event_images/{car_img_filename}"

                plate_rel_path = ""
                if plate_crop_to_save is not None and plate_crop_to_save.size > 0:
                    plate_img_filename = f"plate_{frame_no}.jpg"
                    plate_img_save_path = event_image_dir / plate_img_filename
                    cv2.imwrite(str(plate_img_save_path), plate_crop_to_save)
                    plate_rel_path = f"event_images/{plate_img_filename}"

                if first_frame_plate_text:
                    final_plate_text = first_frame_plate_text
                if first_frame_plate_crop is not None and first_frame_plate_crop.size > 0:
                    plate_crop_to_save = first_frame_plate_crop.copy()

                if not any(e.get("frame_no") == frame_no for e in events):
                    events.append({
                        "frame_no": frame_no,
                        "track_id": target_track_id,
                        "vehicle_type": violating_vehicle_type or "vehicle",
                        "class_name": violating_vehicle_type or "vehicle",
                        "license_number": final_plate_text,
                        "plate_text": final_plate_text,
                        "image_path": f"event_images/{img_filename}",
                        "plate_image_path": plate_rel_path,
                        "car_image_path": car_rel_path,
                        "car_bbox": car_bbox_list,
                    })

                if target_track_id is not None and plate_crop_to_save is not None and plate_crop_to_save.size > 0:
                    for ev in events:
                        if ev.get("track_id") == target_track_id:
                            ev["license_number"] = final_plate_text
                            ev["plate_text"] = final_plate_text
                            ev_plate_rel = ev.get("plate_image_path")
                            if ev_plate_rel:
                                ev_plate_full = OUTPUT_ROOT / ev_plate_rel
                                cv2.imwrite(str(ev_plate_full), plate_crop_to_save)

            writer.write(annotated)
            # 3. Draw Results
            #annotated = draw_results(
              #  frame=frame,
              #  roi_line=roi_line,
               # red_boxes=red_boxes,
              #  vehicle_boxes=vehicle_boxes,
               # red_detected=red_detected,
            #)
            # 4. Violation ဖြစ်မှ annotated ပုံကို သိမ်းပြီး events ထဲ ထည့်ပါ
            #if is_violation_in_frame:
                #plate_text, plate_crop = read_license_plate(
                  #  plate_model=plate_model,
                  #  ocr_model=ocr_model,
                  #  frame=frame,
                  #  confidence=confidence,
                  #  device=device,
                #)

                #img_filename = f"frame_{frame_no}.jpg"
                #img_save_path = event_image_dir / img_filename
                #if not img_save_path.exists():
                   # cv2.imwrite(str(img_save_path), annotated)

                #plate_rel_path = ""
                #if plate_crop is not None and plate_crop.size > 0:
                   # plate_img_filename = f"plate_{frame_no}.jpg"
                   # plate_img_save_path = event_image_dir / plate_img_filename
                   # cv2.imwrite(str(plate_img_save_path), plate_crop)
                    #plate_rel_path = f"event_images/{plate_img_filename}"

               # if not any(e.get("frame_no") == frame_no for e in events):
                  #  events.append({
                    #    "frame_no": frame_no,
                     #   "vehicle_type": violating_vehicle_type or "vehicle",
                      #  "class_name": violating_vehicle_type or "vehicle",
                       # "license_number": plate_text,
                       # "plate_text": plate_text,
                       # "image_path": f"event_images/{img_filename}",
                       # "plate_image_path": plate_rel_path,
                  #  })

            #writer.write(annotated)


            # -------------------------------------------------
            # PROGRESS LOG
            # -------------------------------------------------

            now = time.time()

            if now - last_progress_log >= 10:
                last_progress_log = now

                percentage = (
                    frame_no / total_frames * 100
                    if total_frames > 0
                    else 0
                )

                log(
                    f"Processed {frame_no}/"
                    f"{total_frames or '?'} frames "
                    f"({percentage:.1f}%)"
                )

    finally:
        cap.release()
        writer.release()

    if frame_no == 0:
        raise RuntimeError("No video frames were processed.")

    # =====================================================
    # SAVE EVENTS.JSON
    # =====================================================

    events_path = OUTPUT_ROOT / "events.json"

    with open(events_path, "w", encoding="utf-8") as file:
        json.dump(events, file, indent=2)

    # =====================================================
    # SAVE SUMMARY.JSON
    # =====================================================

    elapsed = time.time() - started_at

    summary = {
        "status": "complete",
        "frames_processed": frame_no,
        "source_fps": source_fps,
        "elapsed_sec": round(elapsed, 2),
        "processing_fps": (
            round(frame_no / elapsed, 2)
            if elapsed > 0
            else None
        ),
        "width": width,
        "height": height,
        "device": str(device),
        "red_model": str(red_model_path),
        "vehicle_model": str(vehicle_model_path),
        "source": str(video_path),
        "output_video": str(output_video),
        "roi_enabled": roi_line is not None,
        "events_count": len(events),
    }

    summary_path = OUTPUT_ROOT / "summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # =====================================================
    # FINISH
    # =====================================================

    log("PROCESSING COMPLETE")
    log(f"Result video: {output_video}")
    log(f"Summary: {summary_path}")
    log(json.dumps(summary, indent=2))


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()