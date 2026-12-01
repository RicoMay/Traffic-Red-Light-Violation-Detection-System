
"""
Desktop -> Kaggle -> Desktop bridge for the traffic red light detection pipeline.

Flow:
1. Upload selected video and config.json to Kaggle dataset.
2. Push Kaggle kernel with Tesla T4 GPU.
3. Monitor kernel execution.
4. Download result.mp4, events.json and summary.json.

ROI is optional.
If ROI is not selected, roi_line=None is sent to Kaggle.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import uuid

from datetime import datetime
from pathlib import Path


try:
    from .result_cache import (
        entry_result as cache_entry_result,
        find as cache_find,
        make_key,
        sha256_file,
        store as cache_store,
    )

except ImportError:
    from result_cache import (
        entry_result as cache_entry_result,
        find as cache_find,
        make_key,
        sha256_file,
        store as cache_store,
    )
# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

BRIDGE_DIR = ROOT / "kaggle_bridge"

KERNEL_SRC = BRIDGE_DIR / "kaggle_kernel"

WORK_DIR = BRIDGE_DIR / "_work"

OUTPUT_ROOT = ROOT / "output_videos"


# ============================================================
# KAGGLE CONFIGURATION
# ============================================================

DEFAULT_MODEL_DATASET = "maymemezaw/red-light-traffic-violation"

DEFAULT_VIDEO_DATASET = "maymemezaw/traffic-video-inbox"

DEFAULT_KERNEL = "maymemezaw/traffic-red-light-detection-kaggle"

DEFAULT_ACCELERATOR = "NvidiaTeslaT4"


VIDEO_EXTS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".m4v",
    ".webm",
}


TERMINAL_OK = {"COMPLETE"}

TERMINAL_FAIL = {
    "ERROR",
    "CANCEL_ACKNOWLEDGED",
}

TERMINAL_STATES = TERMINAL_OK | TERMINAL_FAIL


# ============================================================
# CUSTOM ERRORS
# ============================================================

class KagglePipelineError(RuntimeError):
    """A user-facing failure in the Kaggle pipeline."""


class KaggleCancelled(KagglePipelineError):
    """The user pressed STOP while the pipeline was running."""


# ============================================================
# GENERAL HELPERS
# ============================================================

def _now():
    return datetime.now().strftime("%H:%M:%S")


def _plain_logs(raw):
    """Convert Kaggle JSON logs into readable text."""

    text = (raw or "").strip()

    if not text:
        return ""

    if not text.startswith("["):
        return text

    try:
        payload = json.loads(text)

    except ValueError:
        try:
            payload = json.loads(
                re.sub(r"\n\s*,", ",", text)
            )

        except ValueError:
            return text

    if not isinstance(payload, list):
        return text

    chunks = []

    for item in payload:

        if isinstance(item, dict):

            data = item.get("data")

            if data:
                chunks.append(str(data))

        elif isinstance(item, str):
            chunks.append(item)

    plain = "".join(chunks).strip()

    return plain or text


def _credentials_available():

    if (
        os.environ.get("KAGGLE_USERNAME")
        and os.environ.get("KAGGLE_KEY")
    ):
        return True

    if os.environ.get("KAGGLE_API_TOKEN"):
        return True

    kaggle_dir = Path.home() / ".kaggle"

    for name in (
        "kaggle.json",
        "credentials.json",
        "access_token",
        "access_token.txt",
    ):

        if (kaggle_dir / name).is_file():
            return True

    return False


def _read_username_from_file():

    kaggle_dir = Path.home() / ".kaggle"

    for name in (
        "kaggle.json",
        "credentials.json",
    ):

        try:

            with open(
                kaggle_dir / name,
                "r",
                encoding="utf-8",
            ) as fh:

                data = json.load(fh)

            username = (
                data.get("username")
                or data.get("user")
            )

            if username:
                return username

        except Exception:
            continue

    return None


def _own_ref(ref: str, username: str) -> str:

    ref = (ref or "").strip().strip("/")

    if not ref:
        return ref

    if "/" not in ref:
        return f"{username}/{ref}"

    owner, slug = ref.split("/", 1)

    if owner.lower() != username.lower():
        return f"{username}/{slug}"

    return ref


# ============================================================
# ROI VALIDATION
# ============================================================

def validate_roi_line(roi_line):
    """
    Validate an optional normalized ROI line.

    Expected format:
        [[x1, y1], [x2, y2]]

    Coordinates must be between 0 and 1.

    Returns:
        None if ROI is not selected.
        Normalized list if ROI is valid.
    """

    if roi_line is None:
        return None

    if not isinstance(roi_line, (list, tuple)):
        raise KagglePipelineError(
            "ROI Line must be a list containing exactly two points."
        )

    if len(roi_line) != 2:
        raise KagglePipelineError(
            "ROI Line must contain exactly two points."
        )

    normalized_points = []

    for point in roi_line:

        if not isinstance(point, (list, tuple)):
            raise KagglePipelineError(
                "Each ROI point must contain x and y."
            )

        if len(point) != 2:
            raise KagglePipelineError(
                "Each ROI point must contain exactly x and y."
            )

        try:
            x = float(point[0])
            y = float(point[1])

        except (TypeError, ValueError):
            raise KagglePipelineError(
                "ROI coordinates must be numeric."
            )

        if not (
            0 <= x <= 1
            and 0 <= y <= 1
        ):
            raise KagglePipelineError(
                "Normalized ROI coordinates must be between 0 and 1."
            )

        normalized_points.append([x, y])

    return normalized_points


# ============================================================
# KAGGLE SETUP CHECK
# ============================================================

def check_setup(
    model_dataset=DEFAULT_MODEL_DATASET,
    video_dataset=DEFAULT_VIDEO_DATASET,
    kernel=DEFAULT_KERNEL,
    on_log=print,
):

    if not _credentials_available():

        raise KagglePipelineError(
            "Kaggle credentials not found. "
            "Configure ~/.kaggle/kaggle.json "
            "or KAGGLE_USERNAME / KAGGLE_KEY."
        )

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()

    try:
        api.authenticate()

    except SystemExit as exc:

        raise KagglePipelineError(
            "Kaggle authentication failed"
        ) from exc

    username = None

    try:
        username = api.get_config_value(
            api.CONFIG_NAME_USER
        )

    except Exception:
        username = None

    username = (
        username
        or os.environ.get("KAGGLE_USERNAME")
        or _read_username_from_file()
    )

    if not username:

        raise KagglePipelineError(
            "Could not determine Kaggle username."
        )

    on_log(f"Authenticated as: {username}")

    video_ref = _own_ref(
        video_dataset,
        username,
    )

    kernel_ref = _own_ref(
        kernel,
        username,
    )

    on_log(f"Video dataset : {video_ref}")

    on_log(f"Kernel        : {kernel_ref}")

    ok = True

    # Check model dataset
    try:

        status = api.dataset_status(model_dataset)

        files = [
            f.name
            for f in (
                api.dataset_list_files(
                    model_dataset
                ).files or []
            )
        ]

        has_weights = any(
            name.lower().endswith(".pt")
            for name in files
        )

        on_log(
            f"Model dataset : {model_dataset} [{status}]"
        )

        on_log(f"Model files   : {files}")

        if not has_weights:

            ok = False

            on_log(
                "ERROR: No .pt model found."
            )

        else:

            on_log(
                "Model weights found."
            )

    except Exception as exc:

        ok = False

        on_log(
            f"Model dataset error: {exc}"
        )

    # Check video dataset
    try:

        on_log(
            f"Video dataset : {video_ref} "
            f"[{api.dataset_status(video_ref)}]"
        )

    except Exception:

        on_log(
            f"Video dataset : {video_ref} "
            "(will be created automatically)"
        )

    # Check kernel
    try:

        response = api.kernels_status(
            kernel_ref
        )

        state = getattr(
            response,
            "status",
            response,
        )

        state = getattr(
            state,
            "name",
            str(state),
        ).upper()

        on_log(
            f"Kernel        : {kernel_ref} [{state}]"
        )

    except Exception:

        on_log(
            f"Kernel        : {kernel_ref} "
            "(will be created automatically)"
        )

    on_log(
        "GPU           : Tesla T4 if available"
    )

    on_log(
        "Result        : "
        + ("READY" if ok else "NOT READY")
    )

    return ok


# ============================================================
# KAGGLE RUNNER
# ============================================================

class KaggleRunner:

    """Run one video through Kaggle and download results."""

    # --------------------------------------------------------
    # INITIALIZATION
    # --------------------------------------------------------

    def __init__(
        self,
        video_path,
        model_dataset=DEFAULT_MODEL_DATASET,
        video_dataset=DEFAULT_VIDEO_DATASET,
        kernel=DEFAULT_KERNEL,
        conf=0.25,
        roi_line=None,
        start_id=1,
        accelerator=DEFAULT_ACCELERATOR,
        run_red_detection=True,
        on_log=None,
        on_progress=None,
        should_stop=None,
        keep_staging=False,
        use_cache=True,
    ):

        self.video_path = Path(video_path)

        self.model_dataset = model_dataset

        self.video_dataset = video_dataset

        self.kernel = kernel

        self.conf = float(conf)

        # ROI is optional.
        # None means the user has not selected an ROI line.
        self.roi_line = validate_roi_line(roi_line)

        self.start_id = int(start_id)

        self.accelerator = accelerator

        self.on_log = on_log or (
            lambda msg: None
        )

        self.on_progress = on_progress or (
            lambda pct, msg: None
        )

        self.should_stop = should_stop or (
            lambda: False
        )

        self.keep_staging = keep_staging

        self.use_cache = bool(use_cache)

        self.api = None

        self.username = ""

        self.video_ref = ""

        self.kernel_ref = ""

        self.staging = None

        self.output_dir = None

        self.video_hash = ""

        self.cache_key = ""

        self.run_red_detection = bool(run_red_detection)
    # --------------------------------------------------------
    # LOGGING
    # --------------------------------------------------------

    def log(self, msg):

        self.on_log(
            f"{_now()}  {msg}"
        )

    def progress(self, pct, msg):

        self.on_progress(
            int(pct),
            msg,
        )

        self.log(msg)

    def check_stop(self):

        if self.should_stop():

            raise KaggleCancelled(
                "Stopped by user"
            )

    # --------------------------------------------------------
    # MAIN PIPELINE
    # --------------------------------------------------------

    def run(self):
        if not self.video_path.is_file():
            raise KagglePipelineError(
                f"Video not found: {self.video_path}"
            )

        if self.video_path.suffix.lower() not in VIDEO_EXTS:
            raise KagglePipelineError(
                "Unsupported video format."
            )

        self.progress(0, "Fingerprinting the video...")

        self.video_hash = sha256_file(
            self.video_path,
            on_progress=self._hash_progress,
        )

        self.cache_key = make_key(
            self.video_hash,
            self.model_dataset,
            self.conf,
            self.start_id,
        )

        # --- Cache စစ်ဆေးသည့် အပိုင်း (ထည့်သွင်းရန်) ---
        if self.use_cache:
            cached_entry = cache_find(
                self.video_hash,
                self.model_dataset,
                self.conf,
                self.start_id,
            )
            if cached_entry:
                self.log("Found existing result in cache. Skipping Kaggle upload & GPU run.")
                res = cache_entry_result(cached_entry)
                if res and res.get("video") and Path(res.get("video")).is_file():
                    self.progress(100, "Loaded from cache successfully.")
                    return res
        # ---------------------------------------------

        # ----------------------------------------------------
        # OPTIONAL ROI
        # ----------------------------------------------------

        if self.roi_line is not None:

            self.log(
                f"ROI Line selected: {self.roi_line}"
            )

        else:

            self.log(
                "ROI Line: Not set (Optional)."
            )

            self.log(
                "Continuing without ROI."
            )

        self.progress(
            0,
            "Fingerprinting the video..."
        )

        self.video_hash = sha256_file(
            self.video_path,
            on_progress=self._hash_progress,
        )

        self.cache_key = make_key(
            self.video_hash,
            self.model_dataset,
            self.conf,
            self.start_id,
        )

        self.log(
            f"Video sha256 {self.video_hash[:16]}..."
        )

        # ROI is not included in the current cache key.
        # Therefore cache is intentionally not used here.

        self.check_stop()

        self.progress(
            2,
            "Checking Kaggle credentials..."
        )

        self._connect()

        try:

            # STEP 1: Stage video and config
            self.progress(
                6,
                f"Preparing upload staging for "
                f"{self.video_path.name}..."
            )

            ds_dir, config = self._stage_video()

            self.check_stop()

            # STEP 2: Upload dataset
            self.progress(
                12,
                "Uploading video dataset to Kaggle..."
            )

            self._publish_dataset(ds_dir)

            self.check_stop()

            # STEP 3: Wait dataset
            self.progress(
                30,
                "Waiting for Kaggle dataset..."
            )

            self._wait_dataset_ready()

            self.check_stop()

            # STEP 4: Prepare kernel
            self.progress(
                40,
                "Preparing Kaggle T4 kernel..."
            )

            kernel_dir = self._stage_kernel(
                config
            )

            self._push_kernel(
                kernel_dir
            )

            self.check_stop()

            # STEP 5: Wait kernel
            self.progress(
                48,
                "Waiting for Kaggle GPU execution..."
            )

            self._wait_kernel()

            self.check_stop()

            # STEP 6: Download results
            self.progress(
                90,
                "Downloading traffic results..."
            )

            result = self._download_results()

            result.update({

                "cached": False,

                "cache_key": self.cache_key,

                "video_hash": self.video_hash,

                "video_path": str(
                    self.video_path.resolve()
                ),

                "video_name": self.video_path.name,

                "model_dataset": self.model_dataset,

                "conf": self.conf,

                "start_id": self.start_id,

                "roi_line": self.roi_line,

                "run_red_detection": self.run_red_detection,

            })

            self.progress(
                100,
                "Done - result is ready."
            )

            return result

        finally:

            if (
                self.staging
                and not self.keep_staging
            ):

                shutil.rmtree(
                    self.staging,
                    ignore_errors=True,
                )

                self.staging = None

    # --------------------------------------------------------
    # HASH PROGRESS
    # --------------------------------------------------------

    def _hash_progress(self, pct):

        self.on_progress(
            min(2, int(pct * 2 / 100)),
            "Fingerprinting the video...",
        )

    # --------------------------------------------------------
    # KAGGLE CONNECTION
    # --------------------------------------------------------

    def _connect(self):

        if not _credentials_available():

            raise KagglePipelineError(
                "Kaggle credentials not found."
            )

        try:

            from kaggle.api.kaggle_api_extended import KaggleApi

        except ImportError as exc:

            raise KagglePipelineError(
                "Kaggle package is not installed. "
                "Run: pip install kaggle"
            ) from exc

        api = KaggleApi()

        try:

            api.authenticate()

        except SystemExit as exc:

            raise KagglePipelineError(
                "Kaggle authentication failed."
            ) from exc

        username = None

        try:

            username = api.get_config_value(
                api.CONFIG_NAME_USER
            )

        except Exception:

            username = None

        username = (
            username
            or os.environ.get("KAGGLE_USERNAME")
            or _read_username_from_file()
        )

        if not username:

            raise KagglePipelineError(
                "Could not determine Kaggle username."
            )

        self.api = api

        self.username = username

        self.video_ref = _own_ref(
            self.video_dataset,
            username,
        )

        self.kernel_ref = _own_ref(
            self.kernel,
            username,
        )

        self.log(
            f"Authenticated as {username}"
        )

        self.log(
            f"Model dataset: {self.model_dataset}"
        )

        self.log(
            f"Video dataset: {self.video_ref}"
        )

        self.log(
            f"Kernel: {self.kernel_ref}"
        )

        self.log(
            f"Accelerator: {self.accelerator}"
        )

    # --------------------------------------------------------
    # STAGE VIDEO DATASET
    # --------------------------------------------------------

    def _stage_video(self):

        run_id = (
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_"
            f"{uuid.uuid4().hex[:6]}"
        )

        self.staging = WORK_DIR / run_id

        ds_dir = (
            self.staging / "video_dataset"
        )

        ds_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Copy selected video
        target = (
            ds_dir / self.video_path.name
        )

        try:

            os.link(
                self.video_path,
                target,
            )

        except OSError:

            self.log(
                "Hardlink unavailable. Copying video..."
            )

            shutil.copy2(
                self.video_path,
                target,
            )

        # Dataset metadata
        metadata = {

            "title": "Traffic Video Inbox",

            "id": self.video_ref,

            "subtitle": (
                "Private video uploads for "
                "Traffic Red Light Detection System"
            ),

            "description": (
                "Private inbox for traffic video processing."
            ),

            "licenses": [
                {"name": "other"}
            ],
        }

        with open(
            ds_dir / "dataset-metadata.json",
            "w",
            encoding="utf-8",
        ) as fh:

            json.dump(
                metadata,
                fh,
                indent=2,
            )

        # ----------------------------------------------------
        # CONFIG.JSON
        # ----------------------------------------------------

        config = {

            "video_name": self.video_path.name,

            "conf": self.conf,

            "start_id": self.start_id,

            "roi_line": self.roi_line,

            "roi_normalized": True,

            "run_red_detection": self.run_red_detection,
        }

        config_path = (
            ds_dir / "config.json"
        )

        with open(
            config_path,
            "w",
            encoding="utf-8",
        ) as fh:

            json.dump(
                config,
                fh,
                indent=2,
            )

        self.log(
            f"Staged video: {self.video_path.name}"
        )

        if self.roi_line is not None:

            self.log(
                f"ROI saved to config.json: {self.roi_line}"
            )

        else:

            self.log(
                "ROI saved to config.json: null"
            )

        self.log(
            f"Video size: "
            f"{self.video_path.stat().st_size / (1024 * 1024):.1f} MB"
        )

        return ds_dir, config

    # --------------------------------------------------------
    # PUBLISH DATASET
    # --------------------------------------------------------

    def _publish_dataset(self, ds_dir):

        mine = []

        try:

            mine = (
                self.api.dataset_list(mine=True)
                or []
            )

        except Exception as exc:

            self.log(
                f"Could not list datasets: {exc}"
            )

        refs = {
            getattr(d, "ref", "")
            for d in mine
        }

        notes = (
            f"video {self.video_path.name} @ "
            f"{datetime.now().isoformat(timespec='seconds')}"
        )

        if self.video_ref in refs:

            self.log(
                "Existing dataset found. Creating new version..."
            )

            self.api.dataset_create_version(
                str(ds_dir),
                version_notes=notes,
                dir_mode="skip",
                quiet=True,
                delete_old_versions=False,
            )

        else:

            self.log(
                "Creating new private video dataset..."
            )

            self.api.dataset_create_new(
                str(ds_dir),
                public=False,
                dir_mode="skip",
                quiet=True,
            )

        self.log(
            "Dataset upload accepted by Kaggle."
        )

    # --------------------------------------------------------
    # WAIT DATASET READY
    # --------------------------------------------------------

    def _wait_dataset_ready(
        self,
        timeout=1800,
        interval=10,
    ):

        deadline = (
            time.time() + timeout
        )

        last = None

        while time.time() < deadline:

            self.check_stop()

            try:

                status = (
                    self.api.dataset_status(
                        self.video_ref
                    )
                    or ""
                ).lower()

            except Exception as exc:

                status = f"pending ({exc})"

            if status != last:

                self.log(
                    f"Dataset status: {status}"
                )

                last = status

            if status in {
                "ready",
                "ok",
            }:

                return

            if status in {
                "failed",
                "deleted",
            }:

                raise KagglePipelineError(
                    f"Dataset processing failed: {status}"
                )

            time.sleep(interval)

        raise KagglePipelineError(
            "Timed out waiting for Kaggle dataset."
        )

    # --------------------------------------------------------
    # STAGE KERNEL
    # --------------------------------------------------------

    def _stage_kernel(self, config):

        kernel_dir = (
            self.staging / "kernel"
        )

        kernel_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        source_main = (
            KERNEL_SRC / "main.py"
        )

        if not source_main.is_file():

            raise KagglePipelineError(
                f"Kaggle main.py not found: {source_main}"
            )

        shutil.copy2(
            source_main,
            kernel_dir / "main.py",
        )

        metadata = {

            "id": self.kernel_ref,

            "title": (
                "Traffic Red Light Detection Kaggle"
            ),

            "code_file": "main.py",

            "language": "python",

            "kernel_type": "script",

            "is_private": True,

            "enable_gpu": True,

            "enable_internet": True,

            "machine_shape": self.accelerator,

            "dataset_sources": [
                self.model_dataset,
                self.video_ref,
            ],

            "competition_sources": [],

            "kernel_sources": [],

            "model_sources": [],
        }

        with open(
            kernel_dir / "kernel-metadata.json",
            "w",
            encoding="utf-8",
        ) as fh:

            json.dump(
                metadata,
                fh,
                indent=2,
            )

        self.log(
            f"Kernel metadata prepared. "
            f"ROI: {config.get('roi_line')}"
        )

        return kernel_dir

    # --------------------------------------------------------
    # KERNEL STATE
    # --------------------------------------------------------

    def _get_kernel_state(self):

        try:

            response = (
                self.api.kernels_status(
                    self.kernel_ref
                )
            )

            state = getattr(
                response,
                "status",
                response,
            )

            state = getattr(
                state,
                "name",
                str(state),
            )

            return (
                str(state)
                .upper()
                .split(".")[-1]
                .strip()
            )

        except Exception as exc:

            message = str(exc).lower()

            if (
                "404" in message
                or "not found" in message
            ):

                return "NOT_FOUND"

            raise KagglePipelineError(
                f"Could not check kernel status: {exc}"
            ) from exc

    # --------------------------------------------------------
    # WAIT EXISTING KERNEL IDLE
    # --------------------------------------------------------

    def _wait_until_kernel_idle(
        self,
        timeout=4 * 3600,
        interval=15,
    ):

        active_states = {

            "QUEUED",

            "RUNNING",

            "STARTING",

            "PENDING",

            "INITIALIZING",
        }

        deadline = (
            time.time() + timeout
        )

        while time.time() < deadline:

            self.check_stop()

            state = self._get_kernel_state()

            self.log(
                f"Current kernel state: {state}"
            )

            if state not in active_states:

                return state

            self.log(
                "Kernel is busy. Waiting..."
            )

            time.sleep(interval)

        raise KagglePipelineError(
            "Timed out waiting for previous kernel."
        )

    # --------------------------------------------------------
    # PUSH KERNEL
    # --------------------------------------------------------

    def _push_kernel(self, kernel_dir):

        self.check_stop()

        self.log(
            "Checking existing Kaggle kernel..."
        )

        state = (
            self._wait_until_kernel_idle()
        )

        self.log(
            f"Kernel ready: {state}"
        )

        self.check_stop()

        try:

            self.log(
                "Submitting kernel to Kaggle T4..."
            )

            self.api.kernels_push(
                str(kernel_dir),
                acc=self.accelerator,
                no_run=False,
            )

            self.log(
                "Kernel push accepted."
            )

        except Exception as exc:

            error_text = str(exc)

            if (
                "409" in error_text
                or "Conflict" in error_text
            ):

                self.log(
                    "Kernel push returned 409 Conflict. "
                    "Checking current execution..."
                )

                time.sleep(5)

                state = self._get_kernel_state()

                active_states = {

                    "QUEUED",

                    "RUNNING",

                    "STARTING",

                    "PENDING",

                    "INITIALIZING",
                }

                if state in active_states:

                    self.log(
                        f"Kernel push was rejected. Current state: {state}"
                    )

                    raise KagglePipelineError(
                        "Kaggle returned HTTP 409 Conflict. "
                        "The new kernel execution was not confirmed. "
                        "Stopping to prevent downloading an old result. "
                        f"Current kernel state: {state}. "
                        f"Original error: {error_text}"
                    ) from exc

                    return

                raise KagglePipelineError(
                    "Kaggle rejected kernel push with HTTP 409. "
                    f"Current state: {state}."
                ) from exc

            raise KagglePipelineError(
                f"Kernel push failed: {exc}"
            ) from exc

    # --------------------------------------------------------
    # WAIT KERNEL
    # --------------------------------------------------------

    def _wait_kernel(
        self,
        timeout=4 * 3600,
        interval=15,
    ):

        deadline = (
            time.time() + timeout
        )

        started = time.time()

        last_state = None

        log_offset = 0

        last_marker = time.time()

        last_pct = 48

        while time.time() < deadline:

            self.check_stop()

            try:

                response = (
                    self.api.kernels_status(
                        self.kernel_ref
                    )
                )

            except Exception as exc:

                self.log(
                    f"Status check failed ({exc}); retrying..."
                )

                time.sleep(interval)

                continue

            state = getattr(
                response,
                "status",
                response,
            )

            state = getattr(
                state,
                "name",
                str(state),
            ).upper()

            state = state.split(".")[-1]

            if state != last_state:

                self.log(
                    f"Kernel status: {state}"
                )

                last_state = state

            if state in TERMINAL_OK:

                return

            if state in TERMINAL_FAIL:

                tail = self._failure_tail()

                raise KagglePipelineError(
                    f"Kaggle kernel ended with {state}.\n\n{tail}"
                )

            if (
                time.time() - last_marker >= 20
            ):

                last_marker = time.time()

                logs = self._fetch_logs()

                if (
                    logs
                    and len(logs) > log_offset
                ):

                    new = logs[log_offset:]

                    log_offset = len(logs)

                    for line in (
                        new.strip().splitlines()[-4:]
                    ):

                        line = line.strip()

                        if line:

                            self.log(
                                f"  {line}"
                            )

                pct = (
                    50
                    + min(
                        35,
                        int(
                            (time.time() - started) // 120
                        ),
                    )
                )

                if pct != last_pct:

                    last_pct = pct

                    self.progress(
                        pct,
                        "Kernel running on Kaggle..."
                    )

            time.sleep(interval)

        raise KagglePipelineError(
            "Timed out waiting for Kaggle kernel (4h)."
        )

    # --------------------------------------------------------
    # FETCH LOGS
    # --------------------------------------------------------

    def _fetch_logs(self):

        try:

            raw = (
                self.api.kernels_logs(
                    self.kernel_ref
                )
                or ""
            )

        except Exception:

            return ""

        return _plain_logs(raw)

    # --------------------------------------------------------
    # FAILURE LOG
    # --------------------------------------------------------

    def _failure_tail(
        self,
        attempts=3,
        delay=6,
        lines=20,
    ):

        logs = ""

        for attempt in range(attempts):

            logs = self._fetch_logs()

            if logs.strip():

                break

            if attempt < attempts - 1:

                time.sleep(delay)

        if not logs.strip():

            return (
                "No kernel log available yet. "
                "Open the Kaggle kernel page."
            )

        all_lines = [
            ln.rstrip()
            for ln in logs.splitlines()
            if ln.strip()
        ]

        markers = (
            "Error",
            "error:",
            "Traceback",
            "Exception",
            "raise ",
            "[traffic]",
        )

        interesting = [
            ln
            for ln in all_lines
            if any(
                marker in ln
                for marker in markers
            )
        ]

        chosen = (
            interesting[-lines:]
            if interesting
            else all_lines[-lines:]
        )

        return "\n".join(chosen)

    # --------------------------------------------------------
    # DOWNLOAD RESULTS
    # --------------------------------------------------------

    def _download_results(self):

        suffix = (
            (self.cache_key or "")[:8]
            or datetime.now().strftime("%H%M%S")
        )

        name = (
            f"{self.video_path.stem}_kaggle_{suffix}"
        )

        final_dir = (
            OUTPUT_ROOT / name
        )

        out_dir = (
            OUTPUT_ROOT / f"{name}.download"
        )

        OUTPUT_ROOT.mkdir(
            parents=True,
            exist_ok=True,
        )

        if out_dir.exists():

            shutil.rmtree(
                out_dir,
                ignore_errors=True,
            )

        out_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # DOWNLOAD
        try:

            for attempt in range(1, 6):

                try:

                    self.api.kernels_output(
                        self.kernel_ref,
                        str(out_dir),
                        force=True,
                        quiet=True,
                    )

                    break

                except Exception as exc:

                    self.log(
                        f"Download attempt "
                        f"{attempt}/3 failed: {exc}"
                    )

                    if attempt == 5:

                        raise

                    time.sleep(15)

        except Exception as exc:

            shutil.rmtree(
                out_dir,
                ignore_errors=True,
            )

            raise KagglePipelineError(
                f"Result download failed: {exc}"
            ) from exc

        # FIND OUTPUT FILES
        summary_path = next(
            out_dir.rglob("summary.json"),
            None,
        )

        video_path = next(
            out_dir.rglob("result.mp4"),
            None,
        )

        events_path = next(
            out_dir.rglob("events.json"),
            None,
        )

        event_images_path = next(
            (
                p
                for p in out_dir.rglob("event_images")
                if p.is_dir()
            ),
            None,
        )

        # VALIDATE OUTPUTS
        if (
            summary_path is None
            or video_path is None
            or events_path is None
        ):

            files = [
                str(p.relative_to(out_dir))
                for p in out_dir.rglob("*")
                if p.is_file()
            ]

            shutil.rmtree(
                out_dir,
                ignore_errors=True,
            )

            raise KagglePipelineError(
                "Kernel finished but expected traffic "
                "outputs are missing.\n"
                f"Downloaded: {files[:20]}"
            )

        # READ SUMMARY
        try:

            with open(
                summary_path,
                "r",
                encoding="utf-8",
            ) as fh:

                summary = json.load(fh)

        except Exception as exc:

            shutil.rmtree(
                out_dir,
                ignore_errors=True,
            )

            raise KagglePipelineError(
                f"Could not read summary.json: {exc}"
            ) from exc

        # MOVE DOWNLOAD FOLDER
        if final_dir.exists():

            shutil.rmtree(
                final_dir,
                ignore_errors=True,
            )

        os.replace(
            out_dir,
            final_dir,
        )

        # FINAL PATHS
        summary_path = next(
            final_dir.rglob("summary.json"),
            None,
        )

        video_path = next(
            final_dir.rglob("result.mp4"),
            None,
        )

        events_path = next(
            final_dir.rglob("events.json"),
            None,
        )

        event_images_path = next(
            (
                p
                for p in final_dir.rglob("event_images")
                if p.is_dir()
            ),
            None,
        )

        self.output_dir = final_dir

        self.log(
            f"Downloaded result to {final_dir}"
        )

        if video_path and video_path.is_file():

            self.log(
                f"Video size: "
                f"{video_path.stat().st_size / (1024 * 1024):.1f} MB"
            )

        result_dict = {

            "output_dir": str(final_dir),

            "video": str(video_path),

            "summary": summary,

            "events": str(events_path),

            "event_images": (
                str(event_images_path)
                if event_images_path
                else ""
            ),
        }

        # --- ဤနေရာတွင် Cache သို့ သိမ်းဆည်းရန် ချိတ်ဆက်ပါ ---
        try:
            cache_store(
                result_dict,
                video_path=self.video_path,
                video_hash=self.video_hash,
                model_dataset=self.model_dataset,
                conf=self.conf,
                start_id=self.start_id,
                kernel=self.kernel,
            )
            self.log("Result successfully stored in local cache.")
        except Exception as e:
            self.log(f"Warning: Could not save to result cache: {e}")
        # ----------------------------------------------------

        return result_dict


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main(argv=None):

    parser = argparse.ArgumentParser(
        description="Run traffic video through Kaggle T4"
    )

    parser.add_argument(
        "--video",
        help="Path to input video",
    )

    parser.add_argument(
        "--model-dataset",
        default=DEFAULT_MODEL_DATASET,
    )

    parser.add_argument(
        "--video-dataset",
        default=DEFAULT_VIDEO_DATASET,
    )

    parser.add_argument(
        "--kernel",
        default=DEFAULT_KERNEL,
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--roi-line",
        help=(
            'Optional normalized ROI JSON, e.g. '
            '\'[[0.2,0.6],[0.8,0.6]]\''
        ),
    )

    parser.add_argument(
        "--start-id",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--keep-staging",
        action="store_true",
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
    )

    parser.add_argument(
        "--check",
        action="store_true",
    )

    args = parser.parse_args(argv)

    if args.check:

        try:

            ok = check_setup(
                model_dataset=args.model_dataset,
                video_dataset=args.video_dataset,
                kernel=args.kernel,
            )

        except KagglePipelineError as exc:

            print(
                f"ERROR: {exc}",
                file=sys.stderr,
            )

            return 1

        return 0 if ok else 2

    if not args.video:

        parser.error(
            "--video is required (or use --check)"
        )

    # Parse optional ROI JSON
    roi_line = None

    if args.roi_line:

        try:

            roi_line = json.loads(
                args.roi_line
            )

        except json.JSONDecodeError as exc:

            parser.error(
                f"Invalid --roi-line JSON: {exc}"
            )

    runner = KaggleRunner(

        args.video,

        model_dataset=args.model_dataset,

        video_dataset=args.video_dataset,

        kernel=args.kernel,

        conf=args.conf,

        roi_line=roi_line,

        start_id=args.start_id,

        keep_staging=args.keep_staging,

        use_cache=not args.no_cache,

        on_log=print,

        on_progress=lambda pct, msg: print(
            f"[{pct:3d}%] {msg}",
            flush=True,
        ),
    )

    try:

        result = runner.run()

    except KagglePipelineError as exc:

        print(
            f"ERROR: {exc}",
            file=sys.stderr,
        )

        return 1

    print(
        json.dumps(
            result,
            indent=2,
        )
    )

    return 0


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    sys.exit(main())
