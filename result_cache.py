"""Local result cache for the Kaggle traffic pipeline.

Every finished Kaggle run is remembered here, keyed by the *content* of the
video plus the model/confidence/start-id settings.  Before touching Kaggle the
runner asks this cache first, so:

  * same video + same settings  -> result plays instantly, no upload, no GPU
  * different video             -> cache miss, normal Kaggle run
  * different settings          -> cache miss (new result is stored next to the
                                   old one, so both stay available)

The cache lives next to the downloaded results::

    output_videos/.cache/index.json
    output_videos/<video>_kaggle_<key8>/...

Nothing here imports Qt or Kaggle, so it is safe to use from the worker thread
and from the command line.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = Path(os.environ.get("TRAFFIC_OUTPUT_DIR") or (ROOT / "output_videos"))

CACHE_VERSION = 1
CACHE_DIR = OUTPUT_ROOT / ".cache"
INDEX_FILE = CACHE_DIR / "index.json"

_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
#  Hashing / keys
# ---------------------------------------------------------------------------
def sha256_file(path, chunk_size=4 * 1024 * 1024, on_progress=None):
    """Return the sha256 of a file. Never loads the whole video into RAM."""
    path = Path(path)
    total = path.stat().st_size or 1
    digest = hashlib.sha256()
    done = 0
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            digest.update(block)
            done += len(block)
            if on_progress:
                on_progress(min(100, int(done * 100 / total)))
    return digest.hexdigest()


def make_key(video_hash, model_dataset, conf, start_id):
    """Stable key for one (video content, model, confidence, start id) combo."""
    raw = "|".join((
        f"v{CACHE_VERSION}",
        (video_hash or "").strip().lower(),
        (model_dataset or "").strip().lower(),
        f"{float(conf):.4f}",
        str(int(start_id)),
    ))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
#  Index storage
# ---------------------------------------------------------------------------
def _empty_index():
    return {"version": CACHE_VERSION, "entries": {}}


def _load_index():
    try:
        with open(INDEX_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:  # noqa: BLE001 - missing or corrupt cache is just a miss
        return _empty_index()

    if not isinstance(data, dict):
        return _empty_index()
    entries = data.get("entries")
    if not isinstance(entries, dict):
        return _empty_index()
    return {"version": CACHE_VERSION, "entries": entries}


def _save_index(index):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = INDEX_FILE.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(index, fh, indent=2)
    os.replace(tmp, INDEX_FILE)



def _entry_files_ok(entry):
    if not isinstance(entry, dict):
        return False

    # Check result video file
    video_path = entry.get("video")
    if not video_path or not os.path.isfile(video_path):
        return False

    # Check events file
    events_path = entry.get("events")
    if not events_path or not os.path.isfile(events_path):
        return False

    # Check summary data
    summary = entry.get("summary")

    # summary can be a dictionary or a JSON file path
    if isinstance(summary, dict):
        pass
    elif isinstance(summary, str):
        if not summary or not os.path.isfile(summary):
            return False
    else:
        return False

    return True



def _prune(entries):
    alive = {k: v for k, v in entries.items() if _entry_files_ok(v)}
    return alive


# ---------------------------------------------------------------------------
#  Public API
# ---------------------------------------------------------------------------
def find(video_hash, model_dataset, conf, start_id):
    """Return the cached entry for these settings, or ``None``."""
    key = make_key(video_hash, model_dataset, conf, start_id)
    with _LOCK:
        entry = _load_index()["entries"].get(key)
    return entry if _entry_files_ok(entry) else None


def get_by_key(key):
    if not key:
        return None
    with _LOCK:
        entry = _load_index()["entries"].get(key)
    return entry if _entry_files_ok(entry) else None


def store(result, *, video_path, video_hash, model_dataset, conf, start_id,
          kernel=""):
    """Remember a downloaded result. Returns the stored entry."""
    video_path = Path(video_path)
    key = make_key(video_hash, model_dataset, conf, start_id)
    entry = {
        "key": key,
        "video_hash": video_hash,
        "video_name": video_path.name,
        "video_path": str(video_path.resolve()),
        "video_size": video_path.stat().st_size,
        "model_dataset": model_dataset,
        "conf": float(conf),
        "start_id": int(start_id),
        "kernel": kernel,
        "output_dir": str(result.get("output_dir") or ""),
        "video": str(result.get("video") or ""),
        "events": str(result.get("events") or ""),
        "summary": result.get("summary") or {},
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    with _LOCK:
        index = _load_index()
        index["entries"] = _prune(index["entries"])
        index["entries"][key] = entry
        _save_index(index)
    return entry


def latest():
    """Newest cached entry whose result files still exist, or ``None``."""
    with _LOCK:
        entries = _prune(_load_index()["entries"])
    if not entries:
        return None
    return max(entries.values(), key=lambda e: e.get("created_at") or "")


def latest_result():
    """Newest cached entry, already shaped like a runner result (or ``None``)."""
    return entry_result(latest())


def entry_result(entry):
    """Shape a cache entry like ``KaggleRunner.run()``'s return value."""
    if not entry:
        return None
    return {
        "output_dir": entry.get("output_dir"),
        "video": entry.get("video"),
        "summary": entry.get("summary") or {},
        "events": entry.get("events"),
        "cached": True,
        "cached_at": entry.get("created_at"),
        "cache_key": entry.get("key"),
        "video_name": entry.get("video_name"),
        "video_path": entry.get("video_path"),
        "video_hash": entry.get("video_hash"),
        "model_dataset": entry.get("model_dataset"),
        "conf": entry.get("conf"),
        "start_id": entry.get("start_id"),
    }