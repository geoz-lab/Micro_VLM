"""
Physical timestamp extraction for time-lapse experiment videos.

Reads the "Time = HH:MM:SS min" overlay burned into each frame (top-right corner)
and returns physical experiment time in hours.

OCR path  — tries pytesseract on a colour-isolated crop of every N-th frame.
Fallback  — uses hard-coded calibration control points (collected manually from
            dry_salt_precipitation.avi) and piecewise-linear interpolation.

The video is a non-uniform time-lapse:
  frames   0–450  ~5 s / frame   (fine detail: 19h10m – 19h48m)
  frames 450–500  ~47 s / frame  (transition:  19h48m – 20h27m)
  frames 500–649  ~10 min/frame  (overview:    20h27m – 45h17m)
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import os
from typing import Optional

import cv2
import numpy as np


# ── Hard-coded calibration points (frame_index, physical_hours) ──────────────
# Manually read from dry_salt_precipitation.avi using direct frame inspection.
_CALIBRATION = [
    (0,   19 + 10/60),           # 19:10:00
    (300, 19 + 35/60),           # 19:35:00
    (360, 19 + 40/60),           # 19:40:00
    (400, 19 + 43/60 + 20/3600), # 19:43:20
    (450, 19 + 47/60 + 30/3600), # 19:47:30
    (500, 20 + 27/60),           # 20:27:00
    (550, 28 + 47/60),           # 28:47:00
    (600, 37 +  7/60),           # 37:07:00
    (640, 43 + 47/60),           # 43:47:00
    (649, 45 + 17/60),           # 45:17:00
]


def frame_to_hours(frame_idx: int, n_total: int = 650) -> float:
    """
    Map a frame index to physical experiment time (hours) using
    piecewise-linear interpolation through the calibration points.
    """
    pts = _CALIBRATION
    if frame_idx <= pts[0][0]:
        return pts[0][1]
    if frame_idx >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        f0, h0 = pts[i]
        f1, h1 = pts[i + 1]
        if f0 <= frame_idx <= f1:
            t = (frame_idx - f0) / (f1 - f0)
            return h0 + t * (h1 - h0)
    return pts[-1][1]


def all_frame_hours(n_total: int = 650) -> list[float]:
    """Return physical time in hours for every frame index 0..n_total-1."""
    return [frame_to_hours(i, n_total) for i in range(n_total)]


# ── OCR reader (optional, used when available) ───────────────────────────────

def _parse_hms(text: str) -> Optional[float]:
    """Parse 'HH MM SS' or 'HH:MM:SS' → decimal hours."""
    m = re.search(r'(\d{1,2})[: ](\d{2})[: ](\d{2})', text)
    if m:
        return int(m.group(1)) + int(m.group(2)) / 60 + int(m.group(3)) / 3600
    return None


def read_frame_timestamp(frame: np.ndarray) -> Optional[float]:
    """
    Try to read the physical timestamp burned into frame.
    Returns decimal hours or None if OCR fails.
    """
    h, w = frame.shape[:2]
    roi = frame[:int(h * 0.14), int(w * 0.55):]
    roi = cv2.resize(roi, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    mask = cv2.inRange(roi, (180, 220, 180), (255, 255, 255))
    inv  = cv2.bitwise_not(mask)
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            tmp = f.name
        import PIL.Image
        PIL.Image.fromarray(inv).save(tmp)
        result = subprocess.run(
            ["tesseract", tmp, "stdout", "--psm", "7",
             "-c", "tessedit_char_whitelist=0123456789: "],
            capture_output=True, timeout=5
        )
        os.unlink(tmp)
        text = result.stdout.decode("utf-8", errors="ignore")
        return _parse_hms(text)
    except Exception:
        return None
