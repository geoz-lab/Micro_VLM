"""
Phase-change detection via brightness trajectory analysis.

Signal A — global brightness trajectory:
    Compute mean grayscale intensity per frame, smooth with a Gaussian,
    then take the gradient. Frames where |gradient| > slope_threshold
    and the trend is sustained over min_event_frames are candidate events.
      positive gradient  → brine dry-out  (grey pores → bright/white air-filled pores)
      negative gradient  → salt precipitation  (pores darkening due to crystal growth)

Signal B — spatial block delta map:
    Divide the frame into an (n_rows × n_cols) grid.
    For each detected event, compute per-block brightness delta
    (end_of_event − start_of_event). This heatmap tells the VLM WHERE
    the phase change is concentrated.

Output: PhaseDetectionResult containing a list of PhaseEvent objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from tqdm import tqdm

from src.frame_extractor import FrameStore

PHASE_BRINE_DRYOUT = "brine_dryout"
PHASE_SALT_PRECIP  = "salt_precipitation"
PHASE_MIXED        = "mixed"
PHASE_STABLE       = "stable"

# Brightness change direction → phase label
_SLOPE_TO_PHASE = {
    "positive": PHASE_BRINE_DRYOUT,
    "negative": PHASE_SALT_PRECIP,
    "mixed":    PHASE_MIXED,
}


@dataclass
class PhaseEvent:
    start_frame: int
    end_frame: int
    start_ms: float
    end_ms: float
    duration_ms: float
    phase_type: str              # PHASE_* constant
    brightness_delta: float      # mean_brightness_end − mean_brightness_start
    peak_slope: float            # max |gradient| within the event window
    change_score: float          # normalised 0–1 change magnitude
    mean_brightness_start: float
    mean_brightness_end: float
    frame_brightnesses: list[float] = field(default_factory=list)
    block_change_map: Optional[np.ndarray] = None  # (n_rows, n_cols) delta heatmap

    @property
    def num_frames(self) -> int:
        return self.end_frame - self.start_frame + 1

    @property
    def is_brightening(self) -> bool:
        return self.brightness_delta > 0


@dataclass
class PhaseDetectionResult:
    events: list[PhaseEvent]
    frame_brightnesses: list[float]
    smoothed_brightnesses: list[float]
    brightness_slopes: list[float]
    fps: float


# ── Brightness helpers ──────────────────────────────────────────────────────

def compute_frame_brightnesses(
    frame_store: FrameStore,
    show_progress: bool = True,
) -> list[float]:
    """Mean grayscale intensity (0–255) for every extracted frame."""
    n = len(frame_store.frames)
    brightnesses: list[float] = []
    for i in tqdm(range(n), desc="Computing brightness", disable=not show_progress):
        img = frame_store.get_frame_image(i)
        if img is None:
            # carry forward last known value rather than dropping to 0
            brightnesses.append(brightnesses[-1] if brightnesses else 128.0)
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            brightnesses.append(float(gray.mean()))
    return brightnesses


def _block_brightness_map(
    frame_store: FrameStore,
    frame_idx: int,
    n_rows: int,
    n_cols: int,
) -> Optional[np.ndarray]:
    img = frame_store.get_frame_image(frame_idx)
    if img is None:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    bh, bw = max(1, h // n_rows), max(1, w // n_cols)
    out = np.zeros((n_rows, n_cols), dtype=np.float32)
    for r in range(n_rows):
        for c in range(n_cols):
            r0, r1 = r * bh, min((r + 1) * bh, h)
            c0, c1 = c * bw, min((c + 1) * bw, w)
            out[r, c] = gray[r0:r1, c0:c1].mean()
    return out


# ── Core detection ──────────────────────────────────────────────────────────

def _classify_run_direction(slopes_in_run: np.ndarray, dominance: float = 0.7) -> str:
    """
    Decide phase type from the slope signs within a detected run.
    dominance: fraction required for 'positive' or 'negative' call.
    """
    pos_frac = (slopes_in_run > 0).mean()
    if pos_frac >= dominance:
        return "positive"
    if pos_frac <= 1.0 - dominance:
        return "negative"
    return "mixed"


def run_phase_detection(
    frame_store: FrameStore,
    brightnesses: Optional[list[float]] = None,
    smoothing_sigma: float = 5.0,
    slope_threshold: float = 0.15,       # intensity/frame; below this = stable
    min_event_frames: int = 20,
    max_event_frames: int = 10_000,
    merge_gap_frames: int = 30,
    block_grid_rows: int = 8,
    block_grid_cols: int = 8,
    show_progress: bool = True,
) -> PhaseDetectionResult:
    """
    Full phase-detection pipeline.

    Args:
        frame_store:        Extracted frames.
        brightnesses:       Pre-computed per-frame brightness list (optional; computed
                            here if not supplied).
        smoothing_sigma:    Gaussian smoothing sigma (frames). Higher → detect slower
                            transitions; lower → more sensitive to rapid local changes.
        slope_threshold:    Minimum gradient magnitude (intensity/frame) to flag a
                            frame as part of a phase transition.
        min_event_frames:   Discard events shorter than this.
        max_event_frames:   Discard events longer than this (usually spurious drift).
        merge_gap_frames:   Merge two runs of same type when gap < this.
        block_grid_rows/cols: Spatial grid for the per-block delta heatmap.
        show_progress:      Show tqdm bars.

    Returns:
        PhaseDetectionResult
    """
    fps = frame_store.video_meta.fps

    if brightnesses is None:
        brightnesses = compute_frame_brightnesses(frame_store, show_progress)

    arr = np.array(brightnesses, dtype=np.float64)

    # Smooth and differentiate
    smoothed = gaussian_filter1d(arr, sigma=smoothing_sigma)
    slopes = np.gradient(smoothed)

    # Find frames where |slope| > threshold
    active = np.abs(slopes) >= slope_threshold

    # Collect contiguous runs of active frames
    runs: list[tuple[int, int]] = []
    in_run = False
    r_start = 0
    for i, a in enumerate(active):
        if a and not in_run:
            r_start, in_run = i, True
        elif not a and in_run:
            runs.append((r_start, i - 1))
            in_run = False
    if in_run:
        runs.append((r_start, len(active) - 1))

    # Merge runs of same direction separated by a small gap
    def _direction(start: int, end: int) -> str:
        return _classify_run_direction(slopes[start:end + 1])

    merged: list[tuple[int, int]] = []
    for run in runs:
        if not merged:
            merged.append(run)
            continue
        prev_end = merged[-1][1]
        gap = run[0] - prev_end - 1
        if gap <= merge_gap_frames and _direction(*merged[-1]) == _direction(*run):
            merged[-1] = (merged[-1][0], run[1])
        else:
            merged.append(run)

    # Filter by length and classify
    events: list[PhaseEvent] = []
    for start, end in merged:
        length = end - start + 1
        if length < min_event_frames or length > max_event_frames:
            continue

        seg_slopes = slopes[start:end + 1]
        seg_bright = brightnesses[start:end + 1]
        direction  = _classify_run_direction(seg_slopes)
        phase_type = _SLOPE_TO_PHASE.get(direction, PHASE_STABLE)

        b_start = float(smoothed[start])
        b_end   = float(smoothed[end])
        delta   = b_end - b_start
        # Normalise change score: 30 intensity units ≈ 1.0
        change_score = min(1.0, abs(delta) / 30.0)

        # Spatial block delta map
        map_start = _block_brightness_map(frame_store, start, block_grid_rows, block_grid_cols)
        map_end   = _block_brightness_map(frame_store, end,   block_grid_rows, block_grid_cols)
        block_map = (map_end - map_start) if (map_start is not None and map_end is not None) else None

        events.append(
            PhaseEvent(
                start_frame=start,
                end_frame=end,
                start_ms=frame_store.get_timestamp_ms(start),
                end_ms=frame_store.get_timestamp_ms(end),
                duration_ms=frame_store.get_timestamp_ms(end) - frame_store.get_timestamp_ms(start),
                phase_type=phase_type,
                brightness_delta=delta,
                peak_slope=float(np.max(np.abs(seg_slopes))),
                change_score=change_score,
                mean_brightness_start=b_start,
                mean_brightness_end=b_end,
                frame_brightnesses=list(seg_bright),
                block_change_map=block_map,
            )
        )

    return PhaseDetectionResult(
        events=events,
        frame_brightnesses=brightnesses,
        smoothed_brightnesses=smoothed.tolist(),
        brightness_slopes=slopes.tolist(),
        fps=fps,
    )
