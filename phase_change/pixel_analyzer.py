"""
Pixel-level phase-change analysis.

For each detected event (and for the full video) this module computes:

  Global delta map   — pixel-wise brightness change from video start to each
                       key frame; rendered as a RdBu heatmap (red = brightened =
                       brine dry-out, blue = darkened = salt precipitation).

  Area time series   — fraction of frame (%) where pixels have brightened /
                       darkened beyond a threshold relative to the first frame,
                       tracked for every frame in the video. Gives the "growth
                       curve" of each phase transition.

  Spatial stats      — heterogeneity index (block-level coefficient of variation),
                       connected-region count, centroid of the active front.

All heavy work is done in numpy; no extra GPU required.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from src.frame_extractor import FrameStore


# ── Data containers ──────────────────────────────────────────────────────────

@dataclass
class PixelStats:
    """Per-event pixel-level statistics."""
    dryout_area_px: int          # pixels brightened beyond threshold
    dryout_area_pct: float       # as % of total frame area
    precip_area_px: int          # pixels darkened beyond threshold
    precip_area_pct: float
    total_px: int
    mean_delta: float            # mean brightness change across all pixels
    std_delta: float             # std — high = spatially heterogeneous
    heterogeneity_index: float   # block-level CV of |delta|
    delta_map: np.ndarray        # (H, W) float32 brightness delta
    dryout_mask: np.ndarray      # (H, W) bool
    precip_mask: np.ndarray      # (H, W) bool
    n_dryout_regions: int        # connected components in dryout_mask
    n_precip_regions: int


@dataclass
class AreaTimeSeries:
    """Full-video temporal evolution of phase-change area."""
    times_s: list[float]           # video time in seconds
    times_h: list[float]           # physical experiment time in hours (from timestamp OCR / calibration)
    dryout_area_pct: list[float]   # cumulative brightened area % vs time
    precip_area_pct: list[float]   # cumulative darkened area % vs time
    mean_brightness: list[float]   # mean frame brightness vs time
    frame_indices: list[int]


# ── Frame loading ─────────────────────────────────────────────────────────────

def _gray(frame_store: FrameStore, idx: int) -> Optional[np.ndarray]:
    img = frame_store.get_frame_image(idx)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


# ── Per-event pixel stats ─────────────────────────────────────────────────────

def analyze_event_pixels(
    frame_store: FrameStore,
    start_frame: int,
    end_frame: int,
    reference_frame: int = 0,
    dryout_threshold: float = 10.0,
    precip_threshold: float = 8.0,
    block_grid: int = 8,
) -> PixelStats:
    """
    Compute pixel-level change statistics for a single event window.

    Compares end_frame to reference_frame (default: frame 0 = video baseline).
    """
    ref = _gray(frame_store, reference_frame)
    end = _gray(frame_store, end_frame)
    if ref is None or end is None:
        h, w = frame_store.video_meta.height, frame_store.video_meta.width
        empty = np.zeros((h, w), dtype=np.float32)
        return PixelStats(0, 0.0, 0, 0.0, h * w, 0.0, 0.0, 0.0, empty, empty.astype(bool), empty.astype(bool), 0, 0)

    delta = end - ref                        # positive = brightened, negative = darkened
    total_px = int(delta.size)

    dryout_mask = delta > dryout_threshold
    precip_mask  = delta < -precip_threshold
    dryout_px   = int(dryout_mask.sum())
    precip_px   = int(precip_mask.sum())

    # Heterogeneity: block-level CV of |delta|
    h, w = delta.shape
    bh, bw = max(1, h // block_grid), max(1, w // block_grid)
    block_means = []
    for r in range(block_grid):
        for c in range(block_grid):
            patch = np.abs(delta[r*bh:(r+1)*bh, c*bw:(c+1)*bw])
            block_means.append(float(patch.mean()))
    bm = np.array(block_means)
    het_index = float(bm.std() / (bm.mean() + 1e-6))

    # Connected components
    def _n_regions(mask: np.ndarray) -> int:
        n, _ = cv2.connectedComponents(mask.astype(np.uint8))
        return max(0, n - 1)   # subtract background

    return PixelStats(
        dryout_area_px=dryout_px,
        dryout_area_pct=dryout_px / total_px * 100,
        precip_area_px=precip_px,
        precip_area_pct=precip_px / total_px * 100,
        total_px=total_px,
        mean_delta=float(delta.mean()),
        std_delta=float(delta.std()),
        heterogeneity_index=het_index,
        delta_map=delta,
        dryout_mask=dryout_mask,
        precip_mask=precip_mask,
        n_dryout_regions=_n_regions(dryout_mask),
        n_precip_regions=_n_regions(precip_mask),
    )


# ── Full-video area time series ───────────────────────────────────────────────

def compute_area_time_series(
    frame_store: FrameStore,
    dryout_threshold: float = 10.0,
    precip_threshold: float = 8.0,
    subsample: int = 1,
    show_progress: bool = True,
    physical_times_h: list[float] = None,
) -> AreaTimeSeries:
    """
    For every frame (or every subsample-th frame), compute the fraction of
    pixels that have brightened / darkened relative to frame 0.

    subsample=1  → every frame  (slowest, most accurate)
    subsample=5  → every 5th frame (5× faster, fine for 10 fps video)
    """
    n = len(frame_store.frames)
    ref = _gray(frame_store, 0)
    if ref is None:
        return AreaTimeSeries([], [], [], [], [])

    total_px = float(ref.size)
    times_s, times_h_out, dryout, precip, brightness, fidxs = [], [], [], [], [], []

    for i in tqdm(range(0, n, subsample), desc="Pixel area time series", disable=not show_progress):
        gray = _gray(frame_store, i)
        if gray is None:
            continue
        delta = gray - ref
        times_s.append(frame_store.get_timestamp_ms(i) / 1000)
        times_h_out.append(physical_times_h[i] if physical_times_h else frame_store.get_timestamp_ms(i) / 3600000)
        dryout.append(float((delta >  dryout_threshold).sum()) / total_px * 100)
        precip.append(float((delta < -precip_threshold).sum()) / total_px * 100)
        brightness.append(float(gray.mean()))
        fidxs.append(i)

    return AreaTimeSeries(
        times_s=times_s,
        times_h=times_h_out,
        dryout_area_pct=dryout,
        precip_area_pct=precip,
        mean_brightness=brightness,
        frame_indices=fidxs,
    )


# ── Plot generators (return PNG bytes) ───────────────────────────────────────

def plot_area_time_series(
    ts: AreaTimeSeries,
    events,          # list[PhaseEvent]
    vlm_outputs,     # list[PhaseClassifierOutput or EnsembleOutput]
    figsize: tuple = (12, 4),
) -> bytes:
    """Line plot: brightened & darkened area fraction vs time."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")

    ax.fill_between(ts.times_s, ts.dryout_area_pct, alpha=0.25, color="#e07b00", label="_nolegend_")
    ax.fill_between(ts.times_s, ts.precip_area_pct, alpha=0.25, color="#1a6fa8", label="_nolegend_")
    ax.plot(ts.times_s, ts.dryout_area_pct, color="#e07b00", linewidth=1.6, label="Brine dry-out area (%)")
    ax.plot(ts.times_s, ts.precip_area_pct, color="#1a6fa8", linewidth=1.6, label="Salt precipitation area (%)")

    phase_colors = {"brine_dryout": "#e07b00", "salt_precipitation": "#1a6fa8",
                    "mixed": "#7b3fa8", "stable": "#aaaaaa"}
    for ev, vo in zip(events, vlm_outputs):
        pt = getattr(vo, "phase_type", "stable")
        col = phase_colors.get(pt, "#aaaaaa")
        if pt != "stable":
            ax.axvspan(ev.start_ms / 1000, ev.end_ms / 1000, alpha=0.15, color=col)
            ax.axvline(ev.start_ms / 1000, color=col, linewidth=0.9, linestyle="--")

    ax.set_xlabel("Time (s)", fontsize=11)
    ax.set_ylabel("Affected area (%)", fontsize=11)
    ax.set_title("Temporal Evolution of Phase-Change Area", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10, framealpha=0.9)
    ax.set_xlim(0, max(ts.times_s) if ts.times_s else 1)
    ax.set_ylim(bottom=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def plot_delta_heatmap(
    delta_map: np.ndarray,
    title: str = "Pixel-wise brightness change (end − start)",
    figsize: tuple = (7, 5),
) -> bytes:
    """Spatial heatmap: red = brightened (dry-out), blue = darkened (precipitation)."""
    vmax = max(abs(delta_map.max()), abs(delta_map.min()), 1.0)
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    im = ax.imshow(delta_map, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("Δ brightness (intensity units)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("x (pixels)", fontsize=9)
    ax.set_ylabel("y (pixels)", fontsize=9)
    ax.tick_params(labelsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def plot_phase_map_overlay(
    frame_store: FrameStore,
    pixel_stats: PixelStats,
    reference_frame: int = 0,
    figsize: tuple = (12, 4),
) -> bytes:
    """Side-by-side: reference frame | final frame | overlay with masks."""
    ref_bgr = frame_store.get_frame_image(reference_frame)
    last_bgr = frame_store.get_frame_image(len(frame_store.frames) - 1)
    if ref_bgr is None or last_bgr is None:
        return b""

    ref_rgb  = cv2.cvtColor(ref_bgr,  cv2.COLOR_BGR2RGB)
    last_rgb = cv2.cvtColor(last_bgr, cv2.COLOR_BGR2RGB)

    # Overlay: highlight dry-out (orange) and precip (blue) on last frame
    overlay = last_rgb.copy()
    overlay[pixel_stats.dryout_mask] = [230, 120,  10]
    overlay[pixel_stats.precip_mask]  = [ 30, 100, 200]
    alpha = 0.55
    blended = (alpha * overlay + (1 - alpha) * last_rgb).astype(np.uint8)

    fig, axes = plt.subplots(1, 3, figsize=figsize, facecolor="white")
    for ax, img, ttl in zip(axes,
                             [ref_rgb, last_rgb, blended],
                             ["Reference frame (t = 0 s)",
                              f"Final frame (t = {frame_store.video_meta.duration_ms/1000:.0f} s)",
                              "Phase map overlay"]):
        ax.imshow(img)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.axis("off")

    from matplotlib.patches import Patch
    legend = [Patch(facecolor="#e67800", label=f"Brine dry-out  ({pixel_stats.dryout_area_pct:.1f}%)"),
              Patch(facecolor="#1e64c8", label=f"Salt precip.  ({pixel_stats.precip_area_pct:.1f}%)")]
    axes[2].legend(handles=legend, loc="lower right", fontsize=8, framealpha=0.85)
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.read()
