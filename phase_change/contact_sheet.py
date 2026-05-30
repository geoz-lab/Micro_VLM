"""
Contact sheet generation for phase-change events.

Layout (3 rows, N columns each):
  ROW 0 (START  border):      context_frames BEFORE the event starts
  ROW 1 (TRANSITION border):  up to max_event_frames equally sampled through the event
  ROW 2 (END  border):        context_frames AFTER the event ends

Below the tiles: a stats strip showing brightness trajectory numbers.

Border colours:
  brine_dryout      → golden yellow
  salt_precipitation → steel blue
  mixed              → purple
  stable             → sea green
"""

from __future__ import annotations

import io
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from phase_change.frame_detector import (
    PhaseDetectionResult, PhaseEvent,
    PHASE_BRINE_DRYOUT, PHASE_SALT_PRECIP, PHASE_MIXED,
)
from src.frame_extractor import FrameStore

# RGB colour per phase type
_PHASE_COLORS = {
    PHASE_BRINE_DRYOUT: (255, 200,   0),   # golden yellow
    PHASE_SALT_PRECIP:  ( 70, 130, 180),   # steel blue
    PHASE_MIXED:        (160,  32, 240),   # purple
    "stable":           ( 60, 179, 113),   # sea green
}
COLOR_BG       = (25, 25, 25)
COLOR_TEXT     = (240, 240, 240)
COLOR_STRIP_BG = (15, 15, 15)


# ── PIL helpers ─────────────────────────────────────────────────────────────

def _get_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


def _load_tile(frame_store: FrameStore, idx: int, tile_w: int, tile_h: int) -> Image.Image:
    bgr = frame_store.get_frame_image(idx)
    if bgr is None:
        return Image.new("RGB", (tile_w, tile_h), (50, 50, 50))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb).resize((tile_w, tile_h), Image.LANCZOS)


def _add_border(img: Image.Image, color: tuple, width: int) -> Image.Image:
    bordered = Image.new("RGB", (img.width + 2 * width, img.height + 2 * width), color)
    bordered.paste(img, (width, width))
    return bordered


# ── Brightness mini-plot ─────────────────────────────────────────────────────

def _brightness_plot_png(
    all_brightnesses: list[float],
    smoothed: list[float],
    event: PhaseEvent,
    fps: float,
    width_px: int = 800,
    height_px: int = 100,
) -> bytes:
    """Return a PNG byte-string of the brightness timeline highlighting the event."""
    times = [i / fps for i in range(len(all_brightnesses))]
    fig, ax = plt.subplots(figsize=(width_px / 96, height_px / 96), facecolor="#0f0f0f")
    ax.set_facecolor("#0f0f0f")
    ax.plot(times, all_brightnesses, color="#4a90d9", linewidth=0.7, alpha=0.5, label="raw")
    ax.plot(times, smoothed,         color="#e0e060", linewidth=1.2, label="smoothed")
    t_start = event.start_ms / 1000
    t_end   = event.end_ms   / 1000
    color_hex = "#%02x%02x%02x" % _PHASE_COLORS.get(event.phase_type, (180, 180, 180))
    ax.axvspan(t_start, t_end, alpha=0.25, color=color_hex)
    ax.axvline(t_start, color=color_hex, linewidth=1.0, linestyle="--")
    ax.axvline(t_end,   color=color_hex, linewidth=1.0, linestyle="--")
    ax.set_xlim(max(0, t_start - 5), min(times[-1], t_end + 5))
    ax.set_ylim(0, 255)
    ax.set_xlabel("Time (s)", color="#888", fontsize=7)
    ax.set_ylabel("Brightness", color="#888", fontsize=7)
    ax.tick_params(colors="#888", labelsize=6)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    plt.tight_layout(pad=0.3)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=96, bbox_inches="tight", facecolor="#0f0f0f")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ── Block heatmap ─────────────────────────────────────────────────────────────

def _block_heatmap_png(block_map: np.ndarray, width_px: int, height_px: int) -> bytes:
    """Render the spatial block-delta map as a colourmap PNG."""
    fig, ax = plt.subplots(figsize=(width_px / 96, height_px / 96), facecolor="#0f0f0f")
    vmax = max(abs(block_map.max()), abs(block_map.min()), 1.0)
    im = ax.imshow(block_map, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(labelsize=6, colors="#888")
    ax.set_title("Block Δ brightness", color="#ccc", fontsize=7)
    ax.tick_params(colors="#888", labelsize=6)
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    plt.tight_layout(pad=0.3)
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=96, bbox_inches="tight", facecolor="#0f0f0f")
    plt.close(fig)
    buf.seek(0)
    return buf.read()


# ── Main sheet builder ────────────────────────────────────────────────────────

def build_contact_sheet(
    event: PhaseEvent,
    detection: PhaseDetectionResult,
    frame_store: FrameStore,
    output_path: str,
    context_frames: int = 5,
    max_transition_frames: int = 8,
    tile_w: int = 280,
    tile_h: int = 180,
    border_px: int = 5,
    font_size: int = 12,
    stats_strip_h: int = 130,
) -> str:
    border_color = _PHASE_COLORS.get(event.phase_type, (180, 180, 180))
    n_total = len(frame_store.frames)
    fps = frame_store.video_meta.fps

    # Row 0: context before
    before_idxs = list(range(max(0, event.start_frame - context_frames), event.start_frame))

    # Row 1: event frames — equally spaced sample
    ev_range = list(range(event.start_frame, event.end_frame + 1))
    if len(ev_range) <= max_transition_frames:
        trans_idxs = ev_range
    else:
        step = len(ev_range) / max_transition_frames
        trans_idxs = [ev_range[int(i * step)] for i in range(max_transition_frames)]

    # Row 2: context after
    after_idxs = list(range(event.end_frame + 1, min(n_total, event.end_frame + 1 + context_frames)))

    max_cols = max(len(before_idxs), len(trans_idxs), len(after_idxs), 1)
    tbw = tile_w + 2 * border_px
    tbh = tile_h + 2 * border_px
    label_h = 18

    sheet_w = max_cols * tbw
    sheet_h = 3 * (tbh + label_h) + stats_strip_h
    sheet = Image.new("RGB", (sheet_w, sheet_h), COLOR_BG)
    draw  = ImageDraw.Draw(sheet)
    font_sm  = _get_font(font_size - 2)
    font_lbl = _get_font(font_size)

    rows_meta = [
        (before_idxs, (60, 200, 100), "START CONTEXT"),
        (trans_idxs,  border_color,   "TRANSITION"),
        (after_idxs,  (60, 200, 100), "END CONTEXT"),
    ]

    for row_i, (idxs, bcolor, row_label) in enumerate(rows_meta):
        y0 = row_i * (tbh + label_h)
        for col_i in range(max_cols):
            x = col_i * tbw
            if col_i < len(idxs):
                fidx = idxs[col_i]
                tile = _load_tile(frame_store, fidx, tile_w, tile_h)
                tile = _add_border(tile, bcolor, border_px)
                sheet.paste(tile, (x, y0))
                ts = frame_store.get_timestamp_ms(fidx) / 1000
                draw.text((x + border_px + 2, y0 + tbh + 2), f"{ts:.2f}s #{fidx}",
                          font=font_sm, fill=COLOR_TEXT)
            else:
                blank = Image.new("RGB", (tbw, tbh), (40, 40, 40))
                sheet.paste(blank, (x, y0))
        draw.text((2, y0 + tile_h // 2), row_label, font=font_lbl, fill=bcolor)

    # Stats strip
    strip_y = 3 * (tbh + label_h)
    strip = Image.new("RGB", (sheet_w, stats_strip_h), COLOR_STRIP_BG)
    d = ImageDraw.Draw(strip)
    label = event.phase_type.upper().replace("_", " ")
    line1 = (
        f"Phase: {label}  |  "
        f"Frames {event.start_frame}–{event.end_frame}  |  "
        f"{event.start_ms/1000:.2f}s – {event.end_ms/1000:.2f}s  |  "
        f"Duration: {event.duration_ms/1000:.1f}s  |  "
        f"Change score: {event.change_score:.3f}"
    )
    line2 = (
        f"Brightness: {event.mean_brightness_start:.1f} → {event.mean_brightness_end:.1f}  "
        f"(Δ {event.brightness_delta:+.1f})  |  "
        f"Peak slope: {event.peak_slope:.3f} intensity/frame"
    )
    d.text((8,  8), line1, font=font_lbl, fill=(200, 200, 200))
    d.text((8, 28), line2, font=font_lbl, fill=(160, 200, 160) if event.is_brightening else (160, 180, 220))

    # Embed brightness mini-plot
    try:
        plot_png = _brightness_plot_png(
            detection.frame_brightnesses,
            detection.smoothed_brightnesses,
            event, fps,
            width_px=sheet_w - 16,
            height_px=stats_strip_h - 50,
        )
        plot_img = Image.open(io.BytesIO(plot_png)).resize(
            (sheet_w - 16, stats_strip_h - 50), Image.LANCZOS
        )
        strip.paste(plot_img, (8, 48))
    except Exception:
        pass

    sheet.paste(strip, (0, strip_y))
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    sheet.save(output_path, quality=95)
    return output_path


def build_all_contact_sheets(
    detection: PhaseDetectionResult,
    frame_store: FrameStore,
    output_dir: str,
    **kwargs,
) -> list[dict]:
    """
    Build contact sheets for all detected phase events.
    Returns list of dicts: {event, sheet_path}
    """
    os.makedirs(output_dir, exist_ok=True)
    items = []
    for i, event in enumerate(detection.events):
        sheet_path = os.path.join(output_dir, f"phase_event_{i:04d}.jpg")
        build_contact_sheet(event, detection, frame_store, sheet_path, **kwargs)
        items.append({"event": event, "sheet_path": sheet_path})
    return items
