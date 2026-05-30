"""
Report generation for phase-change analysis.

Outputs:
  <video_name>_phase_report.json  — full machine-readable results
  <video_name>_phase_report.html  — visual report with timeline and contact sheets
"""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from phase_change.frame_detector import PhaseDetectionResult, PhaseEvent
from phase_change.vlm_classifier import PhaseClassifierOutput
from src.frame_extractor import VideoMeta


# Phase → colour for plots
_PHASE_PLOT_COLORS = {
    "brine_dryout":       "#ffc800",
    "salt_precipitation": "#4682b4",
    "mixed":              "#a020f0",
    "stable":             "#3cb371",
}

# ── Helpers ──────────────────────────────────────────────────────────────────

def _img_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _ms_to_ts(ms: float) -> str:
    s = ms / 1000
    m = int(s // 60)
    return f"{m:02d}:{s % 60:06.3f}"


# ── Timeline plot ─────────────────────────────────────────────────────────────

def _build_timeline(
    video_meta: VideoMeta,
    detection: PhaseDetectionResult,
    vlm_outputs: list[PhaseClassifierOutput],
    output_path: str,
):
    fps = video_meta.fps
    times = [i / fps for i in range(len(detection.frame_brightnesses))]

    fig, axes = plt.subplots(2, 1, figsize=(16, 5), facecolor="#1a1a1a", sharex=True)
    fig.subplots_adjust(hspace=0.05)

    # Top: brightness + smoothed
    ax1 = axes[0]
    ax1.set_facecolor("#1a1a1a")
    ax1.plot(times, detection.frame_brightnesses, color="#4a90d9", linewidth=0.6, alpha=0.5, label="raw")
    ax1.plot(times, detection.smoothed_brightnesses, color="#e0e060", linewidth=1.2, label="smoothed")
    ax1.set_ylabel("Mean brightness", color="#aaa", fontsize=9)
    ax1.set_ylim(0, 255)

    # Bottom: slope signal
    ax2 = axes[1]
    ax2.set_facecolor("#1a1a1a")
    ax2.plot(times, detection.brightness_slopes, color="#ff8c69", linewidth=0.8, label="gradient")
    ax2.axhline(0, color="#555", linewidth=0.7)
    ax2.set_ylabel("Brightness slope", color="#aaa", fontsize=9)
    ax2.set_xlabel("Time (s)", color="#aaa", fontsize=9)

    legend_handles = []
    for ev, vlm in zip(detection.events, vlm_outputs):
        t0, t1 = ev.start_ms / 1000, ev.end_ms / 1000
        # Use VLM phase_type if available, else detector
        label = vlm.phase_type if vlm else ev.phase_type
        col = _PHASE_PLOT_COLORS.get(label, "#aaa")
        ax1.axvspan(t0, t1, alpha=0.22, color=col)
        ax2.axvspan(t0, t1, alpha=0.22, color=col)
        ax1.axvline(t0, color=col, linewidth=0.8, linestyle="--")
        ax1.axvline(t1, color=col, linewidth=0.8, linestyle="--")

    for ax in axes:
        ax.tick_params(colors="#888", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#555")

    # Legend
    for phase, col in _PHASE_PLOT_COLORS.items():
        legend_handles.append(mpatches.Patch(color=col, alpha=0.6, label=phase.replace("_", " ")))
    ax1.legend(handles=legend_handles, facecolor="#333", labelcolor="#ccc", fontsize=8, loc="upper right")
    ax1.set_title("Phase Change Timeline", color="#ddd", pad=6, fontsize=11)

    plt.savefig(output_path, dpi=120, bbox_inches="tight", facecolor="#1a1a1a")
    plt.close()


# ── HTML templates ────────────────────────────────────────────────────────────

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Phase Change Report — {video_name}</title>
<style>
  body {{ background:#111827; color:#e5e7eb; font-family:'Segoe UI',sans-serif; margin:0; padding:20px; }}
  h1   {{ color:#a78bfa; border-bottom:1px solid #374151; padding-bottom:8px; }}
  h2   {{ color:#60a5fa; margin-top:28px; }}
  .meta {{ background:#1f2937; border-radius:8px; padding:14px; margin-bottom:18px; }}
  .meta table {{ border-collapse:collapse; width:100%; }}
  .meta td {{ padding:4px 12px; }}
  .meta td:first-child {{ color:#9ca3af; width:200px; }}
  .summary {{ display:flex; gap:16px; margin-bottom:22px; flex-wrap:wrap; }}
  .stat {{ background:#1f2937; border-radius:8px; padding:14px 18px; flex:1; min-width:120px; text-align:center; }}
  .stat .val {{ font-size:2em; font-weight:bold; }}
  .dryout {{ color:#ffc800; }}
  .precip {{ color:#4682b4; }}
  .mixed  {{ color:#c084fc; }}
  .stable {{ color:#4ade80; }}
  .timeline img {{ width:100%; border-radius:8px; margin:12px 0; }}
  .event {{ background:#1f2937; border-radius:10px; padding:16px; margin-bottom:22px; border-left:5px solid #6b7280; }}
  .event.brine_dryout       {{ border-left-color:#ffc800; }}
  .event.salt_precipitation  {{ border-left-color:#4682b4; }}
  .event.mixed               {{ border-left-color:#c084fc; }}
  .event.stable              {{ border-left-color:#4ade80; }}
  .event h3 {{ margin:0 0 8px; font-size:1.1em; }}
  .pills {{ display:flex; gap:8px; flex-wrap:wrap; margin:8px 0; }}
  .pill {{ background:#374151; border-radius:20px; padding:3px 12px; font-size:0.82em; }}
  .pill.highlight {{ background:#312e81; }}
  .reason {{ font-style:italic; color:#9ca3af; margin:6px 0; }}
  .spatial {{ color:#93c5fd; margin:4px 0; font-size:0.9em; }}
  .sheet img {{ width:100%; border-radius:6px; margin-top:10px; }}
</style>
</head>
<body>
<h1>Phase Change Analysis Report</h1>
<div class="meta">
  <table>
    <tr><td>Video</td><td>{video_name}</td></tr>
    <tr><td>Duration</td><td>{duration}</td></tr>
    <tr><td>FPS</td><td>{fps}</td></tr>
    <tr><td>Resolution</td><td>{resolution}</td></tr>
    <tr><td>VLM backend</td><td>{vlm_backend}</td></tr>
    <tr><td>Generated</td><td>{generated_at}</td></tr>
  </table>
</div>
<div class="summary">
  <div class="stat"><div class="val">{n_events}</div>Events detected</div>
  <div class="stat dryout"><div class="val dryout">{n_dryout}</div>Brine dry-out</div>
  <div class="stat precip"><div class="val precip">{n_precip}</div>Salt precipitation</div>
  <div class="stat mixed"><div class="val mixed">{n_mixed}</div>Mixed</div>
</div>
<h2>Brightness Timeline</h2>
<div class="timeline"><img src="data:image/png;base64,{timeline_b64}" /></div>
<h2>Detected Events</h2>
{events_html}
</body>
</html>"""

_EVENT_TEMPLATE = """\
<div class="event {css_class}">
  <h3>Event {idx}: <span class="{css_class}">{phase_display}</span>
    <small style="font-weight:normal;color:#9ca3af;">
      {t_start} – {t_end} &nbsp;({duration_s:.1f}s, {n_frames} frames)
    </small>
  </h3>
  <div class="pills">
    <span class="pill highlight">Confidence: {confidence:.0%}</span>
    <span class="pill">Completeness: {completeness:.0f}%</span>
    <span class="pill">Brightness Δ: {delta:+.1f}</span>
    <span class="pill">Change score: {change_score:.3f}</span>
  </div>
  <p class="spatial">&#x1f4cd; {spatial}</p>
  <p class="reason">{reason}</p>
  <div class="sheet"><img src="data:image/jpeg;base64,{sheet_b64}" /></div>
</div>"""


# ── Main function ─────────────────────────────────────────────────────────────

def generate_report(
    video_meta: VideoMeta,
    detection: PhaseDetectionResult,
    vlm_outputs: list[PhaseClassifierOutput],
    sheet_items: list[dict],
    output_dir: str,
    vlm_backend: str = "anthropic",
    formats: tuple = ("json", "html"),
) -> dict[str, str]:
    os.makedirs(output_dir, exist_ok=True)
    video_name  = Path(video_meta.video_path).stem
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = {}

    events = detection.events
    vlm = vlm_outputs  # may be shorter if some events had no VLM call

    # ── JSON ──────────────────────────────────────────────────────────────────
    if "json" in formats:
        payload = {
            "video": {
                "path": video_meta.video_path,
                "fps": video_meta.fps,
                "duration_ms": video_meta.duration_ms,
                "width": video_meta.width,
                "height": video_meta.height,
            },
            "summary": {
                "total_events": len(events),
                "n_brine_dryout": sum(1 for o in vlm if o.phase_type == "brine_dryout"),
                "n_salt_precipitation": sum(1 for o in vlm if o.phase_type == "salt_precipitation"),
                "n_mixed": sum(1 for o in vlm if o.phase_type == "mixed"),
                "vlm_backend": vlm_backend,
                "generated_at": generated_at,
            },
            "events": [
                {
                    "idx": i,
                    "detector_phase_type": ev.phase_type,
                    "vlm_phase_type": vlm[i].phase_type if i < len(vlm) else None,
                    "confidence": vlm[i].confidence if i < len(vlm) else None,
                    "spatial_description": vlm[i].spatial_description if i < len(vlm) else None,
                    "completeness_pct": vlm[i].completeness_pct if i < len(vlm) else None,
                    "reason": vlm[i].reason if i < len(vlm) else None,
                    "start_frame": ev.start_frame,
                    "end_frame": ev.end_frame,
                    "start_ms": ev.start_ms,
                    "end_ms": ev.end_ms,
                    "duration_ms": ev.duration_ms,
                    "brightness_delta": ev.brightness_delta,
                    "change_score": ev.change_score,
                    "sheet_path": sheet_items[i]["sheet_path"] if i < len(sheet_items) else None,
                }
                for i, ev in enumerate(events)
            ],
        }
        json_path = os.path.join(output_dir, f"{video_name}_phase_report.json")
        with open(json_path, "w") as f:
            json.dump(payload, f, indent=2)
        out["json"] = json_path

    # ── HTML ──────────────────────────────────────────────────────────────────
    if "html" in formats:
        timeline_path = os.path.join(output_dir, f"{video_name}_phase_timeline.png")
        _build_timeline(video_meta, detection, vlm, timeline_path)
        timeline_b64 = _img_b64(timeline_path)

        events_html_parts = []
        for i, ev in enumerate(events):
            vo = vlm[i] if i < len(vlm) else None
            phase = vo.phase_type if vo else ev.phase_type
            css_map = {
                "brine_dryout": "brine_dryout",
                "salt_precipitation": "salt_precipitation",
                "mixed": "mixed",
                "stable": "stable",
            }
            css_class = css_map.get(phase, "stable")
            phase_display = phase.replace("_", " ").title()
            sheet_b64 = ""
            if i < len(sheet_items) and os.path.exists(sheet_items[i]["sheet_path"]):
                sheet_b64 = _img_b64(sheet_items[i]["sheet_path"])

            events_html_parts.append(_EVENT_TEMPLATE.format(
                idx=i + 1,
                css_class=css_class,
                phase_display=phase_display,
                t_start=_ms_to_ts(ev.start_ms),
                t_end=_ms_to_ts(ev.end_ms),
                duration_s=ev.duration_ms / 1000,
                n_frames=ev.num_frames,
                confidence=vo.confidence if vo else 0.0,
                completeness=vo.completeness_pct if vo else 0.0,
                delta=ev.brightness_delta,
                change_score=ev.change_score,
                spatial=vo.spatial_description if vo else "—",
                reason=vo.reason if vo else "—",
                sheet_b64=sheet_b64,
            ))

        n_dryout = sum(1 for o in vlm if o.phase_type == "brine_dryout")
        n_precip  = sum(1 for o in vlm if o.phase_type == "salt_precipitation")
        n_mixed   = sum(1 for o in vlm if o.phase_type == "mixed")

        html = _HTML_TEMPLATE.format(
            video_name=video_name,
            duration=_ms_to_ts(video_meta.duration_ms),
            fps=f"{video_meta.fps:.2f}",
            resolution=f"{video_meta.width}×{video_meta.height}",
            vlm_backend=vlm_backend,
            generated_at=generated_at,
            n_events=len(events),
            n_dryout=n_dryout,
            n_precip=n_precip,
            n_mixed=n_mixed,
            timeline_b64=timeline_b64,
            events_html="\n".join(events_html_parts) or "<p>No phase-change events detected.</p>",
        )
        html_path = os.path.join(output_dir, f"{video_name}_phase_report.html")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)
        out["html"] = html_path

    return out
