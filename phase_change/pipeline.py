"""
Phase-change analysis pipeline orchestrator.

Modes:
  single   — one VLM backend (config["classifier"]["backend"])
  ensemble — Anthropic + OpenAI + local Qwen in parallel (--ensemble flag)

Steps:
  1. Extract frames
  2. Compute per-frame brightness
  3. Detect phase-change events (brightness slope threshold)
  4. Build contact sheets
  5. VLM classify (single or ensemble)
  6. Pixel-level area analysis
  7. Scientific HTML report + standard JSON/HTML report
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional

import yaml
from rich.console import Console
from rich.table import Table

from phase_change.contact_sheet import build_all_contact_sheets
from phase_change.ensemble import EnsembleClassifier
from phase_change.frame_detector import compute_frame_brightnesses, run_phase_detection
from phase_change.pixel_analyzer import analyze_event_pixels, compute_area_time_series
from phase_change.report_generator import generate_report
from phase_change.scientific_report import generate_scientific_report
from phase_change.timestamp_reader import all_frame_hours
from phase_change.vlm_classifier import create_classifier
from src.frame_extractor import extract_frames

console = Console()

_DEFAULT_CONFIG = "configs/phase_pipeline_config.yaml"


def load_config(path: str = _DEFAULT_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_phase_pipeline(
    video_path: str,
    config: Optional[dict] = None,
    config_path: str = _DEFAULT_CONFIG,
    work_dir: Optional[str] = None,
    keep_frames: bool = False,
    ensemble: bool = False,
) -> dict:
    cfg = config or load_config(config_path)

    video_path = str(Path(video_path).resolve())
    video_name = Path(video_path).stem
    auto_work  = work_dir is None
    if auto_work:
        work_dir = tempfile.mkdtemp(prefix=f"phase_{video_name}_")

    frames_dir = os.path.join(work_dir, "frames")
    sheets_dir = os.path.join(work_dir, "sheets")
    report_dir = os.path.join(cfg["report"]["output_dir"], video_name)

    mode_tag = "ensemble (Anthropic + OpenAI + local Qwen)" if ensemble else cfg["classifier"]["backend"]
    console.rule(f"[bold blue]Phase-Change Analysis: {video_name}  [{mode_tag}]")

    # ── 1. Extract frames ────────────────────────────────────────────────────
    console.print("[1/7] Extracting frames…")
    vcfg = cfg["video"]
    frame_store = extract_frames(
        video_path=video_path,
        output_dir=frames_dir,
        target_fps=vcfg.get("target_fps"),
        save_frames=True,
        frame_quality=vcfg.get("frame_quality", 90),
    )
    fps = frame_store.video_meta.fps
    console.print(f"      {len(frame_store.frames)} frames @ {fps:.1f} fps  "
                  f"({frame_store.video_meta.duration_ms/1000:.1f}s)")

    # ── 2. Brightness signal ─────────────────────────────────────────────────
    console.print("[2/7] Computing per-frame brightness…")
    brightnesses = compute_frame_brightnesses(frame_store)

    # ── 3. Phase detection ───────────────────────────────────────────────────
    console.print("[3/7] Detecting phase-change events…")
    dcfg = cfg["detection"]
    detection = run_phase_detection(
        frame_store,
        brightnesses=brightnesses,
        smoothing_sigma=dcfg["smoothing_sigma"],
        slope_threshold=dcfg["slope_threshold"],
        min_event_frames=dcfg["min_event_frames"],
        max_event_frames=dcfg["max_event_frames"],
        merge_gap_frames=dcfg["merge_gap_frames"],
        block_grid_rows=dcfg["block_grid_rows"],
        block_grid_cols=dcfg["block_grid_cols"],
    )
    console.print(f"      {len(detection.events)} candidate event(s) detected.")

    # ── 4. Contact sheets ────────────────────────────────────────────────────
    sheet_items = []
    if detection.events:
        console.print("[4/7] Building contact sheets…")
        cscfg = cfg["contact_sheet"]
        sheet_items = build_all_contact_sheets(
            detection=detection,
            frame_store=frame_store,
            output_dir=sheets_dir,
            context_frames=cscfg["context_frames"],
            max_transition_frames=cscfg["max_transition_frames"],
            tile_w=cscfg["tile_width"],
            tile_h=cscfg["tile_height"],
            border_px=cscfg["border_px"],
            font_size=cscfg["font_size"],
            stats_strip_h=cscfg["stats_strip_height"],
        )
        console.print(f"      {len(sheet_items)} contact sheet(s) saved.")
    else:
        console.print("[4/7] No events — skipping contact sheets.")

    # ── 5. VLM classification ─────────────────────────────────────────────────
    vlm_outputs = []
    backends_used = []
    if detection.events:
        if ensemble:
            console.print("[5/7] Running ensemble VLM (Anthropic + OpenAI + local Qwen)…")
            clf = EnsembleClassifier(cfg["classifier"])
            backends_used = clf.active_backends
        else:
            backend = cfg["classifier"]["backend"]
            console.print(f"[5/7] Running VLM classifier (backend: {backend})…")
            clf = create_classifier(backend, cfg["classifier"])
            backends_used = [backend]

        classify_inputs = [
            {"sheet_path": item["sheet_path"], "event": item["event"]}
            for item in sheet_items
        ]
        vlm_outputs = clf.classify_batch(classify_inputs)
        console.print(f"      Classification complete ({', '.join(backends_used)}).")

    # ── 6. Pixel-level area analysis ─────────────────────────────────────────
    console.print("[6/7] Running pixel-level area analysis…")
    physical_times_h = all_frame_hours(len(frame_store.frames))
    area_ts = compute_area_time_series(
        frame_store, subsample=1, show_progress=True,
        physical_times_h=physical_times_h,
    )
    pixel_stats_all = analyze_event_pixels(
        frame_store,
        start_frame=0,
        end_frame=len(frame_store.frames) - 1,
        reference_frame=0,
    )
    console.print(f"      Dry-out area: {pixel_stats_all.dryout_area_pct:.2f}%  "
                  f"| Precip area: {pixel_stats_all.precip_area_pct:.2f}%  "
                  f"| Heterogeneity H={pixel_stats_all.heterogeneity_index:.3f}")

    # ── 7. Reports ────────────────────────────────────────────────────────────
    console.print("[7/7] Generating reports…")

    # Standard JSON + HTML report
    report_paths = generate_report(
        video_meta=frame_store.video_meta,
        detection=detection,
        vlm_outputs=vlm_outputs,
        sheet_items=sheet_items,
        output_dir=report_dir,
        vlm_backend=", ".join(backends_used) if backends_used else "none",
        formats=_parse_formats(cfg),
    )

    # Auto-detect paper figures from data/paper_figures/
    _pf = "data/paper_figures"
    sci_path = generate_scientific_report(
        video_meta=frame_store.video_meta,
        frame_store=frame_store,
        detection=detection,
        events=detection.events,
        vlm_outputs=vlm_outputs,
        sheet_items=sheet_items,
        pixel_stats_all=pixel_stats_all,
        area_ts=area_ts,
        output_dir=report_dir,
        backends_used=backends_used,
        paper_initial_bytes=_read_bytes(os.path.join(_pf, "initial_state.tif")),
        paper_final_bytes=_read_bytes(os.path.join(_pf, "final_state.tif")),
        paper_stat_bytes=_read_bytes(os.path.join(_pf, "statitical_analysis.png")),
    )
    report_paths["scientific"] = sci_path

    if vlm_outputs:
        _print_summary(detection.events, vlm_outputs)

    for fmt, path in report_paths.items():
        console.print(f"[bold]Report ({fmt}):[/bold] {path}")

    _cleanup(work_dir, frames_dir, keep_frames, auto_work)

    return {
        "report_paths": report_paths,
        "events": detection.events,
        "vlm_outputs": vlm_outputs,
        "detection": detection,
        "pixel_stats": pixel_stats_all,
        "area_ts": area_ts,
        "video_meta": frame_store.video_meta,
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _read_bytes(path: Optional[str]) -> Optional[bytes]:
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    return None


def _parse_formats(cfg: dict) -> tuple:
    fmt = cfg["report"]["format"]
    return tuple(fmt.split(",")) if isinstance(fmt, str) else (fmt,)


def _print_summary(events, vlm_outputs):
    table = Table(title="Phase-Change Summary", show_header=True, header_style="bold magenta")
    table.add_column("#", width=4, style="dim")
    table.add_column("Start", width=9)
    table.add_column("End", width=9)
    table.add_column("Dur (s)", width=8)
    table.add_column("Detector", width=20)
    table.add_column("VLM label", width=20)
    table.add_column("Conf.", width=8)
    table.add_column("Agree.", width=8)
    table.add_column("Δ bright.", width=10)

    color_map = {"brine_dryout": "yellow", "salt_precipitation": "blue",
                 "mixed": "magenta", "stable": "green"}
    for i, (ev, vo) in enumerate(zip(events, vlm_outputs)):
        col   = color_map.get(vo.phase_type, "white")
        agree = getattr(vo, "agreement", 1.0)
        table.add_row(
            str(i + 1),
            f"{ev.start_ms/1000:.1f}s",
            f"{ev.end_ms/1000:.1f}s",
            f"{ev.duration_ms/1000:.1f}",
            ev.phase_type,
            f"[{col}]{vo.phase_type}[/{col}]",
            f"{vo.confidence:.0%}",
            f"{agree:.0%}",
            f"{ev.brightness_delta:+.1f}",
        )
    console.print(table)


def _cleanup(work_dir, frames_dir, keep_frames, auto_work):
    if not keep_frames and os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    if auto_work and os.path.exists(work_dir) and not os.listdir(work_dir):
        shutil.rmtree(work_dir)
