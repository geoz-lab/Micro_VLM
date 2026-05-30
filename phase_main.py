#!/usr/bin/env python3
"""
Phase-change detection pipeline entry point.

Examples:
    # Ensemble (Anthropic + OpenAI + local Qwen) — recommended:
    python phase_main.py --ensemble

    # Single backend:
    python phase_main.py --backend anthropic

    # With paper figures for comparison section:
    python phase_main.py --ensemble \\
        --paper-seg-fig  data/paper_figures/segmentation.png \\
        --paper-quant-fig data/paper_figures/quantitative.png

    # Tune detection sensitivity:
    python phase_main.py --ensemble --sigma 2 --slope 0.1 --min-frames 3
"""

import argparse
import os
import sys

from dotenv import load_dotenv
load_dotenv()

from phase_change.pipeline import load_config, run_phase_pipeline


def parse_args():
    p = argparse.ArgumentParser(
        description="Pore-scale phase-change analysis (brine dry-out & salt precipitation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video", "-v",
                   default="video_input/dry_salt_precipitation.avi",
                   help="Input video path.")
    p.add_argument("--config", "-c",
                   default="configs/phase_pipeline_config.yaml")
    p.add_argument("--ensemble", action="store_true",
                   help="Run all three VLM backends and ensemble their outputs.")
    p.add_argument("--backend", "-b",
                   choices=["anthropic", "openai", "local"], default=None,
                   help="Single-backend mode (ignored when --ensemble is set).")
    # Detection tuning
    p.add_argument("--sigma",     type=float, default=None, help="Gaussian smoothing sigma.")
    p.add_argument("--slope",     type=float, default=None, help="Slope threshold (intensity/frame).")
    p.add_argument("--min-frames",type=int,   default=None, help="Minimum event duration (frames).")
    p.add_argument("--merge-gap", type=int,   default=None, help="Gap in frames to merge events.")
    # I/O
    p.add_argument("--fps",       type=float, default=None, help="Target extraction FPS (None = native).")
    p.add_argument("--output-dir","-o",       default=None, help="Report output directory.")
    p.add_argument("--work-dir",              default=None, help="Intermediate files directory.")
    p.add_argument("--keep-frames", action="store_true")
    p.add_argument("--format",
                   choices=["html", "json", "html,json"], default=None)
    # Paper figure comparison
    p.add_argument("--paper-seg-fig",
                   default=None,
                   metavar="PATH",
                   help="Path to your paper's pore-scale segmentation figure image "
                        "(PNG/JPG) for embedding in the comparison section.")
    p.add_argument("--paper-quant-fig",
                   default=None,
                   metavar="PATH",
                   help="Path to your paper's quantitative area chart image.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg  = load_config(args.config)

    # Apply CLI overrides
    if args.backend and not args.ensemble:
        cfg["classifier"]["backend"] = args.backend
    if args.sigma      is not None: cfg["detection"]["smoothing_sigma"]  = args.sigma
    if args.slope      is not None: cfg["detection"]["slope_threshold"]   = args.slope
    if args.min_frames is not None: cfg["detection"]["min_event_frames"]  = args.min_frames
    if args.merge_gap  is not None: cfg["detection"]["merge_gap_frames"]  = args.merge_gap
    if args.fps        is not None: cfg["video"]["target_fps"]            = args.fps
    if args.output_dir             : cfg["report"]["output_dir"]          = args.output_dir
    if args.format                 : cfg["report"]["format"]              = args.format

    result = run_phase_pipeline(
        video_path=args.video,
        config=cfg,
        work_dir=args.work_dir,
        keep_frames=args.keep_frames,
        ensemble=args.ensemble,
        paper_seg_fig=args.paper_seg_fig,
        paper_quant_fig=args.paper_quant_fig,
    )

    n = len(result["events"])
    confirmed = sum(1 for vo in result["vlm_outputs"]
                    if getattr(vo, "phase_type", "stable") != "stable")
    print(f"\nDone. {n} candidate(s), {confirmed} confirmed by VLM.")
    for fmt, path in result["report_paths"].items():
        print(f"  {fmt.upper()}: {path}")


if __name__ == "__main__":
    main()
