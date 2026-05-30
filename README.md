# Pore-Scale Phase-Change Analyser

Automated detection and quantification of **brine dry-out** and **salt precipitation** in pore-scale microscopy videos. Built as a companion analysis tool to:

> Zhang, Ge, et al. "Pore-scale mechanisms of salt precipitation in heterogeneous media under geological carbon storage conditions." *Lab on a Chip* **25**.19 (2025): 4957–4971.

---

## How It Works

A two-stage pipeline requires no GPU and no pre-labelled data to get started:

1. **Brightness detector** — Gaussian-smoothed brightness gradient thresholding flags candidate phase-transition intervals directly from pixel intensity.
2. **VLM ensemble** — Anthropic Claude + OpenAI GPT-4o (+ optional local Qwen2.5-VL) review each candidate in parallel and vote on the classification.
3. **Pixel analysis** — every frame is compared to the baseline; brightened / darkened area fractions are tracked over time.
4. **Scientific report** — self-contained HTML with brightness timeline, spatial heatmaps, accumulation curves, and a comparison section against the published manual segmentation.

| Phase | Visual cue | Brightness signal |
|-------|-----------|------------------|
| Brine dry-out | Grey pores → bright/white (air fills pores) | Sustained ↑ |
| Salt precipitation | Dark patches appearing (halite crystals) | Sustained ↓ |
| Mixed | Both occurring simultaneously in different pore locations | Variable |

> **Note:** Within a single video frame, brine dry-out and salt precipitation can occur concurrently at different spatial locations. The pipeline detects both the global brightness trend (Stage 1) and the spatial distribution per block (Stage 2 VLM), capturing co-occurring phase transitions as a `mixed` classification.

---

## Demo

**Input:** `video_input/dry_salt_precipitation.avi` — 65 s · 10 fps · 512 × 377 px

### Brightness trajectory

![Brightness timeline](assets/demo_timeline.png)

### Spatial phase map (final frame vs. baseline)

![Spatial heatmap](assets/demo_spatial.png)

*Red = brightened (brine dry-out). Blue = darkened (salt precipitation).*

### Accumulation curves vs. published manual segmentation

![Accumulation curves](assets/demo_accumulation.png)

*(A) Zhang et al. manual segmentation — dry-out and salt areas (mm²) in high- and low-perm zones.
(B) This study — automated pixel-area accumulation (% of frame).
(C) Normalised shape comparison — both datasets show the same sigmoidal growth pattern consistent with capillary-dominated invasion.*

The scientific report also embeds a direct spatial comparison between the paper's initial/final segmented states (`data/paper_figures/initial_state.tif`, `final_state.tif`) and the pipeline's spatial brightness delta map, plus a side-by-side of the published area chart (`statitical_analysis.png`) against the automated accumulation curves.

### Confirmed events (ensemble, σ = 2, slope ≥ 0.08)

| Time | Phase | Δ brightness | Confidence | Agreement |
|------|-------|-------------|------------|-----------|
| 14.4–16.2 s | **Brine dry-out** | +4.2 | 71% | Both ✓✓ |
| 16.9–17.2 s | Salt precipitation | −0.8 | 64% | Anthropic ✓ |
| 18.2–18.5 s | Salt precipitation | −0.6 | 71% | OpenAI ✓ |
| 33.4–33.7 s | **Brine dry-out** | +1.7 | 71% | Anthropic ✓ |
| 36.5–38.1 s | **Salt precipitation** | **−3.9** | **81%** | **Both ✓✓** |
| 38.6–39.1 s | **Brine dry-out** | +4.2 | 71% | Anthropic ✓ |
| 45.3–45.5 s | Salt precipitation | −0.4 | 68% | Anthropic ✓ |
| 49.2–50.4 s | **Brine dry-out** | **+12.3** | **84%** | **Both ✓✓** |
| 60.7–61.5 s | **Brine dry-out** | +2.0 | 71% | Anthropic ✓ |

**Pixel summary:** 65.6% dry-out area · 13.9% precipitation area · heterogeneity H = 0.140

---

## Installation

```bash
conda create -n micro_vlm python=3.11 -y
conda activate micro_vlm
pip install -r requirements.txt
cp .env.example .env        # add your API keys
```

`.env`:
```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
QWEN_MODEL_PATH=            # local path or HF hub ID (GPU required)
```

---

## Usage

```bash
# Ensemble — recommended
python phase_main.py --ensemble

# Single backend
python phase_main.py --backend anthropic
python phase_main.py --backend openai

# Your own video
python phase_main.py --ensemble --video video_input/my_experiment.avi

# Tune sensitivity (lower slope = more events detected)
python phase_main.py --ensemble --sigma 2 --slope 0.05 --min-frames 3
```

| Flag | Default | Effect |
|------|---------|--------|
| `--sigma` | 2.0 | Gaussian smoothing (frames) |
| `--slope` | 0.08 | Gradient threshold (intensity/frame) |
| `--min-frames` | 3 | Minimum event duration |
| `--merge-gap` | 10 | Gap (frames) to merge adjacent events |

---

## Fine-Tuning on Your Own Data

Fine-tuning Qwen2.5-VL improves sensitivity to subtle local events (e.g. single-pore nucleation).

**1. Label contact sheets** — run the pipeline with `--keep-frames`, then annotate:

```jsonl
{"image": "sheet_0001.jpg", "label": "brine_dryout",      "reason": "pores whitening"}
{"image": "sheet_0002.jpg", "label": "salt_precipitation", "reason": "dark clusters forming"}
{"image": "sheet_0003.jpg", "label": "stable",             "reason": "no visible transition"}
```

Place at `data/phase_dataset/train/annotations.jsonl` and `.../val/annotations.jsonl`.
Recommended ≥ 50 examples per class (`brine_dryout` / `salt_precipitation` / `mixed` / `stable`).

**2. Train** (single GPU, QLoRA):
```bash
python scripts/fine_tune_qwen.py \
    --train-data data/phase_dataset/train/annotations.jsonl \
    --val-data   data/phase_dataset/val/annotations.jsonl \
    --config     configs/training_config.yaml
```

Multi-GPU with DeepSpeed ZeRO-3:
```bash
deepspeed --num_gpus 4 scripts/fine_tune_qwen.py \
    --train-data data/phase_dataset/train/annotations.jsonl \
    --val-data   data/phase_dataset/val/annotations.jsonl \
    --config     configs/training_config.yaml \
    --deepspeed  configs/deepspeed_zero3.json
```

**3. Merge and use:**
```bash
python scripts/merge_adapter.py \
    --adapter ./models/qwen_phase_detector \
    --output  ./models/qwen_phase_merged
# then set QWEN_MODEL_PATH=./models/qwen_phase_merged in .env
python phase_main.py --backend local
```

---

## Citation

```bibtex
@article{zhang2025pore,
  title   = {Pore-scale mechanisms of salt precipitation in heterogeneous media
             under geological carbon storage conditions},
  author  = {Zhang, Ge and others},
  journal = {Lab on a Chip},
  volume  = {25},
  number  = {19},
  pages   = {4957--4971},
  year    = {2025},
  publisher = {Royal Society of Chemistry}
}
```
