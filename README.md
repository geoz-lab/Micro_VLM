# Pore-Scale Phase-Change Analyser

Automated detection and quantification of **brine dry-out** and **salt precipitation** in pore-scale microscopy videos, using a two-stage pipeline:

1. **Stage 1 — Brightness detector**: Gaussian-smoothed brightness gradient thresholding locates candidate phase-transition intervals without GPU or labels.
2. **Stage 2 — VLM ensemble**: Each candidate is reviewed by up to three vision-language models (Anthropic Claude, OpenAI GPT-4o, local Qwen2.5-VL) running in parallel. Results are combined by confidence-weighted majority vote.
3. **Pixel analysis**: Every frame is compared pixel-by-pixel to the baseline; brightened / darkened area fractions are tracked over time.
4. **Scientific report**: Self-contained HTML report with brightness timeline, spatial heatmaps, area-growth curves, and a comparison section against the published manual segmentation.

Built as a companion tool to:

> **Zhang, G. et al.** "Pore-scale mechanisms of salt precipitation in heterogeneous media under geological carbon storage conditions." *(submitted)*

---

## Demo

Input: `video_input/dry_salt_precipitation.avi` — 65 s · 10 fps · 512 × 377 px  
Pore-scale microscopy of a CO₂–brine–halite system under geological carbon storage conditions.

### Confirmed phase-change events (ensemble run, σ = 2, slope ≥ 0.08)

| # | Time window | Phase | Δ brightness | Confidence | Agreement |
|---|------------|-------|-------------|------------|-----------|
| 1 | 14.4–16.2 s | **Brine dry-out** | +4.2 | 71% | Anthropic ✓ OpenAI ✓ |
| 2 | 16.9–17.2 s | Salt precipitation | −0.8 | 64% | Anthropic ✓ |
| 3 | 18.2–18.5 s | Salt precipitation | −0.6 | 71% | OpenAI ✓ |
| 4 | 33.4–33.7 s | **Brine dry-out** | +1.7 | 71% | Anthropic ✓ |
| 5 | 36.5–38.1 s | **Salt precipitation** | **−3.9** | **81%** | **Both models ✓✓** |
| 6 | 38.6–39.1 s | **Brine dry-out** | +4.2 | 71% | Anthropic ✓ |
| 7 | 45.3–45.5 s | Salt precipitation | −0.4 | 68% | Anthropic ✓ |
| 8 | 49.2–50.4 s | **Brine dry-out** | **+12.3** | **84%** | **Both models ✓✓** |
| 9 | 60.7–61.5 s | **Brine dry-out** | +2.0 | 71% | Anthropic ✓ |

**Pixel-level summary (final frame vs baseline)**

| Metric | Value |
|--------|-------|
| Brine dry-out area | **65.61%** of frame |
| Salt precipitation area | **13.86%** of frame |
| Spatial heterogeneity index H | 0.140 |
| Total candidates submitted to VLM | 52 |
| Confirmed by ensemble | 9 |

Reports are saved to `reports/phase_change/dry_salt_precipitation/`:

| Report | Description |
|--------|-------------|
| `*_phase_report.html` | Interactive event viewer with contact sheets |
| `*_phase_report.json` | Machine-readable full results |
| `*_scientific_report.html` | Structured research report with comparison to Zhang et al. |

---

## Installation

```bash
# 1. Create the conda environment
conda create -n micro_vlm python=3.11 -y
conda activate micro_vlm

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set API keys
cp .env.example .env   # fill in ANTHROPIC_API_KEY and/or OPENAI_API_KEY
```

**`.env.example`**
```
ANTHROPIC_API_KEY=    # backend: anthropic  (recommended — fast, cheap with Haiku)
OPENAI_API_KEY=       # backend: openai     (GPT-4o)
QWEN_MODEL_PATH=      # backend: local      (HF hub ID or local path; GPU required)
```

---

## Quick Start

```bash
conda activate micro_vlm

# Recommended: ensemble of Anthropic + OpenAI
python phase_main.py --ensemble

# Single backend
python phase_main.py --backend anthropic
python phase_main.py --backend openai

# With paper figures embedded in the scientific report comparison section
python phase_main.py --ensemble \
    --paper-seg-fig   data/paper_figures/segmentation.png \
    --paper-quant-fig data/paper_figures/quantitative.png

# Analyse your own video
python phase_main.py --ensemble --video video_input/my_experiment.avi

# Fine-tune detection sensitivity (lower slope = more sensitive)
python phase_main.py --ensemble --sigma 2 --slope 0.05 --min-frames 3
```

### Detection tuning reference

| Flag | Default | Guidance |
|------|---------|----------|
| `--sigma` | 2.0 | Gaussian smoothing window (frames). Increase for slow, gradual transitions. |
| `--slope` | 0.08 | Gradient threshold (intensity/frame). Decrease to catch subtle local events. |
| `--min-frames` | 3 | Minimum event length. Keep at 3 to capture brief pore-throat transitions. |
| `--merge-gap` | 10 | Max gap (frames) to merge adjacent same-type events. |

---

## How It Works

```
video_input/experiment.avi
        │
        ▼  1. Extract frames at native FPS (src/frame_extractor.py)
        │
        ▼  2. Per-frame mean brightness (phase_change/frame_detector.py)
        │
        ▼  3. Gaussian smooth → gradient → threshold
        │       positive slope → brine_dryout candidate
        │       negative slope → salt_precipitation candidate
        │
        ▼  4. Contact sheets: START | TRANSITION | END + brightness plot
        │     (phase_change/contact_sheet.py)
        │
        ▼  5. VLM ensemble — parallel API calls (phase_change/ensemble.py)
        │       Anthropic Claude Haiku ─┐
        │       OpenAI GPT-4o          ─┼─→ confidence-weighted majority vote
        │       Local Qwen2.5-VL       ─┘   (skipped if no GPU)
        │
        ▼  6. Pixel-level analysis (phase_change/pixel_analyzer.py)
        │       brightened / darkened area % per frame
        │       spatial delta heatmap · heterogeneity index H
        │
        ▼  7. Reports (phase_change/report_generator.py + scientific_report.py)
                phase_report.json/html   — event viewer
                scientific_report.html   — research paper format with comparison
```

### Phase signatures

| Phase | Visual cue in greyscale microscopy | Brightness signal |
|-------|-----------------------------------|-------------------|
| Brine dry-out | Grey (brine-filled pores) → bright/white (air) | Sustained ↑ |
| Salt precipitation | Dark patches appearing (halite crystals blocking pores) | Sustained ↓ |
| Mixed | Both simultaneously in different regions | Variable |
| Stable | No significant phase change | Flat |

---

## File Structure

```
Micro_VLM/
├── phase_main.py                    # CLI entry point
├── .env                             # API keys  (git-ignored)
├── .env.example                     # Template
├── requirements.txt
│
├── configs/
│   ├── phase_pipeline_config.yaml   # Detection + VLM + report settings
│   ├── training_config.yaml         # Fine-tuning hyperparameters
│   └── deepspeed_zero3.json         # Multi-GPU ZeRO-3 config
│
├── phase_change/                    # Core analysis module
│   ├── frame_detector.py            # Brightness-gradient phase detection
│   ├── contact_sheet.py             # 3-row contact sheet generator
│   ├── vlm_classifier.py            # Anthropic / OpenAI / local Qwen backends
│   ├── ensemble.py                  # Parallel multi-model combination
│   ├── pixel_analyzer.py            # Pixel-level area & heatmap analysis
│   ├── pipeline.py                  # Pipeline orchestrator
│   ├── report_generator.py          # Standard HTML + JSON report
│   └── scientific_report.py         # Research-grade HTML report
│
├── src/
│   └── frame_extractor.py           # Video → FrameStore (shared utility)
│
├── scripts/
│   ├── fine_tune_qwen.py            # Qwen2.5-VL LoRA fine-tuning
│   └── merge_adapter.py             # Merge LoRA adapter into base model
│
├── video_input/                     # Input experiment videos (.avi / .mp4)
│   └── dry_salt_precipitation.avi   # Demo video
│
├── data/
│   └── paper_figures/               # Optional: paper images for comparison section
│
├── models/                          # Fine-tuned checkpoints
└── reports/                         # Generated reports (git-ignored)
    └── phase_change/
        └── dry_salt_precipitation/
            ├── *_phase_report.html
            ├── *_phase_report.json
            └── *_scientific_report.html
```

---

## Fine-Tuning Qwen2.5-VL on Phase-Change Data

The base Qwen model can classify obvious dry-out and precipitation events. Fine-tuning on your own labelled contact sheets will improve sensitivity to subtle local events (e.g. single-pore nucleation, partial pore-throat blockage).

### 1 — Generate and label contact sheets

Run the pipeline with `--keep-frames` to retain extracted frames and sheets:

```bash
python phase_main.py --ensemble --keep-frames --work-dir ./data/phase_dataset/raw
```

Then manually review and label each contact sheet image. Create JSONL annotation files:

```jsonl
{"image": "path/to/sheet_0001.jpg", "label": "brine_dryout",      "spatial": "upper-left", "reason": "pores whitening progressively"}
{"image": "path/to/sheet_0002.jpg", "label": "salt_precipitation", "spatial": "centre",     "reason": "dark crystal clusters forming"}
{"image": "path/to/sheet_0003.jpg", "label": "stable",             "spatial": "N/A",        "reason": "no visible transition"}
```

Recommended: **≥ 50 examples per class**. Labels: `brine_dryout`, `salt_precipitation`, `mixed`, `stable`.

Place files at:
```
data/phase_dataset/train/annotations.jsonl
data/phase_dataset/val/annotations.jsonl
```

### 2 — Configure hyperparameters

Edit `configs/training_config.yaml` (key settings):

```yaml
model:
  base: "Qwen/Qwen2.5-VL-7B-Instruct"
  output_dir: "./models/qwen_phase_detector"

lora:
  r: 16
  alpha: 32
  target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]

training:
  epochs: 3
  batch_size: 2
  grad_accum: 8
  lr: 2.0e-4
  use_4bit: true    # QLoRA — fits on a single 24 GB GPU
```

### 3 — Run fine-tuning

```bash
conda activate micro_vlm
pip install transformers peft trl datasets accelerate bitsandbytes

# Single GPU (≥ 24 GB VRAM, or use use_4bit: true for 12 GB)
python scripts/fine_tune_qwen.py \
    --train-data data/phase_dataset/train/annotations.jsonl \
    --val-data   data/phase_dataset/val/annotations.jsonl \
    --config     configs/training_config.yaml

# Multi-GPU with DeepSpeed ZeRO-3
deepspeed --num_gpus 4 scripts/fine_tune_qwen.py \
    --train-data data/phase_dataset/train/annotations.jsonl \
    --val-data   data/phase_dataset/val/annotations.jsonl \
    --config     configs/training_config.yaml \
    --deepspeed  configs/deepspeed_zero3.json
```

Training artifacts are saved to `models/qwen_phase_detector/`.

### 4 — Merge adapter and switch to fine-tuned model

```bash
# Merge LoRA weights into the base model weights
python scripts/merge_adapter.py \
    --adapter  ./models/qwen_phase_detector \
    --output   ./models/qwen_phase_merged

# Option A: set in .env
echo "QWEN_MODEL_PATH=./models/qwen_phase_merged" >> .env

# Option B: set in config
# configs/phase_pipeline_config.yaml → use_finetuned: true
```

Then run:

```bash
python phase_main.py --backend local    # uses QWEN_MODEL_PATH from .env
```

---

## Citation

If you use this tool in your research, please cite:

```bibtex
@article{zhang2024pore,
  title   = {Pore-scale mechanisms of salt precipitation in heterogeneous media
             under geological carbon storage conditions},
  author  = {Zhang, G. and others},
  journal = {Journal of Geophysical Research: Solid Earth},
  year    = {2024},
  note    = {submitted}
}
```

---

## Requirements

| Category | Packages |
|----------|----------|
| Core (always) | `opencv-python`, `Pillow`, `numpy`, `scipy`, `matplotlib`, `pyyaml`, `rich`, `tqdm`, `python-dotenv` |
| API VLM | `anthropic`, `openai` |
| Local Qwen (GPU) | `torch`, `torchvision`, `transformers`, `accelerate`, `bitsandbytes`, `qwen-vl-utils` |
| Fine-tuning | `peft`, `trl`, `datasets` |
| Optional speedup | `flash-attn` (`pip install flash-attn --no-build-isolation`) |

Full pinned versions: see `requirements.txt`.
