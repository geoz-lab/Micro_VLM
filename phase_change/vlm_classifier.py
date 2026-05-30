"""
VLM classifier for phase-change events.

Two backends — select via config:
  "anthropic"  →  Anthropic Claude API (default; requires ANTHROPIC_API_KEY)
  "openai"     →  OpenAI GPT-4o vision (requires OPENAI_API_KEY)
  "local"      →  Local Qwen2.5-VL-7B-Instruct (no API key; GPU required)

Each backend accepts a contact-sheet image + event statistics and returns a
PhaseClassifierOutput with:
  phase_type          — confirmed label (may differ from detector's initial call)
  confidence          — 0.0–1.0
  spatial_description — where in the frame the change is happening
  completeness_pct    — 0–100 estimated % of transition already completed
  reason              — one-sentence explanation
"""

from __future__ import annotations

import base64
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from phase_change.frame_detector import PhaseEvent

# ── Output dataclass ─────────────────────────────────────────────────────────

@dataclass
class PhaseClassifierOutput:
    phase_type: str           # "brine_dryout" | "salt_precipitation" | "mixed" | "stable"
    confidence: float         # 0.0–1.0
    spatial_description: str  # qualitative location of active change
    completeness_pct: float   # 0–100
    reason: str
    raw_response: str


# ── Prompts ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert in porous-media flow and phase-change analysis. \
You examine microscopy video frames from brine evaporation and salt precipitation \
experiments in porous rock or sand cores.

Two main phase transitions:
1. BRINE DRY-OUT  (brine_dryout): Brine evaporates, pores fill with air.
   Visual cue: regions transition from GREY (brine-filled) to BRIGHT WHITE \
(air-filled). Progressive brightening over many frames.

2. SALT PRECIPITATION  (salt_precipitation): Salt supersaturates and crystallises.
   Visual cue: DARK spots or patches emerge in previously lighter regions. \
Often localised — only some pores are affected first.

3. MIXED  (mixed): Both processes visible simultaneously in different regions.

4. STABLE  (stable): No significant phase change — normal experiment state.

Contact sheet layout:
- TOP ROW    (context border):    frames from BEFORE the transition window
- MIDDLE ROW (coloured border):   frames sampled through the TRANSITION
- BOTTOM ROW (context border):    frames from AFTER the transition window

Respond ONLY with valid JSON, no markdown, no extra text outside the JSON object."""


def _user_prompt(event: PhaseEvent, frame_stats: dict) -> str:
    direction = "brightening" if event.is_brightening else "darkening"
    return f"""Analyse the contact sheet for phase-change evidence.

Detected event statistics:
- Detector initial label : {event.phase_type}
- Brightness direction   : {direction}
- Mean brightness START  : {event.mean_brightness_start:.1f} / 255
- Mean brightness END    : {event.mean_brightness_end:.1f} / 255
- Brightness Δ           : {event.brightness_delta:+.1f}
- Change score (0–1)     : {event.change_score:.3f}
- Duration               : {event.duration_ms/1000:.1f} s  ({event.num_frames} frames)
- Event window           : {event.start_ms/1000:.2f}s – {event.end_ms/1000:.2f}s

Respond with JSON exactly:
{{
  "phase_type": "brine_dryout" | "salt_precipitation" | "mixed" | "stable",
  "confidence": <float 0.0–1.0>,
  "spatial_description": "<which region/quadrant is changing, e.g. 'upper-left quadrant'>\",
  "completeness_pct": <int 0–100, how complete is the transition>,
  "reason": "<one concise sentence>"
}}"""


# ── Response parsing ─────────────────────────────────────────────────────────

def _parse_response(raw: str, fallback_phase: str) -> PhaseClassifierOutput:
    text = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    text = re.sub(r"\s*```$", "", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        data = json.loads(m.group()) if m else {}

    return PhaseClassifierOutput(
        phase_type=data.get("phase_type", fallback_phase),
        confidence=float(data.get("confidence", 0.5)),
        spatial_description=data.get("spatial_description", "unknown"),
        completeness_pct=float(data.get("completeness_pct", 50.0)),
        reason=data.get("reason", ""),
        raw_response=raw,
    )


def _image_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


# ── Anthropic backend ─────────────────────────────────────────────────────────

class AnthropicPhaseClassifier:
    """Uses the Anthropic Messages API (claude-haiku-4-5-20251001 by default)."""

    def __init__(
        self,
        model: str = "claude-haiku-4-5-20251001",
        api_key: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ):
        import anthropic
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def classify(self, sheet_path: str, event: PhaseEvent, frame_stats: dict = {}) -> PhaseClassifierOutput:
        img_b64 = _image_b64(sheet_path)
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": img_b64},
                    },
                    {"type": "text", "text": _user_prompt(event, frame_stats)},
                ],
            }],
        )
        raw = msg.content[0].text
        return _parse_response(raw, event.phase_type)

    def classify_batch(self, items: list[dict]) -> list[PhaseClassifierOutput]:
        return [self.classify(**item) for item in items]


# ── OpenAI backend ────────────────────────────────────────────────────────────

class OpenAIPhaseClassifier:
    """Uses OpenAI GPT-4o vision."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ):
        from openai import OpenAI
        self._client = OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def classify(self, sheet_path: str, event: PhaseEvent, frame_stats: dict = {}) -> PhaseClassifierOutput:
        img_b64 = _image_b64(sheet_path)
        response = self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                        {"type": "text", "text": _user_prompt(event, frame_stats)},
                    ],
                },
            ],
        )
        raw = response.choices[0].message.content
        return _parse_response(raw, event.phase_type)

    def classify_batch(self, items: list[dict]) -> list[PhaseClassifierOutput]:
        return [self.classify(**item) for item in items]


# ── Local Qwen backend ────────────────────────────────────────────────────────

class LocalQwenPhaseClassifier:
    """
    Uses a local Qwen2.5-VL-7B-Instruct checkpoint (or fine-tuned adapter).
    Lazy-loads on first call to avoid GPU memory allocation at import time.
    """

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        use_4bit: bool = False,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
    ):
        self.model_path = model_path
        self.use_4bit   = use_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        from qwen_vl_utils import process_vision_info

        qcfg = None
        if self.use_4bit:
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        # Detect adapter
        adapter_cfg = os.path.join(self.model_path, "adapter_config.json")
        if os.path.exists(adapter_cfg):
            import json as _json
            with open(adapter_cfg) as f:
                base_name = _json.load(f)["base_model_name_or_path"]
            base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_name, torch_dtype=torch.bfloat16, quantization_config=qcfg, device_map="auto"
            )
            from peft import PeftModel
            self._model = PeftModel.from_pretrained(base, self.model_path)
        else:
            self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path, torch_dtype=torch.bfloat16, quantization_config=qcfg, device_map="auto"
            )

        self._model.eval()
        self._processor = AutoProcessor.from_pretrained(
            self.model_path, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28
        )
        self._process_vision_info = process_vision_info

    def classify(self, sheet_path: str, event: PhaseEvent, frame_stats: dict = {}) -> PhaseClassifierOutput:
        self._load()
        import torch
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": sheet_path},
                    {"type": "text", "text": _user_prompt(event, frame_stats)},
                ],
            },
        ]
        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = self._process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
        ).to(self._model.device)

        with torch.no_grad():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
            )
        generated = out_ids[:, inputs["input_ids"].shape[1]:]
        raw = self._processor.batch_decode(generated, skip_special_tokens=True)[0]
        return _parse_response(raw, event.phase_type)

    def classify_batch(self, items: list[dict]) -> list[PhaseClassifierOutput]:
        return [self.classify(**item) for item in items]


# ── Factory ───────────────────────────────────────────────────────────────────

def create_classifier(backend: str, cfg: dict):
    """
    Instantiate the appropriate VLM classifier from pipeline config.

    Args:
        backend: "anthropic" | "openai" | "local"
        cfg:     The "classifier" section of phase_pipeline_config.yaml.
    """
    if backend == "anthropic":
        return AnthropicPhaseClassifier(
            model=cfg.get("anthropic_model", "claude-haiku-4-5-20251001"),
            max_tokens=cfg.get("max_new_tokens", 512),
            temperature=cfg.get("temperature", 0.1),
        )
    if backend == "openai":
        return OpenAIPhaseClassifier(
            model=cfg.get("openai_model", "gpt-4o"),
            max_tokens=cfg.get("max_new_tokens", 512),
            temperature=cfg.get("temperature", 0.1),
        )
    if backend == "local":
        model_path = (
            cfg.get("finetuned_path") if cfg.get("use_finetuned")
            else os.environ.get("QWEN_MODEL_PATH") or cfg.get("local_model_path", "Qwen/Qwen2.5-VL-7B-Instruct")
        )
        return LocalQwenPhaseClassifier(
            model_path=model_path,
            use_4bit=cfg.get("use_4bit", False),
            max_new_tokens=cfg.get("max_new_tokens", 512),
            temperature=cfg.get("temperature", 0.1),
        )
    raise ValueError(f"Unknown VLM backend: {backend!r}. Choose 'anthropic', 'openai', or 'local'.")
