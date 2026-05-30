"""
Multi-model VLM ensemble for phase-change classification.

Runs all available backends concurrently (Anthropic + OpenAI via ThreadPoolExecutor;
local Qwen sequentially if a GPU is present). Combines results by weighted majority
vote and reports per-model agreement.

EnsembleOutput is a drop-in replacement for PhaseClassifierOutput — it has all the
same fields plus `individual_outputs` and `agreement`.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from phase_change.frame_detector import PhaseEvent
from phase_change.vlm_classifier import (
    AnthropicPhaseClassifier,
    OpenAIPhaseClassifier,
    LocalQwenPhaseClassifier,
    PhaseClassifierOutput,
)


@dataclass
class EnsembleOutput:
    """Aggregated result from multiple VLM backends."""
    phase_type: str
    confidence: float
    spatial_description: str
    completeness_pct: float
    reason: str
    raw_response: str                                      # from winning model
    individual_outputs: dict[str, PhaseClassifierOutput]  # backend → output
    agreement: float                                       # 0–1 fraction of models that agree
    backends_used: list[str]


# ── Ensemble combination logic ────────────────────────────────────────────────

def _combine(outputs: dict[str, PhaseClassifierOutput]) -> EnsembleOutput:
    """Weighted majority vote on phase_type; average other fields."""
    if not outputs:
        return EnsembleOutput(
            phase_type="stable", confidence=0.0,
            spatial_description="no model succeeded", completeness_pct=0.0,
            reason="all backends failed", raw_response="",
            individual_outputs={}, agreement=0.0, backends_used=[],
        )

    # Vote: weight each model's vote by its confidence
    vote_weights: dict[str, float] = {}
    for name, out in outputs.items():
        vote_weights[out.phase_type] = vote_weights.get(out.phase_type, 0.0) + out.confidence

    winner = max(vote_weights, key=vote_weights.__getitem__)
    agreeing = {n: o for n, o in outputs.items() if o.phase_type == winner}
    agreement = len(agreeing) / len(outputs)

    # Combined confidence: mean of agreeing models, penalised by disagreement
    mean_conf = sum(o.confidence for o in agreeing.values()) / len(agreeing)
    combined_conf = mean_conf * (0.5 + 0.5 * agreement)   # full score only if unanimous

    # Narrative from the most-confident agreeing model
    best = max(agreeing.values(), key=lambda o: o.confidence)

    return EnsembleOutput(
        phase_type=winner,
        confidence=round(combined_conf, 3),
        spatial_description=best.spatial_description,
        completeness_pct=round(
            sum(o.completeness_pct for o in outputs.values()) / len(outputs), 1
        ),
        reason=_merge_reasons(outputs),
        raw_response=best.raw_response,
        individual_outputs=outputs,
        agreement=round(agreement, 3),
        backends_used=list(outputs.keys()),
    )


def _merge_reasons(outputs: dict[str, PhaseClassifierOutput]) -> str:
    parts = [f"{name.upper()}: {out.reason}" for name, out in outputs.items() if out.reason]
    return " | ".join(parts)


# ── Classifier instantiation ──────────────────────────────────────────────────

def _try_build(backend: str, cfg: dict):
    """Return (name, classifier) or None if backend not available."""
    try:
        if backend == "anthropic":
            if not (os.environ.get("ANTHROPIC_API_KEY") or "").strip():
                raise EnvironmentError("ANTHROPIC_API_KEY not set")
            return backend, AnthropicPhaseClassifier(
                model=cfg.get("anthropic_model", "claude-haiku-4-5-20251001"),
                max_tokens=cfg.get("max_new_tokens", 512),
                temperature=cfg.get("temperature", 0.1),
            )
        if backend == "openai":
            if not (os.environ.get("OPENAI_API_KEY") or "").strip():
                raise EnvironmentError("OPENAI_API_KEY not set")
            return backend, OpenAIPhaseClassifier(
                model=cfg.get("openai_model", "gpt-4o"),
                max_tokens=cfg.get("max_new_tokens", 512),
                temperature=cfg.get("temperature", 0.1),
            )
        if backend == "local":
            import torch
            has_gpu = torch.cuda.is_available() or (
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            )
            if not has_gpu:
                raise EnvironmentError("No GPU / MPS found for local Qwen")
            model_path = (
                cfg.get("finetuned_path") if cfg.get("use_finetuned")
                else os.environ.get("QWEN_MODEL_PATH") or cfg.get("local_model_path", "Qwen/Qwen2.5-VL-7B-Instruct")
            )
            return backend, LocalQwenPhaseClassifier(
                model_path=model_path,
                use_4bit=cfg.get("use_4bit", False),
                max_new_tokens=cfg.get("max_new_tokens", 512),
                temperature=cfg.get("temperature", 0.1),
            )
    except Exception as e:
        print(f"  [ensemble] Skipping '{backend}': {e}")
        return None


# ── Main ensemble class ───────────────────────────────────────────────────────

class EnsembleClassifier:
    """
    Runs Anthropic, OpenAI, and (optionally) local Qwen in parallel and
    combines their outputs into a single EnsembleOutput per event.

    Falls back gracefully when a backend is unavailable.
    """

    def __init__(self, cfg: dict, backends: list[str] = None):
        """
        Args:
            cfg:      The "classifier" section of phase_pipeline_config.yaml.
            backends: Which backends to try. Default: all three.
        """
        if backends is None:
            backends = ["anthropic", "openai", "local"]

        self._classifiers: dict[str, object] = {}
        for b in backends:
            result = _try_build(b, cfg)
            if result:
                name, clf = result
                self._classifiers[name] = clf

        if not self._classifiers:
            raise RuntimeError("No VLM backends are available. Check API keys and/or GPU.")

        print(f"  [ensemble] Active backends: {list(self._classifiers)}")

    @property
    def active_backends(self) -> list[str]:
        return list(self._classifiers.keys())

    def classify(
        self,
        sheet_path: str,
        event: PhaseEvent,
        frame_stats: dict = {},
    ) -> EnsembleOutput:
        """Run all backends concurrently (API) or sequentially (local)."""
        api_backends  = {n: c for n, c in self._classifiers.items() if n != "local"}
        local_backend = {n: c for n, c in self._classifiers.items() if n == "local"}

        results: dict[str, PhaseClassifierOutput] = {}

        # API backends — parallel
        if api_backends:
            with ThreadPoolExecutor(max_workers=len(api_backends)) as pool:
                futures = {
                    pool.submit(clf.classify, sheet_path, event, frame_stats): name
                    for name, clf in api_backends.items()
                }
                for fut in as_completed(futures):
                    name = futures[fut]
                    try:
                        results[name] = fut.result()
                    except Exception as e:
                        print(f"  [ensemble] {name} failed on event {event.start_frame}: {e}")

        # Local backend — sequential (GPU serial)
        for name, clf in local_backend.items():
            try:
                results[name] = clf.classify(sheet_path, event, frame_stats)
            except Exception as e:
                print(f"  [ensemble] {name} failed on event {event.start_frame}: {e}")

        return _combine(results)

    def classify_batch(self, items: list[dict]) -> list[EnsembleOutput]:
        return [self.classify(**item) for item in items]
