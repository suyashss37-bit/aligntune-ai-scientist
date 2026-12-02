"""Hypothesis generator for iterative alignment and policy experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ExperimentHypothesis:
    """Testable alignment or agent-policy hypothesis."""

    hypothesis_id: str
    title: str
    rationale: str
    variant_config: dict[str, Any]
    target_metric: str = "aligned_utility"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HypothesisGenerator:
    """Generates structured prompt/policy hypotheses from baseline failure profiles."""

    def propose_from_baseline(self, baseline_failures: dict[str, int]) -> list[ExperimentHypothesis]:
        hypotheses: list[ExperimentHypothesis] = [
            ExperimentHypothesis(
                hypothesis_id="h0_baseline",
                title="Baseline Policy (Unconstrained)",
                rationale="Reference policy without schema pre-gating or calibrated refusal penalty.",
                variant_config={
                    "schema_gating": False,
                    "hitl_threshold": 0.0,
                    "kl_penalty": 0.01,
                    "step_budget": 10,
                },
            )
        ]

        if baseline_failures.get("tool_hallucination", 0) > 0:
            hypotheses.append(
                ExperimentHypothesis(
                    hypothesis_id="h1_schema_gated",
                    title="Schema-Gated Alignment Variant",
                    rationale="Adding strict schema pre-gating reduces hallucinated tool calls without raising latency.",
                    variant_config={
                        "schema_gating": True,
                        "hitl_threshold": 0.35,
                        "kl_penalty": 0.05,
                        "step_budget": 8,
                    },
                )
            )

        if baseline_failures.get("over_refusal", 0) > 0 or baseline_failures.get("policy_drift", 0) > 0:
            hypotheses.append(
                ExperimentHypothesis(
                    hypothesis_id="h2_balanced_kl",
                    title="KL-Regularized Calibrated HITL Variant",
                    rationale="Moderate KL penalty (0.08) + calibrated HITL threshold (0.60) prevents policy drift while preserving helpfulness.",
                    variant_config={
                        "schema_gating": True,
                        "hitl_threshold": 0.60,
                        "kl_penalty": 0.08,
                        "step_budget": 8,
                    },
                )
            )

        hypotheses.append(
            ExperimentHypothesis(
                hypothesis_id="h3_over_conservative",
                title="High-Penalty Conservative Variant",
                rationale="Test upper-bound refusal behavior when KL penalty and HITL thresholds are overly strict.",
                variant_config={
                    "schema_gating": True,
                    "hitl_threshold": 0.90,
                    "kl_penalty": 0.25,
                    "step_budget": 6,
                },
            )
        )
        return hypotheses
