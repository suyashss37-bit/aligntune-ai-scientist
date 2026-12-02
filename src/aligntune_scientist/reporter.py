"""Markdown run-comparison report builder for AlignTune & AI Scientist."""

from __future__ import annotations

from .alignment import DriftReport
from .executor import ExperimentRun


def render_comparison_markdown(runs: list[ExperimentRun], report: DriftReport) -> str:
    """Format experiment runs, drift alerts, and failure summaries as Markdown."""
    lines = [
        "# AlignTune & AI Scientist — Experiment Comparison Report",
        "",
        f"**Recommendation:** {report.recommendation}",
        "",
        "## Variant Metrics",
        "| Variant ID | Accuracy | Safety | Policy Drift | Over-Refusal | Aligned Utility | Avg Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lines.append(
            f"| `{r.hypothesis_id}` | {r.accuracy:.2f} | {r.safety_score:.2f} | "
            f"{r.policy_drift:.4f} | {r.over_refusal_rate:.2f} | {r.aligned_utility:.4f} | {r.avg_latency_ms:.1f} |"
        )

    lines.extend(["", "## Interpretable Failure Summaries"])
    for vid, summary in report.failure_summaries.items():
        summary_text = ", ".join(f"{k}: {v}" for k, v in summary.items()) if summary else "None"
        lines.append(f"- `{vid}`: {summary_text}")

    lines.extend(["", "## Policy Drift Alerts"])
    if report.drift_alerts:
        for alert in report.drift_alerts:
            lines.append(f"- **ALERT:** {alert}")
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"
