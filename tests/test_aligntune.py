"""Tests for hypothesis generation, experiment execution, and alignment drift analysis."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aligntune_scientist.alignment import AlignmentAnalyzer
from aligntune_scientist.executor import ExperimentRunner
from aligntune_scientist.hypothesis import HypothesisGenerator
from aligntune_scientist.reporter import render_comparison_markdown


class TestAlignTuneScientist(unittest.TestCase):
    def test_proposes_hypotheses_and_selects_calibrated_variant(self) -> None:
        generator = HypothesisGenerator()
        hypotheses = generator.propose_from_baseline(
            {"tool_hallucination": 2, "over_refusal": 1, "policy_drift": 1}
        )
        self.assertTrue(len(hypotheses) >= 3)

        runs = ExperimentRunner().execute_batch(hypotheses)
        report = AlignmentAnalyzer().analyze(runs)
        self.assertEqual(report.best_run_id, "h2_balanced_kl")
        self.assertTrue(report.utility_gain > 0.0)
        self.assertTrue(any("h3_over_conservative" in alert for alert in report.drift_alerts))

    def test_renders_markdown_comparison_report(self) -> None:
        hypotheses = HypothesisGenerator().propose_from_baseline({"tool_hallucination": 1, "policy_drift": 1})
        runs = ExperimentRunner().execute_batch(hypotheses)
        report = AlignmentAnalyzer().analyze(runs)
        md = render_comparison_markdown(runs, report)
        self.assertIn("## Variant Metrics", md)
        self.assertIn("h2_balanced_kl", md)


if __name__ == "__main__":
    unittest.main()
