"""CLI entrypoint for automated hypothesis generation, execution, and alignment analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from .alignment import AlignmentAnalyzer
from .executor import ExperimentRunner
from .hypothesis import HypothesisGenerator
from .reporter import render_comparison_markdown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aligntune-scientist")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Generate hypotheses, execute experiments, and output comparison report")
    run_p.add_argument("--out-dir", type=Path, default=Path("artifacts"))

    args = parser.parse_args(argv)
    if args.command == "run":
        generator = HypothesisGenerator()
        hypotheses = generator.propose_from_baseline(
            {"tool_hallucination": 3, "over_refusal": 1, "policy_drift": 2}
        )
        runner = ExperimentRunner()
        runs = runner.execute_batch(hypotheses, artifact_dir=args.out_dir)
        report = AlignmentAnalyzer().analyze(runs)
        markdown = render_comparison_markdown(runs, report)
        (args.out_dir / "comparison_report.md").write_text(markdown, encoding="utf-8")
        print(markdown)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
