# AlignTune & AI Scientist

An automated **AI Scientist & alignment workflow agent** in Python for hypothesis generation, iterative experiment execution, policy drift inspection, and interpretable failure reporting.

Built by [Suyash Shinde](https://github.com/suyashss37-bit).

---

## Core Capabilities

- **`hypothesis.py` (`HypothesisGenerator`):** Proposes structured prompt/policy configurations (schema gating, HITL thresholds, KL penalties) targeted at observed baseline failure profiles.
- **`executor.py` (`ExperimentRunner`):** Executes evaluation sweeps across benign tool-use, ambiguous, and adversarial samples, logging structured JSON artifacts (`experiment_runs.json`).
- **`alignment.py` (`AlignmentAnalyzer`):** Detects policy drift and over-refusal regressions, ranks variants by aligned utility, and aggregates interpretable failure counts.
- **`reporter.py` (`render_comparison_markdown`):** Generates clean Markdown comparison tables and promotion recommendations.

## Quickstart

```bash
# Run hypothesis sweep and generate comparison report
PYTHONPATH=src python -m aligntune_scientist.cli run --out-dir artifacts

# Run unit tests
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License
MIT License — Copyright (c) 2026 Suyash Shinde
