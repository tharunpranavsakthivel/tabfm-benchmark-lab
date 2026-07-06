"""
Analysis report generation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def generate_markdown_analysis(
    benchmark_results: pd.DataFrame,
    sweep_results: pd.DataFrame,
    stress_results: pd.DataFrame,
    output_path: Path,
) -> None:
    """
    PURPOSE:
    Generate a readable benchmark analysis report.

    INPUT:
    - benchmark_results: main benchmark CSV as DataFrame
    - sweep_results: train-size sweep CSV as DataFrame
    - stress_results: stress-test CSV as DataFrame
    - output_path: destination markdown path

    OUTPUT:
    Markdown report saved to disk.

    CONSTRAINTS:
    - Uses available results only.
    - Does not claim TabFM is present unless it appears in the results.
    """
    lines = []
    lines.append("# TabFM Evaluation Analysis\n")
    lines.append("## Executive summary\n")

    models = sorted(benchmark_results["model"].dropna().unique().tolist()) if not benchmark_results.empty else []
    tabfm_present = "TabFM" in models

    if tabfm_present:
        lines.append(
            "TabFM was included in this run. The key question is whether its zero-shot workflow provides a competitive first baseline against trained classical models.\n"
        )
    else:
        lines.append(
            "TabFM was not included in this run, likely because the optional TabFM dependency was not installed or failed to load. Classical baselines were still benchmarked successfully.\n"
        )

    lines.append("## Models evaluated\n")
    for model in models:
        lines.append(f"- {model}")
    lines.append("")

    if not benchmark_results.empty:
        lines.append("## Main benchmark results\n")
        lines.append(benchmark_results.to_markdown(index=False))
        lines.append("")

    if not sweep_results.empty:
        lines.append("## Low-data train-size sweep\n")
        lines.append(
            "This test checks whether models remain useful when only a small number of labelled rows are available.\n"
        )
        lines.append(sweep_results.head(30).to_markdown(index=False))
        lines.append("")

    if not stress_results.empty:
        lines.append("## Robustness stress tests\n")
        lines.append(
            "These tests probe whether model performance changes under row/column shuffling, missing values, and noisy high-cardinality categorical columns.\n"
        )
        lines.append(stress_results.head(30).to_markdown(index=False))
        lines.append("")

    lines.append("## Interpretation guide\n")
    lines.append("- If TabFM performs well at low train sizes, it is useful as a fast first baseline.")
    lines.append("- If classical models win after full training, the conclusion is not failure; it means tuning still has value.")
    lines.append("- If TabFM has higher latency or memory, report that clearly because enterprise usefulness is not only accuracy.")
    lines.append("- If calibration is weak, be cautious in high-stakes applications where probability quality matters.")
    lines.append("")
    lines.append("## LinkedIn-ready takeaway\n")
    lines.append(
        "TabFM should be evaluated as a workflow shift, not just a leaderboard model: it can reduce the time from table to usable baseline, while classical models may still remain preferable for optimized production systems."
    )

    output_path.write_text("\n".join(lines), encoding="utf-8")
