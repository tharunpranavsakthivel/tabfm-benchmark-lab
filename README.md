# tabfm-eval-suite

A reproducible benchmark suite for evaluating **Google Research TabFM** against classical tabular ML models across:

- classification and regression performance
- low-data performance
- latency
- memory footprint
- calibration quality
- row/column shuffle robustness
- missing-value robustness
- high-cardinality categorical stress tests

## Why this repo exists

TabFM reframes tabular prediction as an **in-context learning** problem. Instead of training a new model for every dataset, it reads labelled rows as context and predicts target rows in a forward pass.

This repo tests the practical question:

> Is TabFM a better first baseline than classical tabular ML models like Random Forest, XGBoost, and CatBoost?

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

# Optional, if you want TabFM included:
pip install -r requirements-tabfm.txt
```

Run the benchmark:

```bash
python experiments/run_benchmark.py --config configs/datasets.yaml
```

Run stress tests:

```bash
python experiments/run_stress_tests.py --config configs/datasets.yaml
```

Launch the dashboard:

```bash
streamlit run app/streamlit_app.py
```

## Output files

```txt
results/
├── metrics/
│   ├── benchmark_results.csv
│   ├── train_size_sweep.csv
│   └── stress_test_results.csv
├── plots/
│   ├── classification_score.png
│   ├── regression_score.png
│   ├── latency.png
│   └── train_size_sweep.png
└── reports/
    └── analysis.md
```

## Recommended workflow

1. Run baselines first.
2. Install TabFM and rerun.
3. Open Streamlit dashboard.
4. Export charts for LinkedIn.
5. Write the final post from `results/reports/analysis.md`.

## Notes

- TabFM weights are released under a non-commercial license.
- TabFM classification has a maximum class limit.
- Memory usage increases with context rows.
- This repo is intended for educational and benchmarking use.
