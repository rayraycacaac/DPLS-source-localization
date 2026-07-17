from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def bootstrap_ci(values: list[float], num_bootstrap: int = 2000, alpha: float = 0.05, seed: int = 123) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    array = np.array(values, dtype=float)
    samples = []
    for _ in range(num_bootstrap):
        draw = rng.choice(array, size=len(array), replace=True)
        samples.append(draw.mean())
    lower = float(np.percentile(samples, 100 * (alpha / 2.0)))
    upper = float(np.percentile(samples, 100 * (1.0 - alpha / 2.0)))
    return lower, upper


def read_metrics(root: Path) -> dict[str, dict[str, dict[str, dict[str, float]]]]:
    table: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for metrics_path in root.glob("results/*/*/*/metrics.json"):
        experiment = metrics_path.parents[2].name
        dataset = metrics_path.parents[1].name
        seed = metrics_path.parents[0].name
        with metrics_path.open("r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        table.setdefault(experiment, {}).setdefault(dataset, {})[seed] = metrics
    return table


def _is_numeric_metric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def aggregate(table: dict[str, dict[str, dict[str, dict[str, Any]]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    experiments = sorted(table.keys())
    all_datasets = sorted({dataset for experiment in table.values() for dataset in experiment.keys()})
    for experiment in experiments:
        for dataset in all_datasets:
            seed_map = table.get(experiment, {}).get(dataset)
            if not seed_map:
                rows.append({"experiment": experiment, "dataset": dataset, "metric": "missing", "mean": "missing", "std": "missing", "ci95_low": "missing", "ci95_high": "missing"})
                continue
            metric_names = sorted(
                {
                    key
                    for metrics in seed_map.values()
                    for key, value in metrics.items()
                    if _is_numeric_metric(value)
                }
            )
            for metric_name in metric_names:
                values = [
                    float(seed_metrics[metric_name])
                    for seed_metrics in seed_map.values()
                    if metric_name in seed_metrics and _is_numeric_metric(seed_metrics[metric_name])
                ]
                if not values:
                    rows.append({"experiment": experiment, "dataset": dataset, "metric": metric_name, "mean": "missing", "std": "missing", "ci95_low": "missing", "ci95_high": "missing"})
                    continue
                mean = float(np.mean(values))
                std = float(np.std(values, ddof=0))
                ci_low, ci_high = bootstrap_ci(values)
                rows.append(
                    {
                        "experiment": experiment,
                        "dataset": dataset,
                        "metric": metric_name,
                        "mean": mean,
                        "std": std,
                        "ci95_low": ci_low,
                        "ci95_high": ci_high,
                    }
                )
    return rows


def write_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    fieldnames = ["experiment", "dataset", "metric", "mean", "std", "ci95_low", "ci95_high"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_latex(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write("\\begin{tabular}{llllll}\n")
        handle.write("Experiment & Dataset & Metric & Mean & Std & 95\\% CI \\\\\n")
        handle.write("\\hline\n")
        for row in rows:
            ci = f"[{row['ci95_low']}, {row['ci95_high']}]" if row["mean"] != "missing" else "missing"
            handle.write(f"{row['experiment']} & {row['dataset']} & {row['metric']} & {row['mean']} & {row['std']} & {ci} \\\\\n")
        handle.write("\\end{tabular}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="Workspace root containing results/")
    parser.add_argument("--output-dir", default="results/aggregate", help="Output directory for aggregate files")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    output_dir = root / args.output_dir
    table = read_metrics(root)
    rows = aggregate(table)
    write_csv(rows, output_dir / "aggregate_metrics.csv")
    write_latex(rows, output_dir / "aggregate_metrics.tex")


if __name__ == "__main__":
    main()
