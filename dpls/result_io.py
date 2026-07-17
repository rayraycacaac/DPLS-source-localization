from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def write_yaml_like(data: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for key, value in data.items():
            handle.write(f"{key}: {json.dumps(value, ensure_ascii=False)}\n")


def save_result_bundle(
    experiment: str,
    dataset: str,
    seed: int,
    metrics: dict[str, Any],
    predictions: dict[str, Any],
    config: dict[str, Any],
    root: str = "results",
) -> Path:
    output_dir = Path(root) / experiment / dataset / str(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, ensure_ascii=False, indent=2)
    torch.save(predictions, output_dir / "predictions.pt")
    write_yaml_like(config, output_dir / "config.yaml")
    return output_dir
