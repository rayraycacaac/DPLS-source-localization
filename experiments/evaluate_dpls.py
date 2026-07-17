import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls import DPLSConfig, DPLSModel
from dpls.metrics import summarize_metrics
from dpls.result_io import save_result_bundle
from dpls.synthetic_batch import cascade_to_batch, load_synthetic_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=False, default="results/dual_relation_synthetic/karate/17/synthetic_bundle.json")
    parser.add_argument("--mode", default="mc_test", choices=["mc_test", "deterministic_test", "train"])
    parser.add_argument("--num-mc-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--experiment", default="dpls_synthetic_eval")
    parser.add_argument("--results-root", default="results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    bundle = load_synthetic_bundle(args.bundle)
    cascades = [cascade for cascade in bundle["cascades"] if cascade["split"] == "test"]
    config = DPLSConfig(
        batch_size=1,
        node_feature_dim=int(bundle["config"]["behavioral_dim"]),
        behavioral_profile_dim=int(bundle["config"]["behavioral_dim"]),
        snapshot_feature_dim=1,
        mc_num_samples=args.num_mc_samples,
    )
    model = DPLSModel(config)

    per_cascade = []
    prediction_store = []
    for cascade in cascades:
        batch = cascade_to_batch(bundle, cascade, workspace_root=ROOT)
        outputs = model(batch, mode=args.mode, num_mc_samples=args.num_mc_samples)
        predicted_sources = model.predict_sources(batch)
        num_nodes = batch.source_labels.shape[1]
        distance = torch.abs(torch.arange(num_nodes).view(-1, 1) - torch.arange(num_nodes).view(1, -1)).float()
        metrics = summarize_metrics(
            outputs["probabilities"],
            batch.source_labels,
            batch.activation_times,
            k=max(1, len(cascade["source_nodes"])),
            predicted_sources=predicted_sources,
            distance_matrix=distance,
        )
        metrics["loss"] = float(outputs["loss"].item())
        metrics["cascade_id"] = cascade["cascade_id"]
        per_cascade.append(metrics)
        prediction_store.append(
            {
                "cascade_id": cascade["cascade_id"],
                "probabilities": outputs["probabilities"].detach().cpu(),
                "predicted_sources": predicted_sources.detach().cpu(),
            }
        )

    aggregate = {}
    if per_cascade:
        numeric_keys = [key for key, value in per_cascade[0].items() if isinstance(value, (float, int))]
        for key in numeric_keys:
            values = [float(entry[key]) for entry in per_cascade]
            aggregate[key] = float(sum(values) / len(values))
    aggregate["num_test_cascades"] = len(per_cascade)
    aggregate["mode"] = args.mode

    output_dir = save_result_bundle(
        experiment=args.experiment,
        dataset=bundle["topology"]["name"],
        seed=args.seed,
        metrics=aggregate,
        predictions={"per_cascade": prediction_store, "metrics_per_cascade": per_cascade},
        config={**bundle["config"], "eval_mode": args.mode, "num_mc_samples": args.num_mc_samples},
        root=args.results_root,
    )
    print(f"output_dir={output_dir}")
    print(aggregate)


if __name__ == "__main__":
    main()
