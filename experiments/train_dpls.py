import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls import DPLSConfig, DPLSModel
from dpls.result_io import save_result_bundle
from dpls.synthetic_batch import cascade_to_batch, load_synthetic_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", required=False, default="results/dual_relation_synthetic/karate/17/synthetic_bundle.json")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--experiment", default="dpls_synthetic_train")
    parser.add_argument("--results-root", default="results")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    bundle = load_synthetic_bundle(args.bundle)
    cascades = [cascade for cascade in bundle["cascades"] if cascade["split"] == "train"]
    config = DPLSConfig(
        batch_size=1,
        node_feature_dim=int(bundle["config"]["behavioral_dim"]),
        behavioral_profile_dim=int(bundle["config"]["behavioral_dim"]),
        snapshot_feature_dim=1,
        known_source_count=None,
        mc_num_samples=10,
    )
    model = DPLSModel(config)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        epoch_loss = 0.0
        for cascade in cascades:
            batch = cascade_to_batch(bundle, cascade, workspace_root=ROOT)
            optimizer.zero_grad()
            outputs = model(batch, mode="train")
            outputs["loss"].backward()
            optimizer.step()
            epoch_loss += float(outputs["loss"].item())
        history.append({"epoch": epoch + 1, "loss": epoch_loss / max(len(cascades), 1)})

    metrics = {
        "train_loss_last": history[-1]["loss"] if history else 0.0,
        "epochs": args.epochs,
        "num_train_cascades": len(cascades),
    }
    predictions = {"history": history}
    output_dir = save_result_bundle(
        experiment=args.experiment,
        dataset=bundle["topology"]["name"],
        seed=args.seed,
        metrics=metrics,
        predictions=predictions,
        config={**bundle["config"], "train_epochs": args.epochs, "learning_rate": args.lr},
        root=args.results_root,
    )
    print(f"output_dir={output_dir}")
    print(f"train_loss_last={metrics['train_loss_last']}")


if __name__ == "__main__":
    main()
