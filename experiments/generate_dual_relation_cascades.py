import os
import sys

import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.synthetic import SyntheticGeneratorConfig, generate_dual_relation_synthetic, save_synthetic_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topology", default="karate", choices=["karate", "jazz", "facebook", "power_grid"])
    parser.add_argument("--simulator", default="ic", choices=["si", "ic", "sir"])
    parser.add_argument("--seed", type=int, default=111)
    parser.add_argument("--num-event-families", type=int, default=8)
    parser.add_argument("--cascades-per-family", type=int, default=4)
    parser.add_argument("--output-root", default="results")
    args = parser.parse_args()

    config = SyntheticGeneratorConfig(
        output_root=args.output_root,
        topology=args.topology,
        simulator=args.simulator,
        seed=args.seed,
        num_event_families=args.num_event_families,
        cascades_per_family=args.cascades_per_family,
    )
    bundle = generate_dual_relation_synthetic(config)
    output_dir = save_synthetic_bundle(bundle, output_root=args.output_root, topology=args.topology, seed=args.seed)
    print(f"families={len(bundle['families'])} cascades={len(bundle['cascades'])} output={output_dir}")


if __name__ == "__main__":
    main()
