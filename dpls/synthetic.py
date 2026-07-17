from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
try:
    import yaml  # type: ignore
except ImportError:  # pragma: no cover
    yaml = None


LOW_RANGE = (0.05, 0.20)
HIGH_RANGE = (0.60, 0.80)
TOPIC_CATEGORIES = [
    "public safety update",
    "transportation service notice",
    "consumer product discussion",
    "education policy debate",
    "health information bulletin",
    "local community announcement",
]
MISSPECIFIED_SETTINGS = (
    "weak_affinity",
    "noisy_behavior",
    "community_error",
    "out_of_window_edges",
    "candidate_miss",
    "third_unmodeled_relation",
    "overlapping_relations",
)


@dataclass(frozen=True)
class TopologySpec:
    name: str
    edge_path: str
    num_nodes: int
    edge_count: int


@dataclass
class SyntheticGeneratorConfig:
    output_root: str = "results/synthetic_dual_relation"
    topology: str = "karate"
    simulator: str = "ic"
    seed: int = 111
    num_event_families: int = 8
    cascades_per_family: int = 4
    diffusion_limit: int = 8
    observation_steps: int = 5
    behavioral_dim: int = 4
    num_communities: int = 4
    source_count_settings: tuple[int, ...] = (1, 2, 5, 10, 20)
    source_ratio_settings: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05)
    include_ratio_pressure: bool = True
    misspecified_settings: tuple[str, ...] = MISSPECIFIED_SETTINGS
    family_split: tuple[float, float, float] = (0.6, 0.2, 0.2)
    lambda_cal: float = 0.0
    enable_oracle_calibration: bool = False


TOPOLOGY_REGISTRY: dict[str, TopologySpec] = {
    "facebook": TopologySpec("facebook", "data/social_net_data/facebook_edge_index0.txt", 4039, 88234),
    "jazz": TopologySpec("jazz", "data/social_net_data/jazz_edge_index0.txt", 198, 2742),
    "karate": TopologySpec("karate", "data/Karate/Karate_A.txt", 34, 78),
    "power_grid": TopologySpec("power_grid", "data/social_net_data/power_grid_edge_index0.txt", 4941, 6594),
}


def _load_edge_index(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Topology file not found: {path}")
    edges = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().replace(",", " ").split()
            if len(parts) < 2:
                continue
            edges.append((int(parts[0]), int(parts[1])))
    return np.array(edges, dtype=np.int64)


def _build_neighbors(num_nodes: int, edge_index: np.ndarray) -> list[list[int]]:
    neighbors = [[] for _ in range(num_nodes)]
    for src, dst in edge_index.tolist():
        if src == dst:
            continue
        neighbors[src].append(dst)
        neighbors[dst].append(src)
    return neighbors


def _uniform_density(label: str, rng: random.Random) -> float:
    low, high = LOW_RANGE if label == "low" else HIGH_RANGE
    return rng.uniform(low, high)


def _topic_description(rng: random.Random) -> str:
    category = rng.choice(TOPIC_CATEGORIES)
    template = rng.choice(
        [
            "Discussion about {category} with mixed public reactions.",
            "Ongoing conversation related to {category} across several communities.",
            "Event family centered on {category} with uncertain network response.",
        ]
    )
    return template.format(category=category)


def _assign_splits(family_ids: list[str], rng: random.Random, ratios: tuple[float, float, float]) -> dict[str, str]:
    shuffled = family_ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    train_n = int(round(n * ratios[0]))
    val_n = int(round(n * ratios[1]))
    train_ids = set(shuffled[:train_n])
    val_ids = set(shuffled[train_n: train_n + val_n])
    return {
        family_id: ("train" if family_id in train_ids else "validation" if family_id in val_ids else "test")
        for family_id in shuffled
    }


def _compute_source_counts(config: SyntheticGeneratorConfig, num_nodes: int) -> list[int]:
    counts = {count for count in config.source_count_settings if count <= num_nodes}
    if config.include_ratio_pressure:
        for ratio in config.source_ratio_settings:
            derived = max(1, int(round(num_nodes * ratio)))
            if derived <= num_nodes:
                counts.add(derived)
    return sorted(counts)


def _sample_sources(num_nodes: int, source_count: int, rng: random.Random) -> list[int]:
    return sorted(rng.sample(range(num_nodes), k=min(source_count, num_nodes)))


def _probability_matrix(neighbors: list[list[int]], rng: random.Random) -> list[dict[int, float]]:
    matrix: list[dict[int, float]] = []
    avg_degree = sum(len(neigh) for neigh in neighbors) / max(len(neighbors), 1)
    for node_index, node_neighbors in enumerate(neighbors):
        degree = len(node_neighbors)
        edge_prob = 0.05 if degree > avg_degree else 0.03
        matrix.append({neighbor: rng.choice([edge_prob, edge_prob, edge_prob, edge_prob, edge_prob]) for neighbor in node_neighbors})
    return matrix


def simulate_ic(neighbors: list[list[int]], prob_matrix: list[dict[int, float]], source_nodes: list[int], diffusion_limit: int, rng: random.Random) -> np.ndarray:
    activated = np.zeros((len(neighbors),), dtype=np.float32)
    activated[source_nodes] = 1.0
    last_activated = source_nodes[:]
    influence = [activated.copy()]
    while last_activated and len(influence) < diffusion_limit:
        next_activated = []
        for src in last_activated:
            for dst in neighbors[src]:
                if activated[dst] > 0:
                    continue
                if rng.random() <= prob_matrix[src].get(dst, 0.0):
                    activated[dst] = 1.0
                    next_activated.append(dst)
        influence.append(activated.copy())
        last_activated = next_activated
    while len(influence) < diffusion_limit:
        influence.append(influence[-1].copy())
    return np.stack(influence, axis=0)


def simulate_si(neighbors: list[list[int]], source_nodes: list[int], infected_p: float, infection_fraction: float, diffusion_limit: int, rng: random.Random) -> np.ndarray:
    infected = set(source_nodes)
    current = set(source_nodes)
    snapshots = [np.array([1.0 if node in infected else 0.0 for node in range(len(neighbors))], dtype=np.float32)]
    while current and len(snapshots) < diffusion_limit:
        next_nodes = set()
        for src in current:
            for dst in neighbors[src]:
                if dst in infected:
                    continue
                if rng.random() <= infected_p:
                    next_nodes.add(dst)
        infected.update(next_nodes)
        current = next_nodes
        snapshots.append(np.array([1.0 if node in infected else 0.0 for node in range(len(neighbors))], dtype=np.float32))
        if len(infected) >= infection_fraction * len(neighbors):
            break
    while len(snapshots) < diffusion_limit:
        snapshots.append(snapshots[-1].copy())
    return np.stack(snapshots[:diffusion_limit], axis=0)


def simulate_sir(neighbors: list[list[int]], source_nodes: list[int], infected_p: float, recovery_p: float, diffusion_limit: int, rng: random.Random) -> np.ndarray:
    susceptible = set(range(len(neighbors)))
    infected = set(source_nodes)
    recovered: set[int] = set()
    susceptible.difference_update(infected)
    snapshots = [np.array([1.0 if node in infected or node in recovered else 0.0 for node in range(len(neighbors))], dtype=np.float32)]
    while infected and len(snapshots) < diffusion_limit:
        new_infected = set()
        new_recovered = set()
        for src in infected:
            for dst in neighbors[src]:
                if dst not in susceptible:
                    continue
                if rng.random() <= infected_p:
                    new_infected.add(dst)
            if rng.random() <= recovery_p:
                new_recovered.add(src)
        susceptible.difference_update(new_infected)
        infected = (infected | new_infected) - new_recovered
        recovered.update(new_recovered)
        snapshots.append(np.array([1.0 if node in infected or node in recovered else 0.0 for node in range(len(neighbors))], dtype=np.float32))
    while len(snapshots) < diffusion_limit:
        snapshots.append(snapshots[-1].copy())
    return np.stack(snapshots[:diffusion_limit], axis=0)


def _sample_family_relations(
    num_nodes: int,
    community_labels: np.ndarray,
    rho_bar_aff: float,
    rho_bar_cross: float,
    rng: random.Random,
    allow_overlap: bool,
) -> dict[str, Any]:
    undirected_pairs = [(i, j) for i in range(num_nodes) for j in range(i + 1, num_nodes)]
    cross_pairs = [(i, j) for i in range(num_nodes) for j in range(num_nodes) if i != j and community_labels[i] != community_labels[j]]
    aff_count = int(round(len(undirected_pairs) * rho_bar_aff))
    cross_count = int(round(len(cross_pairs) * rho_bar_cross))
    rng.shuffle(undirected_pairs)
    rng.shuffle(cross_pairs)
    aff_edges = undirected_pairs[:aff_count]
    if not allow_overlap:
        aff_node_pairs = {tuple(sorted(edge)) for edge in aff_edges}
        cross_pairs = [edge for edge in cross_pairs if tuple(sorted(edge)) not in aff_node_pairs]
    cross_edges = cross_pairs[:cross_count]
    return {
        "aff_edges": aff_edges,
        "cross_edges": cross_edges,
        "rho_bar_aff": rho_bar_aff,
        "rho_bar_cross": rho_bar_cross,
        "rho_raw_aff": rho_bar_aff,
        "rho_raw_cross": rho_bar_cross,
        "rho_max_aff": 1.0,
        "rho_max_cross": 1.0,
    }


def _apply_misspecification(
    behavioral_profiles: np.ndarray,
    community_labels: np.ndarray,
    misspecified: str,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    behavior = behavioral_profiles.copy()
    communities = community_labels.copy()
    meta: dict[str, Any] = {"setting": misspecified}
    if misspecified == "weak_affinity":
        behavior = behavior * 0.5
    elif misspecified == "noisy_behavior":
        behavior = behavior + np.array([rng.gauss(0.0, 0.2) for _ in range(behavior.size)], dtype=np.float32).reshape(behavior.shape)
    elif misspecified == "community_error":
        flip_count = max(1, len(communities) // 10)
        indices = rng.sample(range(len(communities)), k=flip_count)
        for idx in indices:
            communities[idx] = rng.randrange(max(int(communities.max()) + 1, 1))
        meta["flipped_nodes"] = indices
    elif misspecified == "candidate_miss":
        meta["candidate_drop_rate"] = 0.2
    elif misspecified == "out_of_window_edges":
        meta["out_of_window_fraction"] = 0.1
    elif misspecified == "third_unmodeled_relation":
        meta["third_relation_density"] = rng.uniform(0.05, 0.15)
    elif misspecified == "overlapping_relations":
        meta["overlap_enabled"] = True
    return behavior.astype(np.float32), communities.astype(np.int64), meta


def generate_dual_relation_synthetic(config: SyntheticGeneratorConfig) -> dict[str, Any]:
    rng = random.Random(config.seed)
    np_rng = np.random.default_rng(config.seed)
    topology = TOPOLOGY_REGISTRY[config.topology]
    edge_index = _load_edge_index(Path(topology.edge_path))
    neighbors = _build_neighbors(topology.num_nodes, edge_index)
    prob_matrix = _probability_matrix(neighbors, rng)
    source_counts = _compute_source_counts(config, topology.num_nodes)
    family_ids = [f"{config.topology}_family_{family_idx:03d}" for family_idx in range(config.num_event_families)]
    family_split = _assign_splits(family_ids, rng, config.family_split)

    quadrants = [("low", "low"), ("high", "low"), ("low", "high"), ("high", "high")]
    families = []
    cascades = []
    for family_index, family_id in enumerate(family_ids):
        aff_label, cross_label = quadrants[family_index % len(quadrants)]
        rho_bar_aff = _uniform_density(aff_label, rng)
        rho_bar_cross = _uniform_density(cross_label, rng)
        topic_description = _topic_description(rng)
        community_labels = np_rng.integers(low=0, high=max(config.num_communities, 1), size=topology.num_nodes, dtype=np.int64)
        community_centers = np_rng.normal(0.0, 1.0, size=(max(config.num_communities, 1), config.behavioral_dim)).astype(np.float32)
        behavioral_profiles = community_centers[community_labels] + np_rng.normal(0.0, 0.1, size=(topology.num_nodes, config.behavioral_dim)).astype(np.float32)
        misspecified = config.misspecified_settings[family_index % len(config.misspecified_settings)]
        behavior_observed, community_observed, misspecified_meta = _apply_misspecification(behavioral_profiles, community_labels, misspecified, rng)
        family_relations = _sample_family_relations(
            num_nodes=topology.num_nodes,
            community_labels=community_labels,
            rho_bar_aff=rho_bar_aff,
            rho_bar_cross=rho_bar_cross,
            rng=rng,
            allow_overlap=(misspecified == "overlapping_relations"),
        )
        family_record = {
            "family_id": family_id,
            "split": family_split[family_id],
            "topology": topology.name,
            "topic_description": topic_description,
            "quadrant": {"affinity": aff_label, "cross": cross_label},
            "rho_bar_aff": rho_bar_aff,
            "rho_bar_cross": rho_bar_cross,
            "rho_raw_aff": family_relations["rho_raw_aff"],
            "rho_raw_cross": family_relations["rho_raw_cross"],
            "rho_max_aff": family_relations["rho_max_aff"],
            "rho_max_cross": family_relations["rho_max_cross"],
            "behavioral_profiles": behavior_observed.tolist(),
            "community_labels": community_observed.tolist(),
            "misspecified_setting": misspecified,
            "misspecified_meta": misspecified_meta,
        }
        families.append(family_record)

        for cascade_index in range(config.cascades_per_family):
            source_count = source_counts[(family_index + cascade_index) % len(source_counts)]
            source_nodes = _sample_sources(topology.num_nodes, source_count, rng)
            cascade_beta_aff = min(max(rho_bar_aff + rng.uniform(-0.05, 0.05), 0.0), 1.0)
            cascade_beta_cross = min(max(rho_bar_cross + rng.uniform(-0.05, 0.05), 0.0), 1.0)
            if config.simulator == "ic":
                snapshots = simulate_ic(neighbors, prob_matrix, source_nodes, config.diffusion_limit, rng)
            elif config.simulator == "si":
                snapshots = simulate_si(neighbors, source_nodes, infected_p=0.25, infection_fraction=0.5, diffusion_limit=config.diffusion_limit, rng=rng)
            elif config.simulator == "sir":
                snapshots = simulate_sir(neighbors, source_nodes, infected_p=0.25, recovery_p=0.1, diffusion_limit=config.diffusion_limit, rng=rng)
            else:
                raise ValueError("simulator must be one of {'si', 'ic', 'sir'}")
            if misspecified == "out_of_window_edges":
                observation_cutoff = max(1, config.observation_steps - 1)
            else:
                observation_cutoff = config.observation_steps
            cascades.append(
                {
                    "cascade_id": f"{family_id}_cascade_{cascade_index:03d}",
                    "family_id": family_id,
                    "split": family_split[family_id],
                    "source_nodes": source_nodes,
                    "source_count": source_count,
                    "event_prior": {"beta_aff": rho_bar_aff, "beta_cross": rho_bar_cross},
                    "cascade_correction": {"beta_aff": cascade_beta_aff - rho_bar_aff, "beta_cross": cascade_beta_cross - rho_bar_cross},
                    "beta_aff": cascade_beta_aff,
                    "beta_cross": cascade_beta_cross,
                    "snapshots": snapshots[: config.observation_steps].tolist(),
                    "activation_times": np.argmax(snapshots > 0, axis=0).astype(np.int64).tolist(),
                    "latent_aff_edges": family_relations["aff_edges"],
                    "latent_cross_edges": family_relations["cross_edges"],
                    "observation_cutoff": observation_cutoff,
                    "lambda_cal": config.lambda_cal,
                    "oracle": bool(config.enable_oracle_calibration),
                }
            )

    return {
        "config": asdict(config),
        "topology": asdict(topology),
        "families": families,
        "cascades": cascades,
    }


def save_synthetic_bundle(bundle: dict[str, Any], output_root: str, topology: str, seed: int) -> Path:
    output_dir = Path(output_root) / "dual_relation_synthetic" / topology / str(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "synthetic_bundle.json").open("w", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, indent=2)
    torch.save(bundle, output_dir / "synthetic_bundle.pt")
    with (output_dir / "config.yaml").open("w", encoding="utf-8") as handle:
        if yaml is not None:
            yaml.safe_dump(bundle["config"], handle, sort_keys=True, allow_unicode=True)
        else:
            for key, value in bundle["config"].items():
                handle.write(f"{key}: {json.dumps(value, ensure_ascii=False)}\n")
    return output_dir
