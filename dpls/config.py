from dataclasses import dataclass


@dataclass(frozen=True)
class DPLSConfig:
    batch_size: int = 1
    num_snapshots: int = 5
    snapshot_feature_dim: int = 4
    node_feature_dim: int = 4
    event_embedding_dim: int = 8
    behavioral_profile_dim: int = 4
    community_label_dim: int = 1
    hidden_dim: int = 16
    num_attention_heads: int = 4
    num_graphformer_layers: int = 2
    relation_hidden_dim: int = 8
    predictor_hidden_dim: int = 16
    max_candidate_neighbors: int = 8
    default_budget: int = 3
    dropout: float = 0.0
    use_temporal_encoding: bool = True
    event_encoder_backend: str = "cached"
    event_encoder_name: str = "Qwen2.5-7B-Instruct"
    cached_event_embedding_dim: int = 8
    k_aff: int = 4
    delta_t_max: float = 5.0
    k_t: int = 2
    k_d: int = 2
    rho_max_aff: float = 1.0
    rho_max_cross: float = 1.0
    implicit_budget_temperature: float = 1.0
    mc_num_samples: int = 10
    source_prediction_mode: str = "sigmoid"
    known_source_count: int | None = None
    validation_threshold: float = 0.5
    focal_gamma: float = 0.0
    focal_alpha: float = 0.25
    use_focal_loss: bool = False
    lambda_sem: float = 0.1
    lambda_bin: float = 0.01
    semantic_prior_eps: float = 1e-4
    tau_prior: float = 1.0
    enable_oracle_calibration: bool = False
    lambda_oracle: float = 0.0

    def validate(self) -> None:
        assert self.batch_size >= 1, "batch_size must be positive"
        assert self.num_snapshots >= 1, "num_snapshots must be positive"
        assert self.snapshot_feature_dim >= 1, "snapshot_feature_dim must be positive"
        assert self.node_feature_dim >= 1, "node_feature_dim must be positive"
        assert self.event_embedding_dim >= 1, "event_embedding_dim must be positive"
        assert self.hidden_dim >= 1, "hidden_dim must be positive"
        assert self.hidden_dim % self.num_attention_heads == 0, "hidden_dim must be divisible by num_attention_heads"
        assert self.max_candidate_neighbors >= 1, "max_candidate_neighbors must be positive"
        assert self.default_budget >= 1, "default_budget must be positive"
        assert self.k_aff >= 0, "k_aff must be non-negative"
        assert self.k_t >= 0, "k_t must be non-negative"
        assert self.k_d >= 0, "k_d must be non-negative"
        assert self.delta_t_max >= 0, "delta_t_max must be non-negative"
        assert self.implicit_budget_temperature > 0, "implicit_budget_temperature must be positive"
        assert self.mc_num_samples >= 1, "mc_num_samples must be positive"
