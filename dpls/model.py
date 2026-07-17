import torch
from torch import nn

from .budget_projection import BudgetProjection, ImplicitBudgetProjection
from .candidate_builder import BehavioralAffinityCandidateBuilder, CrossCommunityCandidateBuilder
from .config import DPLSConfig
from .data_contracts import DPLSBatch
from .event_encoder import FrozenEventEncoder
from .fusion import FixedRelationFusion, FusionModule
from .losses import bernoulli_entropy, bernoulli_kl, class_balanced_bce_with_logits
from .predictor import SourcePredictor
from .propensity import DualPropensityController, ExpectedEdgeBudget, PropensityModule
from .relation_encoder import AffinityRelationEncoder, CrossCommunityRelationEncoder, ObservedRelationEncoder, RelationEncoder
from .spatiotemporal_graphformer import SpatiotemporalGraphFormer
from .stochastic_sampler import StraightThroughBernoulliSampler


class DPLSModel(nn.Module):
    def __init__(self, config: DPLSConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.event_encoder = FrozenEventEncoder(config)
        self.graphformer = SpatiotemporalGraphFormer(config)
        self.affinity_builder = BehavioralAffinityCandidateBuilder(k_aff=config.k_aff)
        self.cross_builder = CrossCommunityCandidateBuilder(
            delta_t_max=config.delta_t_max,
            k_t=config.k_t,
            k_d=config.k_d,
        )
        self.relation_encoder = RelationEncoder(config)
        self.fusion = FusionModule(config)
        self.relation_fusion = FixedRelationFusion(config)
        self.predictor = SourcePredictor(config)
        self.propensity = PropensityModule(config)
        self.dual_propensity = DualPropensityController(config)
        self.expected_budget = ExpectedEdgeBudget(rho_max_aff=config.rho_max_aff, rho_max_cross=config.rho_max_cross)
        self.budget_projection = BudgetProjection()
        self.implicit_budget = ImplicitBudgetProjection(temperature=config.implicit_budget_temperature)
        self.stochastic_sampler = StraightThroughBernoulliSampler()
        self.observed_encoder = ObservedRelationEncoder(config)
        self.affinity_encoder = AffinityRelationEncoder(config)
        self.cross_encoder = CrossCommunityRelationEncoder(config)

    def _get_behavioral_profiles(self, batch: DPLSBatch, sample_index: int) -> torch.Tensor:
        if batch.behavioral_profiles is None:
            return batch.node_features[sample_index]
        return batch.behavioral_profiles[sample_index]

    def _get_community_labels(self, batch: DPLSBatch, sample_index: int) -> torch.Tensor:
        if batch.community_labels is None:
            num_nodes = batch.snapshots.shape[2]
            return torch.zeros((num_nodes,), dtype=torch.long, device=batch.snapshots.device)
        labels = batch.community_labels[sample_index]
        if labels.dim() == 2 and labels.shape[1] == 1:
            labels = labels.squeeze(-1)
        return labels.long()

    def _predict_from_fused(self, fused_embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.predictor(fused_embeddings)
        if self.config.source_prediction_mode == "softmax":
            probabilities = torch.softmax(logits, dim=1)
        else:
            probabilities = torch.sigmoid(logits)
        return logits, probabilities

    def _edge_index_from_mask(self, edge_index: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0 or mask.numel() == 0:
            return torch.zeros((2, 0), dtype=torch.long, device=edge_index.device)
        hard_mask = mask > 0.5
        if hard_mask.sum() == 0:
            return torch.zeros((2, 0), dtype=torch.long, device=edge_index.device)
        return edge_index[:, hard_mask]

    def _relation_forward_single(
        self,
        node_embeddings: torch.Tensor,
        observed_edge_index: torch.Tensor,
        aff_edge_index: torch.Tensor,
        cross_edge_index: torch.Tensor,
        pi_aff: torch.Tensor,
        pi_cross: torch.Tensor,
        mode: str,
        num_mc_samples: int,
        generator: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict, list[torch.Tensor] | None]:
        single_node_embeddings = node_embeddings.unsqueeze(0)
        z_obs = self.observed_encoder(single_node_embeddings, observed_edge_index).squeeze(0)

        if mode == "train":
            aff_sample = self.stochastic_sampler.sample(pi_aff, expected_budget=pi_aff.sum(), generator=generator, training=True)
            cross_sample = self.stochastic_sampler.sample(pi_cross, expected_budget=pi_cross.sum(), generator=generator, training=True)
            z_aff = self.affinity_encoder(single_node_embeddings, aff_edge_index, aff_sample.sample).squeeze(0)
            z_cross = self.cross_encoder(single_node_embeddings, cross_edge_index, cross_sample.sample).squeeze(0)
            diagnostics = {
                "sampled_aff_edge_count": aff_sample.sampled_edge_count.detach(),
                "sampled_cross_edge_count": cross_sample.sampled_edge_count.detach(),
            }
            return z_obs, z_aff, z_cross, diagnostics, None

        if mode == "deterministic_test":
            aff_sample = self.stochastic_sampler.deterministic_topk(pi_aff, expected_budget=pi_aff.sum())
            cross_sample = self.stochastic_sampler.deterministic_topk(pi_cross, expected_budget=pi_cross.sum())
            z_aff = self.affinity_encoder(single_node_embeddings, aff_edge_index, aff_sample.sample).squeeze(0)
            z_cross = self.cross_encoder(single_node_embeddings, cross_edge_index, cross_sample.sample).squeeze(0)
            diagnostics = {
                "sampled_aff_edge_count": aff_sample.sampled_edge_count.detach(),
                "sampled_cross_edge_count": cross_sample.sampled_edge_count.detach(),
            }
            return z_obs, z_aff, z_cross, diagnostics, None

        aff_accum = torch.zeros_like(node_embeddings)
        cross_accum = torch.zeros_like(node_embeddings)
        aff_counts = []
        cross_counts = []
        fused_components = []
        for _ in range(num_mc_samples):
            aff_sample = self.stochastic_sampler.sample(pi_aff, expected_budget=pi_aff.sum(), generator=generator, training=False)
            cross_sample = self.stochastic_sampler.sample(pi_cross, expected_budget=pi_cross.sum(), generator=generator, training=False)
            aff_component = self.affinity_encoder(single_node_embeddings, aff_edge_index, aff_sample.sample).squeeze(0)
            cross_component = self.cross_encoder(single_node_embeddings, cross_edge_index, cross_sample.sample).squeeze(0)
            aff_accum = aff_accum + aff_component
            cross_accum = cross_accum + cross_component
            fused_components.append((aff_component, cross_component))
            aff_counts.append(aff_sample.sampled_edge_count.detach())
            cross_counts.append(cross_sample.sampled_edge_count.detach())
        diagnostics = {
            "sampled_aff_edge_count": torch.stack(aff_counts).mean(),
            "sampled_cross_edge_count": torch.stack(cross_counts).mean(),
        }
        return z_obs, aff_accum / num_mc_samples, cross_accum / num_mc_samples, diagnostics, fused_components

    def _semantic_losses(
        self,
        aff_features: torch.Tensor,
        cross_delta_t: torch.Tensor,
        cross_diff: torch.Tensor,
        pi_aff: torch.Tensor,
        pi_cross: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eps = self.config.semantic_prior_eps
        tau = self.config.tau_prior
        if pi_aff.numel() == 0:
            l_sem_aff = pi_aff.new_zeros(())
            l_bin_aff = pi_aff.new_zeros(())
        else:
            aff_prior = ((1.0 + aff_features[:, 0]) / 2.0).clamp(eps, 1.0 - eps)
            l_sem_aff = bernoulli_kl(pi_aff, aff_prior, eps=eps)
            l_bin_aff = bernoulli_entropy(pi_aff, eps=eps)
        if pi_cross.numel() == 0:
            l_sem_cross = pi_cross.new_zeros(())
            l_bin_cross = pi_cross.new_zeros(())
        else:
            cross_prior = (cross_diff.clamp(0.0, 1.0) * torch.exp(-cross_delta_t / tau)).clamp(eps, 1.0 - eps)
            l_sem_cross = bernoulli_kl(pi_cross, cross_prior, eps=eps)
            l_bin_cross = bernoulli_entropy(pi_cross, eps=eps)
        return l_sem_aff + l_sem_cross, l_bin_aff + l_bin_cross

    def compute_loss(self, outputs: dict, batch: DPLSBatch) -> dict:
        l_loc = class_balanced_bce_with_logits(
            outputs["logits"],
            batch.source_labels,
            use_focal_loss=self.config.use_focal_loss,
            focal_gamma=self.config.focal_gamma,
            focal_alpha=self.config.focal_alpha,
        )
        l_sem = outputs["relation_diagnostics"]["l_sem"]
        l_bin = outputs["relation_diagnostics"]["l_bin"]
        total = l_loc + self.config.lambda_sem * l_sem + self.config.lambda_bin * l_bin
        losses = {
            "loss": total,
            "l_loc": l_loc,
            "l_sem": l_sem,
            "l_bin": l_bin,
        }
        if self.config.enable_oracle_calibration:
            oracle = outputs["logits"].new_zeros(())
            losses["oracle_loss"] = oracle
            losses["loss"] = losses["loss"] + self.config.lambda_oracle * oracle
        return losses

    def forward(
        self,
        batch: DPLSBatch,
        mode: str = "train",
        num_mc_samples: int | None = None,
        generator: torch.Generator | None = None,
    ) -> dict:
        batch.validate()
        batch_size, _, num_nodes, _ = batch.snapshots.shape
        node_embeddings, cascade_context = self.graphformer(
            batch.snapshots,
            batch.node_features,
            batch.observed_edge_index,
            batch.snapshot_mask,
        )
        event_context = self.event_encoder(batch.event_embedding, batch.event_text)
        base_fused_embeddings = self.fusion(node_embeddings, event_context)
        propensity_scores = self.propensity(base_fused_embeddings)
        dual_prop = self.dual_propensity(event_context, cascade_context)

        aff_pi_list = []
        cross_pi_list = []
        sampled_aff_edge_index = []
        sampled_cross_edge_index = []
        aff_candidate_counts = []
        cross_candidate_counts = []
        diagnostics = {
            "l_sem_terms": [],
            "l_bin_terms": [],
            "sampled_aff_edge_count": [],
            "sampled_cross_edge_count": [],
        }

        relation_fused_all = []
        mc_probability_rows = []
        mc_logits_rows = []
        mc_samples = num_mc_samples or self.config.mc_num_samples
        for sample_index in range(batch_size):
            behavioral_profiles = self._get_behavioral_profiles(batch, sample_index)
            community_labels = self._get_community_labels(batch, sample_index)
            activation_times = batch.activation_times[sample_index]

            aff_candidates = self.affinity_builder.build(behavioral_profiles=behavioral_profiles, observed_edge_index=None)
            cross_candidates = self.cross_builder.build(
                activation_times=activation_times,
                community_labels=community_labels,
                behavioral_profiles=behavioral_profiles,
                observation_cutoff=float(torch.nan_to_num(activation_times, nan=float("-inf"), posinf=float("-inf")).max().item()),
            )
            aff_candidate_counts.append(torch.tensor(float(aff_candidates.aff_edge_index.shape[1]), device=node_embeddings.device))
            cross_candidate_counts.append(torch.tensor(float(cross_candidates.cross_edge_index.shape[1]), device=node_embeddings.device))

            beta_aff = dual_prop.beta_aff[sample_index: sample_index + 1]
            beta_cross = dual_prop.beta_cross[sample_index: sample_index + 1]
            budget_aff, budget_cross = self.expected_budget(
                beta_aff=beta_aff,
                beta_cross=beta_cross,
                m_aff=aff_candidate_counts[-1].unsqueeze(0),
                m_cross=cross_candidate_counts[-1].unsqueeze(0),
            )

            aff_relation_scores = self.relation_encoder(base_fused_embeddings[sample_index: sample_index + 1], aff_candidates.aff_edge_index)
            cross_relation_scores = self.relation_encoder(base_fused_embeddings[sample_index: sample_index + 1], cross_candidates.cross_edge_index)
            pi_aff = self.implicit_budget(aff_relation_scores, budget_aff.squeeze(0))
            pi_cross = self.implicit_budget(cross_relation_scores, budget_cross.squeeze(0))
            aff_pi_list.append(pi_aff)
            cross_pi_list.append(pi_cross)

            z_obs, z_aff, z_cross, relation_stats, fused_components = self._relation_forward_single(
                node_embeddings=node_embeddings[sample_index],
                observed_edge_index=batch.observed_edge_index,
                aff_edge_index=aff_candidates.aff_edge_index,
                cross_edge_index=cross_candidates.cross_edge_index,
                pi_aff=pi_aff,
                pi_cross=pi_cross,
                mode=mode,
                num_mc_samples=mc_samples,
                generator=generator,
            )
            diagnostics["sampled_aff_edge_count"].append(relation_stats["sampled_aff_edge_count"])
            diagnostics["sampled_cross_edge_count"].append(relation_stats["sampled_cross_edge_count"])

            fused = self.relation_fusion(
                h=node_embeddings[sample_index: sample_index + 1],
                z_obs=z_obs.unsqueeze(0),
                z_aff=z_aff.unsqueeze(0),
                z_cross=z_cross.unsqueeze(0),
            ).squeeze(0)
            relation_fused_all.append(fused)
            if mode == "mc_test" and fused_components is not None:
                prob_samples = []
                for aff_component, cross_component in fused_components:
                    fused_mc = self.relation_fusion(
                        h=node_embeddings[sample_index: sample_index + 1],
                        z_obs=z_obs.unsqueeze(0),
                        z_aff=aff_component.unsqueeze(0),
                        z_cross=cross_component.unsqueeze(0),
                    )
                    logits_mc, prob_mc = self._predict_from_fused(fused_mc)
                    prob_samples.append(prob_mc.squeeze(0))
                mean_prob = torch.stack(prob_samples, dim=0).mean(dim=0)
                mc_probability_rows.append(mean_prob)
                mc_logits_rows.append(torch.logit(mean_prob.clamp(1e-6, 1.0 - 1e-6)))

            l_sem, l_bin = self._semantic_losses(
                aff_features=aff_candidates.aff_candidate_features,
                cross_delta_t=cross_candidates.delta_t,
                cross_diff=cross_candidates.cross_behavior_difference,
                pi_aff=pi_aff,
                pi_cross=pi_cross,
            )
            diagnostics["l_sem_terms"].append(l_sem)
            diagnostics["l_bin_terms"].append(l_bin)

            if mode == "train":
                train_aff = self.stochastic_sampler.sample(pi_aff, expected_budget=budget_aff.squeeze(0), generator=generator, training=True)
                train_cross = self.stochastic_sampler.sample(pi_cross, expected_budget=budget_cross.squeeze(0), generator=generator, training=True)
                sampled_aff_edge_index.append(self._edge_index_from_mask(aff_candidates.aff_edge_index, train_aff.sample))
                sampled_cross_edge_index.append(self._edge_index_from_mask(cross_candidates.cross_edge_index, train_cross.sample))
            elif mode == "deterministic_test":
                det_aff = self.stochastic_sampler.deterministic_topk(pi_aff, budget_aff.squeeze(0))
                det_cross = self.stochastic_sampler.deterministic_topk(pi_cross, budget_cross.squeeze(0))
                sampled_aff_edge_index.append(self._edge_index_from_mask(aff_candidates.aff_edge_index, det_aff.sample))
                sampled_cross_edge_index.append(self._edge_index_from_mask(cross_candidates.cross_edge_index, det_cross.sample))
            else:
                sampled_aff_edge_index.append(aff_candidates.aff_edge_index)
                sampled_cross_edge_index.append(cross_candidates.cross_edge_index)

        relation_fused_embeddings = torch.stack(relation_fused_all, dim=0)
        logits, probabilities = self._predict_from_fused(relation_fused_embeddings)
        if mode == "mc_test":
            probabilities = torch.stack(mc_probability_rows, dim=0)
            logits = torch.stack(mc_logits_rows, dim=0)
        diagnostics["l_sem"] = torch.stack(diagnostics["l_sem_terms"]).mean() if diagnostics["l_sem_terms"] else logits.new_zeros(())
        diagnostics["l_bin"] = torch.stack(diagnostics["l_bin_terms"]).mean() if diagnostics["l_bin_terms"] else logits.new_zeros(())
        diagnostics["sampled_aff_edge_count"] = torch.stack(diagnostics["sampled_aff_edge_count"]) if diagnostics["sampled_aff_edge_count"] else logits.new_zeros((0,))
        diagnostics["sampled_cross_edge_count"] = torch.stack(diagnostics["sampled_cross_edge_count"]) if diagnostics["sampled_cross_edge_count"] else logits.new_zeros((0,))
        diagnostics["oracle"] = bool(self.config.enable_oracle_calibration)

        outputs = {
            "logits": logits,
            "probabilities": probabilities,
            "node_embeddings": relation_fused_embeddings,
            "event_context": event_context,
            "cascade_context": cascade_context,
            "beta_aff": dual_prop.beta_aff,
            "beta_cross": dual_prop.beta_cross,
            "budget_aff": self.config.rho_max_aff * torch.stack(aff_candidate_counts).to(logits.dtype) * dual_prop.beta_aff,
            "budget_cross": self.config.rho_max_cross * torch.stack(cross_candidate_counts).to(logits.dtype) * dual_prop.beta_cross,
            "pi_aff": aff_pi_list,
            "pi_cross": cross_pi_list,
            "sampled_aff_edge_index": sampled_aff_edge_index,
            "sampled_cross_edge_index": sampled_cross_edge_index,
            "aff_candidate_count": torch.stack(aff_candidate_counts).long(),
            "cross_candidate_count": torch.stack(cross_candidate_counts).long(),
            "relation_diagnostics": diagnostics,
            "propensity_scores": propensity_scores,
            "source_logits": logits,
            "source_probabilities": probabilities,
        }
        outputs.update(self.compute_loss(outputs, batch))
        return outputs

    def predict_sources(self, batch: DPLSBatch, budget: int | None = None) -> torch.Tensor:
        outputs = self.forward(batch, mode="deterministic_test")
        probabilities = outputs["probabilities"]
        if self.config.known_source_count is not None:
            k = self.config.known_source_count
        elif budget is not None:
            k = budget
        else:
            k = None
        if self.config.source_prediction_mode == "softmax":
            result = torch.zeros_like(probabilities)
            top_indices = torch.argmax(probabilities, dim=1, keepdim=True)
            result.scatter_(1, top_indices, 1.0)
            return result
        if k is not None:
            return self.budget_projection(probabilities, k)
        return (probabilities >= self.config.validation_threshold).to(probabilities.dtype)
