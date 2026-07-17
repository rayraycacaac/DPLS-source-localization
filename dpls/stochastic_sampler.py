from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class SamplerOutputs:
    sample: torch.Tensor
    sampled_edge_count: torch.Tensor
    expected_budget: torch.Tensor


class StraightThroughBernoulliSampler:
    def sample(
        self,
        pi: torch.Tensor,
        expected_budget: torch.Tensor | float,
        generator: Optional[torch.Generator] = None,
        training: bool = True,
    ) -> SamplerOutputs:
        # pi: [num_edges]
        # sample: [num_edges]
        if pi.dim() != 1:
            raise ValueError("pi must have shape [num_edges]")
        if not torch.all((pi >= 0) & (pi <= 1)):
            raise ValueError("pi must be within [0, 1]")

        if not torch.is_tensor(expected_budget):
            expected_budget_tensor = pi.new_tensor(float(expected_budget))
        else:
            expected_budget_tensor = expected_budget.to(device=pi.device, dtype=pi.dtype).reshape(())

        if pi.numel() == 0:
            empty = pi.new_zeros((0,))
            return SamplerOutputs(
                sample=empty,
                sampled_edge_count=pi.new_zeros((), dtype=pi.dtype),
                expected_budget=expected_budget_tensor,
            )

        if training:
            uniforms = torch.rand(
                pi.shape,
                generator=generator,
                device=pi.device,
                dtype=pi.dtype,
            )
            hard = (uniforms < pi).to(pi.dtype)
            sample = (hard - pi).detach() + pi
            forward_value = hard
        else:
            forward_value = torch.bernoulli(pi, generator=generator)
            sample = forward_value

        sampled_edge_count = forward_value.sum()
        return SamplerOutputs(
            sample=sample,
            sampled_edge_count=sampled_edge_count,
            expected_budget=expected_budget_tensor,
        )

    def monte_carlo_average(
        self,
        pi: torch.Tensor,
        expected_budget: torch.Tensor | float,
        predictor_fn: Callable[[torch.Tensor], torch.Tensor],
        num_samples: int = 10,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        outputs = []
        for _ in range(num_samples):
            sample = self.sample(
                pi=pi,
                expected_budget=expected_budget,
                generator=generator,
                training=False,
            ).sample
            outputs.append(predictor_fn(sample))
        return torch.stack(outputs, dim=0).mean(dim=0)

    def deterministic_topk(self, pi: torch.Tensor, expected_budget: torch.Tensor | float) -> SamplerOutputs:
        if pi.dim() != 1:
            raise ValueError("pi must have shape [num_edges]")
        if not torch.is_tensor(expected_budget):
            expected_budget_tensor = pi.new_tensor(float(expected_budget))
        else:
            expected_budget_tensor = expected_budget.to(device=pi.device, dtype=pi.dtype).reshape(())
        if pi.numel() == 0:
            empty = pi.new_zeros((0,))
            return SamplerOutputs(empty, pi.new_zeros(()), expected_budget_tensor)
        k = int(torch.round(expected_budget_tensor).item())
        k = max(0, min(k, pi.numel()))
        sample = torch.zeros_like(pi)
        if k > 0:
            indices = torch.topk(pi, k=k, dim=0).indices
            sample[indices] = 1.0
        return SamplerOutputs(
            sample=sample,
            sampled_edge_count=sample.sum(),
            expected_budget=expected_budget_tensor,
        )


class StochasticSampler(StraightThroughBernoulliSampler):
    pass
