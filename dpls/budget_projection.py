import torch


class BudgetProjection:
    def __call__(self, scores: torch.Tensor, budget: int) -> torch.Tensor:
        # scores: [batch_size, num_nodes]
        # return: [batch_size, num_nodes]
        if scores.dim() != 2:
            raise ValueError("scores must have shape [batch_size, num_nodes]")
        if budget <= 0:
            raise ValueError("budget must be positive")
        topk = min(budget, scores.shape[1])
        indices = torch.topk(scores, k=topk, dim=1).indices
        projected = torch.zeros_like(scores, dtype=torch.float32)
        projected.scatter_(1, indices, 1.0)
        return projected


class _ImplicitBudgetProjectionFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        standardized_scores: torch.Tensor,
        budget: torch.Tensor,
        temperature: torch.Tensor,
        num_bisection_steps: int,
        eps: float,
    ) -> torch.Tensor:
        # standardized_scores: [num_candidates]
        # budget: scalar tensor
        if standardized_scores.dim() != 1:
            raise ValueError("standardized_scores must have shape [num_candidates]")
        if standardized_scores.numel() == 0:
            empty = standardized_scores.new_zeros((0,))
            ctx.save_for_backward(empty, empty, budget.reshape(()), temperature.reshape(()))
            ctx.eps = eps
            return empty

        temperature_value = temperature.reshape(()).clamp_min(eps)
        budget_value = budget.reshape(()).clamp(min=0.0, max=float(standardized_scores.numel()))

        lower = standardized_scores.min() - 20.0 * temperature_value
        upper = standardized_scores.max() + 20.0 * temperature_value

        for _ in range(int(num_bisection_steps)):
            midpoint = (lower + upper) / 2.0
            probabilities = torch.sigmoid((standardized_scores - midpoint) / temperature_value)
            total = probabilities.sum()
            if bool(total > budget_value):
                lower = midpoint
            else:
                upper = midpoint

        lambda_star = (lower + upper) / 2.0
        probabilities = torch.sigmoid((standardized_scores - lambda_star) / temperature_value)
        ctx.save_for_backward(probabilities, standardized_scores, budget_value, temperature_value)
        ctx.eps = eps
        return probabilities

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        probabilities, standardized_scores, budget_value, temperature = ctx.saved_tensors
        eps = ctx.eps
        if probabilities.numel() == 0:
            return standardized_scores.new_zeros((0,)), budget_value.new_zeros(()), None, None, None

        q = probabilities * (1.0 - probabilities)
        q_sum = q.sum()
        weighted_grad = (grad_output * q).sum()
        grad_scores = q / temperature * (grad_output - weighted_grad / (q_sum + eps))
        grad_budget = weighted_grad / (q_sum + eps)
        return grad_scores, grad_budget.reshape_as(budget_value), None, None, None


class ImplicitBudgetProjection(torch.nn.Module):
    def __init__(self, temperature: float = 1.0, num_bisection_steps: int = 48, eps: float = 1e-8) -> None:
        super().__init__()
        self.temperature = float(temperature)
        self.num_bisection_steps = int(num_bisection_steps)
        self.eps = float(eps)

    def forward(self, scores: torch.Tensor, budget: torch.Tensor | float) -> torch.Tensor:
        # scores: [num_candidates]
        # budget: scalar
        if scores.dim() != 1:
            raise ValueError("scores must have shape [num_candidates]")
        if scores.numel() == 0:
            return scores.new_zeros((0,))

        if not torch.is_tensor(budget):
            budget_tensor = scores.new_tensor(float(budget))
        else:
            budget_tensor = budget.to(device=scores.device, dtype=scores.dtype).reshape(())

        if not torch.isfinite(budget_tensor):
            raise ValueError("budget must be finite")
        if budget_tensor.item() < 0:
            raise ValueError("budget must be non-negative")

        score_mean = scores.mean()
        score_std = scores.std(unbiased=False)
        standardized_scores = (scores - score_mean) / (score_std + self.eps)
        temperature_tensor = scores.new_tensor(self.temperature)
        return _ImplicitBudgetProjectionFunction.apply(
            standardized_scores,
            budget_tensor,
            temperature_tensor,
            self.num_bisection_steps,
            self.eps,
        )
