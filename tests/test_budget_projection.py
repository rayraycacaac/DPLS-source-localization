import os
import sys
import unittest

import torch
from torch.autograd import gradcheck

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.budget_projection import BudgetProjection, ImplicitBudgetProjection
from dpls.config import DPLSConfig
from dpls.propensity import DualPropensityController, ExpectedEdgeBudget


class TestBudgetProjection(unittest.TestCase):
    def test_budget_projection_keeps_topk(self) -> None:
        projector = BudgetProjection()
        scores = torch.tensor([[0.1, 0.9, 0.3, 0.8]], dtype=torch.float32)
        projected = projector(scores, budget=2)
        self.assertEqual(projected.sum().item(), 2.0)
        self.assertEqual(projected.shape, scores.shape)

    def test_implicit_projection_matches_budget(self) -> None:
        projector = ImplicitBudgetProjection(temperature=0.7, num_bisection_steps=64)
        scores = torch.tensor([0.3, 1.0, -0.2, 2.0, 0.7], dtype=torch.float64)
        budget = torch.tensor(2.5, dtype=torch.float64)
        pi = projector(scores, budget)
        self.assertLess(abs(float(pi.sum().item() - budget.item())), 1e-4)

    def test_beta_near_zero_has_finite_gradient(self) -> None:
        config = DPLSConfig(hidden_dim=8, num_attention_heads=4)
        controller = DualPropensityController(config, epsilon_beta=1e-6, delta_beta=1e-4)
        controller.train()
        with torch.no_grad():
            controller.aff_q.weight.fill_(-20.0)
            controller.aff_q.bias.fill_(-20.0)
            controller.aff_r.weight.zero_()
            controller.aff_r.bias.zero_()
            controller.cross_q.weight.zero_()
            controller.cross_q.bias.zero_()
            controller.cross_r.weight.zero_()
            controller.cross_r.bias.zero_()
        q_e = torch.zeros(2, 8, requires_grad=True)
        r_e = torch.zeros(2, 8, requires_grad=True)
        outputs = controller(q_e, r_e)
        loss = outputs.beta_aff.sum()
        loss.backward()
        self.assertTrue(torch.isfinite(q_e.grad).all())
        self.assertTrue(torch.isfinite(r_e.grad).all())

    def test_betas_can_both_be_high(self) -> None:
        config = DPLSConfig(hidden_dim=8, num_attention_heads=4)
        controller = DualPropensityController(config)
        controller.eval()
        with torch.no_grad():
            for module in [controller.aff_q, controller.aff_r, controller.cross_q, controller.cross_r]:
                module.weight.fill_(2.0)
                module.bias.fill_(2.0)
        q_e = torch.ones(1, 8)
        r_e = torch.ones(1, 8)
        outputs = controller(q_e, r_e)
        self.assertGreater(float(outputs.beta_aff.item()), 0.9)
        self.assertGreater(float(outputs.beta_cross.item()), 0.9)

    def test_betas_can_both_be_low(self) -> None:
        config = DPLSConfig(hidden_dim=8, num_attention_heads=4)
        controller = DualPropensityController(config, delta_beta=0.2)
        controller.eval()
        with torch.no_grad():
            for module in [controller.aff_q, controller.aff_r, controller.cross_q, controller.cross_r]:
                module.weight.fill_(-2.0)
                module.bias.fill_(-2.0)
        q_e = torch.ones(1, 8)
        r_e = torch.ones(1, 8)
        outputs = controller(q_e, r_e)
        self.assertEqual(float(outputs.beta_aff.item()), 0.0)
        self.assertEqual(float(outputs.beta_cross.item()), 0.0)

    def test_aff_logit_does_not_force_cross_beta_change(self) -> None:
        config = DPLSConfig(hidden_dim=8, num_attention_heads=4)
        controller = DualPropensityController(config)
        controller.train()
        q_e = torch.randn(1, 8)
        r_e = torch.randn(1, 8)
        outputs_a = controller(q_e, r_e)
        with torch.no_grad():
            controller.aff_q.bias.add_(5.0)
        outputs_b = controller(q_e, r_e)
        self.assertNotEqual(float(outputs_a.beta_aff.item()), float(outputs_b.beta_aff.item()))
        self.assertAlmostEqual(float(outputs_a.beta_cross.item()), float(outputs_b.beta_cross.item()), places=6)

    def test_gradcheck_passes(self) -> None:
        projector = ImplicitBudgetProjection(temperature=0.9, num_bisection_steps=80, eps=1e-10)
        scores = torch.tensor([0.1, -0.4, 1.2, 0.7], dtype=torch.float64, requires_grad=True)
        budget = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
        self.assertTrue(gradcheck(lambda s, b: projector(s, b), (scores, budget), eps=1e-6, atol=1e-4, rtol=1e-3))

    def test_empty_scores_return_empty_tensor(self) -> None:
        projector = ImplicitBudgetProjection()
        scores = torch.zeros((0,), dtype=torch.float32)
        budget = torch.tensor(0.0, dtype=torch.float32)
        pi = projector(scores, budget)
        self.assertEqual(pi.shape, (0,))

    def test_gradients_are_finite(self) -> None:
        projector = ImplicitBudgetProjection(temperature=0.8)
        scores = torch.tensor([0.1, 0.3, -0.2, 2.0], dtype=torch.float64, requires_grad=True)
        budget = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
        pi = projector(scores, budget)
        loss = (pi.pow(2)).sum()
        grad_scores, grad_budget = torch.autograd.grad(loss, (scores, budget))
        self.assertTrue(torch.isfinite(grad_scores).all())
        self.assertTrue(torch.isfinite(grad_budget).all())

    def test_expected_edge_budget(self) -> None:
        module = ExpectedEdgeBudget(rho_max_aff=0.5, rho_max_cross=0.25)
        beta_aff = torch.tensor([0.2, 0.8], dtype=torch.float32)
        beta_cross = torch.tensor([0.1, 0.4], dtype=torch.float32)
        m_aff = torch.tensor([10.0, 20.0], dtype=torch.float32)
        m_cross = torch.tensor([8.0, 12.0], dtype=torch.float32)
        b_aff, b_cross = module(beta_aff, beta_cross, m_aff, m_cross)
        self.assertTrue(torch.allclose(b_aff, torch.tensor([1.0, 8.0])))
        self.assertTrue(torch.allclose(b_cross, torch.tensor([0.2, 1.2])))


if __name__ == "__main__":
    unittest.main()
