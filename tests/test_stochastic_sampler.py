import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.stochastic_sampler import StraightThroughBernoulliSampler


class TestStochasticSampler(unittest.TestCase):
    def test_sampler_returns_binary_shape(self) -> None:
        sampler = StraightThroughBernoulliSampler()
        pi = torch.tensor([0.9, 0.1, 0.5], dtype=torch.float32, requires_grad=True)
        outputs = sampler.sample(pi=pi, expected_budget=torch.tensor(1.5), training=True)
        self.assertEqual(outputs.sample.shape, pi.shape)
        self.assertTrue(torch.all((outputs.sample == 0) | (outputs.sample == 1)))

    def test_sampler_has_gradient_wrt_pi(self) -> None:
        sampler = StraightThroughBernoulliSampler()
        generator = torch.Generator().manual_seed(123)
        pi = torch.tensor([0.2, 0.8, 0.5], dtype=torch.float32, requires_grad=True)
        outputs = sampler.sample(pi=pi, expected_budget=1.5, generator=generator, training=True)
        loss = outputs.sample.sum()
        loss.backward()
        self.assertTrue(torch.isfinite(pi.grad).all())

    def test_sampling_average_edge_count_matches_budget_in_expectation(self) -> None:
        sampler = StraightThroughBernoulliSampler()
        pi = torch.full((4,), 0.5, dtype=torch.float32)
        generator = torch.Generator().manual_seed(7)
        counts = []
        for _ in range(400):
            outputs = sampler.sample(pi=pi, expected_budget=2.0, generator=generator, training=False)
            counts.append(float(outputs.sampled_edge_count.item()))
        average_count = sum(counts) / len(counts)
        self.assertLess(abs(average_count - 2.0), 0.2)

    def test_fixed_seed_is_reproducible(self) -> None:
        sampler = StraightThroughBernoulliSampler()
        pi = torch.tensor([0.3, 0.7, 0.4, 0.9], dtype=torch.float32)
        gen_a = torch.Generator().manual_seed(99)
        gen_b = torch.Generator().manual_seed(99)
        out_a = sampler.sample(pi=pi, expected_budget=2.3, generator=gen_a, training=False)
        out_b = sampler.sample(pi=pi, expected_budget=2.3, generator=gen_b, training=False)
        self.assertTrue(torch.equal(out_a.sample, out_b.sample))


if __name__ == "__main__":
    unittest.main()
