import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.config import DPLSConfig
from dpls.fusion import FixedRelationFusion
from dpls.relation_encoder import (
    AffinityRelationEncoder,
    CrossCommunityRelationEncoder,
    ObservedRelationEncoder,
)


class TestEmptyRelation(unittest.TestCase):
    def test_empty_relation_edge_index(self) -> None:
        config = DPLSConfig(hidden_dim=16, num_attention_heads=4)
        node_embeddings = torch.zeros(1, 4, 16)
        edge_index = torch.zeros((2, 0), dtype=torch.long)

        obs_encoder = ObservedRelationEncoder(config)
        aff_encoder = AffinityRelationEncoder(config)
        cross_encoder = CrossCommunityRelationEncoder(config)

        obs = obs_encoder(node_embeddings, edge_index)
        aff = aff_encoder(node_embeddings, edge_index, torch.zeros((0,), dtype=torch.float32))
        cross = cross_encoder(node_embeddings, edge_index, torch.zeros((0,), dtype=torch.float32))

        self.assertTrue(torch.equal(obs, torch.zeros_like(node_embeddings)))
        self.assertTrue(torch.equal(aff, torch.zeros_like(node_embeddings)))
        self.assertTrue(torch.equal(cross, torch.zeros_like(node_embeddings)))

    def test_fusion_shape_is_correct(self) -> None:
        config = DPLSConfig(hidden_dim=16, num_attention_heads=4)
        fusion = FixedRelationFusion(config)
        h = torch.randn(2, 5, 16)
        z_obs = torch.randn(2, 5, 16)
        z_aff = torch.randn(2, 5, 16)
        z_cross = torch.randn(2, 5, 16)
        out = fusion(h, z_obs, z_aff, z_cross)
        self.assertEqual(out.shape, (2, 5, 16))
