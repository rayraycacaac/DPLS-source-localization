import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dpls.config import DPLSConfig
from dpls.event_encoder import FrozenEventEncoder, sanitize_event_text


class TestEventEncoderFreeze(unittest.TestCase):
    def test_sanitize_event_text(self) -> None:
        raw = "Root user_id:123 forwarded from @origin https://example.com source node 12 keeps rumor"
        sanitized = sanitize_event_text(raw)
        self.assertNotIn("root", sanitized.lower())
        self.assertNotIn("user_id", sanitized.lower())
        self.assertNotIn("@origin", sanitized.lower())
        self.assertNotIn("https://", sanitized.lower())
        self.assertNotIn("source node 12", sanitized.lower())

    def test_frozen_backend_has_no_gradient(self) -> None:
        config = DPLSConfig(
            event_encoder_backend="sentence_transformer",
            cached_event_embedding_dim=8,
            hidden_dim=16,
            num_attention_heads=4,
        )
        encoder = FrozenEventEncoder(config)
        outputs = encoder(event_embedding=None, event_text=["hello world", "hello rumor"])
        loss = outputs.sum()
        loss.backward()

        self.assertIsNotNone(encoder.projection.weight.grad)
        backend_grad_found = False
        for parameter in encoder.backend.parameters():
            if parameter.grad is not None:
                backend_grad_found = True
                break
            self.assertFalse(parameter.requires_grad)
        self.assertFalse(backend_grad_found)

    def test_cached_backend_accepts_controlled_embedding(self) -> None:
        config = DPLSConfig(event_encoder_backend="cached", cached_event_embedding_dim=8, hidden_dim=16, num_attention_heads=4)
        encoder = FrozenEventEncoder(config)
        embedding = torch.ones(2, 8)
        outputs = encoder(event_embedding=embedding, event_text=["@user root text", "safe text"])
        self.assertEqual(outputs.shape, (2, 16))


if __name__ == "__main__":
    unittest.main()
