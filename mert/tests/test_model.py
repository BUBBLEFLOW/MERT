from __future__ import annotations

import importlib.util
import unittest


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "torch is not installed")
class ModelTests(unittest.TestCase):
    def test_forward_shapes_and_bounds(self) -> None:
        import torch

        from mert_mapper.model import SpatialMappingMLP

        model = SpatialMappingMLP(
            input_dim=1024,
            hidden_dims=(256, 128),
            continuous_dim=4,
            preset_count=8,
            dropout=0.1,
        )
        continuous, logits = model(torch.randn(3, 1024))
        self.assertEqual(tuple(continuous.shape), (3, 4))
        self.assertEqual(tuple(logits.shape), (3, 8))
        self.assertTrue(bool(torch.all((continuous >= 0) & (continuous <= 1))))


if __name__ == "__main__":
    unittest.main()

