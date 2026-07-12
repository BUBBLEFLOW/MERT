from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from mert_mapper.schema import LabelSchema


ROOT = Path(__file__).resolve().parents[1]


class LabelSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = LabelSchema.load(ROOT / "configs" / "label_schema_v0.json")

    def test_parameter_order_is_frozen(self) -> None:
        self.assertEqual(
            self.schema.parameter_names,
            ("width", "distance_m", "room_size", "reverb_send"),
        )

    def test_normalization_round_trip(self) -> None:
        original = {
            "width": 0.25,
            "distance_m": 2.75,
            "room_size": 0.75,
            "reverb_send": 0.5,
        }
        normalized = self.schema.normalize_global(original)
        np.testing.assert_allclose(normalized, [0.25, 0.5, 0.75, 0.5])
        restored = self.schema.denormalize_global(normalized)
        for name, value in original.items():
            self.assertAlmostEqual(restored[name], value, places=6)

    def test_invalid_label_is_rejected(self) -> None:
        label = {
            "schema_version": self.schema.schema_version,
            "sample_id": "sample-1",
            "scene_preset": "verse_narrow",
            "global": {
                "width": 1.5,
                "distance_m": 1.0,
                "room_size": 0.2,
                "reverb_send": 0.2,
            },
        }
        with self.assertRaisesRegex(ValueError, "outside"):
            self.schema.validate_label(label)

    def test_unknown_preset_is_rejected(self) -> None:
        label = {
            "schema_version": self.schema.schema_version,
            "sample_id": "sample-1",
            "scene_preset": "not_a_real_preset",
            "global": {
                "width": 0.5,
                "distance_m": 1.0,
                "room_size": 0.2,
                "reverb_send": 0.2,
            },
        }
        with self.assertRaisesRegex(ValueError, "Unknown scene_preset"):
            self.schema.validate_label(label)


if __name__ == "__main__":
    unittest.main()

