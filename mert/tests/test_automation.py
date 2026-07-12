from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from mert_mapper.automation import (
    PredictedSegment,
    build_automation,
    smooth_normalized,
)
from mert_mapper.schema import LabelSchema


ROOT = Path(__file__).resolve().parents[1]


class AutomationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = LabelSchema.load(ROOT / "configs" / "label_schema_v0.json")

    def test_ema_does_not_increase_total_variation(self) -> None:
        values = np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        smoothed = smooth_normalized(values, alpha=0.4)
        original_variation = np.abs(np.diff(values, axis=0)).sum()
        smoothed_variation = np.abs(np.diff(smoothed, axis=0)).sum()
        self.assertLessEqual(float(smoothed_variation), float(original_variation))

    def test_build_automation_sorts_events_and_denormalizes(self) -> None:
        segments = [
            PredictedSegment(
                sample_id="song_000005_000010",
                start_sec=5.0,
                end_sec=10.0,
                normalized_parameters=np.ones(4, dtype=np.float32),
                preset_index=3,
            ),
            PredictedSegment(
                sample_id="song_000000_000005",
                start_sec=0.0,
                end_sec=5.0,
                normalized_parameters=np.zeros(4, dtype=np.float32),
                preset_index=1,
            ),
        ]
        value = build_automation(
            audio_id="song",
            segments=segments,
            schema=self.schema,
            model_version="test",
            ema_alpha=0.5,
        )
        events = value["events"]
        self.assertEqual([event["time_sec"] for event in events], [0.0, 5.0])
        self.assertEqual(events[0]["global"]["distance_m"], 0.5)
        self.assertAlmostEqual(events[1]["global"]["distance_m"], 2.75)
        self.assertEqual(events[1]["scene_preset"], "chorus_wide")


if __name__ == "__main__":
    unittest.main()

