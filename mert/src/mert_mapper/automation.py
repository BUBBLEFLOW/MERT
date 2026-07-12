from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .schema import LabelSchema


@dataclass(frozen=True)
class PredictedSegment:
    sample_id: str
    start_sec: float
    end_sec: float
    normalized_parameters: np.ndarray
    preset_index: int


def smooth_normalized(values: np.ndarray, *, alpha: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected [time, parameters], got shape {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Predictions contain NaN or infinity")
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    result = np.clip(array, 0.0, 1.0).copy()
    for index in range(1, len(result)):
        result[index] = alpha * result[index] + (1.0 - alpha) * result[index - 1]
    return result


def build_automation(
    *,
    audio_id: str,
    segments: Sequence[PredictedSegment],
    schema: LabelSchema,
    model_version: str,
    ema_alpha: float = 0.4,
) -> dict[str, Any]:
    if not audio_id:
        raise ValueError("audio_id cannot be empty")
    if not segments:
        raise ValueError("At least one predicted segment is required")
    ordered = sorted(segments, key=lambda item: (item.start_sec, item.end_sec))
    for item in ordered:
        if (
            not math.isfinite(item.start_sec)
            or not math.isfinite(item.end_sec)
            or item.start_sec < 0
            or item.end_sec <= item.start_sec
        ):
            raise ValueError(f"Invalid event time for {item.sample_id}")
        if not 0 <= item.preset_index < len(schema.presets):
            raise ValueError(f"Invalid preset index for {item.sample_id}")
        shape = np.asarray(item.normalized_parameters).shape
        expected = (len(schema.continuous_parameters),)
        if shape != expected:
            raise ValueError(
                f"Expected prediction shape {expected}, got {shape} for {item.sample_id}"
            )

    normalized = np.stack(
        [np.asarray(item.normalized_parameters, dtype=np.float32) for item in ordered]
    )
    smoothed = smooth_normalized(normalized, alpha=ema_alpha)
    durations = [item.end_sec - item.start_sec for item in ordered]
    analysis_window_sec = float(np.median(np.asarray(durations, dtype=np.float64)))

    events: list[dict[str, Any]] = []
    for item, values in zip(ordered, smoothed, strict=True):
        events.append(
            {
                "sample_id": item.sample_id,
                "time_sec": float(item.start_sec),
                "duration_sec": float(item.end_sec - item.start_sec),
                "scene_preset": schema.presets[item.preset_index],
                "global": schema.denormalize_global(values),
            }
        )
    return {
        "schema_version": schema.schema_version,
        "model_version": model_version,
        "audio_id": audio_id,
        "analysis_window_sec": analysis_window_sec,
        "events": events,
    }


def write_json_atomic(path: str | Path, value: Any) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary_path, output_path)

