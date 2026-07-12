from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    minimum: float
    maximum: float
    unit: str

    @property
    def span(self) -> float:
        return self.maximum - self.minimum


@dataclass(frozen=True)
class LabelSchema:
    schema_version: str
    feature_dim: int
    continuous_parameters: tuple[ParameterSpec, ...]
    presets: tuple[str, ...]
    hidden_dims: tuple[int, ...]
    dropout: float

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "LabelSchema":
        try:
            parameters = tuple(
                ParameterSpec(
                    name=str(item["name"]),
                    minimum=float(item["minimum"]),
                    maximum=float(item["maximum"]),
                    unit=str(item.get("unit", "")),
                )
                for item in raw["continuous_parameters"]
            )
            model = raw["model"]
            schema = cls(
                schema_version=str(raw["schema_version"]),
                feature_dim=int(raw["feature_dim"]),
                continuous_parameters=parameters,
                presets=tuple(str(value) for value in raw["presets"]),
                hidden_dims=tuple(int(value) for value in model["hidden_dims"]),
                dropout=float(model["dropout"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid label schema: {exc}") from exc
        schema._validate_definition()
        return schema

    @classmethod
    def load(cls, path: str | Path) -> "LabelSchema":
        schema_path = Path(path)
        with schema_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("The schema root must be a JSON object")
        return cls.from_dict(raw)

    def _validate_definition(self) -> None:
        if not self.schema_version:
            raise ValueError("schema_version cannot be empty")
        if self.feature_dim <= 0:
            raise ValueError("feature_dim must be positive")
        if not self.continuous_parameters:
            raise ValueError("At least one continuous parameter is required")
        parameter_names = [item.name for item in self.continuous_parameters]
        if len(parameter_names) != len(set(parameter_names)):
            raise ValueError("Continuous parameter names must be unique")
        for item in self.continuous_parameters:
            if not item.name:
                raise ValueError("Continuous parameter names cannot be empty")
            if not math.isfinite(item.minimum) or not math.isfinite(item.maximum):
                raise ValueError(f"Non-finite range for parameter {item.name}")
            if item.maximum <= item.minimum:
                raise ValueError(f"Invalid range for parameter {item.name}")
        if not self.presets or len(self.presets) != len(set(self.presets)):
            raise ValueError("Preset names must be non-empty and unique")
        if any(not value for value in self.presets):
            raise ValueError("Preset names cannot be empty")
        if not self.hidden_dims or any(value <= 0 for value in self.hidden_dims):
            raise ValueError("model.hidden_dims must contain positive integers")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("model.dropout must be in [0, 1)")

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(item.name for item in self.continuous_parameters)

    @property
    def preset_to_index(self) -> dict[str, int]:
        return {name: index for index, name in enumerate(self.presets)}

    def validate_label(
        self,
        label: Mapping[str, Any],
        *,
        expected_sample_id: str | None = None,
    ) -> None:
        if label.get("schema_version") != self.schema_version:
            raise ValueError(
                f"Expected schema_version={self.schema_version!r}, "
                f"got {label.get('schema_version')!r}"
            )
        sample_id = label.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("label.sample_id must be a non-empty string")
        if expected_sample_id is not None and sample_id != expected_sample_id:
            raise ValueError(
                f"Label sample_id {sample_id!r} does not match "
                f"manifest sample_id {expected_sample_id!r}"
            )
        preset = label.get("scene_preset")
        if preset not in self.preset_to_index:
            raise ValueError(f"Unknown scene_preset: {preset!r}")
        global_values = label.get("global")
        if not isinstance(global_values, Mapping):
            raise ValueError("label.global must be a JSON object")
        for spec in self.continuous_parameters:
            value = global_values.get(spec.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"global.{spec.name} must be a number")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"global.{spec.name} must be finite")
            if not spec.minimum <= numeric <= spec.maximum:
                raise ValueError(
                    f"global.{spec.name}={numeric} is outside "
                    f"[{spec.minimum}, {spec.maximum}]"
                )

    def normalize_global(self, global_values: Mapping[str, Any]) -> np.ndarray:
        normalized: list[float] = []
        for spec in self.continuous_parameters:
            value = global_values.get(spec.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"global.{spec.name} must be a number")
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"global.{spec.name} must be finite")
            if not spec.minimum <= numeric <= spec.maximum:
                raise ValueError(
                    f"global.{spec.name}={numeric} is outside "
                    f"[{spec.minimum}, {spec.maximum}]"
                )
            normalized.append((numeric - spec.minimum) / spec.span)
        return np.asarray(normalized, dtype=np.float32)

    def denormalize_global(self, values: Sequence[float]) -> dict[str, float]:
        array = np.asarray(values, dtype=np.float64)
        expected_shape = (len(self.continuous_parameters),)
        if array.shape != expected_shape:
            raise ValueError(f"Expected normalized shape {expected_shape}, got {array.shape}")
        if not np.isfinite(array).all():
            raise ValueError("Normalized predictions must be finite")
        array = np.clip(array, 0.0, 1.0)
        return {
            spec.name: float(spec.minimum + value * spec.span)
            for spec, value in zip(self.continuous_parameters, array, strict=True)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "feature_dim": self.feature_dim,
            "continuous_parameters": [
                {
                    "name": item.name,
                    "minimum": item.minimum,
                    "maximum": item.maximum,
                    "unit": item.unit,
                }
                for item in self.continuous_parameters
            ],
            "presets": list(self.presets),
            "model": {
                "hidden_dims": list(self.hidden_dims),
                "dropout": self.dropout,
            },
        }


def load_json_object(path: str | Path) -> dict[str, Any]:
    json_path = Path(path)
    with json_path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {json_path}")
    return value

