from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from .model import SpatialMappingMLP
from .schema import LabelSchema


CHECKPOINT_FORMAT = "mert_spatial_mapper_checkpoint_v1"


def save_checkpoint(
    path: str | Path,
    *,
    model: SpatialMappingMLP,
    schema: LabelSchema,
    model_version: str,
    epoch: int,
    validation_loss: float,
    seed: int,
) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_format": CHECKPOINT_FORMAT,
        "model_version": model_version,
        "model_state": model.state_dict(),
        "schema": schema.to_dict(),
        "epoch": int(epoch),
        "validation_loss": float(validation_loss),
        "seed": int(seed),
    }
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, temporary_path)
    os.replace(temporary_path, output_path)


def load_checkpoint(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[SpatialMappingMLP, LabelSchema, dict[str, Any]]:
    checkpoint_path = Path(path)
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or payload.get("checkpoint_format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")
    schema_raw = payload.get("schema")
    if not isinstance(schema_raw, dict):
        raise ValueError("Checkpoint does not contain a valid schema snapshot")
    schema = LabelSchema.from_dict(schema_raw)
    model = SpatialMappingMLP(
        input_dim=schema.feature_dim,
        hidden_dims=schema.hidden_dims,
        continuous_dim=len(schema.continuous_parameters),
        preset_count=len(schema.presets),
        dropout=schema.dropout,
    )
    model_state = payload.get("model_state")
    if not isinstance(model_state, dict):
        raise ValueError("Checkpoint does not contain model_state")
    model.load_state_dict(model_state, strict=True)
    model.to(device)
    model.eval()
    return model, schema, payload

