from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from mert_mapper.automation import write_json_atomic
from mert_mapper.checkpoint import save_checkpoint
from mert_mapper.dataset import MappingDataset, read_manifest
from mert_mapper.mert import resolve_device
from mert_mapper.model import SpatialMappingMLP
from mert_mapper.schema import LabelSchema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MVP MERT-to-renderer mapper.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--schema", type=Path, default=Path("configs/label_schema_v0.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mvp"))
    parser.add_argument("--model-version", default="mert_spatial_mapper_v0.1")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--preset-loss-weight", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def macro_f1(
    targets: list[int],
    predictions: list[int],
    *,
    class_count: int,
) -> float:
    scores: list[float] = []
    target_array = np.asarray(targets, dtype=np.int64)
    prediction_array = np.asarray(predictions, dtype=np.int64)
    for class_index in range(class_count):
        true_positive = int(
            np.sum((target_array == class_index) & (prediction_array == class_index))
        )
        false_positive = int(
            np.sum((target_array != class_index) & (prediction_array == class_index))
        )
        false_negative = int(
            np.sum((target_array == class_index) & (prediction_array != class_index))
        )
        # Do not let classes absent from the validation labels distort the metric.
        if true_positive + false_negative == 0:
            continue
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return float(np.mean(scores)) if scores else 0.0


def run_epoch(
    *,
    model: SpatialMappingMLP,
    loader: DataLoader,
    schema: LabelSchema,
    device: str,
    preset_loss_weight: float,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    smooth_l1 = nn.SmoothL1Loss()
    cross_entropy = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_continuous_loss = 0.0
    total_preset_loss = 0.0
    normalized_absolute_error = torch.zeros(
        len(schema.continuous_parameters), dtype=torch.float64
    )
    target_classes: list[int] = []
    predicted_classes: list[int] = []
    sample_count = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in loader:
            features = batch["features"].to(device, non_blocking=True)
            continuous_targets = batch["continuous"].to(device, non_blocking=True)
            preset_targets = batch["preset"].to(device, non_blocking=True)

            continuous_predictions, preset_logits = model(features)
            continuous_loss = smooth_l1(continuous_predictions, continuous_targets)
            preset_loss = cross_entropy(preset_logits, preset_targets)
            loss = continuous_loss + preset_loss_weight * preset_loss

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

            batch_size = int(features.shape[0])
            sample_count += batch_size
            total_loss += float(loss.detach()) * batch_size
            total_continuous_loss += float(continuous_loss.detach()) * batch_size
            total_preset_loss += float(preset_loss.detach()) * batch_size
            normalized_absolute_error += (
                (continuous_predictions.detach() - continuous_targets).abs().sum(dim=0).cpu()
            )
            predicted = preset_logits.detach().argmax(dim=1)
            target_classes.extend(int(value) for value in preset_targets.cpu().tolist())
            predicted_classes.extend(int(value) for value in predicted.cpu().tolist())

    if sample_count == 0:
        raise ValueError("Cannot run an epoch on an empty dataset")
    normalized_mae = normalized_absolute_error.numpy() / sample_count
    physical_mae = {
        spec.name: float(error * spec.span)
        for spec, error in zip(
            schema.continuous_parameters, normalized_mae, strict=True
        )
    }
    accuracy = float(
        np.mean(np.asarray(target_classes) == np.asarray(predicted_classes))
    )
    return {
        "loss": total_loss / sample_count,
        "continuous_loss": total_continuous_loss / sample_count,
        "preset_loss": total_preset_loss / sample_count,
        "normalized_mae": {
            spec.name: float(error)
            for spec, error in zip(
                schema.continuous_parameters, normalized_mae, strict=True
            )
        },
        "physical_mae": physical_mae,
        "preset_accuracy": accuracy,
        "preset_macro_f1": macro_f1(
            target_classes,
            predicted_classes,
            class_count=len(schema.presets),
        ),
    }


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Invalid optimizer settings")
    if args.preset_loss_weight < 0:
        raise ValueError("preset-loss-weight cannot be negative")

    seed_everything(args.seed)
    device = resolve_device(args.device)
    schema = LabelSchema.load(args.schema)
    records = read_manifest(args.manifest)
    train_records = [record for record in records if record.split == "train"]
    validation_records = [record for record in records if record.split == "validation"]
    if not train_records or not validation_records:
        raise ValueError("The manifest must contain both train and validation records")

    train_dataset = MappingDataset(
        manifest_path=args.manifest,
        records=train_records,
        schema=schema,
    )
    validation_dataset = MappingDataset(
        manifest_path=args.manifest,
        records=validation_records,
        schema=schema,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.startswith("cuda"),
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.startswith("cuda"),
    )

    model = SpatialMappingMLP(
        input_dim=schema.feature_dim,
        hidden_dims=schema.hidden_dims,
        continuous_dim=len(schema.continuous_parameters),
        preset_count=len(schema.presets),
        dropout=schema.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "schema_snapshot.json", schema.to_dict())
    history: list[dict[str, Any]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            schema=schema,
            device=device,
            preset_loss_weight=args.preset_loss_weight,
            optimizer=optimizer,
        )
        validation_metrics = run_epoch(
            model=model,
            loader=validation_loader,
            schema=schema,
            device=device,
            preset_loss_weight=args.preset_loss_weight,
            optimizer=None,
        )
        epoch_record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=False, allow_nan=False))

        validation_loss = float(validation_metrics["loss"])
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            save_checkpoint(
                args.output_dir / "best.pt",
                model=model,
                schema=schema,
                model_version=args.model_version,
                epoch=epoch,
                validation_loss=validation_loss,
                seed=args.seed,
            )

    write_json_atomic(
        args.output_dir / "training_history.json",
        {
            "model_version": args.model_version,
            "device": device,
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "history": history,
        },
    )
    print(f"Best checkpoint: {args.output_dir / 'best.pt'} (epoch {best_epoch})")


if __name__ == "__main__":
    main()

