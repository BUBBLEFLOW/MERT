from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re

import numpy as np
import torch

from mert_mapper.automation import PredictedSegment, build_automation, write_json_atomic
from mert_mapper.checkpoint import load_checkpoint
from mert_mapper.dataset import load_embedding, read_manifest, resolve_manifest_path
from mert_mapper.mert import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate renderer automation JSON from MERT embeddings."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("automation"))
    parser.add_argument(
        "--split",
        choices=("train", "validation", "test", "all"),
        default="test",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ema-alpha", type=float, default=0.4)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def safe_output_name(song_id: str) -> str:
    readable = re.sub(r"[^A-Za-z0-9._-]+", "_", song_id).strip("._") or "audio"
    digest = hashlib.sha256(song_id.encode("utf-8")).hexdigest()[:8]
    return f"{readable}_{digest}.automation.json"


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if not 0.0 < args.ema_alpha <= 1.0:
        raise ValueError("ema-alpha must be in (0, 1]")
    device = resolve_device(args.device)
    model, schema, checkpoint = load_checkpoint(args.checkpoint, device=device)
    records = read_manifest(args.manifest)
    if args.split != "all":
        records = [record for record in records if record.split == args.split]
    if not records:
        raise ValueError(f"No manifest records matched split={args.split!r}")
    for record in records:
        if record.mert_embedding_path is None:
            raise ValueError(f"Missing mert_embedding_path for {record.sample_id}")

    predictions: dict[str, tuple[np.ndarray, int]] = {}
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            batch_records = records[start : start + args.batch_size]
            batch_embeddings = []
            for record in batch_records:
                assert record.mert_embedding_path is not None
                embedding_path = resolve_manifest_path(
                    args.manifest, record.mert_embedding_path
                )
                batch_embeddings.append(
                    load_embedding(embedding_path, expected_dim=schema.feature_dim)
                )
            features = torch.from_numpy(np.stack(batch_embeddings)).to(device)
            continuous, preset_logits = model(features)
            continuous_values = continuous.float().cpu().numpy()
            preset_values = preset_logits.argmax(dim=1).cpu().tolist()
            for record, values, preset_index in zip(
                batch_records,
                continuous_values,
                preset_values,
                strict=True,
            ):
                predictions[record.sample_id] = (values, int(preset_index))

    grouped: dict[str, list[PredictedSegment]] = defaultdict(list)
    for record in records:
        normalized, preset_index = predictions[record.sample_id]
        grouped[record.song_id].append(
            PredictedSegment(
                sample_id=record.sample_id,
                start_sec=record.start_sec,
                end_sec=record.end_sec,
                normalized_parameters=normalized,
                preset_index=preset_index,
            )
        )

    model_version = str(checkpoint.get("model_version", "unknown"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for song_id, segments in grouped.items():
        automation = build_automation(
            audio_id=song_id,
            segments=segments,
            schema=schema,
            model_version=model_version,
            ema_alpha=args.ema_alpha,
        )
        output_path = args.output_dir / safe_output_name(song_id)
        write_json_atomic(output_path, automation)
        print(output_path)
    print(f"Generated automation for {len(grouped)} song(s)")


if __name__ == "__main__":
    main()

