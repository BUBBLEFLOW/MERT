from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from mert_mapper.dataset import MappingDataset, read_manifest
from mert_mapper.schema import LabelSchema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the MVP training dataset.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--schema", type=Path, default=Path("configs/label_schema_v0.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    schema = LabelSchema.load(args.schema)
    records = read_manifest(args.manifest)
    dataset = MappingDataset(
        manifest_path=args.manifest,
        records=records,
        schema=schema,
    )
    split_counts: Counter[str] = Counter()
    song_counts: dict[str, set[str]] = {name: set() for name in ("train", "validation", "test")}
    preset_counts: Counter[str] = Counter()
    for index, record in enumerate(records):
        sample = dataset[index]
        split_counts[record.split] += 1
        song_counts[record.split].add(record.song_id)
        preset_counts[schema.presets[int(sample["preset"].item())]] += 1

    missing_presets = [name for name in schema.presets if preset_counts[name] == 0]
    summary = {
        "status": "ok",
        "schema_version": schema.schema_version,
        "samples": len(records),
        "songs_by_split": {key: len(value) for key, value in song_counts.items()},
        "samples_by_split": dict(split_counts),
        "preset_counts": dict(preset_counts),
        "warnings": (
            [f"No training examples were found for presets: {missing_presets}"]
            if missing_presets
            else []
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

