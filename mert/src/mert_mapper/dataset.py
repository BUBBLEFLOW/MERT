from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

from .schema import LabelSchema, load_json_object


VALID_SPLITS = frozenset({"train", "validation", "test"})


@dataclass(frozen=True)
class ManifestRecord:
    sample_id: str
    song_id: str
    start_sec: float
    end_sec: float
    split: str
    audio_path: str | None
    mert_embedding_path: str | None
    target_path: str | None
    raw: dict[str, Any]

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


def _optional_path(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty path string")
    return value


def _parse_record(raw: Any, *, line_number: int) -> ManifestRecord:
    if not isinstance(raw, dict):
        raise ValueError(f"Manifest line {line_number} must be a JSON object")
    try:
        sample_id = raw["sample_id"]
        song_id = raw["song_id"]
        start_sec = float(raw["start_sec"])
        end_sec = float(raw["end_sec"])
        split = raw["split"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid manifest line {line_number}: {exc}") from exc
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError(f"Manifest line {line_number}: sample_id must be non-empty")
    if not isinstance(song_id, str) or not song_id:
        raise ValueError(f"Manifest line {line_number}: song_id must be non-empty")
    if not math.isfinite(start_sec) or start_sec < 0:
        raise ValueError(f"Manifest line {line_number}: invalid start_sec")
    if not math.isfinite(end_sec) or end_sec <= start_sec:
        raise ValueError(f"Manifest line {line_number}: end_sec must exceed start_sec")
    if split not in VALID_SPLITS:
        raise ValueError(
            f"Manifest line {line_number}: split must be one of {sorted(VALID_SPLITS)}"
        )
    return ManifestRecord(
        sample_id=sample_id,
        song_id=song_id,
        start_sec=start_sec,
        end_sec=end_sec,
        split=split,
        audio_path=_optional_path(raw.get("audio_path"), "audio_path"),
        mert_embedding_path=_optional_path(
            raw.get("mert_embedding_path"), "mert_embedding_path"
        ),
        target_path=_optional_path(raw.get("target_path"), "target_path"),
        raw=dict(raw),
    )


def read_manifest(path: str | Path) -> list[ManifestRecord]:
    manifest_path = Path(path)
    records: list[ManifestRecord] = []
    sample_ids: set[str] = set()
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on manifest line {line_number}: {exc}") from exc
            record = _parse_record(raw, line_number=line_number)
            if record.sample_id in sample_ids:
                raise ValueError(f"Duplicate sample_id in manifest: {record.sample_id}")
            sample_ids.add(record.sample_id)
            records.append(record)
    if not records:
        raise ValueError(f"Manifest contains no records: {manifest_path}")
    validate_song_splits(records)
    return records


def validate_song_splits(records: Iterable[ManifestRecord]) -> None:
    split_by_song: dict[str, str] = {}
    for record in records:
        previous = split_by_song.setdefault(record.song_id, record.split)
        if previous != record.split:
            raise ValueError(
                f"song_id={record.song_id!r} appears in both {previous!r} "
                f"and {record.split!r}"
            )


def resolve_manifest_path(manifest_path: str | Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return Path(manifest_path).resolve().parent / candidate


def load_embedding(path: str | Path, *, expected_dim: int) -> np.ndarray:
    embedding_path = Path(path)
    with embedding_path.open("rb") as handle:
        value = np.load(handle, allow_pickle=False)
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (expected_dim,):
        raise ValueError(
            f"Expected embedding shape ({expected_dim},), got {value.shape} in {embedding_path}"
        )
    if not np.isfinite(value).all():
        raise ValueError(f"Embedding contains NaN or infinity: {embedding_path}")
    return np.ascontiguousarray(value)


class MappingDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        *,
        manifest_path: str | Path,
        records: list[ManifestRecord],
        schema: LabelSchema,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.records = records
        self.schema = schema

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        if record.mert_embedding_path is None:
            raise ValueError(f"Missing mert_embedding_path for {record.sample_id}")
        if record.target_path is None:
            raise ValueError(f"Missing target_path for {record.sample_id}")
        embedding_path = resolve_manifest_path(
            self.manifest_path, record.mert_embedding_path
        )
        target_path = resolve_manifest_path(self.manifest_path, record.target_path)
        embedding = load_embedding(embedding_path, expected_dim=self.schema.feature_dim)
        label = load_json_object(target_path)
        self.schema.validate_label(label, expected_sample_id=record.sample_id)
        continuous = self.schema.normalize_global(label["global"])
        preset_index = self.schema.preset_to_index[str(label["scene_preset"])]
        return {
            "features": torch.from_numpy(embedding),
            "continuous": torch.from_numpy(continuous),
            "preset": torch.tensor(preset_index, dtype=torch.long),
            "sample_id": record.sample_id,
            "song_id": record.song_id,
        }

