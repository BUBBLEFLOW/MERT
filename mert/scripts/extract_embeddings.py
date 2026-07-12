from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from mert_mapper.audio import load_audio_segment
from mert_mapper.dataset import load_embedding, read_manifest, resolve_manifest_path
from mert_mapper.mert import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION, MERTEmbedder
from mert_mapper.schema import LabelSchema


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract one mean MERT embedding for every manifest segment."
    )
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--schema", type=Path, default=Path("configs/label_schema_v0.json"))
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--embedding-dir", required=True, type=Path)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def write_npy_atomic(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary_path, path)


def write_jsonl_atomic(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary_path, path)


def path_for_output_manifest(path: Path, output_manifest: Path) -> str:
    """Store a portable relative path, falling back to absolute across drives."""
    resolved = path.resolve()
    try:
        relative = os.path.relpath(resolved, output_manifest.parent)
    except ValueError:
        return resolved.as_posix()
    return Path(relative).as_posix()


def main() -> None:
    args = parse_args()
    schema = LabelSchema.load(args.schema)
    records = read_manifest(args.manifest)
    for record in records:
        if record.audio_path is None:
            raise ValueError(f"Missing audio_path for {record.sample_id}")

    embedder = MERTEmbedder(
        model_id=args.model_id,
        revision=args.model_revision,
        device=args.device,
        local_files_only=args.local_files_only,
    )
    output_manifest = args.output_manifest.resolve()
    embedding_dir = args.embedding_dir.resolve()
    updated_rows: list[dict[str, object]] = []

    for index, record in enumerate(records, start=1):
        embedding_path = embedding_dir / f"{record.sample_id}.npy"
        if embedding_path.exists() and not args.overwrite:
            load_embedding(embedding_path, expected_dim=schema.feature_dim)
        else:
            assert record.audio_path is not None
            audio_path = resolve_manifest_path(args.manifest, record.audio_path)
            waveform, sample_rate = load_audio_segment(
                audio_path,
                start_sec=record.start_sec,
                end_sec=record.end_sec,
                target_sample_rate=embedder.sample_rate,
            )
            result = embedder.embed(
                waveform,
                sample_rate,
                layer=args.layer,
                output="mean",
            )
            if result.values.shape != (schema.feature_dim,):
                raise ValueError(
                    f"MERT layer {args.layer} returned {result.values.shape}; "
                    f"schema expects ({schema.feature_dim},)"
                )
            write_npy_atomic(embedding_path, result.values)

        row = dict(record.raw)
        # Rebase every relative path because the output manifest may live in a
        # different directory from the input manifest.
        assert record.audio_path is not None
        row["audio_path"] = path_for_output_manifest(
            resolve_manifest_path(args.manifest, record.audio_path), output_manifest
        )
        if record.target_path is not None:
            row["target_path"] = path_for_output_manifest(
                resolve_manifest_path(args.manifest, record.target_path), output_manifest
            )
        stem_paths = row.get("stem_paths")
        if isinstance(stem_paths, dict):
            row["stem_paths"] = {
                name: path_for_output_manifest(
                    resolve_manifest_path(args.manifest, path_value), output_manifest
                )
                for name, path_value in stem_paths.items()
                if isinstance(name, str) and isinstance(path_value, str)
            }
        row["mert_embedding_path"] = path_for_output_manifest(
            embedding_path, output_manifest
        )
        updated_rows.append(row)
        print(f"[{index}/{len(records)}] {record.sample_id}")

    write_jsonl_atomic(output_manifest, updated_rows)
    print(f"Wrote {len(updated_rows)} records to {output_manifest}")


if __name__ == "__main__":
    main()
