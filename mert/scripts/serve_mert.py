from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool

from mert_mapper.audio import decode_audio_bytes
from mert_mapper.mert import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    MERTEmbedder,
)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.embedder = MERTEmbedder(
        model_id=os.getenv("MERT_MODEL_ID", DEFAULT_MODEL_ID),
        revision=os.getenv("MERT_MODEL_REVISION", DEFAULT_MODEL_REVISION),
        device=os.getenv("MERT_DEVICE", "auto"),
        local_files_only=_env_flag("MERT_LOCAL_FILES_ONLY"),
    )
    # Serialize requests so one process cannot create several large MERT
    # activation tensors at the same time.
    app.state.inference_lock = asyncio.Lock()
    yield


app = FastAPI(
    title="MERT embedding service",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, object]:
    embedder: MERTEmbedder = app.state.embedder
    return {
        "status": "ok",
        "model_id": embedder.model_id,
        "revision": embedder.revision,
        "device": embedder.device,
        "sample_rate": embedder.sample_rate,
    }


@app.post("/embed")
async def embed(
    file: UploadFile = File(...),
    layer: int = Query(default=-1),
    max_seconds: float = Query(default=30.0, gt=0.0, le=30.0),
    return_frames: bool = Query(default=False),
) -> dict[str, object]:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    def run_inference():
        embedder: MERTEmbedder = app.state.embedder
        waveform, sample_rate = decode_audio_bytes(
            data,
            target_sample_rate=embedder.sample_rate,
            max_seconds=max_seconds,
        )
        return embedder.embed(
            waveform,
            sample_rate,
            layer=layer,
            output="frames" if return_frames else "mean",
        )

    try:
        async with app.state.inference_lock:
            result = await run_in_threadpool(run_inference)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return {
        "model_id": app.state.embedder.model_id,
        "layer": result.layer,
        "sample_rate": result.sample_rate,
        "embedding_shape": list(result.shape),
        "embedding": result.values.tolist(),
    }

