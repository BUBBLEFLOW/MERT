from __future__ import annotations

from io import BytesIO
import math
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def _downmix_to_mono(samples: np.ndarray) -> np.ndarray:
    array = np.asarray(samples, dtype=np.float32)
    if array.ndim == 1:
        return array
    if array.ndim != 2:
        raise ValueError(f"Expected mono or channel-last audio, got shape {array.shape}")
    if array.shape[1] < 1:
        raise ValueError("Audio must contain at least one channel")
    return array.mean(axis=1, dtype=np.float32)


def resample_audio(
    waveform: np.ndarray,
    source_sample_rate: int,
    target_sample_rate: int,
) -> np.ndarray:
    if source_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("Sample rates must be positive")
    mono = _downmix_to_mono(waveform)
    if source_sample_rate == target_sample_rate:
        return np.ascontiguousarray(mono, dtype=np.float32)
    divisor = math.gcd(source_sample_rate, target_sample_rate)
    result = resample_poly(
        mono,
        up=target_sample_rate // divisor,
        down=source_sample_rate // divisor,
    )
    return np.ascontiguousarray(result, dtype=np.float32)


def load_audio_segment(
    path: str | Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    target_sample_rate: int = 24_000,
    max_seconds: float | None = None,
) -> tuple[np.ndarray, int]:
    audio_path = Path(path)
    if start_sec < 0 or not math.isfinite(start_sec):
        raise ValueError("start_sec must be finite and non-negative")
    if end_sec is not None and (not math.isfinite(end_sec) or end_sec <= start_sec):
        raise ValueError("end_sec must be finite and greater than start_sec")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("max_seconds must be finite and positive")

    try:
        with sf.SoundFile(str(audio_path), mode="r") as audio_file:
            source_sample_rate = int(audio_file.samplerate)
            start_frame = round(start_sec * source_sample_rate)
            if start_frame >= len(audio_file):
                raise ValueError(f"start_sec lies beyond the end of {audio_path}")
            audio_file.seek(start_frame)

            requested_end = end_sec
            if max_seconds is not None:
                capped_end = start_sec + max_seconds
                requested_end = (
                    capped_end if requested_end is None else min(requested_end, capped_end)
                )
            frames = -1
            if requested_end is not None:
                frames = max(
                    0, round((requested_end - start_sec) * source_sample_rate)
                )
            samples = audio_file.read(frames=frames, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError(f"Could not decode audio file {audio_path}: {exc}") from exc

    if samples.size == 0:
        raise ValueError(f"No audio samples were read from {audio_path}")
    mono = resample_audio(samples, source_sample_rate, target_sample_rate)
    return mono, target_sample_rate


def decode_audio_bytes(
    data: bytes,
    *,
    target_sample_rate: int = 24_000,
    max_seconds: float = 30.0,
) -> tuple[np.ndarray, int]:
    if not data:
        raise ValueError("The uploaded audio file is empty")
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("max_seconds must be finite and positive")
    try:
        with sf.SoundFile(BytesIO(data), mode="r") as audio_file:
            source_sample_rate = int(audio_file.samplerate)
            frames = min(len(audio_file), round(max_seconds * source_sample_rate))
            samples = audio_file.read(frames=frames, dtype="float32", always_2d=True)
    except sf.LibsndfileError as exc:
        raise ValueError(f"Could not decode uploaded audio: {exc}") from exc
    if samples.size == 0:
        raise ValueError("The uploaded file contains no readable audio")
    mono = resample_audio(samples, source_sample_rate, target_sample_rate)
    return mono, target_sample_rate
