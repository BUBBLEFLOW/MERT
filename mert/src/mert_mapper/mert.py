from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .audio import resample_audio


DEFAULT_MODEL_ID = "m-a-p/MERT-v1-330M"
# Pin the remote-code revision for reproducibility. Override it explicitly when
# you have reviewed a newer model repository revision.
DEFAULT_MODEL_REVISION = "5240c2708a5acaee1007f43fb9735c7dcd0b78c9"


@dataclass(frozen=True)
class MERTResult:
    values: np.ndarray
    layer: int
    sample_rate: int

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(value) for value in self.values.shape)


def resolve_device(requested: str = "auto") -> str:
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return requested


class MERTEmbedder:
    """Load the frozen pretrained MERT model once and reuse it for inference."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = DEFAULT_MODEL_REVISION,
        device: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModel, Wav2Vec2FeatureExtractor

        self._torch = torch
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.sample_rate = int(self.processor.sampling_rate)
        self.model = AutoModel.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
            local_files_only=local_files_only,
        )
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.to(self.device)

    def embed(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        layer: int = -1,
        output: Literal["mean", "frames"] = "mean",
    ) -> MERTResult:
        if output not in {"mean", "frames"}:
            raise ValueError("output must be either 'mean' or 'frames'")
        audio = resample_audio(waveform, sample_rate, self.sample_rate)
        if audio.size < self.sample_rate // 10:
            raise ValueError("MERT input must contain at least 100 ms of audio")
        if not np.isfinite(audio).all():
            raise ValueError("Audio contains NaN or infinity")

        inputs = self.processor(
            audio,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding=False,
        )
        model_inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, self._torch.Tensor)
        }
        with self._torch.inference_mode():
            model_output = self.model(
                **model_inputs,
                output_hidden_states=True,
                return_dict=True,
            )
        hidden_states = model_output.hidden_states
        if hidden_states is None:
            raise RuntimeError("MERT did not return hidden states")
        resolved_layer = layer if layer >= 0 else len(hidden_states) + layer
        if not 0 <= resolved_layer < len(hidden_states):
            raise ValueError(
                f"layer={layer} is invalid; model returned {len(hidden_states)} hidden states"
            )
        frames = hidden_states[resolved_layer][0].detach().float().cpu().numpy()
        values = frames if output == "frames" else frames.mean(axis=0)
        return MERTResult(
            values=np.ascontiguousarray(values, dtype=np.float32),
            layer=layer,
            sample_rate=self.sample_rate,
        )

