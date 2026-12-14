"""四个 audio tokenizer 的统一适配器。

内部约定：单声道 float32、24kHz；encode 返回 (quantizers, frames) 的 int64，
decode 返回 24kHz 的单声道 float32。EnCodec 的 (batch, channels, quantizers, frames)
在这里消掉 batch/channels；WavTokenizer 的单码本只支持 q=1。
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

SAMPLE_RATE = 24000
QUANTIZER_STEPS = (1, 2, 4, 8, 16, 32)


@dataclass(frozen=True)
class TokenizerSpec:
    name: str
    frame_rate_hz: float
    codebook_size: int
    max_quantizers: int
    causal: bool
    license: str
    weights_mb: int
    note: str = ""

    @property
    def token_rate(self) -> float:
        """每秒 token 数（单量化层）。"""
        return self.frame_rate_hz

    def bitrate_kbps(self, n_quantizers: int) -> float:
        """裸码率：定长码，不含熵编码。"""
        if not 1 <= n_quantizers <= self.max_quantizers:
            raise ValueError(
                f"{self.name} 只支持 1..{self.max_quantizers} 层，收到 {n_quantizers}")
        return self.frame_rate_hz * n_quantizers * math.log2(self.codebook_size) / 1000


class AudioTokenizer(Protocol):
    spec: TokenizerSpec

    def encode(self, wav: np.ndarray) -> np.ndarray: ...
    def decode(self, codes: np.ndarray, n_quantizers: int) -> np.ndarray: ...


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("要求 cuda，但 torch.cuda.is_available() 为 False")
    return torch.device(device)


class TorchTokenizer:
    """适配器的公共部分：参数校验、tensor 转换、设备管理和计时边界。"""

    spec: TokenizerSpec

    def __init__(self, model_dir: str | Path, device: str = "auto"):
        self.model_dir = Path(model_dir)
        self.device = resolve_device(device)
        self.model = self._load().to(self.device).eval()

    def _load(self) -> torch.nn.Module:
        raise NotImplementedError

    def _encode(self, wav: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, wav: np.ndarray) -> np.ndarray:
        x = self._wav_tensor(wav)
        with torch.inference_mode():
            codes = self._encode(x)
        return self._codes_numpy(codes)

    def decode(self, codes: np.ndarray, n_quantizers: int) -> np.ndarray:
        c = self._codes_tensor(codes, n_quantizers)
        with torch.inference_mode():
            wav = self._decode(c)
        return self._output_numpy(wav)

    def _wav_tensor(self, wav: np.ndarray) -> torch.Tensor:
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim != 1 or wav.size < SAMPLE_RATE // 2:
            raise ValueError(f"输入必须是至少 0.5 秒的单声道波形，收到 shape={wav.shape}")
        if not np.isfinite(wav).all():
            raise ValueError("输入波形含有 NaN/Inf")
        return torch.from_numpy(np.ascontiguousarray(wav))[None, None].to(self.device)

    def _codes_tensor(self, codes: np.ndarray, n_quantizers: int) -> torch.Tensor:
        codes = np.asarray(codes)
        if codes.ndim != 2 or codes.shape[1] == 0:
            raise ValueError(f"codes 必须是 (quantizers, frames)，收到 shape={codes.shape}")
        self.spec.bitrate_kbps(n_quantizers)          # 复用范围校验
        if n_quantizers > codes.shape[0]:
            raise ValueError(f"codes 只有 {codes.shape[0]} 层，请求 {n_quantizers} 层")
        codes = codes[:n_quantizers]
        if codes.min() < 0 or codes.max() >= self.spec.codebook_size:
            raise ValueError(
                f"codes 超出码本范围 0..{self.spec.codebook_size - 1}: "
                f"[{codes.min()}, {codes.max()}]")
        return torch.from_numpy(np.ascontiguousarray(codes, dtype=np.int64))[None].to(self.device)

    def _codes_numpy(self, codes: torch.Tensor) -> np.ndarray:
        codes = codes.detach().to("cpu", dtype=torch.int64).numpy()
        if codes.ndim != 2:
            raise RuntimeError(f"适配器返回了非 2 维 codes: {codes.shape}")
        return codes

    def _output_numpy(self, wav: torch.Tensor) -> np.ndarray:
        wav = wav.detach().float().cpu().numpy()
        if wav.ndim != 1:
            raise RuntimeError(f"适配器返回了非单声道输出: {wav.shape}")
        if not np.isfinite(wav).all():
            raise RuntimeError("重建波形含有 NaN/Inf")
        return wav


class EnCodecTokenizer(TorchTokenizer):
    spec = TokenizerSpec(
        name="EnCodec", frame_rate_hz=75.0, codebook_size=1024, max_quantizers=32,
        causal=True, license="权重 CC-BY-NC 4.0，代码 MIT", weights_mb=93,
        note="官方带宽 1.5/3/6/12/24kbps",
    )

    def _load(self) -> torch.nn.Module:
        from transformers import EncodecModel
        return EncodecModel.from_pretrained(self.model_dir)

    def _encode(self, wav: torch.Tensor) -> torch.Tensor:
        out = self.model.encode(wav, bandwidth=self.model.config.target_bandwidths[-1])
        if any(scale is not None for scale in (out.audio_scales or [])):
            raise RuntimeError("EnCodec 返回了非空 audio_scales；当前适配器只支持 normalize=False 的权重")
        return out.audio_codes[0, 0]

    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.model.decode(codes[:, None], [None], None).audio_values[0, 0]


class MimiTokenizer(TorchTokenizer):
    spec = TokenizerSpec(
        name="Mimi", frame_rate_hz=12.5, codebook_size=2048, max_quantizers=32,
        causal=True, license="CC-BY 4.0", weights_mb=385,
        note="常用工作点 8 层 = 1.1kbps",
    )

    def _load(self) -> torch.nn.Module:
        from transformers import MimiModel
        return MimiModel.from_pretrained(self.model_dir)

    def _encode(self, wav: torch.Tensor) -> torch.Tensor:
        return self.model.encode(wav).audio_codes[0]

    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.model.decode(codes).audio_values[0, 0]


class DacTokenizer(TorchTokenizer):
    spec = TokenizerSpec(
        name="DAC", frame_rate_hz=75.0, codebook_size=1024, max_quantizers=32,
        causal=False, license="代码 MIT；权重以官方仓库为准", weights_mb=299,
        note="高保真声学 RVQ",
    )

    def _load(self) -> torch.nn.Module:
        from transformers import DacModel
        return DacModel.from_pretrained(self.model_dir)

    def _encode(self, wav: torch.Tensor) -> torch.Tensor:
        return self.model.encode(wav).audio_codes[0]

    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        return self.model.decode(audio_codes=codes).audio_values[0]


class WavTokenizerTokenizer(TorchTokenizer):
    spec = TokenizerSpec(
        name="WavTokenizer", frame_rate_hz=75.0, codebook_size=4096, max_quantizers=1,
        causal=False, license="MIT", weights_mb=1585,
        note="单码本 VQ，75 token/s、0.9kbps；官方代码固定 commit",
    )

    def __init__(self, model_dir: str | Path, device: str = "auto"):
        super().__init__(model_dir, device)
        self._bandwidth_id = torch.tensor([0], dtype=torch.long, device=self.device)

    def _load(self) -> torch.nn.Module:
        code_dir = self.model_dir / "code"
        if not code_dir.is_dir():
            raise FileNotFoundError(f"缺少 WavTokenizer 官方代码目录：{code_dir}")
        if str(code_dir) not in sys.path:
            sys.path.append(str(code_dir))
        from decoder.pretrained import WavTokenizer

        configs = sorted(self.model_dir.glob("*frame75*.yaml"))
        checkpoints = sorted(self.model_dir.glob("*.ckpt"))
        if len(configs) != 1 or len(checkpoints) != 1:
            raise FileNotFoundError(
                f"{self.model_dir} 下应有 1 个 frame75 配置和 1 个 ckpt，"
                f"实际 {len(configs)} / {len(checkpoints)}")
        model = WavTokenizer.from_hparams0802(str(configs[0]))
        raw = torch.load(checkpoints[0], map_location="cpu", weights_only=False)
        state = raw["state_dict"] if "state_dict" in raw else raw
        state = {k: v for k, v in state.items()
                 if k.startswith(("backbone.", "head.", "feature_extractor."))}
        model.load_state_dict(state)
        return model

    def _encode(self, wav: torch.Tensor) -> torch.Tensor:
        _, codes = self.model.encode_infer(wav.squeeze(1), bandwidth_id=self._bandwidth_id)
        return codes[:, 0, :]

    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        features = self.model.codes_to_features(codes)
        return self.model.decode(features, bandwidth_id=self._bandwidth_id)[0]


@dataclass(frozen=True)
class ModelEntry:
    spec: TokenizerSpec
    tokenizer_cls: type[TorchTokenizer]
    dir_name: str
    repo_id: str


REGISTRY: dict[str, ModelEntry] = {
    "encodec": ModelEntry(EnCodecTokenizer.spec, EnCodecTokenizer,
                          "encodec-24khz", "facebook/encodec_24khz"),
    "mimi": ModelEntry(MimiTokenizer.spec, MimiTokenizer,
                       "mimi", "kyutai/mimi"),
    "dac": ModelEntry(DacTokenizer.spec, DacTokenizer,
                      "dac-24khz", "descript/dac_24khz"),
    "wavtokenizer": ModelEntry(WavTokenizerTokenizer.spec, WavTokenizerTokenizer,
                               "wavtokenizer-small-75", "novateur/WavTokenizer"),
}


def default_models_dir() -> Path:
    root = Path(os.environ.get("RAWPIPE_MODELS_DIR", "/root/autodl-tmp/voice-agent-models"))
    return root / "w5-codecs"


def load_tokenizer(name: str, models_dir: str | Path | None = None,
                   device: str = "auto") -> TorchTokenizer:
    if name not in REGISTRY:
        raise ValueError(f"未知 tokenizer {name}，可选：{', '.join(REGISTRY)}")
    entry = REGISTRY[name]
    return entry.tokenizer_cls(Path(models_dir or default_models_dir()) / entry.dir_name, device)


def quantizer_steps(name: str) -> tuple[int, ...]:
    spec = REGISTRY[name].spec
    return tuple(q for q in QUANTIZER_STEPS if q <= spec.max_quantizers)
