"""重建质量与 token 统计的指标口径。

所有波形函数接收 float32 单声道数组，调用方负责先统一到同一采样率、同一长度。
CER/WER 和离线识别复用 rawpipe，不另写编辑距离。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torchaudio
from scipy.signal import correlate

from rawpipe.audio.format import float_to_pcm
from rawpipe.evals.metrics import cer, wer
from rawpipe.services.stt import SherpaOfflineSTT

DEFAULT_ASR_DIR = Path(
    "/root/autodl-tmp/voice-agent-models/asr-sensevoice-int8")


def _align(reference: np.ndarray, estimate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    estimate = np.asarray(estimate, dtype=np.float32).reshape(-1)
    n = min(len(reference), len(estimate))
    if n == 0:
        raise ValueError("参考音频和重建音频长度都为 0")
    return reference[:n], estimate[:n]


def align_waveforms(reference: np.ndarray, estimate: np.ndarray, sample_rate: int,
                    max_lag_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray, int]:
    """用互相关估计并补偿编解码器延迟，返回对齐后的两段波形和延迟采样数。

    DAC 的重建比参考晚约 8 个采样，直接算 SI-SDR 会明显偏低；延迟在
    ±max_lag_ms 内搜索，超过范围按 0 处理。
    """
    reference = np.asarray(reference, dtype=np.float32).reshape(-1)
    estimate = np.asarray(estimate, dtype=np.float32).reshape(-1)
    n = min(len(reference), len(estimate))
    if n == 0:
        raise ValueError("参考音频和重建音频长度都为 0")
    reference, estimate = reference[:n], estimate[:n]
    max_lag = max(1, int(sample_rate * max_lag_ms / 1000))

    window = min(n, sample_rate * 2)
    if n > sample_rate:
        step = max(1, sample_rate // 10)
        energy = np.cumsum(np.concatenate(([0.0], reference.astype(np.float64) ** 2)))
        energies = energy[window:] - energy[:-window]
        start = int(np.argmax(energies[::step])) * step
    else:
        start = 0
    segment_ref = reference[start:start + window]
    segment_est = estimate[start:start + window]
    corr = correlate(segment_est, segment_ref, mode="full", method="fft")
    lag = int(np.argmax(np.abs(corr))) - (len(segment_ref) - 1)
    if abs(lag) > max_lag:
        lag = 0

    if lag > 0:
        return reference[:n - lag], estimate[lag:], lag
    if lag < 0:
        return reference[-lag:], estimate[:n + lag], lag
    return reference, estimate, 0


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float:
    """尺度不变的信噪比，单位 dB；完全相同时封顶到 100dB。"""
    reference, estimate = _align(reference, estimate)
    reference = reference.astype(np.float64)
    estimate = estimate.astype(np.float64)
    reference -= reference.mean()
    estimate -= estimate.mean()
    target_scale = np.dot(estimate, reference) / (np.dot(reference, reference) + 1e-12)
    target = target_scale * reference
    noise = estimate - target
    ratio = np.dot(target, target) / (np.dot(noise, noise) + 1e-12)
    return float(min(100.0, 10.0 * np.log10(ratio + 1e-12)))


def stoi_score(reference: np.ndarray, estimate: np.ndarray, sample_rate: int = 16000) -> float:
    """STOI 可懂度代理；pystoi 只支持 10k/16k。"""
    from pystoi import stoi

    reference, estimate = _align(reference, estimate)
    return float(stoi(np.clip(reference, -1, 1), np.clip(estimate, -1, 1),
                      sample_rate, extended=False))


@lru_cache(maxsize=4)
def _mel_transform(sample_rate: int, n_mels: int) -> torchaudio.transforms.MelSpectrogram:
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=int(sample_rate * 0.025),
        hop_length=int(sample_rate * 0.010),
        n_mels=n_mels,
        power=2.0,
        center=True,
    )


def log_mel_distance(reference: np.ndarray, estimate: np.ndarray,
                     sample_rate: int, n_mels: int = 80) -> float:
    """80 维 log-mel 的平均 L1 距离；按分层采样率计算。"""
    reference, estimate = _align(reference, estimate)
    transform = _mel_transform(sample_rate, n_mels)
    with torch.inference_mode():
        ref = transform(torch.from_numpy(reference)).clamp_min(1e-6).log()
        est = transform(torch.from_numpy(estimate)).clamp_min(1e-6).log()
        return float((ref - est).abs().mean())


class SpeechRecognizer:
    """SenseVoice 离线识别；只用于算重建前后的 CER/WER 差。"""

    def __init__(self, language: str, model_dir: str | Path = DEFAULT_ASR_DIR):
        if language not in ("zh", "en"):
            raise ValueError(f"不支持的识别语言 {language}")
        self.language = language
        self._stt = SherpaOfflineSTT(Path(model_dir), kind="sensevoice",
                                     lang=language, threads=4)

    def recognize(self, wav_16k: np.ndarray) -> str:
        return self._stt._recognize_sync(float_to_pcm(np.clip(wav_16k, -1, 1)))

    def error(self, reference: str, hypothesis: str) -> float:
        return cer(reference, hypothesis) if self.language == "zh" else wer(reference, hypothesis)


def codebook_stats(codes_per_clip: Iterable[np.ndarray], codebook_size: int) -> list[dict]:
    """按量化层统计码本利用率与困惑度；codes 形状 (quantizers, frames)。"""
    layers: list[list[np.ndarray]] = []
    for codes in codes_per_clip:
        codes = np.asarray(codes)
        if codes.ndim != 2 or codes.shape[1] == 0:
            raise ValueError(f"codes 必须是 (quantizers, frames)，收到 {codes.shape}")
        if not layers:
            layers = [[] for _ in range(codes.shape[0])]
        if len(layers) != codes.shape[0]:
            raise ValueError("不同片段的量化层数不一致")
        for i in range(codes.shape[0]):
            layers[i].append(codes[i])

    stats = []
    for i, parts in enumerate(layers, 1):
        tokens = np.concatenate(parts)
        if tokens.min() < 0 or tokens.max() >= codebook_size:
            raise ValueError(f"第 {i} 层 token 超出码本范围 0..{codebook_size - 1}")
        counts = np.bincount(tokens, minlength=codebook_size)
        probabilities = counts[counts > 0] / counts.sum()
        stats.append({
            "layer": i,
            "tokens": int(counts.sum()),
            "utilization": float(np.count_nonzero(counts) / codebook_size),
            "perplexity": float(np.exp(-np.sum(probabilities * np.log(probabilities)))),
        })
    return stats
