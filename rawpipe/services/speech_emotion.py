"""语音情绪：整句 16k/16bit 单声道 PCM -> 统一 EmotionResult。

模型用 emotion2vec/emotion2vec_plus_base（FunASR 离线加载本地目录，不访问网络）。
原始 9 类标签在这里归一到系统统一的 6 类：disgusted 并入 angry，fearful 映射为 anxious；
other / <unk> 不映射，保留为不确定度，主类落在它们上面时按低置信度 neutral 返回。
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from ..audio.format import SAMPLE_RATE, SAMPLE_WIDTH
from ..core import model_dirs
from .emotion import EMOTION_LABELS, EmotionLabel, EmotionResult

EMOTION2VEC_LABELS: tuple[str, ...] = (
    "生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral",
    "其他/other", "难过/sad", "吃惊/surprised", "<unk>",
)
EMOTION2VEC_MAP: dict[str, EmotionLabel | None] = {
    "angry": "angry",
    "disgusted": "angry",
    "fearful": "anxious",
    "happy": "happy",
    "neutral": "neutral",
    "other": None,
    "sad": "sad",
    "surprised": "surprised",
    "<unk>": None,
}
SECONDARY_THRESHOLD = 0.25


@dataclass(frozen=True)
class SpeechEmotionModelSpec:
    dir_name: str


SPEECH_EMOTION_MODELS: dict[str, SpeechEmotionModelSpec] = {
    "emotion2vec-plus-base": SpeechEmotionModelSpec(model_dirs.SPEECH_EMOTION),
}


class SpeechEmotionModel(Protocol):
    device: str
    vram_gb: float

    def classify(self, pcm: bytes) -> EmotionResult: ...


def emotion2vec_result(labels: Sequence[str], scores: Sequence[float]) -> EmotionResult:
    """把 emotion2vec 的 9 类原始输出归一成 6 类统一结果。"""
    if len(labels) != len(scores):
        raise ValueError(f"标签和分数数量不一致：{len(labels)} != {len(scores)}")
    grouped: dict[EmotionLabel, float] = {label: 0.0 for label in EMOTION_LABELS}
    top_key: str | None = None
    top_score = -1.0
    for raw, raw_score in zip(labels, scores):
        score = max(0.0, float(raw_score))
        key = str(raw).rsplit("/", 1)[-1].strip().lower()
        if score > top_score:
            top_key, top_score = key, score
        mapped = EMOTION2VEC_MAP.get(key)
        if mapped is not None:
            grouped[mapped] += score
    rounded: dict[str, float] = {label: round(grouped[label], 4) for label in EMOTION_LABELS}
    if top_key is None or EMOTION2VEC_MAP.get(top_key) is None:
        return EmotionResult("neutral", rounded["neutral"], rounded)
    ordered = sorted(grouped.items(), key=lambda pair: pair[1], reverse=True)
    primary, confidence = ordered[0]
    secondary = tuple(label for label, score in ordered[1:3] if score >= SECONDARY_THRESHOLD)
    return EmotionResult(primary, round(float(confidence), 4), rounded, secondary)


class FakeSpeechEmotionModel:
    """不加载模型的假实现：永远返回平静。"""

    device = "cpu"
    vram_gb = 0.0

    def __init__(self, result: EmotionResult | None = None):
        self._result = result or EmotionResult(
            "neutral", 1.0, {label: (1.0 if label == "neutral" else 0.0) for label in EMOTION_LABELS})

    def classify(self, pcm: bytes) -> EmotionResult:
        return self._result


class Emotion2VecModel:
    """emotion2vec_plus_base 的 FunASR 封装，GPU / CPU 都可以跑。"""

    def __init__(self, model_dir: str | Path, *, device: str = "cuda",
                 max_seconds: float = 10.0):
        import torch
        from funasr import AutoModel  # type: ignore[import-untyped]

        self.device = device
        self.max_seconds = max_seconds
        self._lock = threading.Lock()
        use_cuda = device.startswith("cuda") and torch.cuda.is_available()
        before = torch.cuda.memory_allocated() if use_cuda else 0
        runtime_device = "cuda:0" if use_cuda else "cpu"
        root_logger = logging.getLogger()
        previous_level = root_logger.level
        root_logger.setLevel(logging.ERROR)
        try:
            self._model = AutoModel(
                model=str(model_dir), device=runtime_device, disable_update=True,
                disable_pbar=True, log_level="ERROR")
        finally:
            root_logger.setLevel(previous_level)
        after = torch.cuda.memory_allocated() if use_cuda else 0
        self.vram_gb = max(0, after - before) / 1e9
        # 第一次前向包含 CUDA kernel 初始化，加载时先跑一小段静音避免首句背这几百毫秒
        self._classify_array(np.zeros(int(SAMPLE_RATE * 0.5), dtype=np.int16))

    def _classify_array(self, samples: np.ndarray) -> EmotionResult:
        result = self._model.generate(samples, granularity="utterance", extract_embedding=False)
        if not result:
            raise RuntimeError("语音情绪模型没有返回结果")
        item = result[0]
        labels, scores = item.get("labels"), item.get("scores")
        if not labels or scores is None:
            raise RuntimeError(f"语音情绪模型返回格式不对：{item!r}")
        return emotion2vec_result(labels, scores)

    def classify(self, pcm: bytes) -> EmotionResult:
        usable = len(pcm) - len(pcm) % SAMPLE_WIDTH
        if usable <= 0:
            raise ValueError("语音情绪需要非空 PCM")
        data = pcm[:usable]
        if self.max_seconds > 0:
            max_bytes = max(SAMPLE_WIDTH, int(self.max_seconds * SAMPLE_RATE) * SAMPLE_WIDTH)
            if len(data) > max_bytes:
                data = data[-max_bytes:]
        samples = np.frombuffer(data, dtype=np.int16)
        with self._lock:
            return self._classify_array(samples)
