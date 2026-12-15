"""情绪分类：小型中文文本分类器。

模型只负责把一句话分成我们统一的情绪标签；主 LLM 不参与分类，避免污染回复流和增加关键路径。
不同模型的原始标签在 `EMOTION_MODELS` 里映射到同一套标签，多标签 / 单标签分开处理。
"""

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

EmotionLabel = Literal["neutral", "happy", "sad", "anxious", "angry", "surprised"]
EMOTION_LABELS: tuple[EmotionLabel, ...] = (
    "neutral", "happy", "sad", "anxious", "angry", "surprised")

LABEL_NAMES: dict[EmotionLabel, str] = {
    "neutral": "平静",
    "happy": "开心",
    "sad": "难过",
    "anxious": "焦虑",
    "angry": "生气",
    "surprised": "惊讶",
}


@dataclass(frozen=True)
class EmotionResult:
    label: EmotionLabel
    confidence: float
    scores: dict[str, float]
    secondary: tuple[EmotionLabel, ...] = ()


@dataclass(frozen=True)
class EmotionModelSpec:
    dir_name: str
    label_map: dict[int, EmotionLabel]
    multi_label: bool
    dtype: str = "fp32"


EMOTION_MODELS: dict[str, EmotionModelSpec] = {
    # LXDaugh/chinese-6-emotion-model：BERT-base，多标签（angry/fear/happy/neutral/sad/surprise）
    "emotion-zh-bert": EmotionModelSpec(
        "emotion-zh-bert",
        {0: "angry", 1: "anxious", 2: "happy", 3: "neutral", 4: "sad", 5: "surprised"},
        multi_label=True, dtype="fp16"),
    # Johnson8187/Chinese-Emotion-Small：mDeBERTa-v3-base，单标签 8 类语调
    "emotion-zh-deberta": EmotionModelSpec(
        "emotion-zh-deberta",
        {0: "neutral", 1: "anxious", 2: "happy", 3: "angry",
         4: "sad", 5: "neutral", 6: "surprised", 7: "angry"},
        multi_label=False, dtype="fp32"),
}


class EmotionModel(Protocol):
    def classify(self, text: str) -> EmotionResult: ...


class FakeEmotionModel:
    """不加载模型的假实现：永远返回平静。"""

    vram_gb = 0.0
    device = "cpu"

    def __init__(self, result: EmotionResult | None = None):
        self._result = result or EmotionResult(
            "neutral", 1.0, {label: (1.0 if label == "neutral" else 0.0) for label in EMOTION_LABELS})

    def classify(self, text: str) -> EmotionResult:
        return self._result


class HuggingFaceEmotionModel:
    def __init__(self, model_dir: str | Path, spec: EmotionModelSpec, *, device: str = "cuda",
                 secondary_threshold: float = 0.25):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._spec = spec
        self._threshold = secondary_threshold
        self.device = device
        dtype = torch.float16 if device == "cuda" and spec.dtype == "fp16" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(model_dir), dtype=dtype).to(device).eval()
        with torch.inference_mode():                 # 预热：第一轮不要背 CUDA kernel 初始化的耗时
            inputs = self._tokenizer("你好", return_tensors="pt", truncation=True, max_length=8).to(device)
            self._model(**inputs)
        self.vram_gb = sum(p.numel() * p.element_size() for p in self._model.parameters()) / 1e9
        self._lock = threading.Lock()

    def classify(self, text: str) -> EmotionResult:
        import torch

        with self._lock, torch.inference_mode():
            inputs = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
            logits = self._model(**inputs).logits[0].float()
        if self._spec.multi_label:
            raw = torch.sigmoid(logits).cpu().numpy()
        else:
            raw = torch.softmax(logits, dim=-1).cpu().numpy()

        grouped: dict[EmotionLabel, float] = {}
        for index, score in enumerate(raw):
            label = self._spec.label_map.get(index)
            if label is None:
                continue
            if self._spec.multi_label:
                grouped[label] = max(grouped.get(label, 0.0), float(score))
            else:
                grouped[label] = grouped.get(label, 0.0) + float(score)
        scores: dict[str, float] = {label: round(grouped.get(label, 0.0), 4) for label in EMOTION_LABELS}

        if self._spec.multi_label:
            active = sorted(((label, score) for label, score in grouped.items()
                             if score >= self._threshold), key=lambda pair: pair[1], reverse=True)
            if active:
                primary, confidence = active[0]
                secondary = tuple(label for label, _ in active[1:3])
            else:
                primary = max(grouped, key=lambda label: grouped[label])
                confidence = grouped[primary]
                secondary = ()
        else:
            ordered = sorted(grouped.items(), key=lambda pair: pair[1], reverse=True)
            primary, confidence = ordered[0]
            secondary = tuple(label for label, score in ordered[1:3] if score >= self._threshold)
        return EmotionResult(primary, round(float(confidence), 4), scores, secondary)
