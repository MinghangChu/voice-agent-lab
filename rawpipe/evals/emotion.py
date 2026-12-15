"""情绪分类评测：准确率、macro-F1、混淆矩阵和每句耗时。"""

import json
import time
from pathlib import Path
from typing import Any, Sequence, cast

from ..services.emotion import EMOTION_LABELS, EmotionLabel, EmotionModel


def load_utterances(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    file = path / "utterances.json" if path.is_dir() else path
    data = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{file} 里没有 utterances 列表")
    for item in data:
        if item.get("label") not in EMOTION_LABELS or not item.get("text"):
            raise ValueError(f"{file} 里有不合法的条目：{item!r}")
    return data


def _macro_f1(confusion: dict[EmotionLabel, dict[EmotionLabel, int]]
              ) -> tuple[float, dict[EmotionLabel, dict[str, float]]]:
    per_class: dict[EmotionLabel, dict[str, float]] = {}
    f1s: list[float] = []
    for label in EMOTION_LABELS:
        tp = confusion[label][label]
        gold = sum(confusion[label].values())
        pred = sum(confusion[other][label] for other in EMOTION_LABELS)
        precision = tp / pred if pred else 0.0
        recall = tp / gold if gold else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}
        if gold:
            f1s.append(f1)
    return round(sum(f1s) / len(f1s), 4) if f1s else 0.0, per_class


def evaluate(model: EmotionModel, examples: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    confusion = {gold: {pred: 0 for pred in EMOTION_LABELS} for gold in EMOTION_LABELS}
    latencies: list[float] = []
    correct = 0
    for item in examples:
        started = time.perf_counter()
        result = model.classify(str(item["text"]))
        ms = (time.perf_counter() - started) * 1000
        latencies.append(ms)
        gold = cast(EmotionLabel, str(item["label"]))
        confusion[gold][result.label] += 1
        if result.label == gold:
            correct += 1
        rows.append({
            "id": item.get("id"), "text": item["text"], "gold": gold, "predicted": result.label,
            "confidence": result.confidence, "secondary": list(result.secondary), "scores": result.scores,
            "ms": round(ms, 2),
        })
    latencies.sort()
    n = len(examples)
    macro_f1, per_class = _macro_f1(confusion)
    return {
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion": confusion,
        "latency_ms": {
            "mean": round(sum(latencies) / n, 2) if n else 0.0,
            "p95": round(latencies[min(int(0.95 * (n - 1)), n - 1)], 2) if n else 0.0,
        },
        "rows": rows,
    }
