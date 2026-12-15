"""文本情绪和语音情绪的融合规则：确定性映射，不额外调用模型。

规则：
- 只有一边可用就用那一边；
- 文本是非中性且置信度足够高时以文本为主，语音结果只记录；
- 文本是中性或低置信度时，语音必须非中性、达到置信度门槛并且明显高于 neutral 才采用；
- 两边都没有时返回 None。危机守卫仍然只看文本，不在这里处理。
"""

from dataclasses import dataclass
from typing import Literal

from ..services.emotion import EmotionResult

FusionSource = Literal["text", "audio", "none"]


@dataclass(frozen=True)
class FusedEmotion:
    result: EmotionResult | None
    source: FusionSource


def fuse_emotions(text: EmotionResult | None, audio: EmotionResult | None, *,
                  text_min_confidence: float, audio_min_confidence: float,
                  audio_margin: float) -> FusedEmotion:
    if text is None and audio is None:
        return FusedEmotion(None, "none")
    if audio is None:
        return FusedEmotion(text, "text")
    if text is None:
        return FusedEmotion(audio, "audio")
    if text.label != "neutral" and text.confidence >= text_min_confidence:
        return FusedEmotion(text, "text")
    audio_score = audio.scores.get(audio.label, audio.confidence)
    neutral_score = audio.scores.get("neutral", 0.0)
    audio_strong = (
        audio.label != "neutral"
        and audio.confidence >= audio_min_confidence
        and audio_score - neutral_score >= audio_margin
    )
    if audio_strong:
        return FusedEmotion(audio, "audio")
    return FusedEmotion(text, "text")
