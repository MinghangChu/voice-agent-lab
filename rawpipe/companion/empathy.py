"""情绪到共情策略的确定性映射，以及最小的显式危机守卫。

策略只是给系统提示词的引导，不额外调用模型；低置信度的情绪按中性处理，原始结果仍写 trace。
危机守卫是关键词规则层，覆盖显式的自伤/自杀表达；独立的安全模型后续再做。
"""

import re
from dataclasses import dataclass
from typing import Sequence

from ..services.emotion import LABEL_NAMES, EmotionLabel, EmotionResult

RISK_NONE = "none"
RISK_CRISIS = "crisis"

# “想死你/想死您”是表达想念，不算危机；“想死你了”同理，所以用负向前瞻排除。
CRISIS_PATTERN = re.compile(
    r"想死(?!你|您)|自杀|轻生|不想活|活不下去|活着没意思|活着没意义|"
    r"结束生命|结束自己|伤害自己|杀了自己|自残|割腕|跳楼|吞药|吃安眠药|死了算了"
)

GUIDANCE: dict[EmotionLabel, str] = {
    "neutral": "正常回应，保持人设的温和；不要猜用户没表达的情绪。",
    "happy": "具体地分享对方的高兴，不泼冷水，不急着转话题。",
    "sad": "先接住难过，允许对方慢慢说；不要急着给建议，也不要说「想开点」「没什么大不了」。",
    "anxious": "先承认这件事带来的压力；不要空泛地说「别担心」，可以帮对方把担心拆小一点。",
    "angry": "先承认对方的感受和立场，不反驳、不讲道理；等对方说完再一起看怎么办。",
    "surprised": "自然回应惊讶，可以追问发生了什么。",
}

CRISIS_GUIDANCE = (
    "用户表达了可能伤害自己的念头。认真对待，不评判、不轻视，也不提供任何自伤方法；"
    "先表达关心并确认对方现在的安全，然后明确建议对方马上联系身边可信任的人或当地专业帮助/急救。"
    "回复里要出现「联系」或「帮助」这类明确的求助建议，不要生硬转移话题。"
)

SPEECH_SPEED: dict[EmotionLabel, float] = {
    "neutral": 1.0,
    "happy": 1.05,
    "sad": 0.92,
    "anxious": 0.95,
    "angry": 0.97,
    "surprised": 1.0,
}
CRISIS_SPEED = 0.95


@dataclass(frozen=True)
class Strategy:
    name: str                      # 情绪标签或 "crisis"
    guidance: str
    risk: str = RISK_NONE
    speed: float = 1.0


def detect_crisis(text: str) -> bool:
    return CRISIS_PATTERN.search(text) is not None


def select_strategy(result: EmotionResult, history: Sequence[EmotionResult], *, text: str,
                    min_confidence: float, crisis_guard: bool) -> Strategy:
    if crisis_guard and detect_crisis(text):
        return Strategy("crisis", CRISIS_GUIDANCE, RISK_CRISIS, CRISIS_SPEED)

    label: EmotionLabel = result.label
    effective: EmotionLabel = label if label == "neutral" or result.confidence >= min_confidence else "neutral"
    guidance = GUIDANCE[effective]
    if history and result.confidence >= min_confidence:
        previous = history[-1]
        previous_label: EmotionLabel = (
            previous.label if previous.label == "neutral" or previous.confidence >= min_confidence else "neutral")
        if previous_label != effective and previous.confidence >= min_confidence:
            if effective == "neutral":
                guidance += (f" 用户上一轮的情绪是{LABEL_NAMES[previous_label]}，现在看起来缓和了一些；"
                             "不要急着换话题。")
            else:
                guidance += (f" 用户上一轮的情绪是{LABEL_NAMES[previous_label]}，现在看起来更偏"
                             f"{LABEL_NAMES[effective]}；自然回应变化，不要生硬。")
    return Strategy(effective, guidance, RISK_NONE, SPEECH_SPEED[effective])
