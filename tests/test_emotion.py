"""情绪策略、提示词段落和情绪评测逻辑；不需要模型。"""

from pathlib import Path

import pytest

from rawpipe.companion.empathy import CRISIS_SPEED, RISK_CRISIS, SPEECH_SPEED, detect_crisis, select_strategy
from rawpipe.companion.models import Persona, UserRecord
from rawpipe.companion.prompt import build_prompt
from rawpipe.evals.emotion import evaluate, load_utterances
from rawpipe.services.emotion import EMOTION_LABELS, LABEL_NAMES, EmotionResult, FakeEmotionModel


def result(label: str, confidence: float = 0.9) -> EmotionResult:
    return EmotionResult(label, confidence, {label: confidence})


def test_crisis_guard_matches_explicit_self_harm_and_not_missing_you():
    assert detect_crisis("我真的不想活了")
    assert detect_crisis("我想自杀")
    assert detect_crisis("有点想死")
    assert not detect_crisis("我想死你了")
    assert not detect_crisis("今天天气不错")


def test_strategy_maps_emotion_and_low_confidence_falls_back_to_neutral():
    sad = select_strategy(result("sad"), [], text="我很难过", min_confidence=0.5, crisis_guard=True)
    assert sad.name == "sad" and sad.risk == "none" and "先接住" in sad.guidance
    low = select_strategy(result("sad", 0.3), [], text="还好吧", min_confidence=0.5, crisis_guard=True)
    assert low.name == "neutral" and "不要猜" in low.guidance
    assert LABEL_NAMES["anxious"] == "焦虑"


def test_strategy_carries_speech_speed():
    assert SPEECH_SPEED["sad"] < 1.0 and SPEECH_SPEED["happy"] > 1.0
    assert select_strategy(result("sad"), [], text="难过", min_confidence=0.5, crisis_guard=True).speed == 0.92
    assert select_strategy(result("happy"), [], text="开心", min_confidence=0.5, crisis_guard=True).speed == 1.05
    crisis = select_strategy(result("neutral"), [], text="我不想活了", min_confidence=0.5, crisis_guard=True)
    assert crisis.speed == CRISIS_SPEED


def test_strategy_prefers_crisis_override_and_records_emotion_change():
    crisis = select_strategy(result("neutral"), [], text="我真的不想活了",
                             min_confidence=0.5, crisis_guard=True)
    assert crisis.name == "crisis" and crisis.risk == RISK_CRISIS and "专业帮助" in crisis.guidance
    off = select_strategy(result("sad"), [], text="我真的不想活了", min_confidence=0.5, crisis_guard=False)
    assert off.risk == "none"

    changed = select_strategy(result("sad"), [result("anxious")], text="还是难过",
                              min_confidence=0.5, crisis_guard=True)
    assert "上一轮" in changed.guidance and "焦虑" in changed.guidance
    same = select_strategy(result("sad"), [result("sad")], text="还是难过",
                           min_confidence=0.5, crisis_guard=True)
    assert "上一轮" not in same.guidance


def test_prompt_adds_emotion_section_only_when_present():
    now = __import__("datetime").datetime(2026, 12, 15, 12, 0, 0)
    persona = Persona.model_validate({
        "id": "xiaoman", "name": "小满", "role": "朋友", "relationship": "朋友",
        "personality": "温柔", "speaking_style": "口语化", "reply_chars": 80})
    user = UserRecord("u1", "xiaoman", 1, now)
    with_emotion = build_prompt(persona, user, [], None, [], max_chars=600, max_pinned=8,
                                emotion=result("sad"), emotion_guidance="先接住难过。")
    assert "[用户此刻的情绪]" in with_emotion.system and "难过" in with_emotion.system
    assert "先接住难过" in with_emotion.system and "不要直接说出情绪标签" in with_emotion.system

    without = build_prompt(persona, user, [], None, [], max_chars=600, max_pinned=8)
    assert "[用户此刻的情绪]" not in without.system


def test_fake_emotion_model_is_neutral():
    fake = FakeEmotionModel()
    assert fake.classify("随便").label == "neutral"


def test_emotion_eval_scores_accuracy_macro_f1_and_confusion():
    class Model:
        def __init__(self, replies):
            self.replies = replies

        def classify(self, text: str) -> EmotionResult:
            return result(self.replies[text], 1.0)

    examples = [
        {"id": "a", "text": "a", "label": "sad"},
        {"id": "b", "text": "b", "label": "neutral"},
        {"id": "c", "text": "c", "label": "happy"},
    ]
    out = evaluate(Model({"a": "sad", "b": "sad", "c": "happy"}), examples)
    assert out["n"] == 3 and out["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert out["macro_f1"] == pytest.approx((2 / 3 + 0 + 1) / 3, abs=1e-4)
    assert out["confusion"]["neutral"]["sad"] == 1
    assert out["latency_ms"]["mean"] >= 0 and len(out["rows"]) == 3


def test_emotion_dataset_is_balanced_and_well_formed():
    items = load_utterances(Path(__file__).parents[1] / "data" / "emotion")
    assert len(items) == 48
    counts = {label: sum(1 for item in items if item["label"] == label) for label in EMOTION_LABELS}
    assert all(count == 8 for count in counts.values())
