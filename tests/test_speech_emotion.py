"""语音情绪模型适配、文本/语音情绪融合，以及级联引擎里的并行接入。"""

import asyncio
import threading
import time

import pytest

from rawpipe.companion.emotion_fusion import fuse_emotions
from rawpipe.core.config import SessionConfig
from rawpipe.core.tracing import TraceEvent, TurnTrace
from rawpipe.dialog.agent import Agent
from rawpipe.dialog.cascade import CascadeEngine, CascadeSession
from rawpipe.dialog.conversation import Conversation
from rawpipe.dialog.engine import Utterance
from rawpipe.dialog.prompt import StaticPrompt, TurnPrompt
from rawpipe.services.emotion import EMOTION_LABELS, EmotionResult
from rawpipe.services.llm import FakeLLM
from rawpipe.services.speech_emotion import (
    EMOTION2VEC_LABELS,
    Emotion2VecModel,
    FakeSpeechEmotionModel,
    emotion2vec_result,
)
from rawpipe.services.stt import FakeSTT
from rawpipe.services.tts import FakeTTS


def emotion(label: str, confidence: float = 0.9, **scores: float) -> EmotionResult:
    values = {name: 0.0 for name in EMOTION_LABELS}
    values.update(scores)
    if label not in scores:
        values[label] = confidence
    return EmotionResult(label, confidence, values)


def test_emotion2vec_maps_nine_labels_to_six_and_groups_scores():
    labels = [
        "生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral",
        "其他/other", "难过/sad", "吃惊/surprised", "<unk>",
    ]
    scores = [0.20, 0.05, 0.35, 0.02, 0.03, 0.23, 0.06, 0.05, 0.01]
    result = emotion2vec_result(labels, scores)
    assert result.label == "anxious"
    assert result.confidence == pytest.approx(0.35)
    assert result.scores["angry"] == pytest.approx(0.25)
    assert result.scores["anxious"] == pytest.approx(0.35)
    assert set(result.scores) == set(EMOTION_LABELS)
    assert result.secondary == ("angry",)


def test_emotion2vec_ignores_other_and_unknown_as_low_confidence_neutral():
    result = emotion2vec_result(
        ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral",
         "其他/other", "难过/sad", "吃惊/surprised", "<unk>"],
        [0.01, 0.01, 0.01, 0.01, 0.02, 0.80, 0.08, 0.02, 0.04],
    )
    assert result.label == "neutral"
    assert result.confidence < 0.1


def test_emotion2vec_default_labels_cover_the_official_model():
    assert "生气/angry" in EMOTION2VEC_LABELS and "<unk>" in EMOTION2VEC_LABELS


def test_fake_speech_emotion_model_is_neutral():
    fake = FakeSpeechEmotionModel()
    assert fake.device == "cpu" and fake.vram_gb == 0.0
    assert fake.classify(b"\x00\x00" * 16000).label == "neutral"


def test_emotion2vec_model_trims_to_last_max_seconds_and_rejects_empty():
    import numpy as np

    model = object.__new__(Emotion2VecModel)
    model.device = "cpu"
    model.max_seconds = 1.0
    model._lock = threading.Lock()
    captured: list[np.ndarray] = []

    class Underlying:
        def generate(self, samples, **kwargs):
            captured.append(samples.copy())
            return [{"labels": ["中立/neutral"], "scores": [1.0]}]

    model._model = Underlying()
    pcm = np.arange(32000, dtype=np.int16).tobytes()
    result = model.classify(pcm)
    assert result.label == "neutral"
    assert len(captured[0]) == 16000
    assert int(captured[0][0]) == 16000
    with pytest.raises(ValueError):
        model.classify(b"")


def test_fusion_prefers_confident_text_and_uses_audio_when_text_is_neutral_or_weak():
    sad = emotion("sad", 0.95, sad=0.95, neutral=0.01)
    happy = emotion("happy", 0.99, happy=0.99)
    neutral = emotion("neutral", 0.99, neutral=0.99)
    weak = emotion("sad", 0.2, sad=0.2)

    fused = fuse_emotions(happy, sad, text_min_confidence=0.5, audio_min_confidence=0.6, audio_margin=0.2)
    assert fused.source == "text" and fused.result == happy

    fused = fuse_emotions(neutral, sad, text_min_confidence=0.5, audio_min_confidence=0.6, audio_margin=0.2)
    assert fused.source == "audio" and fused.result == sad

    fused = fuse_emotions(weak, sad, text_min_confidence=0.5, audio_min_confidence=0.6, audio_margin=0.2)
    assert fused.source == "audio" and fused.result == sad

    fused = fuse_emotions(None, sad, text_min_confidence=0.5, audio_min_confidence=0.6, audio_margin=0.2)
    assert fused.source == "audio" and fused.result == sad

    fused = fuse_emotions(sad, None, text_min_confidence=0.5, audio_min_confidence=0.6, audio_margin=0.2)
    assert fused.source == "text" and fused.result == sad

    fused = fuse_emotions(None, None, text_min_confidence=0.5, audio_min_confidence=0.6, audio_margin=0.2)
    assert fused.source == "none" and fused.result is None


def test_fusion_requires_audio_confidence_and_margin_over_neutral():
    neutral = emotion("neutral", 0.99, neutral=0.99)
    low = emotion("sad", 0.5, sad=0.5, neutral=0.05)
    close = emotion("sad", 0.6, sad=0.6, neutral=0.45)

    assert fuse_emotions(neutral, low, text_min_confidence=0.5, audio_min_confidence=0.6,
                         audio_margin=0.2).source == "text"
    assert fuse_emotions(neutral, close, text_min_confidence=0.5, audio_min_confidence=0.6,
                         audio_margin=0.2).source == "text"
    assert fuse_emotions(neutral, emotion("neutral", 0.99, neutral=0.99), text_min_confidence=0.5,
                         audio_min_confidence=0.6, audio_margin=0.2).source == "text"


class SlowTwoPass:
    def __init__(self):
        self.calls: list[bytes] = []

    async def recognize(self, pcm: bytes) -> str:
        self.calls.append(pcm)
        await asyncio.sleep(0.15)
        return "第二遍文本"


class SlowSpeechEmotion:
    device = "cpu"
    vram_gb = 0.0

    def __init__(self):
        self.calls: list[bytes] = []

    def classify(self, pcm: bytes) -> EmotionResult:
        self.calls.append(pcm)
        time.sleep(0.15)
        return emotion("sad", 0.92)


def test_cascade_prepare_runs_two_pass_and_speech_emotion_in_parallel():
    two_pass, speech = SlowTwoPass(), SlowSpeechEmotion()
    llm = FakeLLM(reply="好。")
    engine = CascadeEngine(stt=FakeSTT(), llm=llm, tts=FakeTTS(), agent=Agent(llm),
                           two_pass=two_pass, speech_emotion=speech)
    session = CascadeSession(engine, StaticPrompt("你是语音助手。"))
    trace = TurnTrace(1)
    trace.mark(TraceEvent.TURN_START)
    pcm = b"\x01\x00" * 16000

    started = time.perf_counter()
    out = asyncio.run(session.prepare_utterance(Utterance(pcm=pcm, text="原文本"), trace=trace))
    elapsed = time.perf_counter() - started

    assert out.text == "第二遍文本" and out.pcm == pcm
    assert out.audio_emotion is not None and out.audio_emotion.label == "sad"
    assert speech.calls == [pcm] and two_pass.calls == [pcm]
    assert elapsed < 0.25
    busy = trace.to_dict()["busy_ms"]
    assert busy["stt2"] == pytest.approx(150, abs=50)
    assert busy["speech_emotion"] == pytest.approx(150, abs=50)


def test_cascade_prepare_skips_speech_emotion_when_asr_is_empty():
    speech = SlowSpeechEmotion()
    llm = FakeLLM(reply="好。")
    engine = CascadeEngine(stt=FakeSTT(), llm=llm, tts=FakeTTS(), agent=Agent(llm),
                           speech_emotion=speech)
    session = CascadeSession(engine, StaticPrompt("你是语音助手。"))
    trace = TurnTrace(1)
    trace.mark(TraceEvent.TURN_START)
    out = asyncio.run(session.prepare_utterance(Utterance(pcm=b"\x01\x00" * 16000, text=" "), trace=trace))
    assert out.audio_emotion is None and speech.calls == []


class RecordingPrompt:
    def __init__(self):
        self.audio_emotion = "unset"

    async def for_turn(self, user_text, recent, *, audio_emotion=None) -> TurnPrompt:
        self.audio_emotion = audio_emotion
        return TurnPrompt("你是语音助手。")

    async def opener(self, recent):
        return None


def test_cascade_reply_passes_audio_emotion_to_prompt_source():
    llm = FakeLLM(reply="好。", first_token_delay=0.0, token_interval=0.0)
    engine = CascadeEngine(stt=FakeSTT(), llm=llm, tts=FakeTTS(synth_delay=0.0, sec_per_char=0.0),
                           agent=Agent(llm))
    prompt = RecordingPrompt()
    session = CascadeSession(engine, prompt)
    trace = TurnTrace(1)
    trace.mark(TraceEvent.TURN_START)
    audio = emotion("sad", 0.92)

    async def run():
        async for _ in session.reply(Utterance(pcm=b"\x01\x00" * 16000, text="你好", audio_emotion=audio),
                                     trace=trace, config=SessionConfig(min_silence_sec=0.6),
                                     conversation=Conversation(), should_stop=lambda: False, tool_log=[]):
            pass

    asyncio.run(run())
    assert prompt.audio_emotion is audio
