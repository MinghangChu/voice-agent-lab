"""接口一致性：假实现满足协议，会话依赖的属性都齐全。"""

from rawpipe.endpointing.eot import EOTModel
from rawpipe.endpointing.vad import VAD, EnergyVAD, FakeVAD
from rawpipe.services.llm import LLM, Conversation, FakeLLM
from rawpipe.services.stt import STT, FakeSTT, OfflineSTT
from rawpipe.services.tts import TTS, FakeTTS


class FakeTwoPass:
    kind = "fake"

    async def recognize(self, pcm: bytes) -> str:
        return ""


class FakeEOT:
    def prob_end_of_turn(self, pcm: bytes, lang: str) -> float:
        return 0.0


def test_fake_implementations_satisfy_the_protocols():
    assert isinstance(FakeSTT(), STT)
    assert isinstance(FakeTwoPass(), OfflineSTT)
    assert isinstance(FakeLLM(), LLM)
    assert isinstance(FakeTTS(), TTS)
    assert isinstance(EnergyVAD(), VAD) and isinstance(FakeVAD([]), VAD)
    assert isinstance(FakeEOT(), EOTModel)


def test_fakes_start_idle():
    assert FakeLLM().generating is False
    assert FakeTTS().synthesizing is False
    assert EnergyVAD().threshold is None and FakeVAD([]).threshold is None


def test_conversation_records_question_answer_pairs():
    conv = Conversation()
    conv.record("你好", "你好呀")
    conv.record("再见", "再见")
    assert conv.messages == [
        {"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好呀"},
        {"role": "user", "content": "再见"}, {"role": "assistant", "content": "再见"},
    ]
