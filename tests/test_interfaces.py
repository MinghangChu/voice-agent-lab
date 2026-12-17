"""接口一致性：假实现满足协议，会话依赖的属性都齐全。"""

import pytest

from rawpipe.dialog.cascade import CascadeEngine
from rawpipe.dialog.conversation import Conversation
from rawpipe.dialog.engine import EngineSession, TurnEngine
from rawpipe.endpointing.eot import EOTModel
from rawpipe.endpointing.vad import VAD, EnergyVAD, FakeVAD
from rawpipe.services.llm import LLM, FakeLLM, ToolRecord
from rawpipe.services.omni_engine import FakeOmniSimplexEngine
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


def test_recent_history_keeps_whole_turns():
    conv = Conversation()
    conv.record("第一句", "第一答")
    conv.record("第二句", "第二答")
    assert conv.recent(1) == [
        {"role": "user", "content": "第二句"}, {"role": "assistant", "content": "第二答"},
    ]
    assert conv.recent(2) == conv.messages
    with pytest.raises(ValueError):
        conv.recent(0)


def test_recent_history_does_not_split_a_turn_with_tool_calls():
    conv = Conversation()
    conv.record("帮我查订单", "已经发货了", [ToolRecord("get_order", {"order_id": "1"}, {"status": "已发货"}, 2.0)])
    conv.record("谢谢", "不客气")
    assert [m["role"] for m in conv.recent(1)] == ["user", "assistant"]
    assert [m["role"] for m in conv.recent(2)] == ["user", "assistant", "tool", "assistant", "user", "assistant"]

def test_fake_engines_satisfy_the_engine_protocols():
    from rawpipe.core.config import SessionConfig
    from rawpipe.dialog.agent import Agent
    from rawpipe.dialog.prompt import StaticPrompt
    fake_omni = FakeOmniSimplexEngine()
    assert isinstance(fake_omni, TurnEngine)
    assert isinstance(fake_omni.open_session(prompt_source=None, config=SessionConfig()), EngineSession)
    from rawpipe.services.llm import FakeLLM
    from rawpipe.services.stt import FakeSTT
    from rawpipe.services.tts import FakeTTS
    cascade = CascadeEngine(stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), agent=Agent(FakeLLM()),
                             prompt_source=StaticPrompt("你是语音助手。"))
    assert isinstance(cascade, TurnEngine)
    assert isinstance(cascade.open_session(prompt_source=None, config=SessionConfig()), EngineSession)


def test_eval_prompt_source_is_none_for_route2():
    from rawpipe.endpointing.vad import FakeVAD
    from rawpipe.evals.session import prompt_source_for
    from rawpipe.services.factory import Services

    services = Services(vad=FakeVAD([]), engine=FakeOmniSimplexEngine())
    assert prompt_source_for(services) is None


def test_fake_duplex_engine_satisfies_the_protocols():
    from rawpipe.core.config import SessionConfig
    from rawpipe.dialog.duplex import DuplexEngine, DuplexSession
    from rawpipe.services.edgein_engine import FakeDuplexEngine

    engine = FakeDuplexEngine()
    assert isinstance(engine, DuplexEngine)
    assert engine.sample_rate == 24000 and engine.supports_proactive is False
    session = engine.open_session(config=SessionConfig())
    assert isinstance(session, DuplexSession)
    engine.close()
