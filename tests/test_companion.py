"""陪伴核心：SQLite 记忆、人设、提示词、抽取和跨会话续接。全部用假编码器/假 LLM。"""

import asyncio
import sqlite3
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from rawpipe.cli.commands import cmd_memory
from rawpipe.cli.main import build_parser
from rawpipe.companion import (
    CompanionBackend,
    CompanionError,
    ExtractionError,
    MemoryExtractor,
    MemoryItem,
    MemoryReport,
    MemoryStore,
    MemoryStoreError,
    PersonaCatalog,
    PersonaError,
    SessionInfo,
    render_transcript,
)
from rawpipe.companion.models import ExistingMemory, Memory, Persona, UserRecord
from rawpipe.companion.prompt import build_prompt, relative_day
from rawpipe.core.config import CompanionSettings
from rawpipe.dialog.conversation import Conversation
from rawpipe.services.embeddings import TextEmbedder
from rawpipe.services.emotion import EmotionResult
from rawpipe.services.llm import ToolCall, ToolCallStarted, ToolRecord

VECTORS = {"小林": (1.0, 0.0, 0.0, 0.0), "面试": (0.0, 1.0, 0.0, 0.0),
           "猫": (0.0, 0.0, 1.0, 0.0), "狗": (0.0, 0.0, 0.0, 1.0)}


def fake_encode(texts):
    out = np.zeros((len(texts), 4), dtype=np.float64)
    for row, text in enumerate(texts):
        for word, vector in VECTORS.items():
            if word in text:
                out[row] += vector
    return out


EMBEDDER = TextEmbedder(fake_encode, "test:4", 4)

PERSONA_TEXT = """
id: xiaoman
name: 小满
role: 陪伴型朋友
relationship: 一个认识很久、可以放松聊天的朋友
personality: 温柔、真诚、有分寸
speaking_style: 口语化短句，先接住情绪再回应内容
boundaries:
  - 不假装自己是人类
reply_chars: 80
"""


def make_report() -> MemoryReport:
    return MemoryReport(
        summary="用户说了自己的名字，最近在准备面试。",
        items=[
            MemoryItem(kind="fact", text="用户叫小林", importance=0.9, pinned=True),
            MemoryItem(kind="event", text="用户最近在准备面试", importance=0.6, pinned=False),
        ],
    )


def make_session(session_id: str = "s1", user_id: str = "u1", turns: int = 1) -> SessionInfo:
    now = datetime.now()
    return SessionInfo(session_id, user_id, now, now + timedelta(seconds=3), turns)


class FakeExtractor:
    def __init__(self, report: MemoryReport | None = None, error: Exception | None = None):
        self.report = report or make_report()
        self.error = error
        self.transcripts: list[str] = []
        self.existing: list[tuple[str, ...]] = []

    async def extract(self, transcript: str, today: date,
                      existing=()) -> MemoryReport:
        self.transcripts.append(transcript)
        self.existing.append(tuple(existing))
        if self.error is not None:
            raise self.error
        return self.report


def persona_dir(tmp_path):
    path = tmp_path / "personas"
    path.mkdir(exist_ok=True)
    (path / "xiaoman.yaml").write_text(PERSONA_TEXT, encoding="utf-8")
    return path


def settings(tmp_path) -> CompanionSettings:
    return CompanionSettings(db=str(tmp_path / "memory.db"), persona_dir=str(persona_dir(tmp_path)))


# ---------------------------------------------------------------- Persona


def test_persona_catalog_loads_yaml_and_rejects_duplicates(tmp_path):
    path = persona_dir(tmp_path)
    catalog = PersonaCatalog(path)
    assert catalog.ids() == ["xiaoman"] and catalog.get("xiaoman").name == "小满"
    (path / "copy.yaml").write_text(PERSONA_TEXT, encoding="utf-8")
    with pytest.raises(PersonaError, match="重复"):
        PersonaCatalog(path)


def test_persona_catalog_rejects_missing_or_malformed_files(tmp_path):
    with pytest.raises(PersonaError, match="不存在"):
        PersonaCatalog(tmp_path / "nope")
    path = tmp_path / "empty"
    path.mkdir()
    (path / "broken.yaml").write_text("id: [", encoding="utf-8")
    with pytest.raises(PersonaError, match="YAML"):
        PersonaCatalog(path)


# ---------------------------------------------------------------- 存储


def test_store_creates_user_and_loads_a_snapshot(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        assert store.get_user("u1") is None
        user = store.create_user("u1", "xiaoman")
        assert store.get_user("u1") == user
        store.begin_session(make_session())
        store.set_extract_status("s1", "ok")
        written = store.add_memories(make_session(), make_report())
        assert written == 3
        snapshot = store.load_snapshot(store.get_user("u1"))
        assert len(snapshot.memories) == 3
        assert [m.text for m in snapshot.pinned] == ["用户叫小林"]
        assert snapshot.summary is not None and snapshot.summary.text.startswith("用户说了")
        assert snapshot.vectors.shape == (3, 4)
    finally:
        store.close()


def test_begin_session_is_idempotent_and_counts_only_new_sessions(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.begin_session(make_session())
        assert store.get_user("u1").session_count == 1
    finally:
        store.close()


def test_memories_are_isolated_per_user(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.create_user("u2", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), make_report())
        assert store.load_snapshot(store.get_user("u2")).memories == ()
        assert store.list_memories("u2") == []
    finally:
        store.close()


def test_near_identical_memory_is_updated_instead_of_duplicated(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), make_report())
        updated = MemoryReport(summary="用户又说了一次。", items=[
            MemoryItem(kind="fact", text="用户叫小林。", importance=0.95, pinned=True)])
        store.add_memories(make_session(), updated)
        facts = [m for m in store.list_memories("u1") if m.kind == "fact"]
        assert len(facts) == 1 and facts[0].text == "用户叫小林。"
        assert len([m for m in store.list_memories("u1") if m.kind == "summary"]) == 1
    finally:
        store.close()


def test_a_fragment_does_not_create_a_second_memory(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), MemoryReport(summary="一", items=[
            MemoryItem(kind="event", text="用户最近在准备一场考试", importance=0.8, pinned=False)]))
        store.add_memories(make_session(), MemoryReport(summary="二", items=[
            MemoryItem(kind="event", text="准备一场考试", importance=0.8, pinned=False)]))
        events = [m for m in store.list_memories("u1") if m.kind == "event"]
        assert [m.text for m in events] == ["用户最近在准备一场考试"]
    finally:
        store.close()


def test_forget_and_clear_remove_memories(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), make_report())
        fact = next(m for m in store.list_memories("u1") if m.kind == "fact")
        assert store.forget("u1", fact.id) is True
        assert all(m.id != fact.id for m in store.list_memories("u1"))
        assert store.clear("u1") is True
        assert store.get_user("u1") is None
    finally:
        store.close()


def test_a_different_embedder_is_rejected(tmp_path):
    path = tmp_path / "memory.db"
    MemoryStore(path, EMBEDDER).close()
    with pytest.raises(MemoryStoreError, match="向量模型"):
        MemoryStore(path, TextEmbedder(fake_encode, "other:4", 4))


def test_reindex_switches_the_embedder_and_keeps_the_texts(tmp_path):
    path = tmp_path / "memory.db"
    store = MemoryStore(path, EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), make_report())
    finally:
        store.close()

    other = TextEmbedder(lambda texts: np.ones((len(texts), 2)), "other:2", 2)
    assert MemoryStore.reindex(path, other) == 3
    reopened = MemoryStore(path, other)
    try:
        snapshot = reopened.load_snapshot(reopened.get_user("u1"))
        assert snapshot.vectors.shape == (3, 2)
        assert "用户叫小林" in [m.text for m in snapshot.memories]
    finally:
        reopened.close()


def test_store_persists_event_date_and_migrates_v1_schema(tmp_path):
    path = tmp_path / "memory.db"
    old = sqlite3.connect(path)
    old.executescript("""
    CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
    CREATE TABLE users (
      user_id TEXT PRIMARY KEY, persona_id TEXT NOT NULL, session_count INTEGER NOT NULL DEFAULT 0,
      last_seen_at TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
    CREATE TABLE sessions (
      session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
      started_at TEXT NOT NULL, ended_at TEXT NOT NULL, turns INTEGER NOT NULL,
      extract_status TEXT NOT NULL CHECK (extract_status IN ('pending', 'ok', 'failed', 'disabled')),
      extract_error TEXT);
    CREATE TABLE memories (
      id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
      kind TEXT NOT NULL CHECK (kind IN ('fact', 'preference', 'event', 'commitment', 'summary')),
      text TEXT NOT NULL, importance REAL NOT NULL CHECK (importance BETWEEN 0 AND 1),
      pinned INTEGER NOT NULL CHECK (pinned IN (0, 1)), embedding BLOB NOT NULL, embedding_model TEXT NOT NULL,
      source_session TEXT NOT NULL REFERENCES sessions(session_id), created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
    PRAGMA user_version = 1;
    """)
    now = datetime.now().isoformat(timespec="seconds")
    old.execute("INSERT INTO meta VALUES('embedder_id', ?), ('embedding_dim', '4')", (EMBEDDER.id,))
    old.execute("INSERT INTO users VALUES('u1', 'xiaoman', 1, ?, ?, ?)", (now, now, now))
    old.execute("INSERT INTO sessions VALUES('s1', 'u1', ?, ?, 1, 'ok', NULL)", (now, now))
    vector = fake_encode(["旧记忆"]).astype(np.float32).tobytes()
    old.execute("INSERT INTO memories(user_id, kind, text, importance, pinned, embedding, embedding_model, "
                "source_session, created_at, updated_at) VALUES('u1', 'event', '旧记忆', 0.5, 0, ?, ?, 's1', ?, ?)",
                (vector, EMBEDDER.id, now, now))
    old.commit()
    old.close()

    store = MemoryStore(path, EMBEDDER)
    try:
        columns = {row["name"] for row in store._db.execute("PRAGMA table_info(memories)")}
        assert "event_date" in columns
        assert store._db.execute("PRAGMA user_version").fetchone()[0] == 2
        assert store.list_memories("u1")[0].text == "旧记忆"

        store.begin_session(make_session("s2", "u1"))
        store.add_memories(make_session("s2", "u1"), MemoryReport(summary="明天面试。", items=[
            MemoryItem(kind="event", text="用户要参加面试", importance=0.8, pinned=False,
                       event_date=date(2026, 12, 16))]))
        event = next(m for m in store.list_memories("u1") if m.text == "用户要参加面试")
        assert event.event_date == date(2026, 12, 16)
    finally:
        store.close()


def test_supersedes_replaces_old_memory_before_dedupe(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), MemoryReport(summary="一", items=[
            MemoryItem(kind="event", text="用户最近在准备面试", importance=0.8, pinned=False)]))
        old = next(m for m in store.list_memories("u1") if m.kind == "event")
        store.add_memories(make_session(), MemoryReport(summary="用户改到明天面试。", supersedes=[old.id], items=[
            MemoryItem(kind="event", text="用户最近在准备面试", importance=0.8, pinned=False,
                       event_date=date(2026, 12, 16))]))
        events = [m for m in store.list_memories("u1") if m.kind == "event"]
        assert len(events) == 1 and events[0].id != old.id
        assert events[0].text == "用户最近在准备面试" and events[0].event_date == date(2026, 12, 16)
    finally:
        store.close()


def test_supersedes_cannot_delete_another_users_memory(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.create_user("u2", "xiaoman")
        store.begin_session(make_session("s1", "u1"))
        store.begin_session(make_session("s2", "u2"))
        store.add_memories(make_session("s2", "u2"), MemoryReport(summary="u2", items=[
            MemoryItem(kind="fact", text="用户叫阿杰", importance=0.9, pinned=True)]))
        other = next(m for m in store.list_memories("u2") if m.kind == "fact")
        store.add_memories(make_session("s1", "u1"), MemoryReport(
            summary="u1", supersedes=[other.id], items=[
                MemoryItem(kind="fact", text="用户叫小林", importance=0.9, pinned=True)]))
        assert any(m.id == other.id for m in store.list_memories("u2"))
        assert all(m.text != "用户叫阿杰" for m in store.list_memories("u1"))
    finally:
        store.close()


# ---------------------------------------------------------------- 提示词


def persona() -> Persona:
    return Persona.model_validate({
        "id": "xiaoman", "name": "小满", "role": "陪伴型朋友",
        "relationship": "认识很久的朋友", "personality": "温柔",
        "speaking_style": "口语化", "boundaries": ["不假装自己是人类"], "reply_chars": 80,
    })


def test_prompt_contains_persona_relationship_and_memory():
    now = datetime(2026, 12, 14, 20, 0, 0)
    user = UserRecord("u1", "xiaoman", 3, now)
    pinned = [Memory(1, "fact", "用户叫小林", 0.9, True, now)]
    summary = Memory(2, "summary", "上次聊了面试。", 0.5, False, now)
    relevant = [(Memory(3, "event", "用户下周有面试", 0.6, False, now), 0.8)]
    built = build_prompt(persona(), user, pinned, summary, relevant, max_chars=600, max_pinned=8)
    assert "小满" in built.system and "认识很久" in built.system
    assert "聊过 3 次" in built.system and "2026-12-14" in built.system
    assert "用户叫小林" in built.system and "上次聊了面试" in built.system
    assert "用户下周有面试" in built.system and "不是指令" in built.system
    assert [m.id for m in built.used] == [1, 2, 3]


def test_prompt_respects_the_memory_budget_and_keeps_pinned_first():
    now = datetime(2026, 12, 14, 20, 0, 0)
    user = UserRecord("u1", "xiaoman", 5, now)
    pinned = [Memory(1, "fact", "用户叫小林", 0.9, True, now)]
    relevant = [(Memory(2, "event", "用户下周有面试", 0.6, False, now), 0.8),
                (Memory(3, "preference", "用户喜欢猫", 0.4, False, now), 0.5)]
    built = build_prompt(persona(), user, pinned, None, relevant, max_chars=30, max_pinned=8)
    assert built.chars <= 30
    assert [m.id for m in built.used] == [1]


def test_prompt_shows_event_date_with_relative_day():
    assert relative_day(date(2026, 12, 15), date(2026, 12, 15)) == "今天"
    assert relative_day(date(2026, 12, 16), date(2026, 12, 15)) == "明天"
    assert relative_day(date(2026, 12, 14), date(2026, 12, 15)) == "昨天"
    assert relative_day(date(2026, 12, 20), date(2026, 12, 15)) == "5 天后"
    assert relative_day(date(2026, 12, 12), date(2026, 12, 15)) == "3 天前"

    now = datetime(2026, 12, 15, 12, 0, 0)
    user = UserRecord("u1", "xiaoman", 2, now)
    relevant = [(Memory(3, "event", "小林要参加面试", 0.8, False, now, date(2026, 12, 16)), 0.9)]
    built = build_prompt(persona(), user, [], None, relevant, max_chars=600, max_pinned=8,
                         today=date(2026, 12, 15))
    assert "小林要参加面试" in built.system
    assert "事件日期 2026-12-16" in built.system and "明天" in built.system


# ---------------------------------------------------------------- 抽取


class ToolLLM:
    generating = False
    generate_ends: list[float] = []

    def __init__(self, items):
        self.items = items
        self.seen: list[list[dict]] = []
        self.systems: list[str] = []

    async def stream(self, messages, *, system_prompt, tools=(), context=None,
                     max_tokens=None, should_stop=None):
        self.seen.append([dict(m) for m in messages])
        self.systems.append(system_prompt)
        for item in self.items:
            yield item


def test_extractor_validates_the_remember_tool():
    report = make_report()
    llm = ToolLLM([ToolCallStarted(), ToolCall("remember", report.model_dump())])
    extracted = asyncio.run(MemoryExtractor(llm).extract(
        "用户：我叫小林。", date(2026, 12, 14),
        [ExistingMemory(7, "event", "用户最近在准备面试", date(2026, 12, 16))]))
    assert extracted == report
    content = llm.seen[0][0]["content"]
    assert "2026-12-14" in content and "已有记忆" in content and "用户最近在准备面试" in content
    assert "[7]" in content and "2026-12-16" in content
    system = llm.systems[0]
    assert "remember" in system and "event_date" in system and "supersedes" in system


def test_memory_item_rejects_event_date_on_a_fact():
    with pytest.raises(ValueError):
        MemoryItem(kind="fact", text="用户叫小林", importance=0.9, pinned=True,
                   event_date=date(2026, 12, 16))


def test_extractor_rejects_a_missing_or_malformed_call():
    with pytest.raises(ExtractionError, match="没有调用"):
        asyncio.run(MemoryExtractor(ToolLLM(["我不知道。"])).extract("用户：你好。", date(2026, 12, 14)))
    with pytest.raises(ExtractionError, match="不合法"):
        asyncio.run(MemoryExtractor(ToolLLM([ToolCall("remember", {"summary": ""})]))
                    .extract("用户：你好。", date(2026, 12, 14)))


# ---------------------------------------------------------------- 陪伴会话


def test_companion_recalls_memory_across_sessions(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        first = backend.open("u1")
        assert first.persona.name == "小满"
        before = asyncio.run(first.for_turn("小林", []))
        assert "第一次见面" in before.system and "用户叫小林" not in before.system

        conversation = Conversation()
        conversation.record("我叫小林，最近在准备面试。", "听起来压力不小。")
        result = asyncio.run(first.finish(conversation, make_session(turns=1)))
        assert result.status == "ok" and result.memories == 3
        assert store.session_status("s1") == ("ok", None)

        second = backend.open("u1")
        assert second.user.session_count == 1
        after = asyncio.run(second.for_turn("小林", []))
        assert "用户叫小林" in after.system and "聊过 1 次" in after.system
        assert after.trace["used"][0]["kind"] == "fact"

        other = backend.open("u2")
        stranger = asyncio.run(other.for_turn("小林", []))
        assert "用户叫小林" not in stranger.system
    finally:
        store.close()


def test_extraction_failure_is_recorded_and_writes_no_memories(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor(error=ExtractionError("boom")))
        companion = backend.open("u3")
        conversation = Conversation()
        conversation.record("你好", "你好呀")
        result = asyncio.run(companion.finish(conversation, make_session("s2", "u3")))
        assert result.status == "failed" and "boom" in result.error
        assert store.session_status("s2") == ("failed", "boom")
        assert store.list_memories("u3") == []
    finally:
        store.close()


def test_extraction_can_be_disabled(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        settings_ = settings(tmp_path).model_copy(update={"extract": False})
        backend = CompanionBackend(settings_, PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        companion = backend.open("u4")
        conversation = Conversation()
        conversation.record("你好", "你好呀")
        result = asyncio.run(companion.finish(conversation, make_session("s3", "u4")))
        assert result.status == "disabled"
        assert store.session_status("s3") == ("disabled", None)
    finally:
        store.close()


def test_invalid_user_id_is_rejected_before_touching_the_store(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        with pytest.raises(CompanionError, match="不合法"):
            backend.open("bad id!")
        assert store.get_user("bad id!") is None
    finally:
        store.close()


class ScriptedEmotion:
    def __init__(self, results):
        self._results = list(results)
        self.calls: list[str] = []

    def classify(self, text: str) -> EmotionResult:
        self.calls.append(text)
        return self._results.pop(0) if len(self._results) > 1 else self._results[0]


def test_companion_uses_emotion_strategy_and_tracks_changes(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        emotion = ScriptedEmotion([
            EmotionResult("sad", 0.92, {"sad": 0.92}),
            EmotionResult("neutral", 0.95, {"neutral": 0.95}),
        ])
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor(), emotion)
        companion = backend.open("u1")
        first = asyncio.run(companion.for_turn("我很难过", []))
        assert first.trace["emotion"]["strategy"] == "sad"
        assert "难过" in first.system and "先接住" in first.system
        assert first.speech.speed == 0.92
        assert set(first.timings) == {"memory", "emotion"}
        second = asyncio.run(companion.for_turn("好多了", []))
        assert second.trace["emotion"]["strategy"] == "neutral"
        assert second.speech.speed == 1.0
        assert "上一轮" in second.system and "缓和" in second.system
    finally:
        store.close()


def test_companion_low_confidence_emotion_is_neutral_but_traced(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        emotion = ScriptedEmotion([EmotionResult("sad", 0.2, {"sad": 0.2})])
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor(), emotion)
        turn = asyncio.run(backend.open("u1").for_turn("还好吧", []))
        assert turn.trace["emotion"]["label"] == "sad"
        assert turn.trace["emotion"]["strategy"] == "neutral"
        assert turn.trace["emotion"]["low_confidence"] is True
    finally:
        store.close()


def test_companion_uses_audio_emotion_when_text_is_neutral_and_traces_both(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        text = ScriptedEmotion([EmotionResult("neutral", 0.99, {"neutral": 0.99})])
        audio = EmotionResult("sad", 0.95, {"sad": 0.95, "neutral": 0.02})
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor(), text)
        turn = asyncio.run(backend.open("u1").for_turn("我没事", [], audio_emotion=audio))
        trace = turn.trace["emotion"]
        assert trace["label"] == "sad" and trace["source"] == "audio"
        assert trace["strategy"] == "sad" and trace["speed"] == 0.92
        assert trace["text"]["label"] == "neutral" and trace["audio"]["label"] == "sad"
        assert "难过" in turn.system
    finally:
        store.close()


def test_companion_keeps_confident_text_emotion_over_audio(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        text = ScriptedEmotion([EmotionResult("sad", 0.92, {"sad": 0.92})])
        audio = EmotionResult("happy", 0.99, {"happy": 0.99})
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor(), text)
        turn = asyncio.run(backend.open("u1").for_turn("我很难过", [], audio_emotion=audio))
        trace = turn.trace["emotion"]
        assert trace["label"] == "sad" and trace["source"] == "text"
        assert trace["audio"]["label"] == "happy"
    finally:
        store.close()


def test_companion_audio_emotion_works_when_text_model_is_disabled(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        audio = EmotionResult("anxious", 0.9, {"anxious": 0.9, "neutral": 0.05})
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        turn = asyncio.run(backend.open("u1").for_turn("我没事", [], audio_emotion=audio))
        trace = turn.trace["emotion"]
        assert trace["label"] == "anxious" and trace["source"] == "audio"
        assert trace["strategy"] == "anxious" and trace["low_confidence"] is False
        assert trace["text"] is None and trace["audio"]["label"] == "anxious"
    finally:
        store.close()


def test_companion_low_confidence_audio_uses_audio_threshold(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        audio = EmotionResult("sad", 0.55, {"sad": 0.55, "neutral": 0.05})
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        turn = asyncio.run(backend.open("u1").for_turn("我没事", [], audio_emotion=audio))
        trace = turn.trace["emotion"]
        assert trace["label"] == "sad" and trace["source"] == "audio"
        assert trace["strategy"] == "neutral" and trace["low_confidence"] is True
    finally:
        store.close()


def test_companion_crisis_guard_overrides_emotion(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        emotion = ScriptedEmotion([EmotionResult("neutral", 0.99, {"neutral": 0.99})])
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor(), emotion)
        turn = asyncio.run(backend.open("u1").for_turn("我真的不想活了", []))
        assert turn.trace["emotion"]["strategy"] == "crisis"
        assert turn.trace["emotion"]["risk"] == "crisis"
        assert "专业帮助" in turn.system
    finally:
        store.close()


def test_companion_without_emotion_model_skips_emotion_section(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        turn = asyncio.run(backend.open("u1").for_turn("你好", []))
        assert turn.trace["emotion"] == {"disabled": True}
        assert "[用户此刻的情绪]" not in turn.system
        assert turn.timings["emotion"] == 0.0
        assert turn.speech.speed == 1.0
    finally:
        store.close()


def test_companion_opener_uses_recent_events_and_instructs_greeting(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), make_report())
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        opener = asyncio.run(backend.open("u1").opener([]))
        assert opener.trace["opener"] is True
        assert "新会话开始" in opener.system and "主动关心" in opener.system
        assert "第一次见面" in opener.system and "好久不见" in opener.system
        assert "用户最近在准备面试" in opener.system
        assert any(item["kind"] == "event" for item in opener.trace["used"])
    finally:
        store.close()


def test_companion_opener_prefers_upcoming_dated_event(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), MemoryReport(summary="用户在做准备。", items=[
            MemoryItem(kind="event", text="小林要参加面试", importance=0.8, pinned=False,
                       event_date=date(2026, 12, 16)),
            MemoryItem(kind="event", text="小林最近在学吉他", importance=0.5, pinned=False),
        ]))
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        opener = asyncio.run(backend.open("u1").opener([], today=date(2026, 12, 15)))
        assert "小林要参加面试" in opener.system and "明天" in opener.system
        assert "小林最近在学吉他" not in opener.system
        used = opener.trace["used"]
        event = next(item for item in used if item["kind"] == "event")
        assert event["event_date"] == "2026-12-16"
    finally:
        store.close()


def test_companion_opener_uses_recent_past_event_and_skips_stale_dates(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), MemoryReport(summary="用户刚面试完。", items=[
            MemoryItem(kind="event", text="小林参加了面试", importance=0.8, pinned=False,
                       event_date=date(2026, 12, 14)),
            MemoryItem(kind="event", text="小林最近在学吉他", importance=0.5, pinned=False),
        ]))
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        opener = asyncio.run(backend.open("u1").opener([], today=date(2026, 12, 15)))
        assert "小林参加了面试" in opener.system and "昨天" in opener.system
        assert "小林最近在学吉他" not in opener.system
    finally:
        store.close()

    store = MemoryStore(tmp_path / "stale.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), MemoryReport(summary="用户近况。", items=[
            MemoryItem(kind="event", text="小林参加了旧面试", importance=0.8, pinned=False,
                       event_date=date(2026, 12, 1)),
            MemoryItem(kind="event", text="小林最近在学吉他", importance=0.5, pinned=False),
        ]))
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, FakeExtractor())
        opener = asyncio.run(backend.open("u1").opener([], today=date(2026, 12, 15)))
        assert "小林参加了旧面试" not in opener.system
        assert "小林最近在学吉他" in opener.system
    finally:
        store.close()


def test_finish_passes_existing_memory_ids_and_dates_to_extractor(tmp_path):
    store = MemoryStore(tmp_path / "memory.db", EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session("s1"))
        store.add_memories(make_session("s1"), MemoryReport(summary="一", items=[
            MemoryItem(kind="event", text="小林要参加面试", importance=0.8, pinned=False,
                       event_date=date(2026, 12, 16))]))
        event = next(m for m in store.list_memories("u1") if m.kind == "event")
        extractor = FakeExtractor()
        backend = CompanionBackend(settings(tmp_path), PersonaCatalog(persona_dir(tmp_path)),
                                   store, EMBEDDER, extractor)
        conversation = Conversation()
        conversation.record("我明天面试。", "加油。")
        asyncio.run(backend.open("u1").finish(conversation, make_session("s2")))
        assert extractor.existing[-1] == (ExistingMemory(event.id, "event", "小林要参加面试",
                                                          date(2026, 12, 16)),)
    finally:
        store.close()


def test_transcript_separates_user_and_assistant_and_ignores_tools():
    conversation = Conversation()
    conversation.record("帮我查订单", "已经发货了",
                        [ToolRecord("get_order", {"order_id": "1"}, {"status": "已发货"}, 1.0)])
    text = render_transcript(conversation)
    assert text.startswith("[用户原话]\n用户：帮我查订单")
    assert "[助手原话；只用于判断承诺，不能作为用户事实、情绪或状态的依据]\n助手：已经发货了" in text
    assert "tool" not in text


def test_memory_cli_lists_and_forgets(tmp_path, monkeypatch, capsys):
    db = tmp_path / "memory.db"
    store = MemoryStore(db, EMBEDDER)
    try:
        store.create_user("u1", "xiaoman")
        store.begin_session(make_session())
        store.add_memories(make_session(), make_report())
        fact = next(m for m in store.list_memories("u1") if m.kind == "fact")
    finally:
        store.close()

    monkeypatch.setattr("rawpipe.cli.commands.build_embedder", lambda setup, name=None: EMBEDDER)
    parser = build_parser(None)
    cmd_memory(parser.parse_args(["--memory-db", str(db), "memory", "list", "--user", "u1"]))
    assert "用户叫小林" in capsys.readouterr().out

    other = TextEmbedder(lambda texts: np.ones((len(texts), 2)), "other:2", 2)
    monkeypatch.setattr("rawpipe.cli.commands.build_embedder", lambda setup, name=None: other)
    cmd_memory(parser.parse_args(["--memory-db", str(db), "memory", "reindex"]))
    assert "已重建 3 条记忆" in capsys.readouterr().out

    cmd_memory(parser.parse_args(["--memory-db", str(db), "memory", "forget", str(fact.id), "--user", "u1"]))
    assert "已删除" in capsys.readouterr().out

    cmd_memory(parser.parse_args(["--memory-db", str(db), "memory", "clear", "--user", "u1", "--yes"]))
    assert "已清除" in capsys.readouterr().out
