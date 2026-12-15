"""长期记忆的 SQLite 存储。

只有这里读写 memory.db；人设是 YAML，对话是 trace，记忆库不复制它们。
向量在写入时归一化，查询也用归一化向量，点积就是余弦。
"""

import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path

import numpy as np

from ..services.embeddings import TextEmbedder, normalized
from .models import Memory, MemoryReport, SessionInfo, UserRecord, UserSnapshot

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS users (
  user_id TEXT PRIMARY KEY,
  persona_id TEXT NOT NULL,
  session_count INTEGER NOT NULL DEFAULT 0,
  last_seen_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
  session_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  started_at TEXT NOT NULL,
  ended_at TEXT NOT NULL,
  turns INTEGER NOT NULL,
  extract_status TEXT NOT NULL CHECK (extract_status IN ('pending', 'ok', 'failed', 'disabled')),
  extract_error TEXT
);
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('fact', 'preference', 'event', 'commitment', 'summary')),
  text TEXT NOT NULL,
  importance REAL NOT NULL CHECK (importance BETWEEN 0 AND 1),
  pinned INTEGER NOT NULL CHECK (pinned IN (0, 1)),
  event_date TEXT,
  embedding BLOB NOT NULL,
  embedding_model TEXT NOT NULL,
  source_session TEXT NOT NULL REFERENCES sessions(session_id),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_user_kind ON memories(user_id, kind);
"""


class MemoryStoreError(RuntimeError):
    """记忆库打不开、schema 不匹配或写入失败。"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _user(row: sqlite3.Row) -> UserRecord:
    seen = row["last_seen_at"]
    return UserRecord(row["user_id"], row["persona_id"], row["session_count"],
                      datetime.fromisoformat(seen) if seen else None)


def _memory(row: sqlite3.Row) -> Memory:
    event_date = date.fromisoformat(row["event_date"]) if row["event_date"] else None
    return Memory(row["id"], row["kind"], row["text"], row["importance"],
                  bool(row["pinned"]), datetime.fromisoformat(row["created_at"]), event_date)


class MemoryStore:
    """一个进程一份连接；所有操作由一把锁串行化。SQLite 写入本来就只能串行。"""

    def __init__(self, path: str | Path, embedder: TextEmbedder, *, dedupe_score: float = 0.93):
        self._embedder = embedder
        self._dedupe_score = dedupe_score
        self._lock = threading.Lock()
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        try:
            self._db = sqlite3.connect(self._path, check_same_thread=False)
        except sqlite3.Error as exc:
            raise MemoryStoreError(f"打不开记忆库 {self._path}：{exc}") from exc
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        if self._path != ":memory:":
            self._db.execute("PRAGMA journal_mode = WAL")
        try:
            self._init_schema()
        except BaseException:
            self._db.close()
            raise

    def _init_schema(self) -> None:
        with self._lock, self._db:
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                self._db.executescript(SCHEMA)
                self._db.execute("PRAGMA user_version = 2")
            elif version == 1:
                self._db.execute("ALTER TABLE memories ADD COLUMN event_date TEXT")
                self._db.execute("PRAGMA user_version = 2")
            elif version != 2:
                raise MemoryStoreError(f"记忆库 schema 版本是 {version}，当前只支持 1–2：{self._path}")
            model = self._db.execute("SELECT value FROM meta WHERE key = 'embedder_id'").fetchone()
            dim = self._db.execute("SELECT value FROM meta WHERE key = 'embedding_dim'").fetchone()
            if model is None:
                self._db.execute("INSERT INTO meta(key, value) VALUES('embedder_id', ?)", (self._embedder.id,))
                self._db.execute("INSERT INTO meta(key, value) VALUES('embedding_dim', ?)", (str(self._embedder.dim),))
            elif model["value"] != self._embedder.id or (dim is not None and int(dim["value"]) != self._embedder.dim):
                raise MemoryStoreError(
                    f"记忆库的向量模型是 {model['value']}，当前配置是 {self._embedder.id}；"
                    "先运行 memory reindex")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @classmethod
    def reindex(cls, path: str | Path, embedder: TextEmbedder) -> int:
        """换向量模型后重建全部记忆的向量；不经过构造时的模型一致性检查。"""
        raw = str(path)
        if raw == ":memory:" or not Path(raw).expanduser().is_file():
            raise MemoryStoreError(f"记忆库不存在：{path}")
        db = sqlite3.connect(raw, check_same_thread=False)
        db.row_factory = sqlite3.Row
        try:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version not in (1, 2):
                raise MemoryStoreError(f"记忆库 schema 版本是 {version}，当前只支持 1–2：{path}")
            rows = db.execute("SELECT id, text FROM memories ORDER BY id").fetchall()
            try:
                vectors: np.ndarray = normalized(embedder.encode([row["text"] for row in rows])).astype(np.float32) \
                    if rows else np.zeros((0, embedder.dim), dtype=np.float32)
            except Exception as exc:
                raise MemoryStoreError(f"编码记忆失败：{exc}") from exc
            with db:
                for row, vector in zip(rows, vectors):
                    db.execute("UPDATE memories SET embedding = ?, embedding_model = ? WHERE id = ?",
                               (vector.tobytes(), embedder.id, row["id"]))
                db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('embedder_id', ?)", (embedder.id,))
                db.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('embedding_dim', ?)", (str(embedder.dim),))
            return len(rows)
        finally:
            db.close()

    # ---------------------------------------------------------------- 用户

    def get_user(self, user_id: str) -> UserRecord | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return _user(row) if row is not None else None

    def create_user(self, user_id: str, persona_id: str) -> UserRecord:
        now = _now()
        with self._lock, self._db:
            try:
                self._db.execute(
                    "INSERT INTO users(user_id, persona_id, session_count, created_at, updated_at) "
                    "VALUES(?, ?, 0, ?, ?)", (user_id, persona_id, now, now))
            except sqlite3.Error as exc:
                raise MemoryStoreError(f"创建用户失败：{exc}") from exc
        return UserRecord(user_id, persona_id, 0, None)

    def set_persona(self, user_id: str, persona_id: str) -> UserRecord:
        with self._lock, self._db:
            try:
                self._db.execute("UPDATE users SET persona_id = ?, updated_at = ? WHERE user_id = ?",
                                 (persona_id, _now(), user_id))
            except sqlite3.Error as exc:
                raise MemoryStoreError(f"更新人设失败：{exc}") from exc
            row = self._db.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        if row is None:
            raise MemoryStoreError(f"用户不存在：{user_id}")
        return _user(row)

    # ---------------------------------------------------------------- 会话

    def begin_session(self, session: SessionInfo) -> None:
        """记一次会话；同一 session_id 重复调用不会重复增加会话次数。"""
        ended = session.ended_at.isoformat(timespec="seconds")
        with self._lock, self._db:
            try:
                cur = self._db.execute(
                    "INSERT OR IGNORE INTO sessions(session_id, user_id, started_at, ended_at, turns, extract_status) "
                    "VALUES(?, ?, ?, ?, ?, 'pending')",
                    (session.session_id, session.user_id, session.started_at.isoformat(timespec="seconds"),
                     ended, session.turns))
                if cur.rowcount:
                    self._db.execute(
                        "UPDATE users SET session_count = session_count + 1, last_seen_at = ?, updated_at = ? "
                        "WHERE user_id = ?", (ended, ended, session.user_id))
            except sqlite3.Error as exc:
                raise MemoryStoreError(f"记录会话失败：{exc}") from exc

    def set_extract_status(self, session_id: str, status: str, error: str | None = None) -> None:
        with self._lock, self._db:
            try:
                cur = self._db.execute(
                    "UPDATE sessions SET extract_status = ?, extract_error = ? WHERE session_id = ?",
                    (status, error, session_id))
            except sqlite3.Error as exc:
                raise MemoryStoreError(f"更新记忆抽取状态失败：{exc}") from exc
            if not cur.rowcount:
                raise MemoryStoreError(f"会话不存在：{session_id}")

    def session_status(self, session_id: str) -> tuple[str, str | None]:
        with self._lock:
            row = self._db.execute(
                "SELECT extract_status, extract_error FROM sessions WHERE session_id = ?",
                (session_id,)).fetchone()
        if row is None:
            raise MemoryStoreError(f"会话不存在：{session_id}")
        return row["extract_status"], row["extract_error"]

    # ---------------------------------------------------------------- 记忆

    def load_snapshot(self, user: UserRecord) -> UserSnapshot:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at, id", (user.user_id,)).fetchall()
        memories = tuple(_memory(row) for row in rows)
        if rows:
            vectors = normalized(np.vstack([
                np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]))
        else:
            vectors = np.zeros((0, self._embedder.dim), dtype=np.float64)
        pinned = tuple(memory for memory in memories if memory.pinned and memory.kind != "summary")
        summary = next((memory for memory in reversed(memories) if memory.kind == "summary"), None)
        return UserSnapshot(user, memories, vectors, pinned, summary)

    def add_memories(self, session: SessionInfo, report: MemoryReport) -> int:
        """把抽取结果写进记忆库；同 kind 且余弦 ≥ dedupe_score 的条目原地更新。

        先删除 `report.supersedes` 里属于当前用户的旧记忆，再处理新条目，避免新记忆被
        去重逻辑写回即将删除的旧 id；不属于当前用户的 id 忽略，不会跨用户删除。
        """
        texts = [item.text for item in report.items] + [report.summary]
        try:
            vectors: np.ndarray = normalized(self._embedder.encode(texts)).astype(np.float64)
        except Exception as exc:
            raise MemoryStoreError(f"编码记忆失败：{exc}") from exc
        now = _now()
        written = 0
        with self._lock, self._db:
            try:
                existing = self._db.execute(
                    "SELECT id, kind, text, embedding FROM memories WHERE user_id = ? AND kind != 'summary'",
                    (session.user_id,)).fetchall()
                known = [(row["id"], row["kind"], row["text"],
                          normalized(np.frombuffer(row["embedding"], dtype=np.float32).reshape(1, -1))[0])
                         for row in existing]
                own_ids = {memory_id for memory_id, _, _, _ in known}
                removed = {memory_id for memory_id in report.supersedes if memory_id in own_ids}
                if removed:
                    placeholders = ",".join("?" for _ in removed)
                    self._db.execute(
                        f"DELETE FROM memories WHERE user_id = ? AND id IN ({placeholders})",
                        (session.user_id, *sorted(removed)))
                    known = [entry for entry in known if entry[0] not in removed]
                for index, item in enumerate(report.items):
                    vector = vectors[index]
                    event_date = item.event_date.isoformat() if item.event_date is not None else None
                    same_kind = [(memory_id, text, vec)
                                 for memory_id, kind, text, vec in known if kind == item.kind]
                    scores = [float(np.dot(vector, vec)) for _, _, vec in same_kind]
                    contained = [(memory_id, text) for memory_id, text, _ in same_kind
                                 if item.text in text or text in item.text]
                    if contained:
                        memory_id, existing_text = max(contained, key=lambda pair: len(pair[1]))
                        if len(item.text) > len(existing_text):
                            self._db.execute(
                                "UPDATE memories SET text = ?, importance = ?, pinned = ?, embedding = ?, "
                                "embedding_model = ?, event_date = COALESCE(?, event_date), updated_at = ? "
                                "WHERE id = ? AND user_id = ?",
                                (item.text, item.importance, int(item.pinned),
                                 vector.astype(np.float32).tobytes(), self._embedder.id, event_date, now,
                                 memory_id, session.user_id))
                        else:
                            self._db.execute(
                                "UPDATE memories SET importance = ?, pinned = ?, "
                                "event_date = COALESCE(?, event_date), updated_at = ? "
                                "WHERE id = ? AND user_id = ?",
                                (item.importance, int(item.pinned), event_date, now, memory_id, session.user_id))
                    elif scores and max(scores) >= self._dedupe_score:
                        memory_id = same_kind[int(np.argmax(scores))][0]
                        self._db.execute(
                            "UPDATE memories SET text = ?, importance = ?, pinned = ?, embedding = ?, "
                            "embedding_model = ?, event_date = COALESCE(?, event_date), updated_at = ? "
                            "WHERE id = ? AND user_id = ?",
                            (item.text, item.importance, int(item.pinned), vector.astype(np.float32).tobytes(),
                             self._embedder.id, event_date, now, memory_id, session.user_id))
                    else:
                        cur = self._db.execute(
                            "INSERT INTO memories(user_id, kind, text, importance, pinned, event_date, embedding, "
                            "embedding_model, source_session, created_at, updated_at) "
                            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (session.user_id, item.kind, item.text, item.importance, int(item.pinned), event_date,
                             vector.astype(np.float32).tobytes(), self._embedder.id, session.session_id, now, now))
                        if cur.lastrowid is None:
                            raise MemoryStoreError("插入记忆后没有拿到 id")
                        known.append((cur.lastrowid, item.kind, item.text, vector))   # 同一批里的重复条目也能去重
                    written += 1
                self._db.execute("DELETE FROM memories WHERE user_id = ? AND kind = 'summary'", (session.user_id,))
                self._db.execute(
                    "INSERT INTO memories(user_id, kind, text, importance, pinned, embedding, embedding_model, "
                    "source_session, created_at, updated_at) VALUES(?, 'summary', ?, 0.5, 0, ?, ?, ?, ?, ?)",
                    (session.user_id, report.summary, vectors[-1].astype(np.float32).tobytes(),
                     self._embedder.id, session.session_id, now, now))
                written += 1
            except sqlite3.Error as exc:
                raise MemoryStoreError(f"写入记忆失败：{exc}") from exc
        return written

    def list_memories(self, user_id: str) -> list[Memory]:
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM memories WHERE user_id = ? ORDER BY created_at, id", (user_id,)).fetchall()
        return [_memory(row) for row in rows]

    def forget(self, user_id: str, memory_id: int) -> bool:
        with self._lock, self._db:
            cur = self._db.execute("DELETE FROM memories WHERE user_id = ? AND id = ?", (user_id, memory_id))
        return bool(cur.rowcount)

    def clear(self, user_id: str) -> bool:
        """删除用户及其全部会话、记忆；下次打开会重新创建。"""
        with self._lock, self._db:
            cur = self._db.execute("DELETE FROM users WHERE user_id = ?", (user_id,))
        return bool(cur.rowcount)
