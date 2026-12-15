"""陪伴场景的数据类型：人设、记忆、用户快照和会话结果。"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

MemoryKind = Literal["fact", "preference", "event", "commitment", "summary"]
MemoryItemKind = Literal["fact", "preference", "event", "commitment"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PersonaVoice(_Model):
    speaker: str | None = Field(default=None, description="TTS 音色；None 表示用默认音色")


class Persona(_Model):
    """人设卡：静态角色设定，从 YAML 加载。"""

    id: str = Field(pattern=r"^[a-z0-9_-]{1,64}$")
    name: str = Field(min_length=1, max_length=40)
    role: str = Field(min_length=1, max_length=80)
    relationship: str = Field(min_length=1, max_length=200)
    personality: str = Field(min_length=1, max_length=300)
    speaking_style: str = Field(min_length=1, max_length=300)
    boundaries: list[str] = Field(default_factory=list, max_length=10)
    voice: PersonaVoice = Field(default_factory=PersonaVoice)
    reply_chars: int = Field(default=80, ge=20, le=300)


class MemoryItem(_Model):
    """抽取器从一次会话里抽出来的一条长期记忆。"""
    kind: MemoryItemKind
    text: str = Field(min_length=1, max_length=200)
    importance: float = Field(ge=0.0, le=1.0)
    pinned: bool
    event_date: date | None = Field(default=None, description="event/commitment 的事情日期 YYYY-MM-DD")

    @model_validator(mode="after")
    def _event_date_only_for_events(self) -> "MemoryItem":
        if self.event_date is not None and self.kind not in ("event", "commitment"):
            raise ValueError("只有 event / commitment 可以有 event_date")
        return self


class MemoryReport(_Model):
    """一次会话的抽取结果；这也是 remember 工具的参数 schema。"""
    summary: str = Field(min_length=1, max_length=300)
    items: list[MemoryItem] = Field(default_factory=list, max_length=8)
    supersedes: list[int] = Field(default_factory=list, max_length=8,
                                  description="被用户更正/替换的已有记忆 id")


@dataclass(frozen=True)
class UserRecord:
    user_id: str
    persona_id: str
    session_count: int
    last_seen_at: datetime | None


@dataclass(frozen=True)
class ExistingMemory:
    """抽取时给模型的已有记忆引用：带 id，模型可以用它标记要更正/替换的旧记忆。"""
    id: int
    kind: MemoryKind
    text: str
    event_date: date | None = None


@dataclass(frozen=True)
class Memory:
    id: int
    kind: MemoryKind
    text: str
    importance: float
    pinned: bool
    created_at: datetime
    event_date: date | None = None


@dataclass(frozen=True)
class UserSnapshot:
    """一次会话打开时的只读快照；本会话内不再读记忆库。"""
    user: UserRecord
    memories: tuple[Memory, ...]
    vectors: np.ndarray
    pinned: tuple[Memory, ...]
    summary: Memory | None


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    user_id: str
    started_at: datetime
    ended_at: datetime
    turns: int


@dataclass(frozen=True)
class FinishReport:
    """会话结束后记忆整理的结果。"""
    status: Literal["ok", "failed", "disabled"]
    memories: int = 0
    error: str | None = None
    ms: float = 0.0
