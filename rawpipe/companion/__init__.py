"""陪伴场景：人设、长期记忆和按用户续接的会话上下文。"""

from .extract import ExtractionError, Extractor, MemoryExtractor
from .models import (
    ExistingMemory,
    FinishReport,
    Memory,
    MemoryItem,
    MemoryKind,
    MemoryReport,
    Persona,
    SessionInfo,
    UserRecord,
    UserSnapshot,
)
from .persona import PersonaCatalog, PersonaError
from .service import Companion, CompanionBackend, CompanionError, render_transcript
from .store import MemoryStore, MemoryStoreError

__all__ = [
    "Companion",
    "CompanionBackend",
    "CompanionError",
    "ExistingMemory",
    "Extractor",
    "ExtractionError",
    "FinishReport",
    "Memory",
    "MemoryExtractor",
    "MemoryItem",
    "MemoryKind",
    "MemoryReport",
    "MemoryStore",
    "MemoryStoreError",
    "Persona",
    "PersonaCatalog",
    "PersonaError",
    "SessionInfo",
    "UserRecord",
    "UserSnapshot",
    "render_transcript",
]
