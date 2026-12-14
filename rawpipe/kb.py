"""知识库：把条目编码成向量，按问题找出最相关的几条。

条目在 data/kb/entries.json 里，每项是 {"id": ..., "text": ...}，text 是一段能独立听懂的规定。
编码器是一个把若干段文本变成向量的函数（实现见 services.build_kb），向量在加载时算好，不落盘。
BGE 的中文检索模型要求问题前加一句固定的前缀（官方说明），条目本身不加。
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
ENTRIES_FILE = Path("data/kb/entries.json")
# 没有检索到相关的条目时，作为参考资料交给大模型的那句话（见 Agent.answer）。
NO_MATCH = "没有检索到相关条目。"

Encoder = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class Entry:
    id: str
    text: str


@dataclass(frozen=True)
class Hit:
    entry: Entry
    score: float


def _normalized(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


class KnowledgeBase:
    """min_score 是最相关的那条达到多少分才算检索到了相关内容，低于它按「没有相关资料」处理。

    0.52 是在 data/kb 的 25 道评测题上标定的：范围内 20 题的最高分最低是 0.533，
    范围外 5 题的最高分最高是 0.502（评测结果见 docs/工具调用与知识库.md）。
    """

    def __init__(self, entries: Sequence[Entry], encode: Encoder, k: int = 1, min_score: float = 0.52) -> None:
        ids = [entry.id for entry in entries]
        if len(set(ids)) != len(ids):
            raise ValueError(f"知识库里有重复的条目编号：{ids}")
        self.entries = list(entries)
        self.k = k
        self.min_score = min_score
        self._encode = encode
        self._vectors = _normalized(np.asarray(encode([entry.text for entry in entries]), dtype=np.float64))

    @classmethod
    def from_json(cls, path: str | Path, encode: Encoder, k: int = 1, min_score: float = 0.52) -> "KnowledgeBase":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Entry(item["id"], item["text"]) for item in data], encode, k, min_score)

    def search(self, query: str) -> list[Hit]:
        """最相关的 k 条，按相似度从高到低。条目不够 k 条时返回全部。默认只取第一条：

        31 条、一问对应一条的库里，把三条都给模型，它会在相关性接近的条目之间选错
        （评测里「十天充不进电能不能换新」答成了充电故障的排查步骤）。
        """
        vector = _normalized(np.asarray(self._encode([QUERY_PREFIX + query]), dtype=np.float64))[0]
        scores = self._vectors @ vector
        order = np.argsort(-scores)[: self.k]
        return [Hit(self.entries[i], float(scores[i])) for i in order]

    @staticmethod
    def references(hits: Sequence[Hit]) -> str:
        """检索结果写进提示词的样子。"""
        return "\n".join(f"- {hit.entry.text}" for hit in hits)
