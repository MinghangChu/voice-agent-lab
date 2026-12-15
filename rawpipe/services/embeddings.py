"""文本向量：知识库和长期记忆共用一套编码器。

BGE 的中文检索模型要求问题前加一句固定前缀（官方说明），条目和记忆本身不加。
`TextEmbedder` 把编码函数、模型标识和维度放在一起，落盘的记忆据此判断向量是否属于同一个模型。
"""

import zlib
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："

Encoder = Callable[[Sequence[str]], np.ndarray]


def normalized(matrix: np.ndarray) -> np.ndarray:
    """按行归一化；零向量保持零向量，不会产生 NaN。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


@dataclass(frozen=True)
class TextEmbedder:
    """一个文本编码器：编码函数、模型标识和向量维度。"""
    encode: Encoder
    id: str
    dim: int


def fake_text_embedder(dim: int = 64) -> TextEmbedder:
    """不加载模型的确定性编码器，用于 --fake 和单元测试。"""
    def encode(texts: Sequence[str]) -> np.ndarray:
        out: np.ndarray = np.zeros((len(texts), dim), dtype=np.float64)
        for row, text in enumerate(texts):
            for char in str(text):
                out[row, zlib.crc32(char.encode("utf-8")) % dim] += 1.0
        return out

    return TextEmbedder(encode, f"fake:{dim}", dim)
