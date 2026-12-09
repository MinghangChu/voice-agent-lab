"""识别结果的文本指标：字错误率（中文）、词错误率（英语）。"""

import re


def cer(ref: str, hyp: str) -> float:
    """字错误率（先去掉标点和空白再算编辑距离）。"""
    def strip(text: str) -> str:
        return re.sub(r"[\s，。、！？!?；;：:,.]", "", text)

    ref, hyp = strip(ref), strip(hyp)
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i                  # prev = 左上角那一格（对角线）
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1,               # 删
                      d[j - 1] + 1,           # 插
                      prev + (r != h))        # 对角线：相同则 0，不同则替换
            prev, d[j] = d[j], cur
    return d[len(hyp)] / max(len(ref), 1)


def wer(ref: str, hyp: str) -> float:
    """词错误率：小写、去标点、按空白切词后算编辑距离（英语用）。

    保留词内部的撇号（don't 和 dont 算错一个词），和常见的 WER 评分口径一致。
    """
    def norm(text: str) -> list[str]:
        return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()

    ref_words, hyp_words = norm(ref), norm(hyp)
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref_words, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp_words, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp_words)] / max(len(ref_words), 1)
