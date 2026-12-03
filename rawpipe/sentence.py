"""流式切句器：把 LLM 吐出的 token 流切成可以送去 TTS 的句子。

为什么要切：TTS 需要拿到一段相对完整的文本才能合成。
LLM 一边生成，我们一边切，切出一句就立刻送 TTS，后面的句子边生成边播。

首句切得短（first_max），因为首句的长度直接决定 TTS 首包延迟。

切在哪里只取决于「当前缓冲区的前 limit 个字」，和 token 是一个一个来还是一次来一串无关。
"""

STRONG = "。！？!?；;\n"     # 强边界：一定切
SOFT = "，,、：:"            # 弱边界：够长了才切


class SentenceSplitter:
    def __init__(self, first_max: int = 16, soft_min: int = 6, max_len: int = 40):
        """
        first_max  首句最长多少字（到了就硬切）
        soft_min   首句在弱边界前至少要有多少字，才允许在弱边界切
        max_len    后面每句最长多少字
        """
        self.first_max = first_max
        self.soft_min = soft_min
        self.max_len = max_len
        self.buf = ""
        self.emitted = 0          # 已经切出了几句

    def push(self, delta: str) -> list[str]:
        """喂一段新文本，返回此刻已经切完整的句子（可能 0 个、1 个或多个）。"""
        self.buf += delta
        out = []
        while True:
            sent = self._cut()
            if sent is None:
                break
            out.append(sent)
        return out

    def flush(self) -> list[str]:
        """LLM 说完了，把缓冲区里剩下的文本作为最后一句吐出来。"""
        rest, self.buf = self.buf.strip(), ""
        if rest and not self._only_punct(rest):
            self.emitted += 1
            return [rest]
        return []

    def _cut(self) -> str | None:
        """尝试从缓冲区头部切下一句。切不了返回 None。"""
        buf = self.buf.lstrip(" \t\n" + SOFT + STRONG)      # 句首的标点和空白不要
        self.buf = buf
        if not buf:
            return None
        first = self.emitted == 0
        limit = self.first_max if first else self.max_len
        strong = self._first(buf, STRONG)
        soft = self._first(buf, SOFT)

        if strong is not None and strong < limit:
            cut = strong + 1                      # 强边界：马上切
        elif first and soft is not None and soft < limit and soft + 1 >= self.soft_min:
            cut = soft + 1                        # 首句：弱边界够长就切，为了尽快出声
        elif len(buf) >= limit:
            # 太长了必须切：优先在这个长度内最后一个弱边界切，读起来更自然
            last = max(buf.rfind(c, 0, limit) for c in SOFT)
            cut = last + 1 if last >= 4 else limit
        else:
            return None
        sent, self.buf = buf[:cut].strip(), buf[cut:]
        if not sent or self._only_punct(sent):
            return None
        self.emitted += 1
        return sent

    @staticmethod
    def _first(s: str, chars: str) -> int | None:
        idx = [s.find(c) for c in chars]
        idx = [i for i in idx if i >= 0]
        return min(idx) if idx else None

    @staticmethod
    def _only_punct(s: str) -> bool:
        return all(c in SOFT + STRONG or c.isspace() for c in s)
