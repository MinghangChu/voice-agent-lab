"""流式切句器：把 LLM 吐出的 token 流切成可以送去 TTS 的句子。

为什么要切：TTS 需要拿到一段相对完整的文本才能合成。
LLM 一边生成，我们一边切，切出一句就立刻送 TTS，后面的句子边生成边播。

首句的策略（本机实测，见 README「做过的实验」）：

  等整句生成完再合成     端到端 2446ms   听感最好，但最慢
  首句最长 16 字         端到端 1364ms   在逗号处切，自然
  首句最长 6 字          端到端  869ms   最快，但会把词切断（「…是先｜识字再合成」）
  在第一个标点处切（默认）              既自然又快：「你好，」「会识别插话，」这样的短句先出声

切在哪里只取决于「当前缓冲区的前 limit 个字」，和 token 是一个一个来还是一次来一串无关。

英语（by_word=True）：长度按词数计，不按字符计。硬切只切在词与词之间，不会把一个词劈开；
句末的英文句点（后面跟着空白或到头）也算强边界，小数里的点（3.5）不算。
"""

import re
from bisect import bisect_left

STRONG = "。！？!?；;\n"     # 强边界：一定切
SOFT = "，,、：:"            # 弱边界：逗号、顿号等

_WORD = re.compile(r"\S+")
# 英语的强边界：句末标点，后面是空白、收尾的引号括号，或者到头。
# 数字后面的点不算（3.5、第 3 行末尾的 "3."），否则小数会被切成两句
_EN_STRONG = re.compile(r"(?: (?<!\d)\. | \n | [。！？!?；;]) (?=\s|$|[”’\"')）])", re.VERBOSE)
# 英语的弱边界：逗号等。两个数字之间的逗号不算（1,000）
_EN_SOFT = re.compile(r"(?<!\d)[,，、：:](?!\d)")
_CLOSERS = "”’\"')）"


class SentenceSplitter:
    def __init__(self, first_max: int = 24, soft_min: int = 2, max_len: int = 40, by_word: bool = False):
        """
        first_max  首句最长多少字。到了还没遇到标点才硬切
        soft_min   首句在弱边界前至少要有多少字，才允许在弱边界切（默认 2 = 见标点就切）
        max_len    后面每句最长多少字。后面的句子不着急，可以长一些，读起来更连贯
        by_word    英语用：上面三个长度都按词数计，硬切只切在词边界
        """
        self.first_max = first_max
        self.soft_min = soft_min
        self.max_len = max_len
        self.by_word = by_word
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
        if self.by_word:
            return self._cut_by_word(buf)
        first = self.emitted == 0
        limit = self.first_max if first else self.max_len
        strong = self._first(buf, STRONG)
        soft = self._first(buf, SOFT)

        if first:
            # 首句：第一个标点（句号、逗号都算）处就切，为了尽快出声
            marks = [i for i in (strong, soft)
                     if i is not None and (i != soft or soft + 1 >= self.soft_min)]
        else:
            # 后面的句子：只在强边界切，逗号留着让一句话读得更连贯
            marks = [strong] if strong is not None else []
        if marks and min(marks) < limit:
            cut = min(marks) + 1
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

    def _cut_by_word(self, buf: str) -> str | None:
        """按词数切（英语）。和 _cut 的规则一一对应，只是「字数」换成「词数」。"""
        starts = [m.start() for m in _WORD.finditer(buf)]     # 每个词从第几个字符开始
        def n_words(pos: int) -> int:                         # pos 之前有几个词
            return bisect_left(starts, pos)

        first = self.emitted == 0
        limit = self.first_max if first else self.max_len
        strong = [m.start() for m in _EN_STRONG.finditer(buf)]
        soft = [m.start() for m in _EN_SOFT.finditer(buf)]

        if first:
            # 首句：第一个句末标点，或者 soft_min 个词之后的第一个逗号
            marks = strong + [p for p in soft if n_words(p) >= self.soft_min]
        else:
            marks = strong
        # 刚好在缓冲区末尾的标点先不切：下一个 token 可能是收尾的引号或括号，要让它跟着这句话。
        # 如果那就是最后一句，flush() 会把剩下的整句吐出来
        marks = [p for p in marks if n_words(p) < limit and p + 1 < len(buf)]
        if marks:
            cut = min(marks) + 1
            while cut < len(buf) and buf[cut] in _CLOSERS:      # 收尾的引号、括号跟着这句话走
                cut += 1
        elif len(starts) > limit:
            # 太长了必须切。第 limit+1 个词已经开始，说明第 limit 个词是完整的。
            # 优先在前 limit 个词里最后一个逗号处切，没有就切在第 limit 个词后面
            commas = [p for p in soft if self.soft_min <= n_words(p) < limit]
            cut = commas[-1] + 1 if commas else starts[limit] - 1   # 到下一个词开头的空白之前
            cut = len(buf[:cut].rstrip())
        else:
            return None
        sent, self.buf = buf[:cut].strip(), buf[cut:]
        if not sent or self._only_punct_en(sent):
            return None
        self.emitted += 1
        return sent

    @staticmethod
    def _only_punct_en(s: str) -> bool:
        return all(c in SOFT + STRONG + "." or c.isspace() for c in s)

    @staticmethod
    def _first(s: str, chars: str) -> int | None:
        idx = [s.find(c) for c in chars]
        idx = [i for i in idx if i >= 0]
        return min(idx) if idx else None

    @staticmethod
    def _only_punct(s: str) -> bool:
        return all(c in SOFT + STRONG or c.isspace() for c in s)
