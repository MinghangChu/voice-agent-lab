from rawpipe.evals.metrics import cer, wer
from rawpipe.services.tts import clean_for_tts


def test_wer_counts_word_errors_after_normalization():
    assert wer("Hello, world!", "hello world") == 0.0          # 大小写和标点不算错
    assert wer("one two three", "one three") == 1 / 3          # 删一个词
    assert wer("one two", "one two three four") == 1.0         # 多两个词
    assert wer("I don't know", "I dont know") == 1 / 3         # 撇号不同算一个词错
    assert wer("", "") == 0.0


def test_cer_counts_substitutions_deletions_and_insertions():
    assert cer("你好世界", "你好世界") == 0.0
    assert cer("你好世界", "你好") == 0.5            # 删 2 个字
    assert cer("你好", "你好世界") == 1.0            # 多 2 个字
    assert cer("全双工", "全双供") == 1 / 3           # 替换 1 个字


def test_cer_ignores_punctuation():
    assert cer("你好，请介绍一下。", "你好请介绍一下") == 0.0


def test_clean_for_tts_drops_unpronounceable_symbols():
    assert clean_for_tts("“全双工”是指（双方）可以同时说话。") == "全双工是指双方可以同时说话。"


def test_clean_for_tts_rewrites_percent():
    assert clean_for_tts("提升了 20% 左右") == "提升了 百分之20 左右"
    assert clean_for_tts("提升了 12.5%") == "提升了 百分之12.5"


def test_clean_for_tts_keeps_normal_text():
    s = "今天是 2026 年 12 月 3 日，一共 135 元。"
    assert clean_for_tts(s) == s


def test_clean_for_tts_en_keeps_apostrophes_and_reads_percent():
    assert clean_for_tts("I don't think it's 20% higher.", lang="en") == "I don't think it's 20 percent higher."
    assert clean_for_tts('He said "yes" (twice).', lang="en") == "He said yes twice."
