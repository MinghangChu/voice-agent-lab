from rawpipe.dialog.sentence import SentenceSplitter


def feed(text: str, step: int = 1) -> list[str]:
    """把 text 按 step 个字一段喂给切句器，返回切出的所有句子。"""
    sp = SentenceSplitter()
    out = []
    for i in range(0, len(text), step):
        out += sp.push(text[i:i + step])
    return out + sp.flush()


def test_strong_boundary_always_cuts():
    assert feed("你好。我是助手。") == ["你好。", "我是助手。"]


def test_first_sentence_cuts_at_first_comma_to_speak_soon():
    # 首句见逗号就切，让第一段声音尽快出来
    assert feed("你好，我是一个语音助手，可以回答问题。") == ["你好，", "我是一个语音助手，可以回答问题。"]


def test_later_sentences_keep_commas():
    # 后面的句子不因逗号而切，读起来更连贯
    assert feed("好的。这个问题很简单，我来解释一下，你听好了。") == ["好的。", "这个问题很简单，我来解释一下，你听好了。"]


def test_no_punctuation_gets_hard_cut():
    s = "这是一个没有任何标点符号但是特别特别长的句子需要被硬切掉才行"
    out = feed(s)
    assert "".join(out) == s
    assert len(out) == 2 and len(out[0]) == 24


def test_ascii_period_is_not_a_boundary():
    assert feed("现在的版本是 3.5 的。") == ["现在的版本是 3.5 的。"]


def test_flush_emits_remainder():
    assert feed("你好，我是助手") == ["你好，", "我是助手"]


def test_token_by_token_matches_whole():
    s = "全双工的意思是，双方可以同时说话。就像两个人打电话，谁都不用等对方说完。"
    assert feed(s, step=1) == feed(s, step=7) == feed(s, step=1000)


# ---- 英语模式（by_word=True）：长度按词数计，硬切只切在词边界 ----

def feed_en(text: str, step: int = 1, **kw) -> list[str]:
    sp = SentenceSplitter(by_word=True, **kw)
    out = []
    for i in range(0, len(text), step):
        out += sp.push(text[i:i + step])
    return out + sp.flush()


def test_en_first_sentence_cuts_at_early_comma_then_sentence_end():
    t = "Sure, saving money starts with tracking what you spend. The simplest way is to write it down."
    assert feed_en(t) == ["Sure, saving money starts with tracking what you spend.",
                         "The simplest way is to write it down."]


def test_en_hard_cut_never_splits_a_word():
    s = "This is a very long reply without any punctuation that keeps going until it must be cut"
    out = feed_en(s, first_max=8)
    assert " ".join(out) == s
    assert len(out[0].split()) == 8            # 正好 8 个词，不多不少


def test_en_decimal_and_thousands_separator_are_not_boundaries():
    # 首句在第二个词之后的第一个逗号处切（more, 后面）；小数点、千分位都不是边界
    assert feed_en("It costs 3.5 percent more, or 1,000 dollars.") == \
        ["It costs 3.5 percent more,", "or 1,000 dollars."]


def test_en_keeps_apostrophes_and_streamed_closing_quote():
    assert feed_en("I don't think that's right.") == ["I don't think that's right."]
    assert feed_en('She said "hello there." Then she left.') == ['She said "hello there."', 'Then she left.']


def test_en_result_is_independent_of_token_size():
    t = "Well, that is a good question. Let me think about it for a moment."
    assert feed_en(t, step=1) == feed_en(t, step=5)
