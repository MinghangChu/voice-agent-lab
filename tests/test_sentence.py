from rawpipe.sentence import SentenceSplitter


def feed(text: str, step: int = 1) -> list[str]:
    """把 text 按 step 个字一段喂给切句器，返回切出的所有句子。"""
    sp = SentenceSplitter()
    out = []
    for i in range(0, len(text), step):
        out += sp.push(text[i:i + step])
    return out + sp.flush()


def test_strong_boundary_always_cuts():
    assert feed("你好。我是助手。") == ["你好。", "我是助手。"]


def test_first_sentence_needs_enough_chars_before_comma():
    # 第一个逗号前只有 2 个字，不切；第二个逗号前有 12 个字，切
    assert feed("你好，我是一个语音助手，可以回答问题。") == ["你好，我是一个语音助手，", "可以回答问题。"]


def test_later_sentences_keep_commas():
    # 后面的句子不因逗号而切，读起来更连贯
    assert feed("好的。这个问题很简单，我来解释一下，你听好了。") == ["好的。", "这个问题很简单，我来解释一下，你听好了。"]


def test_no_punctuation_gets_hard_cut():
    s = "这是一个没有任何标点符号但是特别特别长的句子需要被硬切掉才行"
    out = feed(s)
    assert "".join(out) == s
    assert len(out) == 2 and len(out[0]) == 16


def test_ascii_period_is_not_a_boundary():
    assert feed("现在的版本是 3.5 的。") == ["现在的版本是 3.5 的。"]


def test_flush_emits_remainder():
    assert feed("你好，我是助手") == ["你好，我是助手"]


def test_token_by_token_matches_whole():
    s = "全双工的意思是，双方可以同时说话。就像两个人打电话，谁都不用等对方说完。"
    assert feed(s, step=1) == feed(s, step=7) == feed(s, step=1000)
