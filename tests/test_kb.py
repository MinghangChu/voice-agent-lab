"""知识库检索：按问题找最相关的条目。编码器用假的，不加载模型。"""

import math

import numpy as np
import pytest

from rawpipe.dialog.kb import Entry, Hit, KnowledgeBase

VECTORS = {"充电": (1.0, 0.0), "边刷": (1.0, -1.0), "保修": (1.0, 1.0)}


def fake_encode(texts):
    out = []
    for text in texts:
        v = np.zeros(2)
        for word, vec in VECTORS.items():
            if word in text:
                v += vec
        out.append(v)
    return np.array(out)


ENTRIES = [Entry("a", "充电大约需要 4 小时。"), Entry("b", "边刷每 3 到 6 个月更换一次。"),
           Entry("c", "整机保修一年，电机保修两年。")]


def test_the_most_similar_entry_comes_first_and_the_rest_follow():
    kb = KnowledgeBase(ENTRIES, fake_encode, k=3)
    hits = kb.search("保修多久")
    assert [h.entry.id for h in hits] == ["c", "a", "b"]
    assert hits[0].score > hits[1].score > hits[2].score
    assert math.isclose(hits[0].score, 1.0, rel_tol=1e-6)


def test_top_k_is_respected_and_more_than_there_is_returns_everything():
    assert [h.entry.id for h in KnowledgeBase(ENTRIES, fake_encode, k=1).search("边刷")] == ["b"]
    assert len(KnowledgeBase(ENTRIES, fake_encode, k=10).search("边刷")) == 3


def test_an_entry_with_no_known_words_scores_zero_instead_of_nan():
    kb = KnowledgeBase([*ENTRIES, Entry("d", "无关内容")], fake_encode, k=4)
    hits = kb.search("边刷")
    assert hits[-1].entry.id == "d" and hits[-1].score == 0.0


def test_references_are_plain_lines_for_the_prompt():
    hits = [Hit(ENTRIES[0], 0.9), Hit(ENTRIES[1], 0.8)]
    assert KnowledgeBase(ENTRIES, fake_encode).references(hits) == "- 充电大约需要 4 小时。\n- 边刷每 3 到 6 个月更换一次。"


def test_entries_load_from_json(tmp_path):
    path = tmp_path / "entries.json"
    path.write_text('[{"id": "a", "text": "充电大约需要 4 小时。"}]', encoding="utf-8")
    kb = KnowledgeBase.from_json(path, fake_encode)
    assert [h.entry.id for h in kb.search("充电")] == ["a"]


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "entries.json"
    path.write_text('[{"id": "a", "text": "一"}, {"id": "a", "text": "二"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        KnowledgeBase.from_json(path, fake_encode)
