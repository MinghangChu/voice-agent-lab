"""句尾实体保护的规则测试。纯字符串，不需要模型。"""

import pytest

from rawpipe.endpointing.entity import looks_like_entity_tail


@pytest.mark.parametrize("text", [
    "13800138000",
    "我的电话是 13800138000",
    "邮箱是 abc@",
    "abc@qq.com",
    "我住 3 号",
    "中山路",
    "人民大道",
    "建设巷",
    "J-O-H-N",
    "J O H N",
])
def test_entity_tail_positive(text):
    assert looks_like_entity_tail(text)


@pytest.mark.parametrize("text", [
    "",
    None,
    "明天 8 点",
    "我住在三楼",
    "你好，请介绍一下你自己。",
    "OK",
    "state-of-the-art",
    "今天几号",
])
def test_entity_tail_negative(text):
    assert not looks_like_entity_tail(text)
