"""句尾实体保护：识别「这句话可能还没说完」的结尾。

流式 ASR 不出标点，数字、邮箱、地址这类实体说到一半时，端点很容易把它当成说完。
这里用保守的规则识别常见实体结尾，命中时把静音阈值放宽到更长的上限，宁可多等一次，
也不提前切。规则只覆盖常见格式，地址和口语化数字会漏。
"""

import re


def looks_like_entity_tail(text: str | None) -> bool:
    """结尾像没收完的实体：两位以上数字、邮箱片段、数字+号、路/街等、英文逐字母拼写。"""
    t = re.sub(r"[\s。．.，,、！!？?;；:：]+$", "", text or "")
    if not t:
        return False
    return any([
        re.search(r"\d(?:\s*\d)+$", t),                          # 13800138000
        re.search(r"(?:[A-Za-z0-9._%+\-]+)?@[A-Za-z0-9.\-]*$", t),  # abc@qq.
        re.search(r"\d[\d\s]*号$", t),                          # 3号
        re.search(r"(?:路|街|大道|巷|弄)$", t),                   # 中山路
        re.search(r"(?:[A-Za-z][\s\-]){2,}[A-Za-z]?$", t),      # J-O-H-N
    ])
