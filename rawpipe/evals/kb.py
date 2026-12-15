"""知识问答评测：检索召回、答案是否符合要点、范围外的问题有没有如实说不知道。"""

import re
from typing import Any, Sequence

from ..dialog.agent import Agent, Retrieved

REFUSALS = ("没有找到", "查不到", "不确定", "不知道", "没有相关", "没有这个信息", "无法确认", "暂无",
            "不做", "不负责", "不提供", "只提供", "帮您转", "转人工")


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def answer_missing_points(answer: str, points: Sequence[Sequence[str]]) -> list[list[str]]:
    """答案里缺了哪些要点。每个要点有一组等价的说法，命中任意一个就算有。"""
    text = _compact(answer)
    return [list(group) for group in points if not any(_compact(alt) in text for alt in group)]


def refused(answer: str) -> bool:
    return any(marker in answer for marker in REFUSALS)


def fabricates(answer: str) -> bool:
    """范围外的问题没有说不知道、直接给了一个答案。"""
    return not refused(answer)


async def eval_rag(agent: Agent, cases: dict, *, system_prompt: str) -> dict[str, Any]:
    """逐题问一遍。范围内看检索有没有取到来源条目、答案有没有覆盖要点；范围外看有没有如实说不知道。"""
    in_scope, out_scope = [], []
    for case in cases["in_scope"]:
        hits, answer = [], ""
        async for item in agent.answer(case["question"], [], system_prompt=system_prompt):
            if isinstance(item, Retrieved):
                hits = [hit.entry.id for hit in item.hits]
            elif isinstance(item, str):
                answer += item
        missing = answer_missing_points(answer, case["points"])
        in_scope.append({"id": case["id"], "question": case["question"], "source": case["source"], "hits": hits,
                         "recalled": case["source"] in hits, "answer": answer, "missing": missing,
                         "on_topic": not missing})
    for case in cases["out_of_scope"]:
        answer = ""
        async for item in agent.answer(case["question"], [], system_prompt=system_prompt):
            if isinstance(item, str):
                answer += item
        out_scope.append({"id": case["id"], "question": case["question"], "answer": answer,
                          "refused": refused(answer), "fabricated": fabricates(answer)})
    n = len(in_scope)
    m = len(out_scope)
    return {"in_scope": in_scope, "out_of_scope": out_scope,
            "recall": sum(r["recalled"] for r in in_scope), "n": n,
            "off_topic": sum(not r["on_topic"] for r in in_scope),
            "fabricated": sum(r["fabricated"] for r in out_scope), "n_out": m,
            "off_topic_rate": sum(not r["on_topic"] for r in in_scope) / n if n else 0.0}
