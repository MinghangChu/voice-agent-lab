"""工具调用评测：问题以文本直接交给编排，不经过语音。"""

import asyncio
from typing import Any, Sequence

from ..dialog.agent import Agent
from ..dialog.conversation import Conversation
from ..services.llm import ToolRecord


def score_tools(calls: Sequence[ToolRecord], expect: Sequence[dict], allow: Sequence[str]) -> list[str]:
    """对照一例的要求检查工具调用。返回不符合要求的地方，空列表表示正确。

    expect 里的每一项都必须被调用过，给出的参数值要包含在实际参数里；allow 里的工具可以调也可以不调；
    其它工具调用了就算错。被拦下的调用（rejected）没有执行，不参与这两条判断，单独计数。
    """
    executed = [call for call in calls if not call.rejected]
    problems = []
    for want in expect:
        if not any(call.name == want["name"] and _contains(call.arguments, want["arguments"]) for call in executed):
            problems.append(f"没有调用 {want['name']}，参数 {want['arguments']}")
    allowed = {want["name"] for want in expect} | set(allow)
    problems += [f"{'不该调用的时候调用了' if not allowed else '多调用了'} {call.name}"
                 for call in executed if call.name not in allowed]
    return problems


def _contains(actual: dict, expected: dict) -> bool:
    return all(str(part) in str(actual.get(key)) for key, part in expected.items())


async def eval_tools(agent: Agent, cases: list[dict], *, system_prompt: str) -> list[dict[str, Any]]:
    """逐例跑工具调用评测。每例从空的对话历史开始，turns 里的每一句依次说给助手。"""
    results = []
    for case in cases:
        conversation = Conversation()
        calls: list[ToolRecord] = []
        replies = []
        for turn in case["turns"]:
            records, text = [], ""
            async for item in agent.answer(turn, conversation.messages, system_prompt=system_prompt):
                if isinstance(item, ToolRecord):
                    records.append(item)
                elif isinstance(item, str):
                    text += item
            conversation.record(turn, text, records)
            calls += records
            replies.append(text)
        problems = score_tools(calls, case["expect"], case.get("allow", ()))
        results.append({"id": case["id"], "turns": case["turns"], "replies": replies, "expect": case["expect"],
                        "allow": case.get("allow", []),
                        "calls": [{"name": c.name, "arguments": c.arguments, "value": c.value,
                                   "ms": round(c.ms * 1000, 1), "rejected": c.rejected} for c in calls],
                        "rejected": sum(1 for c in calls if c.rejected),
                        "ok": not problems, "problems": problems})
    return results


def run_tools(agent: Agent, cases: list[dict], *, system_prompt: str) -> list[dict[str, Any]]:
    return asyncio.run(eval_tools(agent, cases, system_prompt=system_prompt))
