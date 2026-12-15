"""回复的编排：大模型生成、执行工具调用、再生成，直到模型给出文字回复。

给了知识库（kb）时，先按用户这句话检索，把最相关的几条作为参考资料交给大模型，再开始生成。

一次回复最多走 max_rounds 轮「生成 → 执行工具」：

    消息 = 这一期之前的对话 + 用户这句话
    生成 ──► 文字：直接交给下游
         └─► 工具调用：执行，把调用和结果加进消息，回到「生成」

工具是同步的内存操作，在这里直接执行。执行过的工具调用（ToolRecord）也会交给下游，
由会话决定怎么写进对话历史。

有些参数必须出自用户说过的话（见 tools.py 的 grounded）。模型编造这样的参数时，调用不执行，
把原因作为结果交还给模型，由它向用户询问。

停止开关在两处生效：一轮生成结束之后（置位就不再执行工具），一个工具执行完之后（置位就不再生成）。
生成过程中的停止由大模型自己处理（见 services/llm.py 的 should_stop）。
"""

import asyncio
import json
import time
from dataclasses import dataclass
from typing import AsyncIterator, Sequence

from pydantic import ValidationError

from ..services.llm import LLM, Message, ToolCall, ToolCallStarted, ToolRecord
from .kb import Hit, KnowledgeBase
from .tools import Tool

DEFAULT_MAX_ROUNDS = 3


@dataclass(frozen=True)
class Retrieved:
    """知识库检索的结果：最相关的几条和检索耗时（秒）。"""
    hits: list[Hit]
    ms: float


@dataclass(frozen=True)
class ToolCalled:
    """模型写完了一个工具调用，即将执行。"""
    call: ToolCall


AnswerItem = str | Retrieved | ToolCallStarted | ToolCalled | ToolRecord


class Agent:
    def __init__(self, llm: LLM, tools: Sequence[Tool] = (), max_rounds: int = DEFAULT_MAX_ROUNDS,
                 kb: KnowledgeBase | None = None):
        self.llm = llm
        self.max_rounds = max_rounds
        self.kb = kb
        self._tools = {tool.spec.name: tool for tool in tools}

    async def answer(self, prompt: str, history: Sequence[Message], *, system_prompt: str,
                     should_stop=None) -> AsyncIterator[AnswerItem]:
        """生成对用户这句话的回复。

        history 是这一轮之前的对话，不会被修改；system_prompt 是这一轮的系统提示词，
        由 PromptSource 按用户和轮次生成，Agent 不持有它。
        """
        messages: list[Message] = [*history, {"role": "user", "content": prompt}]
        said = "".join(str(m["content"]) for m in messages if m["role"] == "user")
        specs = [tool.spec for tool in self._tools.values()]
        context = None
        if self.kb is not None:
            from .kb import NO_MATCH

            t0 = time.perf_counter()
            hits = await asyncio.to_thread(self.kb.search, prompt)
            yield Retrieved(hits, time.perf_counter() - t0)
            context = self.kb.references(hits) if hits and hits[0].score >= self.kb.min_score else NO_MATCH
        for round_no in range(self.max_rounds + 1):
            calls: list[ToolCall] = []
            async for item in self.llm.stream(messages, system_prompt=system_prompt, tools=specs,
                                              context=context, should_stop=should_stop):
                if isinstance(item, ToolCall):
                    calls.append(item)
                else:
                    yield item
            if not calls:
                return
            records = []
            for call in calls:
                if should_stop and should_stop():
                    break
                yield ToolCalled(call)
                t0 = time.perf_counter()
                tool = self._tools.get(call.name)
                if tool is None:
                    value, rejected = {"error": f"没有这个工具：{call.name}"}, True
                elif missing := tool.ungrounded(call.arguments, said):
                    value, rejected = {"error": f"{'、'.join(missing)} 必须是用户自己提供的，请先向用户询问"}, True
                else:
                    try:
                        value, rejected = tool(call), False
                    except ValidationError as exc:
                        value, rejected = {"error": _argument_error(exc)}, True
                record = ToolRecord(call.name, call.arguments, value, time.perf_counter() - t0, rejected=rejected)
                records.append(record)
                yield record
            if records:
                messages.append({"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": r.name, "arguments": r.arguments}} for r in records]})
                messages += [{"role": "tool", "name": r.name, "content": json.dumps(r.value, ensure_ascii=False)}
                             for r in records]
            if should_stop and should_stop():
                return
        raise RuntimeError(f"模型连续调用工具，超过了最多的 {self.max_rounds} 轮")

def _argument_error(exc: ValidationError) -> str:
    return "参数不合法：" + "；".join(
        f"{'.'.join(str(part) for part in error['loc'])} {error['msg']}" for error in exc.errors())
