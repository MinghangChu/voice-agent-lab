"""一次会话的对话历史，按「轮」保存。

一轮可能包含：用户的话；这一轮执行过的工具调用（一条带 tool_calls 的 assistant 消息，
加每个调用的结果）；助手的回复。按轮保存是为了按轮裁剪历史时不会把一轮切一半。

存储是唯一来源；`messages` 和 `recent()` 都是它的派生视图。
"""

import json
from dataclasses import dataclass, field
from typing import Sequence

from ..services.llm import Message, ToolRecord


@dataclass(frozen=True)
class Turn:
    """一轮对话产生的消息。"""
    messages: tuple[Message, ...]


@dataclass
class Conversation:
    """一次会话的对话历史。由会话入口持有，大模型只读。"""

    turns: list[Turn] = field(default_factory=list)

    @property
    def messages(self) -> list[Message]:
        """全部历史，按时间顺序。"""
        return [message for turn in self.turns for message in turn.messages]

    def recent(self, max_turns: int) -> list[Message]:
        """最近 max_turns 轮的消息。"""
        if max_turns < 1:
            raise ValueError("max_turns 必须大于 0")
        return [message for turn in self.turns[-max_turns:] for message in turn.messages]

    def record(self, user_text: str, reply_text: str, calls: Sequence[ToolRecord] = ()) -> None:
        """记下一轮。打断时调用方只传实际播出去的那部分回复，没有就传空串；执行过的工具调用照常写。"""
        messages: list[Message] = [{"role": "user", "content": user_text}]
        if calls:
            messages.append({
                "role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                               for c in calls]})
            messages += [{"role": "tool", "name": c.name, "content": json.dumps(c.value, ensure_ascii=False)}
                         for c in calls]
        if reply_text:
            messages.append({"role": "assistant", "content": reply_text})
        self.turns.append(Turn(tuple(messages)))

    def add_assistant(self, reply_text: str) -> None:
        """助手主动说的一轮（没有用户这句话）；空文本不记。"""
        if reply_text:
            self.turns.append(Turn(({"role": "assistant", "content": reply_text},)))
