"""会话结束后抽取长期记忆：用同一个 LLM，调用一个内部 remember 工具。

工具参数 schema 直接来自 `MemoryReport`，抽取结果和存储用同一份类型定义。
"""

from datetime import date
from typing import Protocol, Sequence

from pydantic import ValidationError

from ..services.llm import LLM, ToolCall, ToolSpec
from .models import MemoryReport


class ExtractionError(RuntimeError):
    """抽取模型没有给出合法结果。"""


MEMORY_TOOL = ToolSpec(
    name="remember",
    description="把这次对话中值得长期记住的用户信息写入记忆。只调用一次。",
    parameters=MemoryReport.model_json_schema(),
)

EXTRACTION_SYSTEM = (
    "你是记忆整理器。只从标着「用户原话」的内容里抽取关于用户的、以后还会用到的长期信息；"
    "标着「助手原话」的内容只用于判断承诺，绝对不能当成用户的事实、情绪、偏好或状态来源。"
    "规则：只记录用户明确说过的内容，不推测、不补全；不要记录助手的猜测或安慰；"
    "一次性寒暄和临时情绪波动不记；承诺只在助手明确答应时记录。"
    "焦虑、紧张、害怕、担心、开心、难过这类临时情绪不要记，除非用户明确说这是长期状态；"
    "preference 只记明确的喜好、厌恶和沟通禁忌，不要把情绪记成 preference。"
    "fact 是稳定属性，比如姓名、职业、城市、家人；姓名统一写成「用户叫<名字>」，"
    "不要写成「<名字>叫<名字>」；已有名字就跳过。preference 是喜好、厌恶和沟通禁忌；"
    "event 是用户正在准备、等待、计划或经历的事情，比如面试、考试、旅行、生日，"
    "不知道确切日期就写「最近」；commitment 是助手明确答应过的事。"
    "姓名、重要偏好、沟通禁忌标 pinned=true，其余 false；同一事实只输出一条。"
    "每条写成完整、脱离上下文也能听懂的一句，比如「小林最近在准备面试」，不要写「准备面试」这种碎片；"
    "已有记忆覆盖的事情不要再输出，用户补充了新信息时输出合并后的完整一条。"
    "最多 8 条，每条不超过 200 字；summary 用一到三句话概括用户说了什么、助手回应了什么，"
    "不写推测，不超过 300 字。用户消息里会给出今天的日期和已有记忆，"
    "相对时间要换算成绝对日期；已有记忆里有的信息不要重复，除非用户提供了新内容。"
    "输出前自查：arguments 必须是最外层完整闭合的 JSON 对象，包含 summary 和 items 两个键，"
    "最后以 } 结束；每条 text 只能来自用户原话，不能出现用户没提过的细节；"
    "焦虑、紧张等临时情绪不要写入任何 kind（包括 preference）。"
    "只调用一次 remember 工具，不要输出文字。"
)


class Extractor(Protocol):
    async def extract(self, transcript: str, today: date,
                      existing: Sequence[str] = ()) -> MemoryReport: ...


class MemoryExtractor:
    def __init__(self, llm: LLM, *, max_chars: int = 12000, max_tokens: int = 512):
        self._llm = llm
        self._max_chars = max_chars
        self._max_tokens = max_tokens

    async def extract(self, transcript: str, today: date,
                      existing: Sequence[str] = ()) -> MemoryReport:
        if not transcript.strip():
            raise ExtractionError("没有可抽取的对话")
        conversation = transcript[-self._max_chars:]
        known = "\n".join(f"- {text}" for text in existing[:30]) or "（无）"
        messages = [{"role": "user", "content": (
            f"今天是 {today.isoformat()}。\n\n已有记忆（不要重复）：\n{known}\n\n对话：\n{conversation}")}]
        calls: list[ToolCall] = []
        said = ""
        try:
            async for item in self._llm.stream(messages, system_prompt=EXTRACTION_SYSTEM,
                                               tools=[MEMORY_TOOL], max_tokens=self._max_tokens):
                if isinstance(item, ToolCall):
                    calls.append(item)
                elif isinstance(item, str):
                    said += item
        except Exception as exc:  # noqa: BLE001 - 模型/解析错误统一转成抽取错误
            raise ExtractionError(f"抽取模型调用失败：{exc}") from exc
        call = next((item for item in calls if item.name == "remember"), None)
        if call is None:
            raise ExtractionError(f"模型没有调用 remember 工具，输出：{said[:200]!r}")
        try:
            return MemoryReport.model_validate(call.arguments)
        except ValidationError as exc:
            raise ExtractionError(f"remember 参数不合法：{exc}") from exc
