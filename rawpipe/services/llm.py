"""LLM：带工具调用的流式文本生成。

接口：
    stream(messages, *, tools, context, should_stop=None) -> AsyncIterator[str | ToolCallStarted | ToolCall]
        messages 是这一轮之前的对话（不含系统提示词，系统提示词在构造时给定）和用户这句话，
        context 是检索到的参考资料（没有就是 None），
        逐段吐出三样东西：回复的文字（通常一段是一个 token）、工具调用的开头、解析完整的工具调用。
        should_stop 是停止开关：生成线程取消不了，generate 每一步都会调用它，
        返回 True 就在这一步之后停下。
    generating          生成线程此刻是不是还在跑。由实现自己维护，打断时用来量它真正停下用了多久
    generate_ends       生成线程每次返回的时刻

模型用 Qwen 对话模板的工具调用格式：在输出里写 <tool_call> 加一段 JSON（name、arguments）。
ToolCallStream 负责把它从文字流里拆出来，标签和 JSON 被切在两个片段之间也能处理。

对话历史（Conversation）由会话入口持有，每次会话一份；大模型只读，不写。
播完了写完整回复，被打断只写实际播出去的那部分；执行过的工具调用和结果总是写进去。都由会话决定。
"""

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Protocol, Sequence, runtime_checkable

from ..core.tracing import now

# 语音场景对回答的要求：短、口语化、没有书面符号。回答越短，首句越快出来。
DEFAULT_SYSTEM_PROMPT = (
    "你是一个语音助手，正在和用户实时语音对话。你说的每个字都会被直接转成语音播出来。"
    "请用口语化的中文直接回答，每次不超过两句话、总共不超过 60 个字。"
    "绝对不要使用序号、列表、引号、括号、Markdown、表情符号，因为语音合成读不了它们。"
    "如果要列举几个要点，就用口语说出来，比如第一是什么、第二是什么。"
)


# 打断测试用的版本：回答要长，否则用户还没来得及插话，回答就播完了
LONG_SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT.replace(
    "每次不超过两句话、总共不超过 60 个字。",
    "每次回答 100 到 150 个字，分三到四个要点展开说，每个要点说完整。",
)


EN_DEFAULT_SYSTEM_PROMPT = (
    "You are a voice assistant in a live spoken conversation with the user. "
    "Everything you say is converted directly to speech. "
    "Answer in conversational English, in at most two sentences and about 40 words in total. "
    "Never use numbering, lists, quotation marks, brackets, Markdown, or emojis, "
    "because the speech synthesizer cannot read them. "
    "If you need to list a few points, say them in words, for example first this, second that."
)
EN_LONG_SYSTEM_PROMPT = EN_DEFAULT_SYSTEM_PROMPT.replace(
    "in at most two sentences and about 40 words in total.",
    "in 100 to 150 words, in three or four points, each explained fully.",
)


SUPPORT_RULES = (
    "涉及订单、工单、转人工时，必须先调用工具，再根据工具返回的结果回答。"
    "用户要求转人工时必须调用 transfer_to_agent，需要建工单时必须调用 create_ticket，"
    "不能在回答里直接说已经转接或已经建好。"
    "不要编造订单号、工单号，也不要补充工具没有返回的信息。"
    "查询某个具体订单、创建工单时，用户没有给出订单号就先询问，不能自己猜一个；"
    "退换货、保修、耗材、使用方面的政策问题直接根据参考资料回答，不需要订单号。"
    "回答里的具体规定只能来自工具返回的结果或参考资料，工具和资料都没有的，要如实告诉用户查不到。"
)


def _support_prompt() -> str:
    voice_rules = DEFAULT_SYSTEM_PROMPT.split("请用口语化", 1)[1]
    return "你是扫地机器人品牌「小净」的售后客服，正在和用户实时语音对话。" + SUPPORT_RULES + "请用口语化" + voice_rules


SUPPORT_SYSTEM_PROMPT = _support_prompt()


def system_prompt(lang: str = "zh", long_replies: bool = False, profile: str = "chat") -> str:
    """按语言和场景取系统提示词。售后助手只有中文。"""
    if profile == "support":
        if lang != "zh":
            raise ValueError("售后助手目前只有中文")
        return SUPPORT_SYSTEM_PROMPT
    if lang == "en":
        return EN_LONG_SYSTEM_PROMPT if long_replies else EN_DEFAULT_SYSTEM_PROMPT
    return LONG_SYSTEM_PROMPT if long_replies else DEFAULT_SYSTEM_PROMPT


@dataclass(frozen=True)
class ToolSpec:
    """交给模型的工具定义。parameters 是参数的 JSON Schema。"""
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    """模型要求调用的一次工具：工具名和参数。"""
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolRecord:
    """一次工具调用：调用本身、返回的结果、执行耗时（秒）。写进对话历史用。

    rejected 为 True 表示调用被拦下、没有执行：参数里有必须出自用户原话的值，用户其实没有说过。
    """
    name: str
    arguments: dict[str, Any]
    value: Any
    ms: float
    rejected: bool = False


@dataclass(frozen=True)
class ToolCallStarted:
    """输出里出现了工具调用的开头，接下来是一个工具调用。"""


class ToolCallError(ValueError):
    """模型写的工具调用不合法：没有结束标签，或者内容不是规定的 JSON。"""


Message = dict[str, Any]
LLMItem = str | ToolCall | ToolCallStarted


def tool_definitions(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    """转成对话模板要的格式：每一项是 {"type": "function", "function": {...}}。"""
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
            for t in tools]


def system_text(system_prompt: str, context: str | None = None) -> str:
    """系统提示词：有参考资料时接在后面。"""
    return system_prompt if context is None else f"{system_prompt}\n\n{REFERENCE_PROMPT.format(context=context)}"


def render_prompt(tokenizer, system_prompt: str, messages: Sequence[Message],
                  tools: Sequence[ToolSpec] = (), context: str | None = None) -> str:
    """拼出送给模型的完整提示词：系统提示词（有参考资料时接在后面）、对话和工具定义。"""
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": system_text(system_prompt, context)}, *messages],
        tools=tool_definitions(tools) or None, add_generation_prompt=True, tokenize=False)


CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


class ToolCallStream:
    """把模型的输出流拆成文字、工具调用的开头、完整的工具调用。

    看到开头标签之前，凡是可能是标签前缀的尾巴都先留着不输出，等下一个片段来了再判断。
    输出结束时如果还停在一个工具调用里面，说明调用不完整，报错。
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_call = False

    def feed(self, chunk: str) -> list[LLMItem]:
        out: list[LLMItem] = []
        self._buf += chunk
        while True:
            at = self._buf.find(CALL_END if self._in_call else CALL_START)
            if at < 0:
                break
            if self._in_call:
                out.append(self._parse(self._buf[:at]))
                self._buf = self._buf[at + len(CALL_END):]
                self._in_call = False
            else:
                if at:
                    out.append(self._buf[:at])
                out.append(ToolCallStarted())
                self._buf = self._buf[at + len(CALL_START):]
                self._in_call = True
        if self._in_call:
            return out
        held = next((k for k in range(len(CALL_START) - 1, 0, -1) if self._buf.endswith(CALL_START[:k])), 0)
        if len(self._buf) > held:
            out.append(self._buf[:-held] if held else self._buf)
            self._buf = self._buf[-held:] if held else ""
        return out

    def close(self) -> list[LLMItem]:
        if self._in_call:
            raise ToolCallError(f"工具调用没有结束标签：{self._buf!r}")
        rest, self._buf = self._buf, ""
        return [rest] if rest else []

    @staticmethod
    def _parse(raw: str) -> ToolCall:
        try:
            data = json.loads(raw)
            call = ToolCall(data["name"], data["arguments"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ToolCallError(f"工具调用不是规定的 JSON：{raw!r}") from exc
        if not isinstance(call.name, str) or not isinstance(call.arguments, dict):
            raise ToolCallError(f"工具调用的 name 必须是字符串，arguments 必须是对象：{raw!r}")
        return call


@dataclass
class Conversation:
    """一次会话的对话历史。每次会话新建一份，由会话入口持有，大模型只读。

    每一轮依次是：用户的话；这一轮执行过的工具调用（一条带 tool_calls 的 assistant 消息，
    加每个调用的结果）；助手的回复。
    """
    messages: list[Message] = field(default_factory=list)

    def record(self, user_text: str, reply_text: str, calls: Sequence[ToolRecord] = ()) -> None:
        """记下一轮。打断时调用方只传实际播出去的那部分回复，没有就传空串；执行过的工具调用照常写。"""
        self.messages.append({"role": "user", "content": user_text})
        if calls:
            self.messages.append({
                "role": "assistant", "content": "",
                "tool_calls": [{"type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                               for c in calls]})
            self.messages += [{"role": "tool", "name": c.name, "content": json.dumps(c.value, ensure_ascii=False)}
                              for c in calls]
        if reply_text:
            self.messages.append({"role": "assistant", "content": reply_text})


@runtime_checkable
class LLM(Protocol):
    generating: bool
    generate_ends: list[float]

    def stream(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
               context: str | None = None, should_stop=None) -> AsyncIterator[LLMItem]: ...


REFERENCE_PROMPT = (
    "知识库检索结果：\n{context}\n"
    "回答里涉及小净的产品、服务、价格和活动的具体规定，只能来自上面的检索结果；"
    "检索结果里没有的，就告诉用户这个信息查不到，建议转人工，不要用常识或猜测补充。"
    "寒暄和闲聊可以正常回应。"
)


class FakeLLM:
    """不加载模型的假实现：隔一会儿吐一个字。"""

    def __init__(self, reply: str = "你好！我是一个语音助手，可以回答问题，也能陪你聊天，有什么想问的尽管说。",
                 first_token_delay: float = 0.15, token_interval: float = 0.02,
                 calls: Sequence[ToolCall] = ()):
        self.reply = reply
        self.first_token_delay = first_token_delay
        self.token_interval = token_interval
        self.calls = calls                    # 对话里还没有这些调用的结果时，先吐出工具调用；有了结果之后再吐 reply
        self.generating = False
        self.generate_ends: list[float] = []

    async def stream(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                     context: str | None = None, should_stop=None) -> AsyncIterator[LLMItem]:
        self.generating = True
        try:
            await asyncio.sleep(self.first_token_delay)
            if self.calls and not (messages and messages[-1]["role"] == "tool"):
                yield ToolCallStarted()
                for call in self.calls:
                    yield call
                return
            for ch in self.reply:
                if should_stop and should_stop():
                    return
                yield ch
                await asyncio.sleep(self.token_interval)
        finally:
            self.generating = False
            self.generate_ends.append(now())


def _stop_when(should_stop):
    """把 should_stop 包成 generate 能用的停止条件：每生成一步检查一次，返回 True 就停下。"""
    import torch
    from transformers import StoppingCriteria

    class StopWhen(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            return torch.tensor([bool(should_stop())], device=input_ids.device)

    return StopWhen()


class LocalQwenLLM:
    """本地 Qwen（transformers，GPU）。模型和分词器只加载一次，每轮对话流式生成。"""

    def __init__(self, model_dir: str | Path, system_prompt: str = DEFAULT_SYSTEM_PROMPT,
                 max_new_tokens: int = 128):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        # 2080 Ti 对 bf16 没有硬件加速，这里用 fp16 加载
        self.model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), dtype=torch.float16,
        ).to("cuda").eval()
        self.device = self.model.device
        self.max_new_tokens = max_new_tokens
        self.system_prompt = system_prompt
        self.load_seconds = time.perf_counter() - t0
        self.vram_gb = torch.cuda.memory_allocated() / 1e9
        self.generate_ends: list[float] = []       # 生成线程每次返回的时刻（打断时用来量 LLM 真正停下用了多久）
        self.generating = False                    # 生成线程此刻是不是还在跑。由线程自己维护
        # 预热：第一次 generate 要做 CUDA kernel 的初始化，实测首 token 要 520ms，之后只要 75~170ms。
        # 在加载时先空跑一次，第一轮对话就不会背这个开销
        self.warmup()

    def warmup(self) -> None:
        import torch

        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": "你好"}], add_generation_prompt=True, return_tensors="pt",
        )["input_ids"].to(self.device)
        with torch.inference_mode():
            self.model.generate(ids, max_new_tokens=4, do_sample=False)

    def _generate(self, prompt_ids, streamer, should_stop=None) -> None:
        import torch

        self.generating = True
        try:
            kwargs = {}
            if should_stop is not None:
                kwargs["stopping_criteria"] = [_stop_when(should_stop)]
            with torch.inference_mode():
                self.model.generate(
                    prompt_ids,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,          # 贪心解码：同样的问题回答稳定，方便对比延迟
                    streamer=streamer,
                    **kwargs,
                )
        finally:
            # 不管正常结束还是出错，都给消费端一个结束信号。
            # 否则生成线程一旦抛异常，等待 token 的一方会永远等下去。
            streamer.end()
            self.generate_ends.append(time.perf_counter())
            self.generating = False

    async def stream(self, messages: Sequence[Message], *, tools: Sequence[ToolSpec] = (),
                     context: str | None = None, should_stop=None) -> AsyncIterator[LLMItem]:
        from transformers import TextIteratorStreamer

        prompt = render_prompt(self.tok, self.system_prompt, messages, tools, context)
        prompt_ids = self.tok(prompt, return_tensors="pt").input_ids.to(self.device)

        # TextIteratorStreamer 是一个线程安全队列：generate 在线程里往里塞 token，这里往外取
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        parser = ToolCallStream()
        worker = asyncio.create_task(asyncio.to_thread(self._generate, prompt_ids, streamer, should_stop))

        try:
            while True:
                # next() 取到末尾会抛 StopIteration，用默认值 None 把它变成一个普通返回值
                chunk = await asyncio.to_thread(next, streamer, None)
                if chunk is None:
                    break
                for item in parser.feed(chunk):
                    yield item
        except BaseException:
            # 下游提前不听了（被打断）：放弃这个生成任务。
            # 线程本身取消不了，generate 靠 should_stop 停止开关自己退出；
            # 这一轮写不写历史由调用方决定
            worker.cancel()
            raise
        await worker          # 生成线程如果出了异常，在这里重新抛出
        for item in parser.close():
            yield item
