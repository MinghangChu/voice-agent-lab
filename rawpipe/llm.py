"""LLM：流式文本生成。

接口：
    stream(prompt, *, history, should_stop=None) -> AsyncIterator[str]
        传入用户这句话和之前的对话历史，逐段吐出回复文本（通常一段是一个 token）。
        should_stop 是停止开关：生成线程取消不了，generate 每一步都会调用它，
        返回 True 就在这一步之后停下。
    generating          生成线程此刻是不是还在跑。由实现自己维护，打断时用来量它真正停下用了多久
    generate_ends       生成线程每次返回的时刻

对话历史（Conversation）由会话入口持有，每次会话一份；大模型只读 history，不写。
播完了写完整回复，被打断只写实际播出去的那部分，都由会话决定。
"""

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Protocol, Sequence, runtime_checkable

from .tracing import now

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


def system_prompt(lang: str = "zh", long_replies: bool = False) -> str:
    """按语言取系统提示词。"""
    if lang == "en":
        return EN_LONG_SYSTEM_PROMPT if long_replies else EN_DEFAULT_SYSTEM_PROMPT
    return LONG_SYSTEM_PROMPT if long_replies else DEFAULT_SYSTEM_PROMPT


@dataclass
class Conversation:
    """一次会话的对话历史。每次会话新建一份，由会话入口持有，大模型只读。"""

    messages: list[dict[str, str]] = field(default_factory=list)

    def record(self, user_text: str, reply_text: str) -> None:
        """记下一问一答。打断时调用方只传实际播出去的那部分回复。"""
        self.messages += [{"role": "user", "content": user_text},
                          {"role": "assistant", "content": reply_text}]


@runtime_checkable
class LLM(Protocol):
    generating: bool
    generate_ends: list[float]

    def stream(self, prompt: str, *, history: Sequence[dict[str, str]] = (),
               should_stop=None) -> AsyncIterator[str]: ...


class FakeLLM:
    """不加载模型的假实现：隔一会儿吐一个字。"""

    def __init__(self, reply: str = "你好！我是一个语音助手，可以回答问题，也能陪你聊天，有什么想问的尽管说。",
                 first_token_delay: float = 0.15, token_interval: float = 0.02):
        self.reply = reply
        self.first_token_delay = first_token_delay
        self.token_interval = token_interval
        self.generating = False
        self.generate_ends: list[float] = []

    async def stream(self, prompt: str, *, history: Sequence[dict[str, str]] = (),
                     should_stop=None) -> AsyncIterator[str]:
        self.generating = True
        try:
            await asyncio.sleep(self.first_token_delay)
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

    async def stream(self, prompt: str, *, history: Sequence[dict[str, str]] = (),
                     should_stop=None) -> AsyncIterator[str]:
        from transformers import TextIteratorStreamer

        # system 放最前，后面跟会话给出的多轮历史，再加上这一轮的用户话
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += [*history, {"role": "user", "content": prompt}]
        prompt_ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
        )["input_ids"].to(self.device)

        # TextIteratorStreamer 是一个线程安全队列：generate 在线程里往里塞 token，这里往外取
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        worker = asyncio.create_task(asyncio.to_thread(self._generate, prompt_ids, streamer, should_stop))

        try:
            while True:
                # next() 取到末尾会抛 StopIteration，用默认值 None 把它变成一个普通返回值
                chunk = await asyncio.to_thread(next, streamer, None)
                if chunk is None:
                    break
                yield chunk
        except BaseException:
            # 下游提前不听了（被打断）：放弃这个生成任务。
            # 线程本身取消不了，generate 靠 should_stop 停止开关自己退出；
            # 这一轮写不写历史由调用方决定
            worker.cancel()
            raise
        await worker          # 生成线程如果出了异常，在这里重新抛出
