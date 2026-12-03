"""LLM：流式文本生成。

接口（一个方法）：
    stream(user_text) -> AsyncIterator[str]
        传入用户这句话，逐段吐出回复文本（通常一段是一个 token）。
        多轮对话的历史由实现自己保存。
"""

import asyncio
import time
from pathlib import Path
from typing import AsyncIterator, Protocol

# 语音场景对回答的要求：短、口语化、没有书面符号。回答越短，首句越快出来。
DEFAULT_SYSTEM_PROMPT = (
    "你是一个语音助手，正在和用户实时语音对话。"
    "请用中文口语直接回答，每次回答不超过两句话、总共不超过 60 个字。"
    "不要用列表、标题、Markdown、表情或任何无法读出来的符号。"
)


class LLM(Protocol):
    async def stream(self, user_text: str) -> AsyncIterator[str]: ...


class FakeLLM:
    """不加载模型的假实现：隔一会儿吐一个字。"""

    def __init__(self, reply: str = "你好！我是一个语音助手，可以回答问题，也能陪你聊天，有什么想问的尽管说。",
                 first_token_delay: float = 0.15, token_interval: float = 0.02):
        self.reply = reply
        self.first_token_delay = first_token_delay
        self.token_interval = token_interval
        self.history: list[str] = []

    async def stream(self, user_text: str) -> AsyncIterator[str]:
        self.history.append(user_text)
        await asyncio.sleep(self.first_token_delay)
        for ch in self.reply:
            yield ch
            await asyncio.sleep(self.token_interval)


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
        self.history: list[dict[str, str]] = []
        self.load_seconds = time.perf_counter() - t0
        self.vram_gb = torch.cuda.memory_allocated() / 1e9

    def _generate(self, prompt_ids, streamer) -> None:
        import torch

        with torch.inference_mode():
            self.model.generate(
                prompt_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,          # 贪心解码：同样的问题回答稳定，方便对比延迟
                streamer=streamer,
            )

    async def stream(self, user_text: str) -> AsyncIterator[str]:
        from transformers import TextIteratorStreamer

        # system 放最前，后面跟完整的多轮历史，再加上这一轮的用户话
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += self.history + [{"role": "user", "content": user_text}]
        prompt_ids = self.tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt",
        ).to(self.device)

        # TextIteratorStreamer 是一个线程安全队列：generate 在线程里往里塞 token，这里往外取
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        worker = asyncio.create_task(asyncio.to_thread(self._generate, prompt_ids, streamer))

        reply = ""
        try:
            while True:
                # next() 取到末尾会抛 StopIteration，用默认值 None 把它变成一个普通返回值
                chunk = await asyncio.to_thread(next, streamer, None)
                if chunk is None:
                    break
                reply += chunk
                yield chunk
        finally:
            # 下游提前不听了（W2 的打断会用到）：放弃这个生成任务。
            # 注意线程本身打断不了，generate 会在后台把剩下的 token 跑完，W2 需要加停止开关。
            worker.cancel()
        await worker
        self.history += [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": reply}]
