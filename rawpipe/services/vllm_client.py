"""vLLM 后端：vLLM 跑在独立 Python 环境里，通过标准输入输出管道流式收发 token。

为什么单独一个进程：vLLM 0.8.5 要求 transformers 4.x，项目用的是 5.x（W11 的端点模型只有 5.x 认识），
两边不能装进同一个环境。管道是本机进程间通信，不占端口，也不需要 HTTP 服务。

协议（每行一个 JSON）：
    发  {"type": "generate", "id": 1, "system": "...", "messages": [...], "tools": [...], "max_tokens": 128}
    发  {"type": "abort", "id": 1}
    收  {"type": "ready"}                                          启动完成
    收  {"type": "token", "id": 1, "text": "..."}                  增量文本
    收  {"type": "done", "id": 1, "text": "...", "tokens": 31, "finish_reason": "stop"}
    收  {"type": "error", "id": 1, "message": "..."}

对话模板由 worker 用它自己环境的 tokenizer 套用（版本和项目不同，但 Qwen 的模板一样）；
客户端只负责把系统提示词、对话和工具定义原样送过去。worker 的实现见 scripts/vllm_worker.py。
一次只有一个请求在飞（会话本身是串行的），用一个锁保证。
停止开关置位或者生成任务被取消时，发 abort 让 worker 停掉这次生成；worker 还存活，可以接下一个请求。
"""

import asyncio
import json
import select
import subprocess
import time
from pathlib import Path
from typing import IO, AsyncIterator, Sequence

from ..core.tracing import now
from .llm import LLMItem, Message, ToolCallStream, ToolSpec, system_text, tool_definitions

READY_TIMEOUT = 180.0      # vLLM 加载模型 + 捕获 CUDA Graph，本机约 25 秒


class VLLMPipeLLM:
    """和 LocalQwenLLM 同一个接口的 vLLM 后端。模型加载、显存分配都在子进程里。"""

    def __init__(self, model_dir: str | Path, *, python: str | Path, worker: str | Path,
                 max_model_len: int = 2048, gpu_memory_utilization: float = 0.88,
                 max_num_batched_tokens: int = 2048, max_new_tokens: int = 128,
                 ready_timeout: float = READY_TIMEOUT):
        self.max_new_tokens = max_new_tokens
        self.generating = False
        self.generate_ends: list[float] = []
        self._lock = asyncio.Lock()
        self._next_id = 0
        args = [str(python), str(worker), "--model-dir", str(model_dir),
                "--max-model-len", str(max_model_len),
                "--max-num-batched-tokens", str(max_num_batched_tokens),
                "--gpu-memory-utilization", str(gpu_memory_utilization)]
        self._proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      text=True, bufsize=1)
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._stdin: IO[str] = self._proc.stdin
        self._stdout: IO[str] = self._proc.stdout
        try:
            self._wait_ready(ready_timeout)
        except BaseException:
            self.close()
            raise

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            ready, _, _ = select.select([self._stdout], [], [], remaining)
            if not ready:
                break
            line = self._stdout.readline()
            if not line:
                break
            try:
                message = json.loads(line)
            except ValueError:
                continue                     # vLLM 启动日志，跳过
            if message.get("type") == "ready":
                return
            if message.get("type") == "error":
                raise RuntimeError(f"vLLM worker 启动失败：{message.get('message')}")
        raise RuntimeError(f"vLLM worker 启动失败：{timeout:.0f} 秒内没有就绪")

    def _send(self, message: dict) -> None:
        try:
            self._stdin.write(json.dumps(message, ensure_ascii=False) + "\n")
            self._stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise RuntimeError("vLLM worker 已经退出，发不过去消息") from exc

    async def _readline(self, request_id: int) -> dict:
        while True:
            line = await asyncio.to_thread(self._stdout.readline)
            if not line:
                raise RuntimeError(f"vLLM worker 退出了（退出码 {self._proc.poll()}）")
            try:
                message = json.loads(line)
            except ValueError:
                continue                      # vLLM 偶尔打到 stdout 的日志行，跳过
            if message.get("id") not in (None, request_id):
                continue                      # 上一次请求中止后残留的输出
            return message

    async def stream(self, messages: Sequence[Message], *, system_prompt: str,
                     tools: Sequence[ToolSpec] = (), context: str | None = None,
                     max_tokens: int | None = None,
                     should_stop=None) -> AsyncIterator[LLMItem]:
        request = {"type": "generate", "system": system_text(system_prompt, context),
                   "messages": list(messages), "tools": tool_definitions(tools),
                   "max_tokens": max_tokens or self.max_new_tokens}
        async with self._lock:
            self._next_id += 1
            request_id = self._next_id
            parser = ToolCallStream()
            aborted = False
            self.generating = True
            try:
                self._send({"id": request_id, **request})
                while True:
                    if should_stop and should_stop():
                        self._send({"type": "abort", "id": request_id})
                        aborted = True
                        return
                    message = await self._readline(request_id)
                    kind = message.get("type")
                    if kind == "token":
                        for item in parser.feed(message["text"]):
                            yield item
                    elif kind == "done":
                        for item in parser.close():
                            yield item
                        return
                    elif kind == "error":
                        raise RuntimeError(f"vLLM worker 报错：{message.get('message')}")
            except BaseException:
                if not aborted:
                    self._send({"type": "abort", "id": request_id})
                raise
            finally:
                self.generating = False
                self.generate_ends.append(now())

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def __del__(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.kill()
