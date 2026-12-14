#!/usr/bin/env python3
"""vLLM worker：在 vLLM 自己的 Python 环境里加载模型，按行 JSON 处理生成请求。

由 rawpipe/services/vllm_client.py 启动，协议见那个文件的说明。
stdout 只写协议；vLLM 自己的日志走 stderr。
"""

import argparse
import asyncio
import json
import os
import sys

os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")

# vLLM 的日志（包括 warning）会写到 stdout，和协议抢同一个管道。协议走最初的 stdout，
# 把 sys.stdout 换成 stderr，之后所有日志都落到 stderr。
PROTOCOL = sys.stdout
sys.stdout = sys.stderr


def send(message: dict) -> None:
    print(json.dumps(message, ensure_ascii=False), file=PROTOCOL, flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=args.model_dir,
        dtype="float16",
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        gpu_memory_utilization=args.gpu_memory_utilization,
        # 本机实测（vLLM 0.8.5.post1，V0 引擎，Turing）：开着前缀缓存时，紧跟前一个请求、
        # 且提示词在它基础上继续变长的请求，首 token 会卡 1.5–5 秒（工具调用后紧接着生成答案就是这种）。
        # 关掉之后稳定在 100–250ms。升级 vLLM 或换卡后可以再试。
        enable_prefix_caching=False,
    ))
    send({"type": "ready"})

    tasks: dict[int, asyncio.Task] = {}

    async def generate(message: dict) -> None:
        request_id = f"req-{message['id']}"
        messages = [{"role": "system", "content": message["system"]}, *message["messages"]]
        prompt = tokenizer.apply_chat_template(
            messages, tools=message["tools"] or None, add_generation_prompt=True, tokenize=False)
        params = SamplingParams(temperature=0, max_tokens=message["max_tokens"])
        sent = 0
        try:
            async for output in engine.generate(prompt, params, request_id):
                text = output.outputs[0].text
                delta = text[sent:]
                if delta:
                    send({"type": "token", "id": message["id"], "text": delta})
                    sent = len(text)
                if output.finished:
                    send({"type": "done", "id": message["id"], "text": text,
                          "tokens": len(output.outputs[0].token_ids),
                          "finish_reason": output.outputs[0].finish_reason})
        except asyncio.CancelledError:
            pass
        except Exception as exc:                       # noqa: BLE001 - 协议要求把错误交还给客户端
            send({"type": "error", "id": message["id"], "message": f"{type(exc).__name__}: {exc}"})
        finally:
            tasks.pop(message["id"], None)

    def handle(line: str) -> None:
        message = json.loads(line)
        if message["type"] == "abort":
            task = tasks.pop(message["id"], None)
            if task is not None:
                task.cancel()
            asyncio.ensure_future(engine.abort(f"req-{message['id']}"))
        elif message["type"] == "generate":
            tasks[message["id"]] = asyncio.ensure_future(generate(message))

    loop = asyncio.get_running_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        handle(line)
    for task in tasks.values():
        task.cancel()
    await asyncio.gather(*tasks.values(), return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
