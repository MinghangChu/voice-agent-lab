"""vLLM 管道客户端：子进程协议、流式解析、中止和错误处理。用假 worker，不需要 vLLM。"""

import asyncio
import json
import os
import sys
import textwrap

import pytest

from rawpipe.services.llm import ToolCall, ToolCallError, ToolCallStarted, ToolSpec
from rawpipe.services.vllm_client import VLLMPipeLLM

FAKE_WORKER = textwrap.dedent('''
    import json, os, sys, threading, time

    def send(**msg):
        print(json.dumps(msg), flush=True)

    mode = os.environ.get("FAKE_MODE", "stream")
    text = os.environ.get("FAKE_TEXT", "")
    if mode == "no-ready":
        time.sleep(30)
        sys.exit(0)
    send(type="ready")
    lock = threading.Lock()
    aborted = set()

    def stream(msg):
        for ch in text:
            with lock:
                if msg["id"] in aborted:
                    return
            send(type="token", id=msg["id"], text=ch)
            time.sleep(0.002)
        send(type="done", id=msg["id"], text=text, tokens=len(text), finish_reason="stop")

    for line in sys.stdin:
        msg = json.loads(line)
        if msg["type"] == "abort":
            with lock:
                aborted.add(msg["id"])
            continue
        if mode == "error":
            send(type="error", id=msg["id"], message="boom")
        elif mode == "die":
            sys.exit(1)
        elif mode == "echo":
            send(type="token", id=msg["id"], text=json.dumps(msg, ensure_ascii=False))
            send(type="done", id=msg["id"], text="", tokens=0, finish_reason="stop")
        else:
            threading.Thread(target=stream, args=(msg,), daemon=True).start()
''')



@pytest.fixture
def worker(tmp_path):
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_WORKER, encoding="utf-8")
    return path


def make_llm(worker, tmp_path, mode="stream", text="", ready_timeout=5.0):
    os.environ["FAKE_MODE"] = mode
    os.environ["FAKE_TEXT"] = text
    return VLLMPipeLLM(tmp_path, python=sys.executable, worker=worker, ready_timeout=ready_timeout)


def merge_text(items):
    out = []
    for item in items:
        if isinstance(item, str) and out and isinstance(out[-1], str):
            out[-1] += item
        else:
            out.append(item)
    return out


async def collect(llm, should_stop=None, tools=(), context=None, system_prompt="你是助手。"):
    return merge_text([item async for item in llm.stream(
        [{"role": "user", "content": "你好"}], system_prompt=system_prompt,
        tools=tools, context=context, should_stop=should_stop)])


def test_the_request_carries_the_system_messages_and_tool_definitions(worker, tmp_path):
    """worker 用自己环境的 tokenizer 套模板；客户端只负责把数据原样送过去。"""
    llm = make_llm(worker, tmp_path, mode="echo")
    tool = ToolSpec("get_order", "查订单", {"type": "object"})

    async def run():
        return merge_text([item async for item in llm.stream(
            [{"role": "user", "content": "查订单"}], system_prompt="你是助手。",
            tools=[tool], context="- 充电约 4 小时。")])

    items = asyncio.run(run())[0]
    request = json.loads(items)
    assert request["type"] == "generate" and request["max_tokens"] == 128
    assert "你是助手。" in request["system"] and "充电约 4 小时" in request["system"]
    assert request["messages"] == [{"role": "user", "content": "查订单"}]
    assert request["tools"][0]["function"]["name"] == "get_order"


def test_tokens_stream_back_and_tool_calls_are_parsed(worker, tmp_path):
    text = '你好<tool_call>{"name": "get_order", "arguments": {"order_id": "1"}}</tool_call>'
    llm = make_llm(worker, tmp_path, text=text)
    items = asyncio.run(collect(llm))
    assert items == ["你好", ToolCallStarted(), ToolCall("get_order", {"order_id": "1"})]
    assert llm.generating is False and len(llm.generate_ends) == 1


def test_an_incomplete_tool_call_is_an_error(worker, tmp_path):
    llm = make_llm(worker, tmp_path, text="好的<tool_call>")
    with pytest.raises(ToolCallError):
        asyncio.run(collect(llm))


def test_an_error_message_from_the_worker_is_raised(worker, tmp_path):
    llm = make_llm(worker, tmp_path, mode="error")
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(collect(llm))
    assert llm.generating is False


def test_a_worker_that_dies_surfaces_as_an_error(worker, tmp_path):
    llm = make_llm(worker, tmp_path, mode="die")
    with pytest.raises(RuntimeError, match="退出"):
        asyncio.run(collect(llm))


def test_a_worker_that_never_becomes_ready_times_out(worker, tmp_path):
    with pytest.raises(RuntimeError, match="启动"):
        make_llm(worker, tmp_path, mode="no-ready", ready_timeout=0.5)


def test_stopping_a_stream_aborts_it_and_the_worker_keeps_serving(worker, tmp_path):
    llm = make_llm(worker, tmp_path, text="x" * 200)

    async def main():
        stop = asyncio.Event()

        async def consume():
            async for _ in llm.stream([{"role": "user", "content": "你好"}], system_prompt="你是助手。",
                                      should_stop=stop.is_set):
                stop.set()

        await asyncio.wait_for(asyncio.create_task(consume()), 2)
        assert llm.generating is False

        items = merge_text([item async for item in llm.stream(
            [{"role": "user", "content": "再来"}], system_prompt="你是助手。")])
        return items

    assert asyncio.run(main()) == ["x" * 200]
