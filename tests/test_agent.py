"""工具调用：输出流的解析、对话历史的写法、编排里的工具循环。全部用假的大模型，不加载模型。"""

import asyncio
import json
from typing import AsyncIterator

import pytest
from pydantic import BaseModel

from rawpipe.dialog.agent import Agent, Retrieved
from rawpipe.dialog.conversation import Conversation
from rawpipe.dialog.kb import Entry, Hit
from rawpipe.dialog.tools import Tool
from rawpipe.services.llm import (
    LLM,
    FakeLLM,
    ToolCall,
    ToolCallError,
    ToolCallStarted,
    ToolCallStream,
    ToolRecord,
    ToolSpec,
    tool_definitions,
)

CALL = '{"name": "get_order", "arguments": {"order_id": "20261209001", "note": "他说「坏了」，要退货"}}'
SYSTEM = "你是助手。"


def parse(chunks: list[str]) -> list:
    """喂给解析器并合并相邻的文字：文字是按片段输出的，断在哪里取决于模型怎么吐。"""
    items: list = []
    parser = ToolCallStream()
    for item in [x for chunk in chunks for x in parser.feed(chunk)] + parser.close():
        if items and isinstance(item, str) and isinstance(items[-1], str):
            items[-1] += item
        else:
            items.append(item)
    return items


def test_call_tag_split_across_chunks_is_recognised():
    text = f"我帮您查一下。<tool_call>\n{CALL}\n</tool_call>您的订单已经发货。"
    for cut in range(1, len(text)):
        assert parse([text[:cut], text[cut:]]) == [
            "我帮您查一下。", ToolCallStarted(),
            ToolCall("get_order", {"order_id": "20261209001", "note": "他说「坏了」，要退货"}),
            "您的订单已经发货。",
        ]


def test_text_is_not_held_back_when_nothing_looks_like_a_tag():
    assert parse(["今天", "天气", "真好"]) == ["今天天气真好"]


def test_a_prefix_of_the_tag_is_kept_until_it_is_clear():
    assert parse(["好的<tool", "_x", "！"]) == ["好的<tool_x！"]
    assert parse(["好的<tool", "_call>", '{"name": "a", "arguments": {}}', "</tool_call>"]) == [
        "好的", ToolCallStarted(), ToolCall("a", {})]


@pytest.mark.parametrize("raw", ['{"name": "get_order"}', '{"name": 1, "arguments": {}}', "不是 JSON"])
def test_a_malformed_call_is_an_error(raw):
    with pytest.raises(ToolCallError):
        parse([f"<tool_call>{raw}</tool_call>"])


def test_an_unterminated_call_is_an_error():
    with pytest.raises(ToolCallError):
        parse([f"<tool_call>{CALL}"])


def test_definitions_follow_the_format_the_chat_template_expects():
    spec = ToolSpec("get_order", "按订单号查订单", {"type": "object"})
    assert tool_definitions([spec]) == [
        {"type": "function", "function": {"name": "get_order", "description": "按订单号查订单",
                                          "parameters": {"type": "object"}}}]


def test_fake_llm_calls_its_tools_once_then_replies():
    call = ToolCall("get_order", {"order_id": "1"})
    llm = FakeLLM(reply="好的", calls=[call])
    assert run(llm.stream([], system_prompt=SYSTEM)) == [ToolCallStarted(), call]
    assert run(llm.stream([{"role": "tool", "name": "get_order", "content": "{}"}],
                          system_prompt=SYSTEM)) == ["好", "的"]


def test_conversation_keeps_tool_calls_and_results_in_order():
    conv = Conversation()
    conv.record("帮我查订单", "已经发货了", [ToolRecord("get_order", {"order_id": "1"}, {"status": "已发货"}, 2.0)])
    conv.record("谢谢", "不客气")
    assert conv.messages == [
        {"role": "user", "content": "帮我查订单"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "function": {"name": "get_order", "arguments": {"order_id": "1"}}}]},
        {"role": "tool", "name": "get_order", "content": '{"status": "已发货"}'},
        {"role": "assistant", "content": "已经发货了"},
        {"role": "user", "content": "谢谢"},
        {"role": "assistant", "content": "不客气"},
    ]


def test_a_turn_with_no_spoken_reply_still_keeps_its_tool_calls():
    conv = Conversation()
    conv.record("帮我查订单", "", [ToolRecord("get_order", {}, {"status": "已发货"}, 1.0)])
    assert [m["role"] for m in conv.messages] == ["user", "assistant", "tool"]


# ---------------------------------------------------------------- 工具循环

class GetOrderArgs(BaseModel):
    order_id: str


class CreateTicketArgs(BaseModel):
    order_id: str
    issue: str


def make_tools(log: list, fail: bool = False):
    def get_order(args: GetOrderArgs):
        log.append(("get_order", args.order_id))
        return {"status": "已发货"}

    def create_ticket(args: CreateTicketArgs):
        log.append(("create_ticket", args.order_id, args.issue))
        if fail:
            raise RuntimeError("工单系统不可用")
        return {"ticket_id": "T100"}

    return [Tool("get_order", "按订单号查订单", GetOrderArgs, get_order),
            Tool("create_ticket", "创建售后工单", CreateTicketArgs, create_ticket)]


class ScriptedLLM:
    """按脚本回应：每一轮的输出由「到目前为止的消息」决定。"""

    generating = False
    generate_ends: list[float] = []

    def __init__(self, script):
        self.script = script
        self.seen: list[list[dict]] = []
        self.contexts: list[str | None] = []
        self.systems: list[str] = []

    async def stream(self, messages, *, system_prompt, tools=(), context=None,
                     should_stop=None) -> AsyncIterator:
        self.seen.append([dict(m) for m in messages])
        self.contexts.append(context)
        self.systems.append(system_prompt)
        for item in self.script(messages):
            if isinstance(item, str):
                for ch in item:
                    yield ch
            else:
                yield ToolCallStarted()
                yield item


def run(answer):
    async def main():
        return [item async for item in answer]
    return asyncio.run(main())


def test_two_calls_in_one_pass_are_both_executed_before_the_next_generation():
    log = []
    llm = ScriptedLLM(lambda messages: [
        ToolCall("get_order", {"order_id": "20261209001"}),
        ToolCall("create_ticket", {"order_id": "20261209001", "issue": "噪音很大"}),
    ] if len(messages) == 1 else "已经为您建好工单了。")
    items = run(Agent(llm, make_tools(log)).answer("东西坏了，订单 20261209001", [], system_prompt=SYSTEM))
    kinds = [type(x).__name__ for x in items]
    assert kinds[:6] == ["ToolCallStarted", "ToolCallStarted", "ToolCalled", "ToolRecord", "ToolCalled", "ToolRecord"]
    assert kinds[6:] == ["str"] * len("已经为您建好工单了。")
    assert items[3].value == {"status": "已发货"} and items[5].value == {"ticket_id": "T100"}
    assert log == [("get_order", "20261209001"), ("create_ticket", "20261209001", "噪音很大")]
    assert "".join(x for x in items if isinstance(x, str)) == "已经为您建好工单了。"
    second = llm.seen[1]
    assert [m["role"] for m in second] == ["user", "assistant", "tool", "tool"]
    assert second[2]["content"] == '{"status": "已发货"}' and second[3]["name"] == "create_ticket"
    assert [c["function"]["name"] for c in second[1]["tool_calls"]] == ["get_order", "create_ticket"]


def collect(agent: Agent, stop_on=None) -> list:
    """跑完一次回复。stop_on 指定见到哪种输出之后就置位停止开关。"""
    stop = asyncio.Event()

    async def main():
        items = []
        async for item in agent.answer("查订单", [], system_prompt=SYSTEM, should_stop=stop.is_set):
            items.append(item)
            if isinstance(item, stop_on):
                stop.set()
        return items

    return asyncio.run(main())


def test_each_round_sees_the_calls_and_results_of_the_rounds_before_it():
    log = []
    llm = ScriptedLLM(lambda messages: (
        [ToolCall("get_order", {"order_id": "20261209001"})] if len(messages) == 1 else
        [ToolCall("create_ticket", {"order_id": "20261209001", "issue": "噪音很大"})] if len(messages) == 3 else
        ["已经为您建好工单了。"]))
    items = run(Agent(llm, make_tools(log)).answer("东西坏了，订单 20261209001", [], system_prompt=SYSTEM))
    assert [type(x).__name__ for x in items if not isinstance(x, str)] == [
        "ToolCallStarted", "ToolCalled", "ToolRecord", "ToolCallStarted", "ToolCalled", "ToolRecord"]
    third = llm.seen[2]
    assert [m["role"] for m in third] == ["user", "assistant", "tool", "assistant", "tool"]


def test_text_before_a_tool_call_comes_out_first():
    log = []
    llm = ScriptedLLM(lambda messages: ["我帮您查一下。", ToolCall("get_order", {"order_id": "1"})]
                      if len(messages) == 1 else "已发货。")
    items = run(Agent(llm, make_tools(log)).answer("查订单", [], system_prompt=SYSTEM))
    text = "".join(x for x in items if isinstance(x, str))
    assert text == "我帮您查一下。已发货。"
    assert items[:7] == list("我帮您查一下。") and items[7] == ToolCallStarted()


def test_stopping_right_after_the_generation_skips_the_tool():
    log = []
    llm = ScriptedLLM(lambda messages: [ToolCall("get_order", {"order_id": "1"})])
    items = collect(Agent(llm, make_tools(log)), stop_on=ToolCallStarted)
    assert [type(x).__name__ for x in items] == ["ToolCallStarted"] and log == []


def test_stopping_after_a_tool_call_skips_the_next_generation():
    log = []
    llm = ScriptedLLM(lambda messages: [ToolCall("get_order", {"order_id": "1"})])
    items = collect(Agent(llm, make_tools(log)), stop_on=ToolRecord)
    assert [type(x).__name__ for x in items] == ["ToolCallStarted", "ToolCalled", "ToolRecord"]
    assert log == [("get_order", "1")] and len(llm.seen) == 1


def test_an_argument_the_user_never_said_is_rejected_and_reported_to_the_model():
    class Args(BaseModel):
        order_id: str

    ran = []
    tool = Tool("get_order", "查订单", Args, lambda args: ran.append(args.order_id) or {"status": "已发货"},
                grounded=("order_id",))
    llm = ScriptedLLM(lambda messages: [ToolCall("get_order", {"order_id": "20261209001"})] if len(messages) == 1
                      else "请告诉我您的订单号。")
    items = run(Agent(llm, [tool]).answer("帮我查订单", [], system_prompt=SYSTEM))
    assert ran == [] and items[2].rejected
    assert items[2].value["error"].startswith("order_id 必须是用户自己提供的")
    assert llm.seen[1][2]["content"] == json.dumps(items[2].value, ensure_ascii=False)
    assert "".join(x for x in items if isinstance(x, str)) == "请告诉我您的订单号。"
    assert run(Agent(llm, [tool]).answer("查订单 20261209001", [], system_prompt=SYSTEM))[2].rejected is False


class FakeKB:
    min_score = 0.52

    def __init__(self, best: float = 0.9):
        self.best = best

    def search(self, query: str) -> list[Hit]:
        return [Hit(Entry("charge", "充电大约需要 4 小时。"), self.best),
                Hit(Entry("brush", "边刷每 3 到 6 个月更换一次。"), 0.4)]

    def references(self, hits) -> str:
        return "\n".join(f"- {hit.entry.text}" for hit in hits)


def test_the_knowledge_base_is_searched_before_generating_and_the_hits_go_to_the_prompt():
    llm = ScriptedLLM(lambda messages: ["充电大概四个小时。"])
    items = run(Agent(llm, [], kb=FakeKB()).answer("充电要多久", [], system_prompt=SYSTEM))
    assert isinstance(items[0], Retrieved) and [h.entry.id for h in items[0].hits] == ["charge", "brush"]
    assert items[0].ms >= 0 and "".join(x for x in items if isinstance(x, str)) == "充电大概四个小时。"
    assert llm.contexts == ["- 充电大约需要 4 小时。\n- 边刷每 3 到 6 个月更换一次。"]


def test_when_nothing_in_the_knowledge_base_is_relevant_the_model_is_told_so():
    llm = ScriptedLLM(lambda messages: ["这个我查不到，建议转人工。"])
    run(Agent(llm, [], kb=FakeKB(best=0.3)).answer("能订机票吗", [], system_prompt=SYSTEM))
    assert llm.contexts == ["没有检索到相关条目。"]


def test_without_a_knowledge_base_nothing_is_retrieved_and_no_references_are_passed():
    llm = ScriptedLLM(lambda messages: ["好。"])
    items = run(Agent(llm, []).answer("你好", [], system_prompt=SYSTEM))
    assert not any(isinstance(x, Retrieved) for x in items) and llm.contexts == [None]


def test_a_failing_tool_raises():
    llm = ScriptedLLM(lambda messages: [ToolCall("create_ticket", {"order_id": "1", "issue": "坏了"})])
    with pytest.raises(RuntimeError, match="工单系统不可用"):
        run(Agent(llm, make_tools([], fail=True)).answer("建工单", [], system_prompt=SYSTEM))


def test_unknown_tools_and_bad_arguments_are_reported_back_to_the_model():
    for call, error in ((ToolCall("delete_everything", {}), "没有这个工具"),
                        (ToolCall("get_order", {"number": "1"}), "参数不合法")):
        llm = ScriptedLLM(lambda messages, call=call: [call] if len(messages) == 1 else ["请重新告诉我订单号。"])
        items = run(Agent(llm, make_tools([])).answer("查订单", [], system_prompt=SYSTEM))
        assert items[2].rejected and error in items[2].value["error"]
        assert llm.seen[1][-1]["role"] == "tool" and error in llm.seen[1][-1]["content"]


def test_a_tool_loop_that_never_ends_is_an_error():
    llm = ScriptedLLM(lambda messages: [ToolCall("get_order", {"order_id": "1"})])
    with pytest.raises(RuntimeError, match="最多"):
        run(Agent(llm, make_tools([]), max_rounds=2).answer("查订单", [], system_prompt=SYSTEM))
    assert len(llm.seen) == 3


def test_the_agent_passes_the_system_prompt_to_the_llm():
    llm = ScriptedLLM(lambda messages: ["好。"])
    run(Agent(llm).answer("你好", [], system_prompt=SYSTEM))
    assert llm.systems == [SYSTEM]


def test_the_agent_is_a_thin_layer_over_the_llm_protocol():
    assert isinstance(FakeLLM(), LLM)
    assert isinstance(ScriptedLLM(lambda m: []), LLM)
