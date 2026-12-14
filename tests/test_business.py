"""假的售后业务后端和三个工具。"""

import pytest

from rawpipe.dialog.business import Order, SupportDesk, support_tools
from rawpipe.services.llm import ToolCall

ORDER = {"order_id": "20261209001", "item": "小净 X1 扫地机器人", "amount": 2499, "status": "已发货",
         "tracking": "顺丰 SF1234567890", "placed_at": "2026-12-09"}


def call(name, **arguments):
    return ToolCall(name, arguments)


def test_an_order_is_found_by_its_number_and_a_missing_one_is_reported():
    tools = {t.spec.name: t for t in support_tools(SupportDesk([Order(**ORDER)]))}
    assert tools["get_order"](call("get_order", order_id="20261209001")) == ORDER
    assert tools["get_order"](call("get_order", order_id="999")) == {"error": "没有这个订单"}


def test_tickets_are_numbered_in_order_and_need_an_existing_order():
    desk = SupportDesk([Order(**ORDER)])
    tools = {t.spec.name: t for t in support_tools(desk)}
    assert tools["create_ticket"](call("create_ticket", order_id="20261209001", issue="开不了机")) == {
        "ticket_id": "T1", "status": "已受理"}
    assert tools["create_ticket"](call("create_ticket", order_id="20261209001", issue="有划痕"))["ticket_id"] == "T2"
    assert [t.issue for t in desk.tickets] == ["开不了机", "有划痕"]
    assert tools["create_ticket"](call("create_ticket", order_id="999", issue="坏了")) == {
        "error": "没有这个订单，没有建工单"}


def test_a_transfer_is_recorded_and_tells_the_queue_position():
    desk = SupportDesk([Order(**ORDER)])
    tools = {t.spec.name: t for t in support_tools(desk)}
    assert tools["transfer_to_agent"](call("transfer_to_agent", reason="用户要求")) == {
        "queue_position": 1, "wait_minutes": 3}
    assert desk.transfers == ["用户要求"]


@pytest.mark.parametrize("name, arguments", [
    ("get_order", {"order_id": ""}), ("create_ticket", {"order_id": "1", "issue": ""}),
    ("transfer_to_agent", {"reason": ""}), ("get_order", {"number": "1"})])
def test_empty_or_unknown_arguments_are_rejected(name, arguments):
    with pytest.raises(ValueError):
        {t.spec.name: t for t in support_tools(SupportDesk([]))}[name](call(name, **arguments))


def test_the_definitions_sent_to_the_model_name_every_argument():
    specs = [t.spec for t in support_tools(SupportDesk([]))]
    assert [s.name for s in specs] == ["get_order", "create_ticket", "transfer_to_agent"]
    assert specs[1].parameters["required"] == ["order_id", "issue"]
    assert specs[0].parameters["required"] == ["order_id"]
    assert all(s.description for s in specs)
