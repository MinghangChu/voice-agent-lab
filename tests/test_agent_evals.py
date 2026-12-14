"""工具调用评测的打分规则。"""

from rawpipe.evals.tools import score_tools
from rawpipe.services.llm import ToolRecord

EXPECT = [{"name": "get_order", "arguments": {"order_id": "20261209001"}}]


def record(name, **arguments):
    return ToolRecord(name, arguments, {}, 0.0)


def test_a_rejected_call_did_not_run_so_it_is_counted_separately():
    rejected = ToolRecord("create_ticket", {"order_id": "1"}, {"error": "…"}, 0.0, rejected=True)
    assert score_tools([rejected], [], ()) == []
    assert score_tools([rejected], [{"name": "create_ticket", "arguments": {}}], ()) == [
        "没有调用 create_ticket，参数 {}"]


MISSING = "没有调用 get_order，参数 {'order_id': '20261209001'}"


def test_every_expected_call_must_happen_with_matching_arguments():
    assert score_tools([record("get_order", order_id="20261209001")], EXPECT, ()) == []
    assert score_tools([record("get_order", order_id="20261209002")], EXPECT, ()) == [MISSING]
    assert score_tools([], EXPECT, ()) == [MISSING]


def test_an_expected_value_may_be_part_of_the_actual_one():
    expect = [{"name": "create_ticket", "arguments": {"issue": "噪音"}}]
    assert score_tools([record("create_ticket", order_id="1", issue="机器噪音很大")], expect, ()) == []


def test_calls_outside_the_expectation_fail_unless_they_are_allowed():
    assert score_tools([record("get_order", order_id="x"), record("create_ticket", order_id="x", issue="y")],
                       [{"name": "create_ticket", "arguments": {}}], ("get_order",)) == []
    assert score_tools([record("get_order", order_id="x")], [], ()) == ["不该调用的时候调用了 get_order"]
    assert score_tools([record("transfer_to_agent", reason="r")], EXPECT, ()) == [MISSING, "多调用了 transfer_to_agent"]


def test_nothing_is_expected_and_nothing_was_called():
    assert score_tools([], [], ()) == []
