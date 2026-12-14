"""假的售后业务后端，以及建立在它上面的三个工具。

后端是一个内存对象（SupportDesk）：订单从 data/business/orders.json 读入，工单和转人工的记录只在内存里，
每次建出来的后端都从初始数据开始。三个工具交给大模型（查订单、建工单、转人工），
参数模型同时给出交给模型的参数说明和执行前的校验（见 tools.py）。
"""

import json
from pathlib import Path

from pydantic import BaseModel, Field

from .tools import Tool

ORDERS_FILE = Path("data/business/orders.json")
HUMAN_WAIT_MINUTES = 3


class Order(BaseModel):
    order_id: str
    item: str
    amount: int
    status: str
    tracking: str | None = None
    placed_at: str


class Ticket(BaseModel):
    ticket_id: str
    order_id: str
    issue: str


class OrderArgs(BaseModel):
    order_id: str = Field(min_length=1, description="订单号，11 位数字。必须是用户自己说出来的订单号，用户没有说就先向用户询问，不能猜")


class GetOrderArgs(OrderArgs):
    pass


class CreateTicketArgs(OrderArgs):
    issue: str = Field(min_length=1, description="用户遇到的问题，用一句话概括")


class TransferArgs(BaseModel):
    reason: str = Field(min_length=1, description="转人工的原因")


class SupportDesk:
    def __init__(self, orders: list[Order]) -> None:
        self.orders = {order.order_id: order for order in orders}
        self.tickets: list[Ticket] = []
        self.transfers: list[str] = []

    @classmethod
    def load(cls, path: Path = ORDERS_FILE) -> "SupportDesk":
        return cls([Order(**item) for item in json.loads(path.read_text(encoding="utf-8"))])

    def get_order(self, args: GetOrderArgs) -> dict:
        order = self.orders.get(args.order_id)
        if order is None:
            return {"error": "没有这个订单"}
        return order.model_dump()

    def create_ticket(self, args: CreateTicketArgs) -> dict:
        if args.order_id not in self.orders:
            return {"error": "没有这个订单，没有建工单"}
        ticket = Ticket(ticket_id=f"T{len(self.tickets) + 1}", order_id=args.order_id, issue=args.issue)
        self.tickets.append(ticket)
        return {"ticket_id": ticket.ticket_id, "status": "已受理"}

    def transfer_to_agent(self, args: TransferArgs) -> dict:
        self.transfers.append(args.reason)
        return {"queue_position": len(self.transfers), "wait_minutes": HUMAN_WAIT_MINUTES}


def support_tools(desk: SupportDesk) -> list[Tool]:
    return [
        Tool("get_order", "按订单号查询订单的商品、金额和物流状态", GetOrderArgs, desk.get_order,
             grounded=("order_id",)),
        Tool("create_ticket", "用户的问题需要售后跟进时（退货、换货、维修、少件、投诉），创建一张售后工单",
             CreateTicketArgs, desk.create_ticket, grounded=("order_id",)),
        Tool("transfer_to_agent", "把当前通话转给人工客服。用户明确要求找人工时调用", TransferArgs, desk.transfer_to_agent),
    ]
