"""工具：大模型可以调用的一个操作。

一个工具由三样东西组成：名字和说明（交给模型，让它决定什么时候调用）、参数模型（一个 pydantic 模型，
同时用来生成参数的 JSON Schema 和在执行前校验模型给的参数）、执行函数（拿到校验过的参数，返回结果）。
参数只定义这一次。

grounded 列出必须出自用户原话的参数（比如订单号）：模型有时会编一个看起来合理的订单号。
调用前用 ungrounded() 检查这些参数是不是真的在用户说过的话里，不在就不执行，由编排把原因告诉模型。
"""

from typing import Any, Callable, Sequence

from pydantic import BaseModel

from ..services.llm import ToolCall, ToolSpec


class Tool:
    def __init__(self, name: str, description: str, arguments: type[BaseModel], run: Callable[[BaseModel], Any],
                 grounded: Sequence[str] = ()):
        self.spec = ToolSpec(name, description, arguments.model_json_schema())
        self.grounded = tuple(grounded)
        self._arguments = arguments
        self._run = run

    def ungrounded(self, arguments: dict[str, Any], said: str) -> list[str]:
        """返回取值没有出现在用户原话（said）里的那些参数名。空值也算没有依据。"""
        return [name for name in self.grounded
                if not str(arguments.get(name) or "").strip() or str(arguments.get(name)) not in said]

    def __call__(self, call: ToolCall) -> Any:
        """校验参数并执行。模型给的参数不合法时抛出 ValidationError。"""
        return self._run(self._arguments.model_validate(call.arguments))
