# 陪伴助手评测集

`scenarios.json` 是文本级多会话评测的输入。每个场景：

- `sessions`：按顺序跑的用户会话；每项有 `user` 和 `turns`（用户说的话）。助手回复由模型生成，
  会话结束后按真实流程抽取记忆。
- `probes`：所有会话结束后的记忆探针；`expect` 里的字符串必须出现在回复里才算通过；
  可选 `forbid`（回复不能出现的词）；可选 `event_date`（如
  `{"kind": "event", "contains": "面试", "days_from_now": 1}`），检查该用户记忆里
  对应条目的 `event_date` 距今天的天数。
- `isolation`：另一个用户问同样的问题；`not_expect` 里的字符串不能出现。
- `persona_forbidden`：可选，覆盖默认的跳出角色词表。

跑法：

```bash
python -m rawpipe eval-companion --set data/companion
```

评测用临时记忆库（`runs/companion/<时间戳>/memory.db`），不碰 `data/companion/memory.db`。
