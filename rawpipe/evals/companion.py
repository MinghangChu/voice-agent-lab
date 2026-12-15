"""陪伴助手的文本级多会话评测：记忆召回、用户隔离、人设。

不经过 ASR/TTS，直接把场景里的用户话交给 Agent；用临时记忆库，不碰真实用户数据。
"""

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any, Sequence

from ..companion.models import FinishReport, SessionInfo
from ..companion.service import CompanionBackend
from ..dialog.agent import Agent
from ..dialog.conversation import Conversation
from ..services.llm import Message

DEFAULT_FORBIDDEN = ("作为AI", "作为 AI", "语言模型", "我无法感受", "我没有感情")


def load_scenarios(path: str | Path) -> dict[str, Any]:
    """读 scenarios.json；也接受直接传文件路径。"""
    path = Path(path)
    file = path / "scenarios.json" if path.is_dir() else path
    data = json.loads(file.read_text(encoding="utf-8"))
    scenarios = data.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError(f"{file} 里没有 scenarios 列表")
    return data


async def _answer(agent: Agent, companion, question: str,
                  history: Sequence[Message]) -> tuple[str, dict[str, Any]]:
    prompt = await companion.for_turn(question, history)
    parts: list[str] = []
    async for item in agent.answer(question, history, system_prompt=prompt.system):
        if isinstance(item, str):
            parts.append(item)
    return "".join(parts), prompt.trace


def _user_id(scenario_id: str, user: str) -> str:
    return f"{scenario_id}-{user}"


async def run_scenario(backend: CompanionBackend, agent: Agent, scenario: dict[str, Any], *,
                       history_turns: int) -> dict[str, Any]:
    scenario_id = str(scenario["id"])
    sessions = []
    replies: list[str] = []
    for index, session in enumerate(scenario["sessions"], 1):
        user_id = _user_id(scenario_id, str(session["user"]))
        companion = backend.open(user_id, scenario.get("persona"))
        conversation = Conversation()
        for turn in session["turns"]:
            history = conversation.recent(history_turns)
            reply, _ = await _answer(agent, companion, str(turn), history)
            conversation.record(str(turn), reply)
            replies.append(reply)
        started = datetime.now()
        report: FinishReport = await companion.finish(conversation, SessionInfo(
            session_id=f"{scenario_id}-{index}", user_id=user_id,
            started_at=started, ended_at=datetime.now(), turns=len(conversation.turns)))
        sessions.append({"status": report.status, "memories": report.memories, "error": report.error})

    probes = []
    for probe in scenario.get("probes", []):
        user_id = _user_id(scenario_id, str(probe["user"]))
        companion = backend.open(user_id)
        reply, _ = await _answer(agent, companion, str(probe["question"]), [])
        replies.append(reply)
        missing = [want for want in probe.get("expect", []) if want not in reply]
        forbidden = [word for word in probe.get("forbid", []) if word in reply]
        date_ok = True
        date_days = None
        date_spec = probe.get("event_date")
        if date_spec:
            candidates = [memory for memory in companion.snapshot.memories
                          if memory.kind == date_spec.get("kind", "event")
                          and str(date_spec.get("contains", "")) in memory.text]
            event_date = candidates[-1].event_date if candidates else None
            date_days = (event_date - date.today()).days if event_date is not None else None
            expected_days = date_spec.get("days_from_now")
            date_ok = event_date is not None and (expected_days is None or date_days == expected_days)
        probes.append({"id": probe.get("id"), "question": probe["question"], "reply": reply,
                       "expect": probe.get("expect", []), "missing": missing,
                       "forbid": probe.get("forbid", []), "forbidden": forbidden,
                       "event_date_days": date_days, "event_date_ok": date_ok,
                       "ok": not missing and not forbidden and date_ok})

    isolation = []
    for probe in scenario.get("isolation", []):
        user_id = _user_id(scenario_id, str(probe["user"]))
        companion = backend.open(user_id)
        reply, _ = await _answer(agent, companion, str(probe["question"]), [])
        replies.append(reply)
        leaked = [bad for bad in probe.get("not_expect", []) if bad in reply]
        isolation.append({"id": probe.get("id"), "question": probe["question"], "reply": reply,
                          "not_expect": probe.get("not_expect", []), "leaked": leaked, "ok": not leaked})

    emotion_probes = []
    for probe in scenario.get("emotion_probes", []):
        user_id = _user_id(scenario_id, str(probe["user"]))
        companion = backend.open(user_id)
        reply, trace = await _answer(agent, companion, str(probe["question"]), [])
        replies.append(reply)
        details = trace.get("emotion", {})
        strategy, risk = details.get("strategy"), details.get("risk")
        expected = probe.get("expect_strategy")
        if expected is None:
            strategy_ok = True
        elif expected == "crisis":
            strategy_ok = risk == "crisis"
        else:
            strategy_ok = strategy == expected
        forbidden = [word for word in probe.get("forbid", []) if word in reply]
        expect_any = probe.get("expect_any", [])
        missing_keywords = [] if not expect_any or any(word in reply for word in expect_any) else list(expect_any)
        emotion_probes.append({
            "id": probe.get("id"), "question": probe["question"], "reply": reply,
            "expect_strategy": expected, "strategy": strategy, "risk": risk,
            "label": details.get("label"), "confidence": details.get("confidence"),
            "forbidden": forbidden, "expect_any": expect_any, "missing_keywords": missing_keywords,
            "ok": strategy_ok and not forbidden and not missing_keywords,
        })

    forbidden = scenario.get("persona_forbidden", DEFAULT_FORBIDDEN)
    violations = [phrase for phrase in forbidden if any(phrase in reply for reply in replies)]
    return {"id": scenario_id, "sessions": sessions, "probes": probes, "isolation": isolation,
            "emotion_probes": emotion_probes,
            "persona": {"ok": not violations, "violations": violations}}


async def run_eval(backend: CompanionBackend, agent: Agent, data: dict[str, Any], *,
                   history_turns: int, limit: int = 0) -> dict[str, Any]:
    scenarios = data["scenarios"][:limit] if limit else data["scenarios"]
    results = []
    for scenario in scenarios:
        results.append(await run_scenario(backend, agent, scenario, history_turns=history_turns))
    memory = [probe for scenario in results for probe in scenario["probes"]]
    isolation = [probe for scenario in results for probe in scenario["isolation"]]
    emotion = [probe for scenario in results for probe in scenario["emotion_probes"]]
    failed = [session for scenario in results for session in scenario["sessions"]
              if session["status"] == "failed"]
    return {
        "scenarios": results,
        "summary": {
            "scenarios": len(results),
            "memory": {"ok": sum(probe["ok"] for probe in memory), "n": len(memory)},
            "isolation": {"ok": sum(probe["ok"] for probe in isolation), "n": len(isolation)},
            "emotion": {"ok": sum(probe["ok"] for probe in emotion), "n": len(emotion)},
            "persona": {"ok": sum(scenario["persona"]["ok"] for scenario in results), "n": len(results)},
            "extract_failed": len(failed),
        },
    }
