"""硬门槛、加权评分和权重敏感性检查。"""

from __future__ import annotations

import math
from datetime import datetime

from .candidates import CORE_FORMS
from .resources import LocalConstraints, assess_resources

WEIGHTS = {
    "architecture": 0.30,
    "latency": 0.25,
    "resource": 0.20,
    "license": 0.10,
    "community": 0.15,
}
COMMERCIAL_ALLOWED = {"allowed", "allowed_with_conditions"}
RESOURCE_TIER_SCORES = {"A": 5, "B": 3, "C": 1}
LICENSE_STATUS_SCORES = {
    "allowed": 5,
    "allowed_with_conditions": 4,
    "non_commercial": 1,
    "unknown": 1,
}


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def community_score(primary: dict, fetched_at: str) -> float:
    downloads = max(0, primary.get("downloads") or 0)
    likes = max(0, primary.get("likes") or 0)
    norm_downloads = min(1.0, math.log10(downloads + 1) / 6)
    norm_likes = min(1.0, math.log10(likes + 1) / 4)

    fetched = _parse_time(fetched_at)
    modified = _parse_time(primary.get("last_modified"))
    recency = 0.0
    if fetched is not None and modified is not None:
        age_days = max(0, (fetched - modified).days)
        if age_days <= 180:
            recency = 1.0
        elif age_days <= 365:
            recency = 0.7
        elif age_days <= 730:
            recency = 0.4
        else:
            recency = 0.15
    score = 1 + 4 * (0.5 * norm_downloads + 0.3 * norm_likes + 0.2 * recency)
    return round(score, 3)


def _weighted(scores: dict[str, float], weights: dict[str, float]) -> float:
    return sum(weights[key] * scores[key] for key in weights)


def evaluate_record(record: dict, constraints: LocalConstraints = LocalConstraints()) -> dict:
    resources = assess_resources(record, constraints)
    license_status = record["snapshot"]["license"]["normalized"]["commercial_status"]
    gates = {
        "chinese_s2s": bool(record["chinese_speech_in"] and record["chinese_speech_out"]),
        "license_commercial": license_status in COMMERCIAL_ALLOWED,
        "s2s_form": record["form"] in CORE_FORMS,
        "local_deployable": resources["local_tier"] in ("A", "B"),
    }
    architecture = record["assessments"]["architecture"]
    latency = record["assessments"]["latency"]
    if architecture is None or latency is None:
        raise ValueError(f"{record['key']} 缺少架构/延迟评分")
    scores = {
        "architecture": float(architecture["score"]),
        "latency": float(latency["score"]),
        "resource": float(RESOURCE_TIER_SCORES[resources["local_tier"]]),
        "license": float(LICENSE_STATUS_SCORES[license_status]),
        "community": community_score(record["snapshot"]["primary"], record["snapshot"]["fetched_at"]),
    }
    return {
        "resources": resources,
        "gates": gates,
        "scores": scores,
        "weighted_score": _weighted(scores, WEIGHTS),
        "eligible": all(gates.values()),
    }


def score_records(records: list[dict],
                  constraints: LocalConstraints = LocalConstraints()) -> list[dict]:
    rows = []
    for record in records:
        if record["role"] != "core":
            continue
        derived = evaluate_record(record, constraints)
        rows.append({
            "key": record["key"],
            **derived,
        })
    eligible = sorted(
        (row for row in rows if row["eligible"]),
        key=lambda row: (-row["weighted_score"], row["key"]),
    )
    ranks = {row["key"]: index + 1 for index, row in enumerate(eligible)}
    for row in rows:
        row["rank"] = ranks.get(row["key"]) if row["eligible"] else None
    return rows


def weight_sensitivity(records: list[dict], delta: float = 0.05,
                       constraints: LocalConstraints = LocalConstraints()) -> list[dict]:
    core = [record for record in records if record["role"] == "core"]
    evaluated = {record["key"]: evaluate_record(record, constraints) for record in core}
    baseline_top = _top_eligible(core, evaluated, WEIGHTS)
    scenarios = []
    for donor in WEIGHTS:
        for receiver in WEIGHTS:
            if donor == receiver:
                continue
            weights = dict(WEIGHTS)
            weights[donor] -= delta
            weights[receiver] += delta
            if min(weights.values()) < 0:
                continue
            top = _top_eligible(core, evaluated, weights)
            scenarios.append({
                "from": donor,
                "to": receiver,
                "top_key": top,
                "top_changed": top != baseline_top,
            })
    return scenarios


def _top_eligible(core: list[dict], evaluated: dict[str, dict],
                  weights: dict[str, float]) -> str | None:
    eligible = []
    for record in core:
        derived = evaluated[record["key"]]
        if not derived["eligible"]:
            continue
        eligible.append((
            -_weighted(derived["scores"], weights),
            record["key"],
        ))
    if not eligible:
        return None
    return min(eligible)[1]
