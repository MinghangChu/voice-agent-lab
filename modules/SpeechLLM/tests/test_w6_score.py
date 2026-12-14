import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w6lab.score import (
    WEIGHTS,
    community_score,
    evaluate_record,
    score_records,
    weight_sensitivity,
)


def _record(
    key="demo",
    *,
    chinese_in=True,
    chinese_out=True,
    form="native-full-duplex",
    arch=5,
    lat=4,
    params=9_000_000_000,
    storage_gb=22.0,
    variants=({"label": "int4", "precisions": ["int4"], "usable_for_s2s": True},),
    runtime=11.0,
    license_status="allowed",
    downloads=100_000,
    likes=1_000,
    last_modified="2026-11-01T00:00:00.000Z",
    fetched_at="2026-12-14T00:00:00.000Z",
):
    record = {
        "key": key,
        "display_name": key,
        "role": "core",
        "chinese_speech_in": chinese_in,
        "chinese_speech_out": chinese_out,
        "form": form,
        "runtime": {"official_vram_gb": runtime, "note": ""},
        "variants": list(variants),
        "assessments": {
            "architecture": {"score": arch, "rationale": "r"},
            "latency": {"score": lat, "rationale": "r"},
        },
        "sources": [{"url": "https://example.com", "note": "card"}],
        "snapshot": {
            "fetched_at": fetched_at,
            "primary": {
                "params": params,
                "storage_gb": storage_gb,
                "downloads": downloads,
                "likes": likes,
                "last_modified": last_modified,
            },
            "license": {"normalized": {"commercial_status": license_status}},
        },
    }
    return record


def test_evaluate_record_computes_gates_scores_and_weighted_total():
    result = evaluate_record(_record())
    assert result["gates"] == {
        "chinese_s2s": True,
        "license_commercial": True,
        "s2s_form": True,
        "local_deployable": True,
    }
    assert result["eligible"] is True
    assert result["resources"]["local_tier"] == "B"
    scores = result["scores"]
    assert scores["architecture"] == 5
    assert scores["latency"] == 4
    assert scores["resource"] == 3
    assert scores["license"] == 5
    expected = sum(WEIGHTS[key] * scores[key] for key in WEIGHTS)
    assert result["weighted_score"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "overrides,gate_name",
    [
        ({"chinese_out": False}, "chinese_s2s"),
        ({"license_status": "non_commercial"}, "license_commercial"),
        ({"license_status": "unknown"}, "license_commercial"),
        ({"form": "engineering-reference"}, "s2s_form"),
        ({"storage_gb": 30.0}, "local_deployable"),
        ({"params": 35_000_000_000}, "local_deployable"),
    ],
)
def test_hard_gates_reject_candidates(overrides, gate_name):
    result = evaluate_record(_record(**overrides))
    assert result["gates"][gate_name] is False
    assert result["eligible"] is False


def test_community_score_rewards_traffic_and_freshness():
    fresh = community_score({"downloads": 100_000, "likes": 1_000,
                             "last_modified": "2026-11-01T00:00:00.000Z"},
                            "2026-12-14T00:00:00.000Z")
    old = community_score({"downloads": 100_000, "likes": 1_000,
                           "last_modified": "2024-01-01T00:00:00.000Z"},
                          "2026-12-14T00:00:00.000Z")
    empty = community_score({"downloads": 0, "likes": 0, "last_modified": None},
                            "2026-12-14T00:00:00.000Z")
    assert fresh > old
    assert 1.0 <= empty <= 5.0
    assert fresh == pytest.approx(community_score(
        {"downloads": 100_000, "likes": 1_000, "last_modified": "2026-11-01T00:00:00.000Z"},
        "2026-12-14T00:00:00.000Z"))


def test_score_records_ranks_only_eligible_and_preserves_ineligible():
    good = _record("good", arch=4, runtime=7.0)
    bad = _record("bad", chinese_out=False)
    rows = score_records([bad, good])
    by_key = {row["key"]: row for row in rows}
    assert by_key["good"]["eligible"] is True
    assert by_key["good"]["rank"] == 1
    assert by_key["bad"]["eligible"] is False
    assert by_key["bad"]["rank"] is None


def test_weight_sensitivity_detects_top_flip():
    a = _record("a", arch=5, lat=4, runtime=9.0)   # resource B -> 3, baseline 2.1
    b = _record("b", arch=4, lat=4, runtime=7.0)   # resource A -> 5, baseline 2.2
    records = [a, b]
    baseline = score_records(records)
    assert {row["key"]: row["rank"] for row in baseline} == {"a": 2, "b": 1}

    scenarios = weight_sensitivity(records, delta=0.05)
    assert len(scenarios) == 20
    assert any(s["from"] == "resource" and s["to"] == "architecture" and s["top_key"] == "a"
               and s["top_changed"] for s in scenarios)
