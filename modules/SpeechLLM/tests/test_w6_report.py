import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w6lab.report import (
    load_candidates,
    regenerate_report,
    write_candidates,
    write_meta,
)


def _record(key="demo", *, role="core", chinese=True, license_status="allowed", local_params=9e9):
    return {
        "key": key,
        "display_name": f"Model {key}",
        "family": "demo",
        "role": role,
        "repo_id": f"org/{key}",
        "languages": ["zh", "en"],
        "chinese_speech_in": chinese,
        "chinese_speech_out": chinese,
        "form": "native-full-duplex" if role == "core" else "engineering-reference",
        "architecture": {
            "backbone": "backbone",
            "audio_input": "input",
            "audio_output": "output",
            "codec": "codec",
            "duplex_mechanism": "duplex",
            "text_supervision": "text",
            "tool_calling": "none",
        },
        "latency": {"reported": "未公开", "condition": "—"},
        "runtime": {"official_vram_gb": 11.0, "note": ""},
        "license_notes": "Apache-2.0",
        "assessments": {
            "architecture": {"score": 4, "rationale": "good"},
            "latency": {"score": 3, "rationale": "ok"},
        }
        if role == "core"
        else {"architecture": None, "latency": None},
        "sources": [{"url": "https://example.com/card", "note": "card"}],
        "variants": [{"label": "int4", "precisions": ["int4"], "usable_for_s2s": True}],
        "snapshot": {
            "fetched_at": "2026-12-14T00:00:00.000Z",
            "primary": {
                "repo_id": f"org/{key}",
                "revision": "abc123",
                "params": local_params,
                "storage_gb": 20.0,
                "downloads": 100_000,
                "likes": 1_000,
                "last_modified": "2026-11-01T00:00:00.000Z",
            },
            "variants": {},
            "license": {
                "normalized": {"id": "Apache-2.0", "commercial_status": license_status},
                "file": {"found": True, "name": "LICENSE", "sha256": "deadbeef"},
            },
            "config": {"found": True, "source_repo_id": f"org/{key}", "summary": {}},
        },
    }


def test_regenerate_report_writes_all_outputs_and_ranks(tmp_path: Path):
    records = [
        _record("alpha"),
        _record("beta", chinese=False),
        _record("ref", role="engineering-reference"),
    ]
    write_candidates(records, tmp_path / "candidates.jsonl")
    write_meta({"endpoint": "https://hf-mirror.com", "collected_at": "2026-12-14T00:00:00Z"},
               tmp_path / "meta.json")

    regenerate_report(tmp_path)

    assert load_candidates(tmp_path / "candidates.jsonl") == records
    with open(tmp_path / "comparison.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["key"] for row in rows] == ["alpha", "beta", "ref"]
    alpha = rows[0]
    assert alpha["eligible"] == "true"
    assert alpha["rank"] == "1"
    assert rows[1]["eligible"] == "false"
    assert rows[1]["rank"] == ""
    assert rows[2]["role"] == "engineering-reference"
    assert rows[2]["weighted_score"] == ""

    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "Model alpha" in markdown
    assert "Model beta" in markdown
    assert "权重敏感性" in markdown

    meta = json.loads((tmp_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["weights"]
    assert meta["sensitivity"]["scenario_count"] == 20
    assert meta["constraints"]["vram_gb"] == 11.0

    csv_before = (tmp_path / "comparison.csv").read_bytes()
    md_before = (tmp_path / "comparison.md").read_bytes()
    regenerate_report(tmp_path)
    assert (tmp_path / "comparison.csv").read_bytes() == csv_before
    assert (tmp_path / "comparison.md").read_bytes() == md_before


def test_report_escapes_markdown_pipes(tmp_path: Path):
    record = _record("pipe")
    record["architecture"]["duplex_mechanism"] = "a | b"
    write_candidates([record], tmp_path / "candidates.jsonl")
    write_meta({}, tmp_path / "meta.json")
    regenerate_report(tmp_path)
    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert "a \\| b" in markdown
