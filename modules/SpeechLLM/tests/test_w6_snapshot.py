import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w6lab.candidates import Assessment, Candidate, Source, Variant
from w6lab.hf_snapshot import (
    SnapshotError,
    normalize_license,
    parse_repo_metadata,
    snapshot_candidate,
    summarize_config,
)

ENDPOINT = "https://hf-mirror.com"


class FakeFetcher:
    def __init__(self, json_map, text_map):
        self.json_map = json_map
        self.text_map = text_map
        self.requested = []

    def get_json(self, url):
        self.requested.append(url)
        if url not in self.json_map:
            raise SnapshotError(f"404 {url}")
        return self.json_map[url]

    def get_text(self, url):
        self.requested.append(url)
        return self.text_map.get(url)


def _candidate():
    return Candidate(
        key="demo",
        display_name="Demo",
        repo_id="org/demo",
        family="Demo",
        role="core",
        languages=("zh", "en"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="streaming-s2s",
        backbone="test backbone",
        audio_input="test input",
        audio_output="test output",
        codec="test codec",
        duplex_mechanism="test duplex",
        text_supervision="test text",
        tool_calling="none",
        latency_reported="未公开",
        latency_condition="—",
        runtime_vram_gb=None,
        runtime_requirement_note="—",
        license_notes="Apache-2.0",
        sources=(Source("https://example.com/card", "card"),),
        variants=(Variant("gguf", "org/demo-gguf", "GGUF", ("int4",), True, "q4"),),
        architecture=Assessment(4, "demo"),
        latency=Assessment(3, "demo"),
    )


def _meta(repo_id, *, sha, license="apache-2.0", license_name=None, params=1_000_000_000,
          storage=2_000_000_000, siblings=None, downloads=1234, likes=56):
    card = {"license": license}
    if license_name:
        card["license_name"] = license_name
    return {
        "id": repo_id,
        "sha": sha,
        "createdAt": "2026-01-01T00:00:00.000Z",
        "lastModified": "2026-02-01T00:00:00.000Z",
        "downloads": downloads,
        "likes": likes,
        "safetensors": {"total": params} if params is not None else None,
        "usedStorage": storage,
        "cardData": card,
        "tags": [f"license:{license}"],
        "siblings": siblings if siblings is not None else [
            {"rfilename": "LICENSE"},
            {"rfilename": "config.json"},
            {"rfilename": "model.safetensors", "size": 1_500_000_000},
        ],
    }


def test_parse_repo_metadata_extracts_sizes_and_license_files():
    meta = _meta(
        "org/demo", sha="abc123",
        siblings=[
            {"rfilename": "LICENSE"},
            {"rfilename": "config.json"},
            {"rfilename": "weights-Q4_K_M.gguf", "size": 2_000_000_000},
            {"rfilename": "model.safetensors", "size": 1_500_000_000},
        ],
        storage=4_000_000_000,
    )
    parsed = parse_repo_metadata(meta)
    assert parsed["revision"] == "abc123"
    assert parsed["params"] == 1_000_000_000
    assert parsed["storage_gb"] == pytest.approx(4.0)
    assert parsed["license_files"] == ["LICENSE"]
    assert parsed["gguf_files"] == [{"name": "weights-Q4_K_M.gguf", "size_gb": pytest.approx(2.0)}]
    assert parsed["downloads"] == 1234
    assert parsed["likes"] == 56
    assert parsed["last_modified"] == "2026-02-01T00:00:00.000Z"


@pytest.mark.parametrize(
    "declared,license_name,text,expected_id,expected_status",
    [
        ("apache-2.0", None, None, "Apache-2.0", "allowed"),
        ("other", "apache-2.0", None, "Apache-2.0", "allowed"),
        ("mit", None, None, "MIT", "allowed"),
        ("cc-by-4.0", None, None, "CC-BY-4.0", "allowed"),
        ("cc-by-nc-4.0", None, None, "CC-BY-NC-4.0", "non_commercial"),
        ("other", "qwen-research", "FOR NON-COMMERCIAL PURPOSES ONLY", "Qwen Research License", "non_commercial"),
        ("other", "lfm1.0", "Commercial Use ... Threshold ... 10 million", "LFM Open License v1.0", "allowed_with_conditions"),
        ("other", None, None, "Unknown", "unknown"),
        (None, None, None, "Unknown", "unknown"),
    ],
)
def test_normalize_license(declared, license_name, text, expected_id, expected_status):
    result = normalize_license(declared, license_name, text)
    assert result["id"] == expected_id
    assert result["commercial_status"] == expected_status


def test_normalize_license_records_conditions_for_lfm_and_qwen():
    lfm = normalize_license("other", "lfm1.0", "Threshold ... 10 million")
    assert "1000" in lfm["notes"] or "10 million" in lfm["notes"]
    qwen = normalize_license("other", "qwen-research", "")
    assert "非商业" in qwen["notes"]


def test_summarize_config_keeps_selected_scalars_and_nested_paths():
    config = {
        "model_type": "demo",
        "hidden_size": 1024,
        "audio_config": {"num_hidden_layers": 24, "suppress_tokens": [1, 2, 3]},
        "thinker_config": {"text_config": {"num_hidden_layers": 36, "hidden_size": 2048}},
        "seconds_per_chunk": 2,
    }
    summary = summarize_config(config)
    assert summary["model_type"] == "demo"
    assert summary["hidden_size"] == 1024
    assert summary["audio_config.num_hidden_layers"] == 24
    assert summary["thinker_config.text_config.num_hidden_layers"] == 36
    assert summary["thinker_config.text_config.hidden_size"] == 2048
    assert summary["seconds_per_chunk"] == 2
    assert all("suppress_tokens" not in key for key in summary)


def test_snapshot_candidate_pins_revision_and_falls_back_to_variant_config():
    candidate = _candidate()
    config_payload = {"model_type": "demo", "hidden_size": 1024}
    variant_config_url = f"{ENDPOINT}/org/demo-gguf/resolve/sha-gguf/config.json"
    primary_config_url = f"{ENDPOINT}/org/demo/resolve/sha-primary/config.json"
    license_url = f"{ENDPOINT}/org/demo/resolve/sha-primary/LICENSE"
    fetcher = FakeFetcher(
        json_map={
            f"{ENDPOINT}/api/models/org/demo?blobs=true": _meta("org/demo", sha="sha-primary"),
            f"{ENDPOINT}/api/models/org/demo-gguf?blobs=true": _meta(
                "org/demo-gguf", sha="sha-gguf", params=None, storage=500_000_000),
        },
        text_map={
            license_url: "Apache License Version 2.0",
            variant_config_url: json.dumps(config_payload),
        },
    )

    record = snapshot_candidate(candidate, fetcher, endpoint=ENDPOINT,
                                fetched_at="2026-12-14T00:00:00Z")

    assert record["key"] == "demo"
    assert record["snapshot"]["fetched_at"] == "2026-12-14T00:00:00Z"
    assert record["snapshot"]["primary"]["revision"] == "sha-primary"
    assert record["snapshot"]["variants"]["gguf"]["revision"] == "sha-gguf"
    assert record["snapshot"]["license"]["file"]["found"] is True
    assert record["snapshot"]["license"]["file"]["sha256"] == hashlib.sha256(
        b"Apache License Version 2.0").hexdigest()
    assert record["snapshot"]["license"]["normalized"]["id"] == "Apache-2.0"
    assert record["snapshot"]["config"]["found"] is True
    assert record["snapshot"]["config"]["source_repo_id"] == "org/demo-gguf"
    assert record["snapshot"]["config"]["summary"] == {"model_type": "demo", "hidden_size": 1024}
    assert license_url in fetcher.requested
    assert primary_config_url in fetcher.requested
    assert variant_config_url in fetcher.requested


def test_snapshot_candidate_records_missing_license_and_config():
    candidate = _candidate()
    meta = _meta("org/demo", sha="sha-primary", siblings=[{"rfilename": "model.safetensors"}])
    fetcher = FakeFetcher(
        json_map={
            f"{ENDPOINT}/api/models/org/demo?blobs=true": meta,
            f"{ENDPOINT}/api/models/org/demo-gguf?blobs=true": _meta(
                "org/demo-gguf", sha="sha-gguf", siblings=[]),
        },
        text_map={},
    )

    record = snapshot_candidate(candidate, fetcher, endpoint=ENDPOINT,
                                fetched_at="2026-12-14T00:00:00Z")

    license_info = record["snapshot"]["license"]
    assert license_info["file"]["found"] is False
    assert license_info["normalized"]["id"] == "Apache-2.0"
    assert record["snapshot"]["config"]["found"] is False
    assert record["snapshot"]["config"]["summary"] == {}
