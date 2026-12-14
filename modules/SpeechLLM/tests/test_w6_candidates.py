import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w6lab.candidates import CANDIDATES, to_payload, validate_candidates


def test_registry_is_consistent_and_covers_required_candidates():
    validate_candidates(CANDIDATES)
    core = [candidate for candidate in CANDIDATES if candidate.role == "core"]
    assert len(core) >= 4
    keys = {candidate.key for candidate in CANDIDATES}
    assert len(keys) == len(CANDIDATES)
    assert {
        "minicpm-o-4.5",
        "minicpm-o-2.6",
        "step-audio-2-mini",
        "qwen2.5-omni-3b",
        "qwen2.5-omni-7b",
        "qwen3-omni-30b-a3b",
        "moshi",
        "lfm3-omni-2b",
    } <= keys
    assert any(candidate.role == "engineering-reference" for candidate in CANDIDATES)
    for candidate in core:
        assert candidate.sources
        assert all(source.url.startswith("https://") for source in candidate.sources)
        assert candidate.architecture is not None
        assert candidate.latency is not None
        assert 1 <= candidate.architecture.score <= 5
        assert 1 <= candidate.latency.score <= 5
        assert candidate.license_notes.strip()
    payload = to_payload(core[0])
    assert payload["key"] == core[0].key
    assert payload["assessments"]["architecture"]["score"] == core[0].architecture.score


def test_validate_rejects_duplicate_keys():
    with pytest.raises(ValueError):
        validate_candidates((CANDIDATES[0], CANDIDATES[0]))
