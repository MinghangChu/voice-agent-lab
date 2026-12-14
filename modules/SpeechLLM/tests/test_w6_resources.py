import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w6lab.resources import LocalConstraints, assess_resources, tier_for, weight_floors_gib


def _record(*, params=9_000_000_000, storage_gb=22.0, variants=(), runtime=None):
    return {
        "key": "demo",
        "snapshot": {"primary": {"params": params, "storage_gb": storage_gb}},
        "variants": list(variants),
        "runtime": {"official_vram_gb": runtime, "note": ""},
    }


def test_weight_floors_are_derived_from_params():
    floors = weight_floors_gib(1_000_000_000)
    assert floors["bf16"] == pytest.approx(1.862645, rel=1e-5)
    assert floors["int8"] == pytest.approx(0.9313226, rel=1e-5)
    assert floors["int4"] == pytest.approx(0.4656613, rel=1e-5)
    with pytest.raises(ValueError):
        weight_floors_gib(0)


def test_tier_boundaries():
    constraints = LocalConstraints()
    assert tier_for(8.0, constraints) == "A"
    assert tier_for(8.0001, constraints) == "B"
    assert tier_for(11.0, constraints) == "B"
    assert tier_for(11.0001, constraints) == "C"


def test_assess_resources_uses_usable_variant_and_runtime_requirement():
    variant = {"label": "gguf", "precisions": ["int4", "int8"], "usable_for_s2s": True}
    result = assess_resources(_record(variants=[variant], runtime=11.0))

    assert result["derived_tier"] == "A"
    assert result["effective_floor_gib"] == pytest.approx(9_000_000_000 * 0.5 / 1024**3)
    assert result["usable_variants"] == ["gguf"]
    assert result["local_tier"] == "B"
    assert result["disk_fits"] is True


def test_unusable_variant_is_ignored_and_disk_limit_forces_c():
    variant = {"label": "gguf", "precisions": ["int4"], "usable_for_s2s": False}
    result = assess_resources(_record(params=5_000_000_000, storage_gb=30.0, variants=[variant]))

    assert result["usable_variants"] == []
    assert result["effective_floor_gib"] == pytest.approx(5_000_000_000 * 2 / 1024**3)
    assert result["derived_tier"] == "B"
    assert result["disk_fits"] is False
    assert result["local_tier"] == "C"


def test_missing_params_raises():
    with pytest.raises(ValueError):
        assess_resources(_record(params=None))
