import argparse

import pytest
import yaml

from rawpipe.cli import add_session_args
from rawpipe.config import find_config_path, load_config


def write_config(tmp_path, data: dict):
    path = tmp_path / "rawpipe.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_defaults_without_config():
    assert load_config(None) is None


def test_empty_config_uses_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, {}))
    assert cfg.eot.model == "none"
    assert cfg.eot.threshold == 0.8
    assert cfg.eot.pause_sec == 0.2
    assert cfg.eot.recheck_sec == 0.25
    assert cfg.eot.fast is True
    assert cfg.endpoint.min_silence == 2.0
    assert cfg.general.lang == "zh"


def test_values_and_env_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("RAWPIPE_TEST_MODELS", "/tmp/models")
    cfg = load_config(
        write_config(
            tmp_path,
            {
                "models": {"root": "$RAWPIPE_TEST_MODELS"},
                "general": {"lang": "en"},
                "eot": {"model": "voxturn", "threshold": 0.7, "model_dir": "vox"},
            },
        ),
    )
    assert cfg.models.root == "/tmp/models"
    assert cfg.general.lang == "en"
    assert cfg.eot.model == "voxturn"
    assert cfg.eot.threshold == 0.7
    assert cfg.eot.model_dir == "vox"


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, {"eot": {"threshhold": 0.7}}))


def test_out_of_range_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, {"eot": {"threshold": 1.5}}))


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/rawpipe.yaml")


def test_find_config_path_cli_wins_over_env(tmp_path, monkeypatch):
    monkeypatch.setenv("RAWPIPE_CONFIG", "env.yaml")
    assert str(find_config_path([])) == "env.yaml"
    assert str(find_config_path(["--config", "cli.yaml"])) == "cli.yaml"
    assert str(find_config_path(["--config=a.yaml", "--config", "b.yaml"])) == "b.yaml"


def test_session_defaults_from_config_and_cli_override(tmp_path):
    cfg = load_config(
        write_config(
            tmp_path,
            {
                "endpoint": {"min_silence": 2.5, "entity_silence": 3.5},
                "eot": {
                    "model": "voxturn",
                    "threshold": 0.9,
                    "pause_sec": 0.3,
                    "recheck_sec": 0.5,
                    "fast": False,
                },
            },
        ),
    )
    parser = argparse.ArgumentParser()
    add_session_args(parser, cfg=cfg)

    from_config = parser.parse_args([])
    assert from_config.eot_model == "voxturn"
    assert from_config.eot_threshold == 0.9
    assert from_config.eot_pause == 0.3
    assert from_config.eot_recheck == 0.5
    assert from_config.eot_fast is False
    assert from_config.min_silence == 2.5

    overridden = parser.parse_args(["--eot-threshold", "0.75", "--no-eot-fast"])
    assert overridden.eot_threshold == 0.75
    assert overridden.eot_fast is False
    assert overridden.eot_pause == 0.3
