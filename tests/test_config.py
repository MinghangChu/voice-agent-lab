import argparse

import pytest
import yaml

from rawpipe.cli import add_session_args, build_guard, build_parser, build_vad, splitter_kwargs
from rawpipe.config import find_config_path, load_config
from rawpipe.session import BargeGuard
from rawpipe.vad import EnergyVAD, FakeVAD, SileroVAD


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
    assert cfg.asr.two_pass == "none"
    assert cfg.asr.threads == 4
    assert cfg.asr.itn is None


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


def test_asr_two_pass_from_config_and_cli(tmp_path):
    cfg = load_config(write_config(
        tmp_path, {"asr": {"two_pass": "sensevoice", "threads": 2, "itn": False}}))
    assert cfg.asr.two_pass == "sensevoice" and cfg.asr.threads == 2 and cfg.asr.itn is False

    parser = argparse.ArgumentParser()
    add_session_args(parser, cfg=cfg)
    from_config = parser.parse_args([])
    assert from_config.asr_2pass == "sensevoice"
    assert from_config.asr_2pass_threads == 2
    assert from_config.asr_2pass_itn is False

    overridden = parser.parse_args(["--asr-2pass", "paraformer", "--asr-2pass-itn"])
    assert overridden.asr_2pass == "paraformer"
    assert overridden.asr_2pass_itn is True


def test_serve_vad_args_and_cli_override(tmp_path):
    cfg = load_config(write_config(tmp_path, {"endpoint": {"vad": "energy", "vad_threshold": 0.6}}))

    from_config = build_parser(cfg).parse_args(["serve"])
    assert (from_config.vad, from_config.threshold) == ("energy", 0.6)

    overridden = build_parser(cfg).parse_args(
        ["serve", "--vad", "fake", "--vad-script", "1-3,6-8.5", "--threshold", "0.7"])
    assert (overridden.vad, overridden.vad_script, overridden.threshold) == ("fake", "1-3,6-8.5", 0.7)

    with pytest.raises(SystemExit):
        build_parser(None).parse_args(["serve", "--vad", "nonsense"])


def test_build_vad_follows_args(tmp_path, monkeypatch):
    monkeypatch.setenv("RAWPIPE_MODELS_DIR", str(tmp_path))

    def serve(*extra: str) -> argparse.Namespace:
        return build_parser(None).parse_args(["serve", *extra])

    assert isinstance(build_vad(serve("--vad", "energy")), EnergyVAD)
    fake = build_vad(serve("--vad", "fake", "--vad-script", "1-3,6-8.5"))
    assert isinstance(fake, FakeVAD) and fake.segments == [(1.0, 3.0), (6.0, 8.5)]

    with pytest.raises(SystemExit, match="找不到模型目录"):
        build_vad(serve("--threshold", "0.7"))

    import onnxruntime as ort

    class Session:
        def __init__(self, path, opts, providers):
            self.path = path

    monkeypatch.setattr(ort, "InferenceSession", Session)
    (tmp_path / "vad-silero").mkdir()
    (tmp_path / "vad-silero" / "model.onnx").write_bytes(b"")
    silero = build_vad(serve("--threshold", "0.7"))
    assert isinstance(silero, SileroVAD) and silero.threshold == 0.7
    assert silero._sess.path == str(tmp_path / "vad-silero" / "model.onnx")


EXTENDED = {
    "general": {"fake": True},
    "server": {"host": "0.0.0.0", "port": 9000, "out": "/tmp/rawpipe-live"},
    "tts": {"speaker": "zm_yunxi", "backend": "torch", "device": "cpu"},
    "guard": {"min_speech": 0.3, "threshold": None, "db": -40},
    "splitter": {"first_max": 12, "soft_min": 3},
}


def test_extended_sections_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, {}))
    assert cfg.general.fake is False
    assert cfg.server.model_dump() == {"host": "127.0.0.1", "port": 8000, "out": "runs"}
    assert cfg.tts.model_dump() == {"speaker": None, "backend": "auto", "device": "cuda"}
    assert cfg.guard.model_dump() == {"min_speech": 0.2, "threshold": 0.5, "db": -35.0}
    assert cfg.splitter.model_dump() == {"first_max": None, "soft_min": 2}


def test_extended_sections_values(tmp_path):
    cfg = load_config(write_config(tmp_path, EXTENDED))
    assert cfg.general.fake is True
    assert cfg.server.model_dump() == EXTENDED["server"]
    assert cfg.tts.model_dump() == EXTENDED["tts"]
    assert cfg.guard.model_dump() == EXTENDED["guard"]
    assert cfg.splitter.model_dump() == EXTENDED["splitter"]


@pytest.mark.parametrize("data", [
    {"server": {"port": 0}},
    {"server": {"port": 70000}},
    {"tts": {"backend": "gpu"}},
    {"tts": {"device": "tpu"}},
    {"guard": {"threshold": 1.5}},
    {"guard": {"min_speech": 0}},
    {"splitter": {"first_max": 0}},
])
def test_extended_out_of_range_is_rejected(tmp_path, data):
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, data))


def test_serve_extended_sections_and_cli_override(tmp_path):
    cfg = load_config(write_config(tmp_path, EXTENDED))

    def serve(*extra: str) -> argparse.Namespace:
        return build_parser(cfg).parse_args(["serve", *extra])

    from_config = serve()
    assert (from_config.host, from_config.port, from_config.out) == ("0.0.0.0", 9000, "/tmp/rawpipe-live")
    assert (from_config.speaker, from_config.tts_backend, from_config.tts_device) == ("zm_yunxi", "torch", "cpu")
    assert from_config.fake is True
    assert build_guard(from_config) == BargeGuard(min_speech_sec=0.3, vad_threshold=None, min_dbfs=-40.0)
    assert splitter_kwargs(from_config) == {"first_max": 12, "soft_min": 3}

    overridden = build_parser(cfg).parse_args(
        ["--speaker", "zf_xiaobei", "--tts-backend", "sherpa", "--tts-device", "cuda", "serve",
         "--port", "9001", "--no-fake", "--guard-db", "-30", "--guard-threshold", "0.7", "--soft-min", "1"])
    assert (overridden.port, overridden.speaker, overridden.tts_backend, overridden.tts_device) == (
        9001, "zf_xiaobei", "sherpa", "cuda")
    assert overridden.fake is False
    assert build_guard(overridden) == BargeGuard(min_speech_sec=0.3, vad_threshold=0.7, min_dbfs=-30.0)
    assert splitter_kwargs(overridden) == {"first_max": 12, "soft_min": 1}

    (tmp_path / "off").mkdir()
    off = load_config(write_config(tmp_path / "off", {"guard": {"threshold": 0.5, "db": -35.0}}))
    assert build_guard(build_parser(off).parse_args(["serve", "--no-threshold"])) == BargeGuard(vad_threshold=None)
    assert build_guard(build_parser(off).parse_args(["serve", "--no-energy"])) == BargeGuard(min_dbfs=None)


def test_fake_from_config_applies_to_commands_that_support_it(tmp_path):
    cfg = load_config(write_config(tmp_path, {"general": {"fake": True}}))

    def fake_of(*argv: str):
        return getattr(build_parser(cfg).parse_args(list(argv)), "fake", None)

    assert [fake_of(*argv) for argv in (["run"], ["session", "q.wav"], ["serve"], ["eval-endpoint"])] == [True] * 4
    assert [fake_of(*argv) for argv in
            (["eval-bargein"], ["eval-echo"], ["eval-sweep"], ["eval-asr", "--set", "data"], ["check", "asr"])] == [None] * 5


def test_splitter_from_config_also_reaches_run(tmp_path):
    cfg = load_config(write_config(tmp_path, {"splitter": {"first_max": 12, "soft_min": 3}}))
    args = build_parser(cfg).parse_args(["run"])
    assert (args.first_max, args.soft_min) == (12, 3)
