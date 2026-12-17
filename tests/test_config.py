import argparse
import os
from pathlib import Path

import pytest
import yaml

from rawpipe.cli.commands import serve_address, services_config, session_config
from rawpipe.cli.main import build_parser
from rawpipe.core.config import BargeGuard, EOTPolicy, ServicesConfig, SessionConfig, find_config_path, load_config


def write_config(tmp_path, data: dict):
    path = tmp_path / "rawpipe.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_defaults_without_config():
    assert load_config(None) is None


def test_empty_config_uses_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, {}))
    assert cfg.eot.model is None
    assert cfg.eot.threshold is None
    assert cfg.eot.fast is None
    assert cfg.endpoint.min_silence is None            # 没写的项不带默认值
    assert cfg.endpoint.max_utterance is None
    assert cfg.endpoint.preroll is None
    assert cfg.guard.tail is None
    assert cfg.general.lang is None
    assert cfg.asr.two_pass is None
    assert cfg.asr.threads is None
    assert cfg.dialogue.history_turns is None
    assert cfg.companion.db is None and cfg.companion.persona is None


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


def serve(cfg=None, *extra: str) -> argparse.Namespace:
    return build_parser(cfg).parse_args(["serve", *extra])


def session_of(args: argparse.Namespace, cfg) -> SessionConfig:
    return session_config(args, cfg, "zh")


def test_session_defaults(tmp_path):
    assert session_of(serve(), None) == SessionConfig()
    cfg = load_config(write_config(tmp_path, {}))
    assert session_of(serve(cfg), cfg) == SessionConfig()


def test_yaml_overrides_session_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "endpoint": {"min_speech": 0.2, "min_silence": 2.5, "entity_silence": 3.5, "entity_hold": False},
        "guard": {"min_speech": 0.3, "threshold": None, "db": -40},
        "eot": {"pause_sec": 0.3, "recheck_sec": 0.5, "threshold": 0.9},
        "splitter": {"first_max": 12, "soft_min": 3},
    }))
    config = session_of(serve(cfg), cfg)
    assert (config.min_speech_sec, config.min_silence_sec, config.entity_silence_sec, config.entity_hold) == (
        0.2, 2.5, 3.5, False)
    assert config.guard == BargeGuard(min_speech_sec=0.3, vad_threshold=None, min_dbfs=-40.0)
    assert config.eot_policy == EOTPolicy(pause_sec=0.3, recheck_sec=0.5, threshold=0.9)
    assert config.splitter.first_max == 12 and config.splitter.soft_min == 3


def test_cli_overrides_yaml(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "endpoint": {"min_silence": 2.5, "entity_hold": False},
        "guard": {"threshold": None, "db": -40},
        "eot": {"threshold": 0.9},
        "splitter": {"first_max": 12},
    }))
    config = session_of(serve(cfg, "--min-silence", "1.5", "--entity-hold", "--guard-threshold", "0.7",
                                  "--guard-db", "-30", "--eot-threshold", "0.75", "--first-max", "20"), cfg)
    assert config.min_silence_sec == 1.5 and config.entity_hold is True
    assert config.guard == BargeGuard(vad_threshold=0.7, min_dbfs=-30.0)
    assert config.eot_policy.threshold == 0.75 and config.splitter.first_max == 20


def test_dialogue_history_turns_from_yaml_and_cli(tmp_path):
    cfg = load_config(write_config(tmp_path, {"dialogue": {"history_turns": 5}}))
    assert session_of(serve(cfg), cfg).history_turns == 5
    assert session_of(serve(cfg, "--history-turns", "3"), cfg).history_turns == 3


def test_yaml_overrides_max_utterance_preroll_and_guard_tail(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "endpoint": {"max_utterance": 20.0, "preroll": 0.5},
        "guard": {"tail": 0.1},
    }))
    config = session_of(serve(cfg), cfg)
    assert (config.max_utterance_sec, config.preroll_sec, config.guard.tail_sec) == (20.0, 0.5, 0.1)


def test_cli_overrides_yaml_for_max_utterance_preroll_and_guard_tail(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "endpoint": {"max_utterance": 20.0, "preroll": 0.5},
        "guard": {"tail": 0.1},
    }))
    config = session_of(serve(cfg, "--max-utterance", "15", "--preroll", "0.2", "--guard-tail", "0"), cfg)
    assert (config.max_utterance_sec, config.preroll_sec, config.guard.tail_sec) == (15.0, 0.2, 0.0)


def test_cli_switches_off_a_guard_layer(tmp_path):
    cfg = load_config(write_config(tmp_path, {"guard": {"threshold": 0.6, "db": -40}}))
    config = session_of(serve(cfg, "--no-threshold"), cfg)
    assert config.guard == BargeGuard(vad_threshold=None, min_dbfs=-40.0)
    assert session_of(serve(cfg, "--no-energy"), cfg).guard == BargeGuard(vad_threshold=0.6, min_dbfs=None)


@pytest.mark.parametrize("lang, default", [("zh", 24), ("en", 16)])
def test_first_sentence_length_defaults_by_language(lang, default):
    assert SessionConfig(lang=lang).splitter.first_max == default
    assert SessionConfig(lang="en", splitter={"first_max": 12}).splitter.first_max == 12


@pytest.mark.parametrize("data", [
    {"endpoint": {"min_speech": 0}},
    {"endpoint": {"min_silence": 1.5, "entity_silence": 0}},
    {"endpoint": {"max_utterance": 0}},
    {"endpoint": {"preroll": -1}},
    {"guard": {"tail": -0.1}},
    {"eot": {"recheck_sec": 0}},
    {"eot": {"threshold": 1.5}},
    {"dialogue": {"history_turns": 0}},
])
def test_session_values_out_of_range_are_rejected_on_load(tmp_path, data):
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, data))


def test_services_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv("RAWPIPE_MODELS_DIR", "/from-env")
    cfg = load_config(write_config(tmp_path, {}))
    expected = ServicesConfig(models_root=Path("/from-env"))
    assert services_config(serve(), None) == expected
    assert services_config(serve(cfg), cfg) == expected


def test_models_root_from_cli_then_yaml_then_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RAWPIPE_MODELS_DIR", "/from-env")
    cfg = load_config(write_config(tmp_path, {"models": {"root": "/from-yaml"}}))
    assert services_config(serve(), None).models_root == Path("/from-env")
    assert services_config(serve(cfg), cfg).models_root == Path("/from-yaml")
    cli = build_parser(None).parse_args(["--models-dir", "/from-cli", "serve"])
    assert services_config(cli, None).models_root == Path("/from-cli")
    assert services_config(cli, cfg).models_root == Path("/from-cli")


def test_yaml_overrides_service_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "models": {"root": "/models"},
        "general": {"lang": "en", "fake": True, "profile": "support"},
        "llm": {"backend": "vllm", "model_dir": "llm-awq", "python": "/opt/vllm/bin/python", "max_model_len": 1536,
                "gpu_memory_utilization": 0.7, "max_num_batched_tokens": 1024},
        "endpoint": {"vad": "energy", "vad_threshold": 0.6},
        "tts": {"speaker": "am_adam", "backend": "torch", "device": "cpu"},
        "asr": {"two_pass": "sensevoice", "threads": 2, "itn": False},
        "eot": {"model": "voxturn", "fast": False, "device": "cpu", "model_dir": "vox"},
    }))
    assert services_config(serve(cfg), cfg) == ServicesConfig(
        models_root=Path("/models"), lang="en", fake=True, profile="support",
        llm_backend="vllm", llm_model_dir="llm-awq", vllm_python="/opt/vllm/bin/python",
        vllm_max_model_len=1536, vllm_gpu_memory_utilization=0.7, vllm_max_num_batched_tokens=1024,
        vad="energy", vad_threshold=0.6,
        tts_backend="torch", tts_device="cpu", speaker="am_adam",
        asr_two_pass="sensevoice", asr_threads=2, asr_itn=False,
        eot_model="voxturn", eot_fast=False, eot_device="cpu", eot_model_dir="vox")


def test_cli_overrides_yaml_for_services(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "models": {"root": "/models"}, "general": {"lang": "en", "fake": True}, "tts": {"backend": "torch"}}))
    args = build_parser(cfg).parse_args([
        "--models-dir", "/cli", "--lang", "zh", "--profile", "chat", "--llm-backend", "vllm",
        "--llm-model-dir", "llm-awq",
        "--tts-backend", "sherpa", "serve", "--no-fake",
        "--vad", "fake", "--vad-script", "1-3", "--threshold", "0.7",
        "--asr-2pass", "paraformer", "--asr-2pass-threads", "3", "--asr-2pass-itn",
        "--eot-model", "voxturn", "--no-eot-fast", "--eot-device", "cpu", "--eot-model-dir", "v"])
    config = services_config(args, cfg)
    assert (config.models_root, config.lang, config.fake, config.tts_backend) == (Path("/cli"), "zh", False, "sherpa")
    assert (config.vad, config.profile, config.llm_backend, config.llm_model_dir) == ("fake", "chat", "vllm", "llm-awq")
    assert (config.vad_script, config.vad_threshold) == ("1-3", 0.7)
    assert (config.asr_two_pass, config.asr_threads, config.asr_itn) == ("paraformer", 3, True)
    assert (config.eot_model, config.eot_fast, config.eot_device, config.eot_model_dir) == ("voxturn", False, "cpu", "v")


def test_the_w4_evaluations_run_in_the_support_profile_by_default(tmp_path):
    parser = build_parser(None)
    assert [services_config(parser.parse_args([cmd]), None).profile for cmd in ("eval-tools", "eval-rag")] == [
        "support", "support"]
    assert services_config(parser.parse_args(["--profile", "chat", "eval-rag"]), None).profile == "chat"
    cfg = load_config(write_config(tmp_path, {"general": {"profile": "chat"}}))
    assert services_config(build_parser(cfg).parse_args(["eval-rag"]), cfg).profile == "chat"


def test_proactive_settings_from_yaml_and_cli(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "proactive": {"opener": True, "backchannel": True, "opener_delay_sec": 0.3}}))
    config = session_of(serve(cfg), cfg)
    assert config.proactive.opener and config.proactive.backchannel
    assert config.proactive.opener_delay_sec == 0.3

    args = build_parser(None).parse_args(["serve", "--proactive-opener", "--no-backchannel"])
    config = session_of(args, None)
    assert config.proactive.opener is True and config.proactive.backchannel is False


def test_eval_companion_runs_in_the_companion_profile():
    parser = build_parser(None)
    assert services_config(parser.parse_args(["eval-companion"]), None).profile == "companion"
    assert services_config(parser.parse_args(["eval-emotion"]), None).profile == "companion"


def test_fake_is_only_an_option_where_it_applies(tmp_path):
    cfg = load_config(write_config(tmp_path, {"general": {"fake": True}}))

    def fake_of(*argv: str) -> bool:
        return services_config(build_parser(cfg).parse_args(list(argv)), cfg).fake

    assert [fake_of(*argv) for argv in (["session", "q.wav"], ["serve"], ["eval-endpoint"])] == [True] * 3
    assert [fake_of(*argv) for argv in
            (["eval-bargein"], ["eval-echo"], ["eval-sweep"], ["eval-asr", "--set", "data"], ["check", "asr"])] == [False] * 5


def test_long_replies_default_for_interruption_evals(tmp_path):
    def long_replies(*argv: str) -> bool:
        return services_config(build_parser(None).parse_args(list(argv)), None).long_replies

    assert long_replies("eval-bargein") and long_replies("eval-echo")
    assert not long_replies("eval-bargein", "--short-replies")
    assert not long_replies("session", "q.wav")


def test_companion_profile_and_settings_from_yaml_and_cli(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "general": {"profile": "companion"},
        "companion": {"db": "/tmp/mem.db", "persona": "xiaoman", "top_k": 3, "min_score": 0.4,
                      "emotion": {"model": "emotion-zh-deberta", "min_confidence": 0.6},
                      "speech_emotion": {"model": "none", "min_confidence": 0.7, "margin": 0.3,
                                         "max_seconds": 8}},
    }))
    setup = services_config(build_parser(cfg).parse_args(["serve"]), cfg)
    assert setup.profile == "companion"
    assert (setup.companion.db, setup.companion.top_k, setup.companion.min_score) == ("/tmp/mem.db", 3, 0.4)
    assert (setup.companion.emotion.model, setup.companion.emotion.min_confidence) == (
        "emotion-zh-deberta", 0.6)
    speech = setup.companion.speech_emotion
    assert (speech.model, speech.min_confidence, speech.margin, speech.max_seconds) == ("none", 0.7, 0.3, 8)

    args = build_parser(cfg).parse_args(
        ["--persona", "other", "--memory-db", "/tmp/cli.db", "--emotion-model", "none",
         "--speech-emotion-model", "emotion2vec-plus-base", "serve"])
    setup = services_config(args, cfg)
    assert (setup.companion.persona, setup.companion.db) == ("other", "/tmp/cli.db")
    assert setup.companion.emotion.model == "none"
    assert setup.companion.speech_emotion.model == "emotion2vec-plus-base"


def test_serve_address_from_cli_or_yaml(tmp_path):
    cfg = load_config(write_config(tmp_path, {"server": {"host": "0.0.0.0", "port": 9000, "out": "/live"}}))
    assert serve_address(serve(cfg), cfg) == ("0.0.0.0", 9000, "/live")
    assert serve_address(serve(None), None) == ("127.0.0.1", 8000, "runs")
    args = build_parser(cfg).parse_args(["serve", "--port", "9001"])
    assert serve_address(args, cfg) == ("0.0.0.0", 9001, "/live")


def test_endpoint_model_directories_are_expanded(tmp_path):
    config = ServicesConfig(models_root=".", eot_model_dir="~/vox", eot_backbone_dir="$HOME/bb")
    assert config.eot_model_dir == os.path.expanduser("~/vox") and config.eot_backbone_dir == os.path.expandvars("$HOME/bb")


EXTENDED = {
    "general": {"fake": True},
    "server": {"host": "0.0.0.0", "port": 9000, "out": "/tmp/rawpipe-live"},
    "tts": {"speaker": "zm_yunxi", "backend": "torch", "device": "cpu"},
    "guard": {"min_speech": 0.3, "threshold": None, "db": -40},
    "splitter": {"first_max": 12, "soft_min": 3},
}


def test_extended_sections_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, {}))
    assert cfg.general.lang is None and cfg.general.fake is None
    assert cfg.server.model_dump() == {"host": "127.0.0.1", "port": 8000, "out": "runs"}
    assert cfg.tts.model_dump(exclude_unset=True) == {}
    assert cfg.guard.model_dump(exclude_unset=True) == {}
    assert cfg.splitter.model_dump(exclude_unset=True) == {}


def test_extended_sections_values(tmp_path):
    cfg = load_config(write_config(tmp_path, EXTENDED))
    assert cfg.general.fake is True
    assert cfg.server.model_dump() == EXTENDED["server"]
    assert cfg.tts.model_dump(exclude_unset=True) == EXTENDED["tts"]
    assert cfg.guard.model_dump(exclude_unset=True) == EXTENDED["guard"]
    assert cfg.splitter.model_dump(exclude_unset=True) == EXTENDED["splitter"]


@pytest.mark.parametrize("data", [
    {"server": {"port": 0}},
    {"server": {"port": 70000}},
    {"tts": {"backend": "gpu"}},
    {"tts": {"device": "tpu"}},
    {"guard": {"threshold": 1.5}},
    {"guard": {"min_speech": 0}},
    {"splitter": {"first_max": 0}},
    {"asr": {"threads": 0}},
    {"eot": {"fast": "maybe"}},
    {"companion": {"top_k": 0}},
    {"companion": {"emotion": {"min_confidence": 1.5}}},
    {"companion": {"speech_emotion": {"margin": 1.5}}},
    {"proactive": {"backchannel_interval_sec": 0.1}},
])
def test_extended_out_of_range_is_rejected(tmp_path, data):
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, data))


def test_serve_extended_sections_and_cli_override(tmp_path):
    cfg = load_config(write_config(tmp_path, EXTENDED))
    from_config = serve(cfg)
    assert (from_config.host, from_config.port, from_config.out) == (None, None, None)
    assert serve_address(from_config, cfg) == ("0.0.0.0", 9000, "/tmp/rawpipe-live")
    setup = services_config(from_config, cfg)
    assert (setup.speaker, setup.tts_backend, setup.tts_device, setup.fake) == ("zm_yunxi", "torch", "cpu", True)
    assert session_of(from_config, cfg).guard == BargeGuard(min_speech_sec=0.3, vad_threshold=None, min_dbfs=-40.0)
    assert session_of(from_config, cfg).splitter.first_max == 12

    overridden = build_parser(cfg).parse_args(
        ["--speaker", "zf_xiaobei", "--tts-backend", "sherpa", "--tts-device", "cuda", "serve",
         "--port", "9001", "--no-fake", "--guard-db", "-30", "--guard-threshold", "0.7", "--soft-min", "1"])
    setup = services_config(overridden, cfg)
    assert serve_address(overridden, cfg) == ("0.0.0.0", 9001, "/tmp/rawpipe-live")
    assert (setup.speaker, setup.tts_backend, setup.tts_device, setup.fake) == ("zf_xiaobei", "sherpa", "cuda", False)
    config = session_of(overridden, cfg)
    assert config.guard == BargeGuard(min_speech_sec=0.3, vad_threshold=0.7, min_dbfs=-30.0)
    assert (config.splitter.first_max, config.splitter.soft_min) == (12, 1)

def test_e2e_route_and_settings(tmp_path):
    cfg = load_config(write_config(tmp_path, {
        "general": {"route": "e2e-simplex", "lang": "zh", "profile": "chat"},
        "e2e": {"ctx_size": 2048, "n_gpu_layers": 34, "token2wav_device": "gpu:0"},
    }))
    assert cfg.general.route == "e2e-simplex"
    assert cfg.e2e.ctx_size == 2048 and cfg.e2e.n_gpu_layers == 34
    assert cfg.e2e.token2wav_device == "gpu:0"
    defaults = ServicesConfig(models_root=tmp_path, route="e2e-simplex")
    assert defaults.e2e.token2wav_device == "gpu:0"
    assert defaults.e2e.tts_gpu_layers == 100


def test_e2e_route_rejects_unsupported_profiles_and_languages(tmp_path):
    with pytest.raises(ValueError, match="只支持 --profile chat"):
        ServicesConfig(models_root=tmp_path, route="e2e-simplex", profile="support")
    with pytest.raises(ValueError, match="只支持中文"):
        ServicesConfig(models_root=tmp_path, route="e2e-simplex", lang="en")
    with pytest.raises(ValueError, match="只支持 --profile chat"):
        load_config(write_config(tmp_path, {"general": {"route": "e2e-simplex", "profile": "companion"}}))


def test_w9_compare_configs_share_endpoint_and_disable_entity_hold():
    configs = Path(__file__).resolve().parents[1] / "configs"
    cascade = load_config(configs / "compare-cascade.w9.yaml")
    e2e = load_config(configs / "compare-e2e.w9.yaml")
    assert cascade.general.route == "cascade" and e2e.general.route == "e2e-simplex"
    assert cascade.general.profile == e2e.general.profile == "chat"
    assert cascade.endpoint.model_dump() == e2e.endpoint.model_dump()
    assert cascade.endpoint.entity_hold is False
    assert cascade.guard.model_dump() == e2e.guard.model_dump()
    assert cascade.eot.model_dump() == e2e.eot.model_dump()


def test_duplex_route_and_edgein_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("EDGEIN_TEST_SRC", "/srv/edgein-src")
    monkeypatch.setenv("EDGEIN_TEST_BUNDLE", "/models/edgein")
    cfg = load_config(write_config(tmp_path, {
        "general": {"route": "e2e-duplex", "lang": "zh", "profile": "chat"},
        "edgein": {
            "source_dir": "$EDGEIN_TEST_SRC",
            "bundle_dir": "$EDGEIN_TEST_BUNDLE",
            "threads": 2,
            "port": 18612,
            "startup_timeout": 60,
        },
    }))
    assert cfg.general.route == "e2e-duplex"
    assert cfg.edgein.source_dir == "/srv/edgein-src"
    assert cfg.edgein.bundle_dir == "/models/edgein"
    assert cfg.edgein.threads == 2 and cfg.edgein.port == 18612
    assert cfg.edgein.startup_timeout == 60
    setup = services_config(serve(cfg), cfg)
    assert setup.route == "e2e-duplex"
    assert setup.edgein.threads == 2 and setup.edgein.source_dir == "/srv/edgein-src"

    defaults = ServicesConfig(models_root=tmp_path, route="e2e-duplex-gated")
    assert defaults.edgein.threads == 4 and defaults.edgein.port == 0
    assert defaults.edgein.startup_timeout == 300.0
    assert ServicesConfig(models_root=tmp_path, route="e2e-duplex").route == "e2e-duplex"
    home = ServicesConfig(models_root=tmp_path, edgein={"bundle_dir": "~/edgein"})
    assert home.edgein.bundle_dir == str(Path.home() / "edgein")


@pytest.mark.parametrize("route", ["e2e-duplex", "e2e-duplex-gated"])
def test_duplex_routes_reject_unsupported_profiles_languages_and_eot(tmp_path, route):
    with pytest.raises(ValueError, match="只支持 --profile chat"):
        ServicesConfig(models_root=tmp_path, route=route, profile="support")
    with pytest.raises(ValueError, match="只支持中文"):
        ServicesConfig(models_root=tmp_path, route=route, lang="en")
    with pytest.raises(ValueError, match="端点模型"):
        ServicesConfig(models_root=tmp_path, route=route, eot_model="voxturn")
    with pytest.raises(ValueError, match="只支持 --profile chat"):
        load_config(write_config(tmp_path, {"general": {"route": route, "profile": "companion"}}))


def test_cli_accepts_duplex_routes():
    for route in ("e2e-duplex", "e2e-duplex-gated"):
        args = build_parser(None).parse_args(["--route", route, "serve"])
        assert args.route == route
        assert services_config(args, None).route == route


def test_edgein_settings_out_of_range_rejected(tmp_path):
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, {"edgein": {"threads": 0}}))
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, {"edgein": {"port": 70000}}))
    with pytest.raises(ValueError, match="不合法"):
        load_config(write_config(tmp_path, {"edgein": {"startup_timeout": 0}}))


def test_duplex_configs_share_runtime_and_differ_only_by_gate():
    configs = Path(__file__).resolve().parents[1] / "configs"
    route4 = load_config(configs / "e2e-duplex.zh.yaml")
    route3 = load_config(configs / "e2e-duplex-gated.zh.yaml")
    assert route4.general.route == "e2e-duplex"
    assert route3.general.route == "e2e-duplex-gated"
    assert route4.general.profile == route3.general.profile == "chat"
    assert route4.edgein.model_dump() == route3.edgein.model_dump()
    assert route4.endpoint.vad is None and route3.endpoint.vad == "silero"
    assert route3.guard.tail == 0.3
