"""服务工厂：按构造参数建出各项服务。不需要任何模型，也不导入 torch。"""

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from rawpipe.core import model_dirs
from rawpipe.core.config import ServicesConfig
from rawpipe.core.tracing import REPO_ROOT
from rawpipe.dialog.prompt import StaticPrompt
from rawpipe.endpointing.vad import EnergyVAD, FakeVAD, SileroVAD
from rawpipe.services import vllm_client
from rawpipe.services.emotion import FakeEmotionModel
from rawpipe.services.factory import (
    ServiceSetupError,
    build_emotion_model,
    build_llm,
    build_services,
    build_speech_emotion,
    build_stt,
    build_tts,
    build_two_pass,
    build_vad,
    open_prompt_source,
    resolve_tts_backend,
)
from rawpipe.services.llm import FakeLLM
from rawpipe.services.omni_engine import FakeOmniSimplexEngine
from rawpipe.services.speech_emotion import FakeSpeechEmotionModel
from rawpipe.services.stt import FakeSTT
from rawpipe.services.tts import KOKORO_TORCH_MODEL, FakeTTS


def torch_model(root: Path, name: str = "tts-kokoro-82m-torch") -> None:
    (root / name).mkdir(parents=True)
    (root / name / "config.json").write_text("{}")
    (root / name / KOKORO_TORCH_MODEL).write_bytes(b"")


@pytest.fixture
def kokoro_module(monkeypatch):
    """让「装了 kokoro 依赖」成立，不真的导入 torch。"""
    module = types.ModuleType("kokoro")
    module.__spec__ = importlib.machinery.ModuleSpec("kokoro", loader=None)
    monkeypatch.setitem(sys.modules, "kokoro", module)


def test_fake_services_load_no_model(tmp_path):
    services = build_services(ServicesConfig(models_root=tmp_path, fake=True, vad="energy"))
    cascade = services.cascade
    assert cascade is not None
    assert isinstance(cascade.stt, FakeSTT) and isinstance(cascade.llm, FakeLLM) and isinstance(cascade.tts, FakeTTS)
    assert isinstance(services.vad, EnergyVAD)
    assert cascade.two_pass is None and services.eot is None
    assert isinstance(cascade.require_prompt_source(), StaticPrompt)


def test_fake_companion_services_use_an_in_memory_store(tmp_path):
    services = build_services(ServicesConfig(models_root=tmp_path, fake=True, vad="energy", profile="companion"))
    cascade = services.cascade
    assert cascade is not None
    assert cascade.companion is not None and cascade.prompt_source is None
    assert isinstance(cascade.emotion, FakeEmotionModel)
    assert isinstance(cascade.speech_emotion, FakeSpeechEmotionModel)
    assert services.backchannel is not None
    prompt_source, companion = open_prompt_source(services, "u1")
    assert companion is not None and prompt_source is companion
    assert companion.persona.name == "小满"
    with pytest.raises(RuntimeError, match="Companion"):
        cascade.require_prompt_source()


def test_emotion_model_can_be_disabled_or_reports_a_missing_directory(tmp_path):
    assert build_emotion_model(ServicesConfig(
        models_root=tmp_path, companion={"emotion": {"model": "none"}})) is None
    with pytest.raises(ServiceSetupError, match="emotion-zh-bert"):
        build_emotion_model(ServicesConfig(models_root=tmp_path))
    fake = build_emotion_model(ServicesConfig(models_root=tmp_path, fake=True))
    assert isinstance(fake, FakeEmotionModel)


def test_speech_emotion_model_can_be_disabled_or_reports_a_missing_directory(tmp_path):
    assert build_speech_emotion(ServicesConfig(
        models_root=tmp_path, companion={"speech_emotion": {"model": "none"}})) is None
    with pytest.raises(ServiceSetupError, match=model_dirs.SPEECH_EMOTION):
        build_speech_emotion(ServicesConfig(models_root=tmp_path))
    fake = build_speech_emotion(ServicesConfig(models_root=tmp_path, fake=True))
    assert isinstance(fake, FakeSpeechEmotionModel)


def test_a_quantized_model_directory_is_only_for_the_vllm_backend(tmp_path, monkeypatch):
    monkeypatch.delenv("RAWPIPE_VLLM_PYTHON", raising=False)
    (tmp_path / "llm-awq").mkdir()
    with pytest.raises(ServiceSetupError, match="只用于 vllm"):
        build_llm(ServicesConfig(models_root=tmp_path, llm_model_dir="llm-awq"))
    fake = build_llm(ServicesConfig(models_root=tmp_path, fake=True, llm_backend="vllm", llm_model_dir="llm-awq"))
    assert isinstance(fake, FakeLLM)


def test_the_vllm_backend_needs_a_python_and_keeps_the_fake_override(tmp_path, monkeypatch):
    monkeypatch.delenv("RAWPIPE_VLLM_PYTHON", raising=False)
    (tmp_path / model_dirs.LLM).mkdir()
    with pytest.raises(ServiceSetupError, match="RAWPIPE_VLLM_PYTHON"):
        build_llm(ServicesConfig(models_root=tmp_path, llm_backend="vllm"))
    fake = build_llm(ServicesConfig(models_root=tmp_path, fake=True, llm_backend="vllm"))
    assert isinstance(fake, FakeLLM)


def test_the_default_vllm_worker_is_resolved_from_the_repository_root(tmp_path, monkeypatch):
    (tmp_path / model_dirs.LLM).mkdir()
    python = tmp_path / "python"
    python.write_text("")
    captured: dict = {}

    class StubLLM:
        def __init__(self, model_dir, **kwargs):
            captured.update(model_dir=model_dir, **kwargs)

    monkeypatch.setattr(vllm_client, "VLLMPipeLLM", StubLLM)
    build_llm(ServicesConfig(models_root=tmp_path, llm_backend="vllm", vllm_python=str(python)))
    assert Path(captured["worker"]) == REPO_ROOT / "scripts" / "vllm_worker.py"


def test_vad_kinds(tmp_path, monkeypatch):
    config = ServicesConfig(models_root=tmp_path, vad="energy")
    assert isinstance(build_vad(config), EnergyVAD)

    config = ServicesConfig(models_root=tmp_path, vad="fake", vad_script="1-3,6-8.5")
    fake = build_vad(config)
    assert isinstance(fake, FakeVAD) and fake.segments == [(1.0, 3.0), (6.0, 8.5)]

    with pytest.raises(ServiceSetupError, match="vad-silero"):
        build_vad(ServicesConfig(models_root=tmp_path))

    import onnxruntime as ort

    class Session:
        def __init__(self, path, opts, providers):
            self.path = path

    monkeypatch.setattr(ort, "InferenceSession", Session)
    (tmp_path / "vad-silero").mkdir()
    (tmp_path / "vad-silero" / "model.onnx").write_bytes(b"")
    silero = build_vad(ServicesConfig(models_root=tmp_path, vad_threshold=0.7))
    assert isinstance(silero, SileroVAD) and silero.threshold == 0.7
    assert silero._sess.path == str(tmp_path / "vad-silero" / "model.onnx")


def test_fake_vad_needs_a_script(tmp_path):
    with pytest.raises(ServiceSetupError, match="vad-script"):
        build_vad(ServicesConfig(models_root=tmp_path, vad="fake"))


def test_auto_backend_uses_torch_only_when_the_model_and_dependency_exist(tmp_path, kokoro_module):
    config = ServicesConfig(models_root=tmp_path)
    assert resolve_tts_backend(config) == "sherpa"
    torch_model(tmp_path)
    assert resolve_tts_backend(config) == "torch"
    assert resolve_tts_backend(ServicesConfig(models_root=tmp_path, tts_backend="sherpa")) == "sherpa"


def test_auto_backend_without_the_kokoro_dependency(tmp_path, capsys, monkeypatch):
    torch_model(tmp_path)
    monkeypatch.setitem(sys.modules, "kokoro", None)      # 没装这个依赖
    assert resolve_tts_backend(ServicesConfig(models_root=tmp_path)) == "sherpa"
    assert "找不到 kokoro 依赖" in capsys.readouterr().err


def test_english_needs_the_torch_backend(tmp_path):
    with pytest.raises(ServiceSetupError, match="英语"):
        build_tts(ServicesConfig(models_root=tmp_path, lang="en", tts_backend="sherpa"))


def test_paraformer_is_chinese_only(tmp_path):
    with pytest.raises(ServiceSetupError, match="Paraformer"):
        build_two_pass(ServicesConfig(models_root=tmp_path, lang="en", asr_two_pass="paraformer"))


def test_missing_model_directory_is_named(tmp_path):
    with pytest.raises(ServiceSetupError, match="asr-zipformer-zh-int8"):
        build_stt(ServicesConfig(models_root=tmp_path))


def test_model_directories_match_the_download_script():
    spec = importlib.util.spec_from_file_location("download_models", Path(__file__).parents[1] / "scripts" / "download_models.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    downloaded = {subdir for subdir, _ in script.GROUPS.values()}
    assert downloaded == set(model_dirs.all_directories())

def test_e2e_route_fake_builds_fake_omni_engine(tmp_path):
    services = build_services(ServicesConfig(models_root=tmp_path, fake=True, vad="energy", route="e2e-simplex"))
    assert isinstance(services.engine, FakeOmniSimplexEngine)
    assert services.cascade is None and services.engine.sample_rate == 24000
    with pytest.raises(ServiceSetupError, match="没有提示词来源"):
        open_prompt_source(services, "u1")


def test_e2e_route_missing_server_files_is_reported(tmp_path):
    with pytest.raises(ServiceSetupError, match="路线 2 缺文件"):
        build_services(ServicesConfig(models_root=tmp_path, route="e2e-simplex"))


def test_duplex_route_fake_builds_fake_duplex_services(tmp_path):
    from rawpipe.services.edgein_engine import FakeDuplexEngine
    from rawpipe.services.factory import build_duplex_services

    route4 = build_duplex_services(ServicesConfig(
        models_root=tmp_path, fake=True, route="e2e-duplex", vad="energy"))
    assert isinstance(route4.engine, FakeDuplexEngine)
    assert route4.vad is None

    route3 = build_duplex_services(ServicesConfig(
        models_root=tmp_path, fake=True, route="e2e-duplex-gated", vad="energy"))
    assert isinstance(route3.engine, FakeDuplexEngine)
    assert isinstance(route3.vad, EnergyVAD)


def test_duplex_route_real_engine_reports_missing_runtime_files(tmp_path):
    from rawpipe.services.factory import build_duplex_services

    with pytest.raises(ServiceSetupError, match="缺文件"):
        build_duplex_services(ServicesConfig(
            models_root=tmp_path,
            route="e2e-duplex",
            edgein={"source_dir": str(tmp_path / "missing-src")},
        ))
