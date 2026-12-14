"""一次会话用到的全部服务，以及按构造参数建出它们的工厂。

会话只认 Services 这个对象，不关心各个服务是怎么构造出来的。
构造参数是 core/config.py 的 ServicesConfig；模型目录名在 core/model_dirs.py。
模型类都在各自的模块里（stt.py、llm.py、tts.py、endpointing/vad.py、endpointing/eot.py），用到时才导入，
所以用假服务时不需要装 torch、sherpa-onnx 这些依赖。
"""

import importlib.util
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..core import model_dirs
from ..core.config import ServicesConfig
from ..dialog.agent import Agent
from ..endpointing.eot import EOTModel
from ..endpointing.vad import VAD
from .llm import LLM
from .stt import STT, OfflineSTT
from .tts import TTS, Filler

DEFAULT_MODELS_DIR = "/root/autodl-tmp/voice-agent-models"


class ServiceSetupError(Exception):
    """服务建不起来：模型目录不存在，或者参数组合不受支持。"""


@dataclass
class Services:
    stt: STT                       # 流式识别
    llm: LLM                       # 流式生成
    tts: TTS                       # 语音合成
    vad: VAD                       # 语音活动检测
    two_pass: OfflineSTT | None = None     # 可选的离线识别
    eot: EOTModel | None = None            # 可选的语义端点模型
    agent: Agent = field(kw_only=True)     # 回复的编排：生成、执行工具调用
    filler: Filler | None = None           # 调用工具期间播的一句话


def require_models(root: Path, *dirs: str) -> None:
    for d in dirs:
        if not (root / d).is_dir():
            raise ServiceSetupError(f"找不到模型目录 {root / d}，先运行 python scripts/download_models.py")


def _load(name: str, make):
    """建一个服务并打印耗时。显存和设备只有部分模型才有。"""
    t0 = time.perf_counter()
    obj = make()
    extra = f"，权重显存 {obj.vram_gb:.2f}GB" if hasattr(obj, "vram_gb") else ""
    if hasattr(obj, "device"):
        extra += f"，设备 {obj.device}"
    print(f"[加载] {name} {time.perf_counter() - t0:.1f}s{extra}", flush=True)
    return obj


def build_stt(config: ServicesConfig):
    from .stt import SherpaSTT

    if config.fake:
        from .stt import FakeSTT
        return FakeSTT()
    model_dir = config.models_root / model_dirs.ASR[config.lang]
    require_models(config.models_root, model_dirs.ASR[config.lang])
    return _load("ASR", lambda: SherpaSTT(model_dir, lang=config.lang))


def build_llm(config: ServicesConfig):
    from .llm import LocalQwenLLM, system_prompt

    if config.fake:
        from .llm import FakeLLM
        return FakeLLM()
    llm_dir = config.llm_model_dir or model_dirs.LLM
    require_models(config.models_root, llm_dir)
    model_dir = config.models_root / llm_dir
    prompt = system_prompt(config.lang, config.long_replies, config.profile)
    if config.llm_backend != "vllm" and config.llm_model_dir:
        raise ServiceSetupError("llm.model_dir / --llm-model-dir 只用于 vllm 后端；local 后端加载不了量化模型")
    if config.llm_backend == "vllm":
        python = config.vllm_python or os.environ.get("RAWPIPE_VLLM_PYTHON")
        if not python:
            raise ServiceSetupError("--llm-backend vllm 需要 vLLM worker 的 Python：设置环境变量 "
                                    "RAWPIPE_VLLM_PYTHON，或 YAML 的 llm.python")
        worker = Path(config.vllm_worker)
        if not worker.is_absolute():
            worker = Path(__file__).resolve().parents[1] / worker
        if not Path(python).is_file():
            raise ServiceSetupError(f"找不到 vLLM 的 Python：{python}")
        if not worker.is_file():
            raise ServiceSetupError(f"找不到 vLLM worker 脚本：{worker}")
        from .vllm_client import VLLMPipeLLM
        return _load("LLM(vLLM)", lambda: VLLMPipeLLM(
            model_dir, python=python, worker=worker, system_prompt=prompt,
            max_model_len=config.vllm_max_model_len,
            gpu_memory_utilization=config.vllm_gpu_memory_utilization,
            max_num_batched_tokens=config.vllm_max_num_batched_tokens))
    return _load("LLM", lambda: LocalQwenLLM(model_dir, system_prompt=prompt))


def resolve_tts_backend(config: ServicesConfig) -> str:
    """auto：有 torch 版模型和依赖就用 torch（GPU），否则保持 sherpa（CPU）。"""
    if config.tts_backend != "auto":
        return config.tts_backend
    from .tts import KOKORO_TORCH_MODEL, KOKORO_V11_MODEL, pick_torch_tts_dir

    d = config.models_root / pick_torch_tts_dir(config.models_root, config.lang, config.speaker)
    model_ok = (d / "config.json").is_file() and (
        (d / KOKORO_TORCH_MODEL).is_file() or (d / KOKORO_V11_MODEL).is_file())
    if not model_ok:
        return "sherpa"
    try:
        has_kokoro = importlib.util.find_spec("kokoro") is not None
    except ValueError:                  # 依赖不可用时 sys.modules 里可能是个 None
        has_kokoro = False
    if not has_kokoro:
        print("[TTS] 找不到 kokoro 依赖，回退 sherpa；pip install -r requirements.txt", file=sys.stderr)
        return "sherpa"
    return "torch"


def build_tts(config: ServicesConfig):
    if config.fake:
        from .tts import FakeTTS
        return FakeTTS()
    from .tts import KOKORO_V11_DIR, SherpaTTS, default_speaker_for, pick_torch_tts_dir

    backend = resolve_tts_backend(config)
    if config.lang == "en" and backend != "torch":
        # 英语音色只有 torch 版的音色文件；sherpa 那份是按中文配置的（cmn + 中文数字规则）
        raise ServiceSetupError("英语目前只支持 torch 版 kokoro：模型没下齐的话先运行 "
                                "python scripts/download_models.py --only tts-torch --only tts-en-voices")
    if backend == "torch":
        tts_dir = pick_torch_tts_dir(config.models_root, config.lang, config.speaker)
    else:
        tts_dir = model_dirs.TTS_SHERPA
    require_models(config.models_root, tts_dir)
    speaker = config.speaker or default_speaker_for(config.lang, tts_dir == KOKORO_V11_DIR)
    model_dir = config.models_root / tts_dir
    if backend == "torch":
        from .tts import KokoroTorchTTS
        return _load("TTS", lambda: KokoroTorchTTS(model_dir, speaker=speaker, lang=config.lang,
                                                   device=config.tts_device))
    return _load("TTS", lambda: SherpaTTS(model_dir, speaker=speaker))


def build_vad(config: ServicesConfig):
    from ..endpointing.vad import EnergyVAD, FakeVAD, SileroVAD

    if config.vad == "energy":
        return EnergyVAD()
    if config.vad == "fake":
        if not config.vad_script:
            raise ServiceSetupError("--vad fake 需要用 --vad-script 给出哪几段是语音，比如 '1-3,6-8.5'")
        segments = [tuple(float(x) for x in part.split("-")) for part in config.vad_script.split(",")]
        return FakeVAD(segments)
    require_models(config.models_root, model_dirs.VAD)
    return SileroVAD(config.models_root / model_dirs.VAD / "model.onnx", threshold=config.vad_threshold)


def build_two_pass(config: ServicesConfig):
    """二次识别的离线模型。不用（none）或者用假服务时返回 None。"""
    if config.fake or config.asr_two_pass == "none":
        return None
    if config.asr_two_pass == "paraformer" and config.lang != "zh":
        raise ServiceSetupError("Paraformer 只有中文模型，英语请用 --asr-2pass sensevoice")
    from .stt import SherpaOfflineSTT

    model_dir = config.models_root / model_dirs.ASR_TWO_PASS[config.asr_two_pass]
    require_models(config.models_root, model_dirs.ASR_TWO_PASS[config.asr_two_pass])
    return _load(f"二次识别 {config.asr_two_pass}", lambda: SherpaOfflineSTT(
        model_dir, kind=config.asr_two_pass, lang=config.lang, threads=config.asr_threads, itn=config.asr_itn))


def build_eot(config: ServicesConfig):
    """语义端点模型。不用（none）或者用假服务时返回 None，这时只按静音时长判说完。"""
    if config.fake or config.eot_model == "none":
        return None
    from ..endpointing.eot import build_eot as build_model

    try:
        model = build_model(
            config.eot_model, config.models_root, device=config.eot_device, fast=config.eot_fast,
            model_dir=config.eot_model_dir, backbone_dir=config.eot_backbone_dir)
    except FileNotFoundError as exc:
        raise ServiceSetupError(
            f"端点模型没下齐：{exc}\n"
            f"需要 {config.models_root / config.eot_model_dir}（hf download AustinXiao/voxturn）和 "
            f"{config.models_root / config.eot_backbone_dir}（hf download Qwen/Qwen3-ASR-0.6B-hf），"
            "下载前先设 HF_ENDPOINT=https://hf-mirror.com") from exc
    print(f"[加载] 端点模型 {config.eot_model}：权重显存 {model.vram_gb:.2f}GB，设备 {model.device}", flush=True)
    return model


def build_kb(config: ServicesConfig):
    from sentence_transformers import SentenceTransformer

    from ..dialog.kb import ENTRIES_FILE, KnowledgeBase

    require_models(config.models_root, model_dirs.KB_EMBEDDING)
    model = _load("知识库检索模型", lambda: SentenceTransformer(
        str(config.models_root / model_dirs.KB_EMBEDDING), device="cpu"))
    return KnowledgeBase.from_json(ENTRIES_FILE, lambda texts: model.encode(list(texts), batch_size=64))


def build_agent(config: ServicesConfig, llm: LLM) -> Agent:
    if config.profile == "chat":
        return Agent(llm)
    from ..dialog.business import SupportDesk, support_tools

    return Agent(llm, support_tools(SupportDesk.load()), kb=build_kb(config))


def build_services(config: ServicesConfig) -> Services:
    """建齐一次会话要用的服务。模型只加载一次，所有会话共用。"""
    llm = build_llm(config)
    tts = build_tts(config)
    return Services(build_stt(config), llm, tts, build_vad(config), build_two_pass(config), build_eot(config),
                    agent=build_agent(config, llm), filler=Filler(tts) if config.profile == "support" else None)
