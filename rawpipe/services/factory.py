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

from ..companion.extract import MemoryExtractor
from ..companion.persona import PersonaCatalog, PersonaError
from ..companion.service import Companion, CompanionBackend
from ..companion.store import MemoryStore, MemoryStoreError
from ..core import model_dirs
from ..core.config import ServicesConfig
from ..dialog.agent import Agent
from ..dialog.prompt import PromptSource, StaticPrompt
from ..dialog.prompts import system_prompt
from ..endpointing.eot import EOTModel
from ..endpointing.vad import VAD
from .embeddings import TextEmbedder, fake_text_embedder
from .emotion import EMOTION_MODELS, EmotionModel, FakeEmotionModel, HuggingFaceEmotionModel
from .llm import LLM
from .stt import STT, OfflineSTT
from .tts import TTS, Backchannel, Filler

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
    prompt_source: PromptSource | None = field(default=None, kw_only=True)  # 静态提示词；陪伴场景由 Companion 提供
    companion: CompanionBackend | None = field(default=None, kw_only=True)  # 陪伴场景的记忆库和人设
    emotion: EmotionModel | None = field(default=None, kw_only=True)       # 陪伴场景的情绪分类器
    backchannel: Backchannel | None = field(default=None, kw_only=True)    # 陪伴场景用户说话时的短附和

    def require_prompt_source(self) -> PromptSource:
        """取静态提示词。陪伴场景没有它（由 Companion 按用户生成），不能走这里。"""
        if self.prompt_source is None:
            raise RuntimeError("这个 Services 没有静态提示词；陪伴场景要用 Companion 生成")
        return self.prompt_source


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
    from .llm import LocalQwenLLM

    if config.fake:
        from .llm import FakeLLM
        return FakeLLM()
    llm_dir = config.llm_model_dir or model_dirs.LLM
    require_models(config.models_root, llm_dir)
    model_dir = config.models_root / llm_dir
    if config.llm_backend != "vllm" and config.llm_model_dir:
        raise ServiceSetupError("llm.model_dir / --llm-model-dir 只用于 vllm 后端；local 后端加载不了量化模型")
    if config.llm_backend == "vllm":
        python = config.vllm_python or os.environ.get("RAWPIPE_VLLM_PYTHON")
        if not python:
            raise ServiceSetupError("--llm-backend vllm 需要 vLLM worker 的 Python：设置环境变量 "
                                    "RAWPIPE_VLLM_PYTHON，或 YAML 的 llm.python")
        worker = Path(config.vllm_worker)
        if not worker.is_absolute():
            worker = Path(__file__).resolve().parents[2] / worker
        if not Path(python).is_file():
            raise ServiceSetupError(f"找不到 vLLM 的 Python：{python}")
        if not worker.is_file():
            raise ServiceSetupError(f"找不到 vLLM worker 脚本：{worker}")
        from .vllm_client import VLLMPipeLLM
        return _load("LLM(vLLM)", lambda: VLLMPipeLLM(
            model_dir, python=python, worker=worker,
            max_model_len=config.vllm_max_model_len,
            gpu_memory_utilization=config.vllm_gpu_memory_utilization,
            max_num_batched_tokens=config.vllm_max_num_batched_tokens))
    return _load("LLM", lambda: LocalQwenLLM(model_dir))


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


def build_embedder(config: ServicesConfig, model_name: str | None = None) -> TextEmbedder:
    """加载一次文本编码器；知识库和长期记忆共用。"""
    if config.fake:
        return fake_text_embedder()
    from sentence_transformers import SentenceTransformer

    name = model_name or model_dirs.KB_EMBEDDING
    require_models(config.models_root, name)
    model = _load("文本编码器", lambda: SentenceTransformer(str(config.models_root / name), device="cpu"))
    dim = model.get_embedding_dimension()
    if dim is None:
        raise ServiceSetupError(f"文本编码器没有给出向量维度：{name}")
    return TextEmbedder(lambda texts: model.encode(list(texts), batch_size=64), f"{name}:{dim}", dim)


def build_kb(config: ServicesConfig, embedder: TextEmbedder):
    from ..dialog.kb import ENTRIES_FILE, KnowledgeBase

    return KnowledgeBase.from_json(ENTRIES_FILE, embedder.encode)


def build_agent(config: ServicesConfig, llm: LLM, embedder: TextEmbedder | None = None) -> Agent:
    if config.profile in ("chat", "companion"):
        return Agent(llm)
    from ..dialog.business import SupportDesk, support_tools

    return Agent(llm, support_tools(SupportDesk.load()),
                 kb=build_kb(config, embedder if embedder is not None else build_embedder(config)))


def build_emotion_model(config: ServicesConfig) -> EmotionModel | None:
    settings = config.companion.emotion
    if settings.model == "none":
        return None
    if config.fake:
        return FakeEmotionModel()
    spec = EMOTION_MODELS.get(settings.model)
    if spec is None:
        raise ServiceSetupError(f"没有这个情绪模型：{settings.model}")
    require_models(config.models_root, spec.dir_name)
    device = settings.device
    if device in ("auto", "cuda"):
        import torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif not torch.cuda.is_available():
            print("[情绪模型] CUDA 不可用，回退 CPU", file=sys.stderr)
            device = "cpu"
    return _load("情绪模型", lambda: HuggingFaceEmotionModel(
        config.models_root / spec.dir_name, spec, device=device,
        secondary_threshold=settings.secondary_threshold))


def build_companion(config: ServicesConfig, llm: LLM, embedder: TextEmbedder,
                    emotion: EmotionModel | None = None) -> CompanionBackend:
    settings = config.companion
    if config.fake:
        # 假服务不落盘、不抽取，避免污染真实记忆库
        settings = settings.model_copy(update={"db": ":memory:", "extract": False})
    try:
        personas = PersonaCatalog(settings.persona_dir)
        store = MemoryStore(settings.db, embedder, dedupe_score=settings.dedupe_score)
    except (PersonaError, MemoryStoreError) as exc:
        raise ServiceSetupError(str(exc)) from exc
    extractor = MemoryExtractor(llm, max_chars=settings.extract_chars)
    return CompanionBackend(settings, personas, store, embedder, extractor, emotion)


def open_prompt_source(services: Services, user_id: str,
                       persona_id: str | None = None) -> tuple[PromptSource, Companion | None]:
    """按场景打开一次会话的提示词来源；陪伴场景同时返回 Companion，用于会话结束整理记忆。"""
    if services.companion is not None:
        companion = services.companion.open(user_id, persona_id)
        return companion, companion
    return services.require_prompt_source(), None


def build_services(config: ServicesConfig) -> Services:
    """建齐一次会话要用的服务。模型只加载一次，所有会话共用。"""
    llm = build_llm(config)
    tts = build_tts(config)
    companion: CompanionBackend | None = None
    emotion: EmotionModel | None = None
    backchannel: Backchannel | None = None
    if config.profile == "companion":
        embedder = build_embedder(config, config.companion.embedding_model)
        emotion = build_emotion_model(config)
        companion = build_companion(config, llm, embedder, emotion)
        backchannel = Backchannel(tts)
        agent = Agent(llm)
        prompt_source: PromptSource | None = None
        filler = None
    elif config.profile == "support":
        agent = build_agent(config, llm, build_embedder(config))
        prompt_source = StaticPrompt(system_prompt(config.lang, config.long_replies, config.profile))
        filler = Filler(tts)
    else:
        agent = Agent(llm)
        prompt_source = StaticPrompt(system_prompt(config.lang, config.long_replies, config.profile))
        filler = None
    return Services(build_stt(config), llm, tts, build_vad(config), build_two_pass(config), build_eot(config),
                    agent=agent, filler=filler, prompt_source=prompt_source, companion=companion,
                    emotion=emotion, backchannel=backchannel)
