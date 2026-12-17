"""配置：会话参数的类型定义，以及 YAML 配置文件。

参数各有一个定义处：`SessionConfig`（会话参数）和 `ServicesConfig`（服务的构造参数），
默认值和取值范围都写在它们里面。

YAML 配置只表示「改了哪几项」，本身不带默认值。入口在 `rawpipe.cli.main()`：先扫描
`--config` / RAWPIPE_CONFIG，读入配置，再和命令行合并（`cli.session_config`、`cli.services_config`）。优先级：

    命令行显式参数  >  --config / RAWPIPE_CONFIG  >  类型定义里的默认值

示例：

    python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
    RAWPIPE_CONFIG=configs/fixed-silence.yaml python -m rawpipe eval-endpoint

`--config` 也可以放在支持它的子命令后面（session / serve / eval-*），效果一样。
字段和命令行的对应关系见 configs/README.md。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from . import model_dirs

DUPLEX_ROUTES = ("e2e-duplex", "e2e-duplex-gated")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- 会话参数

class BargeGuard(_Model):
    """防自打断的几道关口。只在 THINKING、SPEAKING 两个状态下生效，None 表示这一层不用。

    min_dbfs        能量门槛：播放期间帧能量低于它不算语音。这是起主要作用的一层
    min_speech_sec  防抖：播放期间连续有声要更久才算开口
    vad_threshold   阈值：播放期间把 VAD 的阈值抬高（只对有 threshold 属性的 VAD 生效）
    tail_sec        播放结束之后，这几道关口继续生效多久

    取值的依据（W2 回声对照，见 docs/W2-问题与解决方案.md）：
      回声 -30dB 时，能量门槛 -35dBFS 一层就够；阈值从 0.7 降到 0.5、防抖从 0.3s 降到 0.2s，
      自打断的临界点都还在 -18dB 附近。所以默认不再抬高阈值，防抖取 0.2s，
      这样插话的停播时间能快 100ms 左右。
    """

    min_speech_sec: float = Field(default=0.2, gt=0.0)
    vad_threshold: float | None = Field(default=0.5, ge=0.0, le=1.0)
    min_dbfs: float | None = -35.0
    # 扬声器的最后一帧放完，回声还要经过延迟和一帧的边界才到麦克风，VAD 自己也有几十毫秒的拖尾。
    # 实测播完 115ms 后还会被尾音误触发
    tail_sec: float = Field(default=0.3, ge=0.0)


class EOTPolicy(_Model):
    """什么时候问语义端点模型、概率多高算说完。

    pause_sec     静音达到这么久才第一次问。VoxTurn 作者给的 LiveKit 接入是在 200 毫秒静音处问第一次
    recheck_sec   没达到阈值时，隔多久再问一次。停顿越久模型越有把握，所以要反复问而不是只问一次
    threshold     「说完了」的概率达到多少就判说完。VoxTurn 论文的默认值是 0.8；
                  调低响应更快、更容易打断，调高更稳、但更多的话要等到静音上限
    """

    pause_sec: float = Field(default=0.2, ge=0.0)
    recheck_sec: float = Field(default=0.25, gt=0.0)
    threshold: float = Field(default=0.8, ge=0.0, le=1.0)


class SplitterSettings(_Model):
    first_max: int | None = Field(default=None, ge=1, description="首句最长多少字；None 表示按语言取默认")
    soft_min: int = Field(default=2, ge=0)


class ProactiveSettings(_Model):
    """主动交互和附和的开关与节奏。默认都关闭，演示配置再打开。"""

    opener: bool = False
    opener_delay_sec: float = Field(default=0.6, ge=0.0)
    backchannel: bool = False
    backchannel_after_sec: float = Field(default=1.2, ge=0.0)
    backchannel_interval_sec: float = Field(default=2.5, ge=0.5)


class SessionConfig(_Model):
    """一次连续会话的全部参数。

    lang                 对话语言，决定切句按字还是按词，以及首句长度的默认值
    min_speech_sec       连续有声多久才算开口
    min_silence_sec      开口后连续无声多久才算说完；开了语义端点模型时是兜底的上限
    max_utterance_sec    一句话最长多久，到了强制判说完
    preroll_sec          开口之前缓存多长的音频，用来找回这句话真正的开头
    entity_hold          句尾像数字、邮箱、地址时把静音放宽到 entity_silence_sec
    guard                防自打断的关口，见 BargeGuard
    eot_policy           语义端点模型的用法，见 EOTPolicy
    splitter             切句的首句长度
    history_turns        发给模型的历史轮数；更早的轮次不再进上下文
    proactive            主动开场和用户说话时的附和的开关与节奏
    """

    lang: Literal["zh", "en"] = "zh"
    min_speech_sec: float = Field(default=0.12, gt=0.0)
    min_silence_sec: float = Field(default=2.0, gt=0.0)
    max_utterance_sec: float = Field(default=30.0, gt=0.0)
    preroll_sec: float = Field(default=1.0, ge=0.0)
    entity_hold: bool = True
    entity_silence_sec: float = Field(default=3.0, gt=0.0)
    guard: BargeGuard = Field(default_factory=BargeGuard)
    eot_policy: EOTPolicy = Field(default_factory=EOTPolicy)
    splitter: SplitterSettings = Field(default_factory=SplitterSettings)
    history_turns: int = Field(default=8, ge=1)
    proactive: ProactiveSettings = Field(default_factory=ProactiveSettings)

    @model_validator(mode="after")
    def _first_max_by_lang(self) -> "SessionConfig":
        if self.splitter.first_max is None:
            self.splitter.first_max = 16 if self.lang == "en" else 24
        return self


# ---------------------------------------------------------------- 服务的构造参数

class EmotionSettings(_Model):
    """陪伴场景的情绪分类器参数。"""

    model: Literal["none", "emotion-zh-bert", "emotion-zh-deberta"] = "emotion-zh-bert"
    device: Literal["cuda", "cpu", "auto"] = "cuda"
    min_confidence: float = Field(default=0.5, ge=0.0, le=1.0, description="低于它按中性处理")
    secondary_threshold: float = Field(default=0.25, ge=0.0, le=1.0, description="次要情绪的门槛")
    crisis_guard: bool = Field(default=True, description="显式自伤表达时切换到危机策略")


class SpeechEmotionSettings(_Model):
    """陪伴场景的语音情绪分类器参数。"""

    model: Literal["none", "emotion2vec-plus-base"] = "emotion2vec-plus-base"
    device: Literal["cuda", "cpu", "auto"] = "cuda"
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0, description="语音情绪低于它不覆盖文本")
    margin: float = Field(default=0.2, ge=0.0, le=1.0, description="语音情绪主类至少要高出 neutral 这么多")
    max_seconds: float = Field(default=10.0, ge=0.1, description="最多分析最近多少秒的音频")


class CompanionSettings(_Model):
    """陪伴场景：人设、记忆库和检索参数。"""

    db: str = Field(default="data/companion/memory.db", description="SQLite 记忆库路径")
    persona: str = Field(default="xiaoman", description="默认人设 id；新用户第一次会话使用")
    persona_dir: str = Field(default="configs/personas", description="人设 YAML 目录")
    embedding_model: str = Field(default=model_dirs.KB_EMBEDDING, description="向量模型目录名，相对 models.root")
    top_k: int = Field(default=6, ge=1, le=20, description="每轮注入的相关记忆条数")
    min_score: float = Field(default=0.35, ge=0.0, le=1.0, description="记忆检索的最低余弦分数")
    max_chars: int = Field(default=600, ge=100, description="注入提示词的记忆字符上限")
    max_pinned: int = Field(default=8, ge=1, le=20, description="始终注入的 pinned 记忆上限")
    extract: bool = Field(default=True, description="会话结束后是否抽取长期记忆")
    dedupe_score: float = Field(default=0.93, ge=0.0, le=1.0, description="同 kind 记忆去重的余弦阈值")
    extract_chars: int = Field(default=12000, ge=1000, description="交给抽取器的对话字符上限")
    emotion: EmotionSettings = Field(default_factory=EmotionSettings)
    speech_emotion: SpeechEmotionSettings = Field(default_factory=SpeechEmotionSettings)

    @field_validator("db", "persona_dir")
    @classmethod
    def _expand(cls, value: str) -> str:
        return os.path.expandvars(os.path.expanduser(value))


class E2ESettings(_Model):
    """路线 2（单工端到端）的 llama-omni-server 配置。

    binary / source_dir / model_dir 不写时按 models_root 下的 w7 部署目录取。
    默认配置是降显存档：ctx 2048 + LLM 最后 2 层（n_gpu_layers=34）放 CPU，TTS 和 token2wav
    留在 GPU（实测 token2wav 放 CPU 时 RTF > 5、不可实时；TTS 层放 CPU 会拖慢首音和播放）。
    实测与 VoxTurn（1.46GB）同卡无 OOM，首音约 1.5 秒；不开 VoxTurn 时可调高 n_gpu_layers。
    """

    binary: str | None = None
    source_dir: str | None = None
    model_dir: str | None = None
    model_file: str = "MiniCPM-o-4_5-Q4_K_M.gguf"
    ref_audio: str | None = None
    ctx_size: int = Field(default=2048, ge=512)
    n_gpu_layers: int = Field(default=34, ge=0)
    tts_gpu_layers: int = Field(default=100, ge=0)
    token2wav_device: Literal["gpu:0", "cpu"] = "gpu:0"
    host: str = "127.0.0.1"
    port: int = Field(default=0, ge=0, le=65535)
    startup_timeout: float = Field(default=180.0, gt=0.0)
    tts_timeout: float = Field(default=120.0, gt=0.0)
    extra_args: list[str] = Field(default_factory=list)

    @field_validator("binary", "source_dir", "model_dir", "ref_audio")
    @classmethod
    def _expand(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return os.path.expandvars(os.path.expanduser(value))


class EdgeInSettings(_Model):
    """路线 3/4（全双工端到端）的 EdgeIn-Omni-2B-INT8 运行时配置。

    路径是当前隔离环境的默认位置；bundle_dir 不写时按 models_root/edgein-omni-2b-int8-ms 取。
    python 不写时用启动 rawpipe 的解释器。
    """

    source_dir: str = "/root/autodl-tmp/edgein-src"
    deps_dir: str = "/root/autodl-tmp/edgein-deps"
    bundle_dir: str | None = None
    cuda_home: str = "/root/autodl-tmp/cuda-12.6"
    kernel_dir: str = "/root/autodl-tmp/edgein-kernels"
    python: str | None = None
    host: str = "127.0.0.1"
    port: int = Field(default=0, ge=0, le=65535)
    threads: int = Field(default=4, ge=1, le=16)
    startup_timeout: float = Field(default=300.0, gt=0.0)

    @field_validator("source_dir", "deps_dir", "bundle_dir", "cuda_home", "kernel_dir", "python")
    @classmethod
    def _expand(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return os.path.expandvars(os.path.expanduser(value))


class ServicesConfig(_Model):
    """构造一次会话的各项服务要用到的参数。

    models_root      模型根目录
    lang             对话语言：决定识别模型、音色和提示词
    fake             用假服务，不加载任何模型
    vad              语音活动检测的实现；fake 按脚本返回结果，只用于测试
    vad_threshold    Silero 判「有声」的概率门槛
    vad_script       vad 为 fake 时哪几段时间是语音，比如 "1-3,6-8.5"
    tts_backend      合成后端：auto 表示有 torch 版模型和依赖就用 GPU，否则用 sherpa（CPU）
    tts_device       torch 后端跑在哪里；cuda 不可用时自动回退 CPU
    speaker          音色；None 表示按语言和模型版本取默认
    long_replies     用长回答的提示词（打断评测需要）
    profile          场景：chat 是通用聊天助手；support 是售后助手，带查订单、建工单、转人工三个工具；
                     companion 是陪伴助手，带人设和长期记忆
    companion        陪伴场景的参数，见 CompanionSettings
    llm_backend      生成后端：local 在进程内跑 transformers；vllm 通过管道调用独立环境的 vLLM worker
    llm_model_dir    生成模型目录（相对模型根目录，也可以写绝对路径）；默认 llm-qwen3-4b-instruct-2507。
                     量化模型（如 AWQ）只能配合 vllm 后端
    vllm_python      vLLM worker 用的 Python，默认环境变量 RAWPIPE_VLLM_PYTHON
    vllm_worker      worker 脚本，默认 scripts/vllm_worker.py（相对仓库根目录）
    vllm_max_model_len             vLLM 的上下文长度，显存有限，默认 2048
    vllm_gpu_memory_utilization    vLLM 预分配的显存比例。默认 0.88 是在本机 11GB 卡上标定的：
                                   4B 权重 + 2048 上下文的 KV 正好放得下（KV 容量约 2900 token），
                                   还留得下合成（约 0.6GB）；语义端点模型（1.46GB）放不下，不能同时开
    vllm_max_num_batched_tokens    vLLM 单批最大 token 数
    asr_two_pass     二次识别的离线模型；none 表示只用流式识别
    asr_threads      二次识别的线程数
    asr_itn          二次识别是否做数字规整；None 表示按语言取默认（中文开、英语关）
    eot_model        语义端点模型；none 表示只按静音时长判断
    eot_fast         VoxTurn 服务模式：合并 LoRA、启用 CUDA Graph
    eot_device       语义端点模型的推理设备
    eot_model_dir    VoxTurn 权重目录，相对模型根目录，也可以写绝对路径
    eot_backbone_dir VoxTurn 的骨干模型目录，相对模型根目录
    route            路线：cascade 是级联链路（路线 1）；e2e-simplex 是单工端到端 + 外部端点（路线 2）；
                     e2e-duplex 是纯全双工端到端（路线 4）；e2e-duplex-gated 是全双工端到端 + VAD 门控（路线 3）
    e2e              路线 2 的 llama-omni-server 配置
    edgein           路线 3/4 的 EdgeIn-Omni-2B-INT8 运行时配置
    """

    models_root: Path
    lang: Literal["zh", "en"] = "zh"
    fake: bool = False
    vad: Literal["silero", "energy", "fake"] = "silero"
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    vad_script: str = ""
    tts_backend: Literal["auto", "sherpa", "torch"] = "auto"
    tts_device: Literal["cuda", "cpu", "auto"] = "cuda"
    speaker: str | None = None
    long_replies: bool = False
    profile: Literal["chat", "support", "companion"] = "chat"
    companion: CompanionSettings = Field(default_factory=CompanionSettings)
    llm_backend: Literal["local", "vllm"] = "local"
    llm_model_dir: str | None = None
    vllm_python: str | None = None
    vllm_worker: str = "scripts/vllm_worker.py"
    vllm_max_model_len: int = Field(default=2048, ge=512)
    vllm_gpu_memory_utilization: float = Field(default=0.88, gt=0.0, le=1.0)
    vllm_max_num_batched_tokens: int = Field(default=2048, ge=512)
    asr_two_pass: Literal["none", "sensevoice", "paraformer"] = "none"
    asr_threads: int = Field(default=4, ge=1, le=16)
    asr_itn: bool | None = None
    eot_model: Literal["none", "voxturn"] = "none"
    eot_fast: bool = True
    eot_device: Literal["cuda", "cpu"] = "cuda"
    eot_model_dir: str = "voxturn"
    eot_backbone_dir: str = "qwen3-asr-0.6b-hf"
    route: Literal["cascade", "e2e-simplex", "e2e-duplex", "e2e-duplex-gated"] = "cascade"
    e2e: E2ESettings = Field(default_factory=E2ESettings)
    edgein: EdgeInSettings = Field(default_factory=EdgeInSettings)

    @field_validator("eot_model_dir", "eot_backbone_dir")
    @classmethod
    def _expand(cls, value: str) -> str:
        return os.path.expandvars(os.path.expanduser(value))

    @model_validator(mode="after")
    def _route_constraints(self) -> "ServicesConfig":
        if self.route in ("e2e-simplex", "e2e-duplex", "e2e-duplex-gated"):
            label = "路线 2（e2e-simplex）" if self.route == "e2e-simplex" else "路线 3/4（全双工端到端）"
            if self.profile != "chat":
                raise ValueError(f"{label}只支持 --profile chat")
            if self.lang != "zh":
                raise ValueError(f"{label}目前只支持中文")
        if self.route in ("e2e-duplex", "e2e-duplex-gated") and self.eot_model != "none":
            raise ValueError("全双工端到端路线不使用外部端点模型（eot.model / --eot-model 须为 none）")
        return self


# ---------------------------------------------------------------- YAML 配置文件

class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelsConfig(_Section):
    root: str | None = Field(
        default=None,
        description="模型根目录，等价于 --models-dir；默认 $RAWPIPE_MODELS_DIR 或 /root/autodl-tmp/voice-agent-models",
    )

    @field_validator("root")
    @classmethod
    def _expand(cls, value: str | None) -> str | None:
        return _expand_path(value)


class GeneralConfig(_Section):
    lang: Literal["zh", "en"] | None = Field(default=None, description="等价于 --lang")
    fake: bool | None = Field(default=None, description="等价于 --fake：用假服务，不加载模型")
    route: Literal["cascade", "e2e-simplex", "e2e-duplex", "e2e-duplex-gated"] | None = Field(
        default=None,
        description="等价于 --route：cascade 级联链路，e2e-simplex 单工端到端 + 外部端点，"
                    "e2e-duplex 纯全双工端到端，e2e-duplex-gated 全双工端到端 + VAD 门控")
    profile: Literal["chat", "support", "companion"] | None = Field(
        default=None,
        description="等价于 --profile：chat 是通用聊天助手，support 是带工具和知识库的售后助手，"
                    "companion 是带人设和长期记忆的陪伴助手")


class E2EConfig(_Section):
    binary: str | None = Field(default=None, description="llama-omni-server 路径")
    source_dir: str | None = Field(default=None, description="llama.cpp-omni 源码目录（服务工作目录）")
    model_dir: str | None = Field(default=None, description="MiniCPM-o GGUF 目录")
    model_file: str | None = Field(default=None, description="GGUF 主模型文件名")
    ref_audio: str | None = Field(default=None, description="参考音色 WAV")
    ctx_size: int | None = Field(default=None, ge=512, description="上下文长度（降显存档默认 2048）")
    n_gpu_layers: int | None = Field(default=None, description="LLM GPU 层数")
    tts_gpu_layers: int | None = Field(default=None, ge=0, description="TTS GPU 层数")
    token2wav_device: Literal["gpu:0", "cpu"] | None = Field(default=None, description="token2wav 推理设备")
    host: str | None = Field(default=None, description="服务监听地址")
    port: int | None = Field(default=None, ge=0, le=65535, description="服务端口；0 表示自动挑空闲端口")
    startup_timeout: float | None = Field(default=None, gt=0.0, description="启动健康检查超时（秒）")
    tts_timeout: float | None = Field(default=None, gt=0.0, description="等待一段 TTS 音频的超时（秒）")
    extra_args: list[str] | None = Field(default=None, description="额外传给 llama-omni-server 的参数")


class EdgeInConfig(_Section):
    source_dir: str | None = Field(default=None, description="EdgeIn 源码目录")
    deps_dir: str | None = Field(default=None, description="EdgeIn 隔离依赖目录")
    bundle_dir: str | None = Field(default=None, description="EdgeIn 权重目录；默认 <models.root>/edgein-omni-2b-int8-ms")
    cuda_home: str | None = Field(default=None, description="CUDA 工具链目录（nvcc/头文件）")
    kernel_dir: str | None = Field(default=None, description="EdgeIn 自定义内核缓存目录")
    python: str | None = Field(default=None, description="启动 EdgeIn 子进程的 Python；默认当前解释器")
    host: str | None = Field(default=None, description="服务监听地址")
    port: int | None = Field(default=None, ge=0, le=65535, description="服务端口；0 表示自动挑空闲端口")
    threads: int | None = Field(default=None, ge=1, le=16, description="CPU 线程数")
    startup_timeout: float | None = Field(default=None, gt=0.0, description="启动就绪超时（秒）")

    @field_validator("source_dir", "deps_dir", "bundle_dir", "cuda_home", "kernel_dir", "python")
    @classmethod
    def _expand(cls, value: str | None) -> str | None:
        return _expand_path(value)


class ServerConfig(_Section):
    host: str = Field(default="127.0.0.1", description="serve 的监听地址，等价于 --host")
    port: int = Field(default=8000, ge=1, le=65535, description="serve 的监听端口，等价于 --port")
    out: str = Field(default="runs", description="serve 的会话记录输出目录，等价于 --out")


class TTSConfig(_Section):
    speaker: str | None = Field(default=None, description="kokoro 音色，等价于 --speaker；不写表示按语言取默认")
    backend: Literal["auto", "sherpa", "torch"] | None = Field(
        default=None, description="等价于 --tts-backend：auto 有 torch 模型就用 GPU，否则 sherpa（CPU）")
    device: Literal["cuda", "cpu", "auto"] | None = Field(
        default=None, description="torch 后端的设备，等价于 --tts-device；cuda 不可用时自动回退 CPU")


class GuardConfig(_Section):
    min_speech: float | None = Field(default=None, description="播放期间连续有声多久才算插话，等价于 --guard-min-speech")
    threshold: float | None = Field(
        default=None, description="播放期间的 VAD 阈值，等价于 --guard-threshold；null 等价于 --no-threshold")
    db: float | None = Field(
        default=None, description="播放期间的能量门槛（dBFS），等价于 --guard-db；null 等价于 --no-energy")
    tail: float | None = Field(default=None, description="播放结束后关口继续生效多久，等价于 --guard-tail")


class SplitterConfig(_Section):
    first_max: int | None = Field(
        default=None, description="首句最长多少字（英语按词计），等价于 --first-max；不写表示按语言取默认")
    soft_min: int | None = Field(
        default=None, description="首句在逗号前至少多少字才切（英语按词计），等价于 --soft-min")


class DialogueConfig(_Section):
    history_turns: int | None = Field(
        default=None, ge=1, description="发给模型的历史轮数，等价于 --history-turns")


class ProactiveConfig(_Section):
    opener: bool | None = Field(default=None, description="新会话开始时主动开场")
    opener_delay_sec: float | None = Field(default=None, ge=0.0, description="开场前等用户开口的秒数")
    backchannel: bool | None = Field(default=None, description="用户说话期间播短附和")
    backchannel_after_sec: float | None = Field(default=None, ge=0.0, description="开口后多久开始附和")
    backchannel_interval_sec: float | None = Field(default=None, ge=0.5, description="两次附和的最小间隔")


class EndpointConfig(_Section):
    vad: Literal["silero", "energy", "fake"] | None = None
    vad_threshold: float | None = Field(default=None, description="Silero 判「有声」的概率门槛，等价于 --threshold")
    min_speech: float | None = Field(default=None, description="连续有声多久才算开口，等价于 --min-speech")
    min_silence: float | None = Field(default=None, description="开口后连续无声多久才算说完，等价于 --min-silence")
    max_utterance: float | None = Field(default=None, description="一句话最长多久，到了强制判说完，等价于 --max-utterance")
    preroll: float | None = Field(default=None, description="开口之前缓存多长的音频，等价于 --preroll")
    entity_silence: float | None = Field(
        default=None, description="句尾像数字、邮箱、地址时，静音放宽到这个上限，等价于 --entity-silence")
    entity_hold: bool | None = Field(default=None, description="是否启用句尾实体保护，等价于 --entity-hold")


class EOTConfig(_Section):
    model: Literal["none", "voxturn"] | None = Field(default=None, description="等价于 --eot-model")
    pause_sec: float | None = Field(default=None, description="静音多久后开始问模型，等价于 --eot-pause")
    recheck_sec: float | None = Field(default=None, description="模型说「没说完」时，隔多久再问一次，等价于 --eot-recheck")
    threshold: float | None = Field(default=None, description="「说完了」的概率达到多少就判说完，等价于 --eot-threshold")
    fast: bool | None = Field(default=None, description="VoxTurn 服务模式（合并 LoRA + CUDA Graph），等价于 --eot-fast")
    device: Literal["cuda", "cpu"] | None = Field(default=None, description="等价于 --eot-device")
    model_dir: str | None = Field(default=None, description="相对 models.root 的 VoxTurn 权重目录，等价于 --eot-model-dir")
    backbone_dir: str | None = Field(
        default=None,
        description="相对 models.root 的 Qwen3-ASR-0.6B 骨干目录，等价于 --eot-backbone-dir",
    )


class ASRConfig(_Section):
    two_pass: Literal["none", "sensevoice", "paraformer"] | None = Field(
        default=None,
        description="等价于 --asr-2pass：判说完后用离线模型再识别一遍（none 表示只用流式）",
    )
    threads: int | None = Field(default=None, description="等价于 --asr-2pass-threads")
    itn: bool | None = Field(
        default=None,
        description="等价于 --asr-2pass-itn / --no-asr-2pass-itn；null 表示按语言取默认（中文开、英语关）",
    )


class EmotionConfig(_Section):
    model: Literal["none", "emotion-zh-bert", "emotion-zh-deberta"] | None = Field(
        default=None, description="情绪分类模型；none 表示关闭")
    device: Literal["cuda", "cpu", "auto"] | None = Field(default=None, description="情绪模型设备")
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="低于它按中性处理")
    secondary_threshold: float | None = Field(default=None, ge=0.0, le=1.0, description="次要情绪的门槛")
    crisis_guard: bool | None = Field(default=None, description="显式自伤表达时切换到危机策略")


class SpeechEmotionConfig(_Section):
    model: Literal["none", "emotion2vec-plus-base"] | None = Field(
        default=None, description="语音情绪模型；none 表示关闭，等价于 --speech-emotion-model")
    device: Literal["cuda", "cpu", "auto"] | None = Field(default=None, description="语音情绪模型设备")
    min_confidence: float | None = Field(default=None, ge=0.0, le=1.0, description="语音情绪置信度门槛")
    margin: float | None = Field(default=None, ge=0.0, le=1.0, description="语音情绪高出 neutral 的最小差值")
    max_seconds: float | None = Field(default=None, ge=0.1, description="最多分析最近多少秒的音频")


class CompanionConfig(_Section):
    db: str | None = Field(default=None, description="记忆库路径；等价于 --memory-db")
    persona: str | None = Field(default=None, description="默认人设 id；等价于 --persona")
    persona_dir: str | None = Field(default=None, description="人设 YAML 目录")
    embedding_model: str | None = Field(default=None, description="向量模型目录名，相对 models.root")
    top_k: int | None = Field(default=None, ge=1, le=20, description="每轮注入的相关记忆条数")
    min_score: float | None = Field(default=None, ge=0.0, le=1.0, description="记忆检索的最低余弦分数")
    max_chars: int | None = Field(default=None, ge=100, description="注入提示词的记忆字符上限")
    max_pinned: int | None = Field(default=None, ge=1, le=20, description="始终注入的 pinned 记忆上限")
    extract: bool | None = Field(default=None, description="会话结束后是否抽取长期记忆")
    dedupe_score: float | None = Field(default=None, ge=0.0, le=1.0, description="同 kind 记忆去重的余弦阈值")
    extract_chars: int | None = Field(default=None, ge=1000, description="交给抽取器的对话字符上限")
    emotion: EmotionConfig = Field(default_factory=EmotionConfig)
    speech_emotion: SpeechEmotionConfig = Field(default_factory=SpeechEmotionConfig)

    @field_validator("db", "persona_dir")
    @classmethod
    def _expand(cls, value: str | None) -> str | None:
        return _expand_path(value)


class LLMConfig(_Section):
    backend: Literal["local", "vllm"] | None = Field(default=None, description="等价于 --llm-backend")
    model_dir: str | None = Field(
        default=None, description="模型目录，等价于 --llm-model-dir；默认 llm-qwen3-4b-instruct-2507。量化模型只能配合 vllm")
    python: str | None = Field(default=None, description="vLLM worker 的 Python，等价于环境变量 RAWPIPE_VLLM_PYTHON")
    worker: str | None = Field(default=None, description="worker 脚本，默认 scripts/vllm_worker.py")
    max_model_len: int | None = Field(default=None, ge=512, description="vLLM 的上下文长度")
    gpu_memory_utilization: float | None = Field(default=None, gt=0.0, le=1.0, description="vLLM 预分配的显存比例")
    max_num_batched_tokens: int | None = Field(default=None, ge=512, description="vLLM 单批最大 token 数")

    @field_validator("python", "worker", "model_dir")
    @classmethod
    def _expand(cls, value: str | None) -> str | None:
        return _expand_path(value)


class RawpipeConfig(_Section):
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    e2e: E2EConfig = Field(default_factory=E2EConfig)
    edgein: EdgeInConfig = Field(default_factory=EdgeInConfig)
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    endpoint: EndpointConfig = Field(default_factory=EndpointConfig)
    eot: EOTConfig = Field(default_factory=EOTConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    splitter: SplitterConfig = Field(default_factory=SplitterConfig)
    dialogue: DialogueConfig = Field(default_factory=DialogueConfig)
    proactive: ProactiveConfig = Field(default_factory=ProactiveConfig)
    companion: CompanionConfig = Field(default_factory=CompanionConfig)

    def session_overrides(self) -> dict:
        """YAML 里写出来的会话参数，按 SessionConfig 的结构返回。没写的项不在返回值里。"""
        overrides = _renamed(self.endpoint, {"min_speech": "min_speech_sec", "min_silence": "min_silence_sec",
                                             "max_utterance": "max_utterance_sec", "preroll": "preroll_sec",
                                             "entity_silence": "entity_silence_sec", "entity_hold": "entity_hold"})
        if self.dialogue.history_turns is not None:
            overrides["history_turns"] = self.dialogue.history_turns
        if proactive := self.proactive.model_dump(exclude_unset=True):
            overrides["proactive"] = proactive
        for key, section, names in (
            ("guard", self.guard, {"min_speech": "min_speech_sec", "threshold": "vad_threshold", "db": "min_dbfs",
                                   "tail": "tail_sec"}),
            ("eot_policy", self.eot, {"pause_sec": "pause_sec", "recheck_sec": "recheck_sec", "threshold": "threshold"}),
            ("splitter", self.splitter, {"first_max": "first_max", "soft_min": "soft_min"}),
        ):
            part = _renamed(section, names)
            if part:
                overrides[key] = part
        return overrides

    def services_overrides(self) -> dict:
        """YAML 里写出来的服务构造参数，按 ServicesConfig 的结构返回。没写的项不在返回值里。"""
        overrides = _renamed(self.models, {"root": "models_root"})
        overrides.update(_renamed(self.endpoint, {"vad": "vad", "vad_threshold": "vad_threshold"}))
        if companion := self.companion.model_dump(exclude_unset=True):
            overrides["companion"] = companion
        if e2e := self.e2e.model_dump(exclude_unset=True):
            overrides["e2e"] = e2e
        if edgein := self.edgein.model_dump(exclude_unset=True):
            overrides["edgein"] = edgein
        for section, names in (
            (self.general, {"lang": "lang", "fake": "fake", "profile": "profile", "route": "route"}),
            (self.llm, {"backend": "llm_backend", "model_dir": "llm_model_dir", "python": "vllm_python",
                        "worker": "vllm_worker",
                        "max_model_len": "vllm_max_model_len",
                        "gpu_memory_utilization": "vllm_gpu_memory_utilization",
                        "max_num_batched_tokens": "vllm_max_num_batched_tokens"}),
            (self.tts, {"speaker": "speaker", "backend": "tts_backend", "device": "tts_device"}),
            (self.asr, {"two_pass": "asr_two_pass", "threads": "asr_threads", "itn": "asr_itn"}),
            (self.eot, {"model": "eot_model", "fast": "eot_fast", "device": "eot_device",
                        "model_dir": "eot_model_dir", "backbone_dir": "eot_backbone_dir"}),
        ):
            overrides.update(_renamed(section, names))
        return overrides


def _renamed(section: BaseModel, names: dict[str, str]) -> dict:
    given = section.model_dump(exclude_unset=True)
    return {new: given[old] for old, new in names.items() if old in given}


def _expand_path(value: str | None) -> str | None:
    if value is None:
        return None
    return os.path.expandvars(os.path.expanduser(value))


def find_config_path(argv: list[str]) -> Path | None:
    """从命令行或环境变量里找配置文件。命令行优先，多个 --config 取最后一个。"""
    raw: str | None = None
    for index, arg in enumerate(argv):
        if arg == "--config" and index + 1 < len(argv):
            raw = argv[index + 1]
        elif arg.startswith("--config="):
            raw = arg.split("=", 1)[1]
    if raw is None:
        raw = os.environ.get("RAWPIPE_CONFIG")
    return Path(raw).expanduser() if raw else None


def load_config(path: str | Path | None) -> RawpipeConfig | None:
    """读 YAML 配置；path 为 None 时返回 None，表示全用命令行/代码默认值。"""
    if path is None:
        return None
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"配置文件不是合法 YAML：{config_path}\n{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"配置文件顶层必须是映射（key: value）：{config_path}")
    try:
        config = RawpipeConfig.model_validate(data)
        SessionConfig.model_validate(config.session_overrides())     # 取值范围在这里一并检查
        ServicesConfig.model_validate({"models_root": ".", **config.services_overrides()})
        return config
    except ValidationError as exc:
        raise ValueError(f"配置文件不合法：{config_path}\n{exc}") from exc
