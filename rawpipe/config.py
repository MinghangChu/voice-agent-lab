"""YAML 配置：把模型路径、端点参数和 EOT 策略从命令行参数里抽出来。

入口在 `rawpipe.cli.main()`：先扫描 `--config` / `RAWPIPE_CONFIG`，加载配置，再把它当作
argparse 的默认值。优先级：

    命令行显式参数  >  --config / RAWPIPE_CONFIG  >  代码里的默认值

示例：

    python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
    RAWPIPE_CONFIG=configs/fixed-silence.yaml python -m rawpipe eval-endpoint

`--config` 也可以放在支持它的子命令后面（session / serve / eval-*），效果一样。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class _Section(BaseModel):
    # 拼错 key 时直接报错，不要静默忽略。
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
    lang: Literal["zh", "en"] = Field(default="zh", description="等价于 --lang")
    fake: bool = Field(default=False, description="等价于 --fake：用假服务，不加载模型")


class ServerConfig(_Section):
    host: str = Field(default="127.0.0.1", description="serve 的监听地址，等价于 --host")
    port: int = Field(default=8000, ge=1, le=65535, description="serve 的监听端口，等价于 --port")
    out: str = Field(default="runs", description="serve 的会话记录输出目录，等价于 --out")


class TTSConfig(_Section):
    speaker: str | None = Field(default=None, description="kokoro 音色，等价于 --speaker；null 表示按语言取默认")
    backend: Literal["auto", "sherpa", "torch"] = Field(
        default="auto", description="等价于 --tts-backend：auto 有 torch 模型就用 GPU，否则 sherpa（CPU）")
    device: Literal["cuda", "cpu", "auto"] = Field(
        default="cuda", description="torch 后端的设备，等价于 --tts-device；cuda 不可用时自动回退 CPU")


class GuardConfig(_Section):
    min_speech: float = Field(default=0.2, gt=0.0, description="播放期间连续有声多久才算插话，等价于 --guard-min-speech")
    threshold: float | None = Field(
        default=0.5, ge=0.0, le=1.0, description="播放期间的 VAD 阈值，等价于 --guard-threshold；null 等价于 --no-threshold")
    db: float | None = Field(
        default=-35.0, description="播放期间的能量门槛（dBFS），等价于 --guard-db；null 等价于 --no-energy")


class SplitterConfig(_Section):
    first_max: int | None = Field(
        default=None, ge=1, description="首句最长多少字（英语按词计），等价于 --first-max；null 表示按语言取默认")
    soft_min: int = Field(
        default=2, ge=0, description="首句在逗号前至少多少字才切（英语按词计），等价于 --soft-min")


class EndpointConfig(_Section):
    vad: Literal["silero", "energy", "fake"] = "silero"
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    min_speech: float = Field(default=0.12, gt=0.0)
    min_silence: float = Field(default=2.0, gt=0.0)
    entity_silence: float = Field(default=3.0, gt=0.0)
    entity_hold: bool = True


class EOTConfig(_Section):
    model: Literal["none", "voxturn"] = Field(default="none", description="等价于 --eot-model")
    pause_sec: float = Field(default=0.2, ge=0.0, description="等价于 --eot-pause")
    recheck_sec: float = Field(default=0.25, gt=0.0, description="等价于 --eot-recheck")
    threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="等价于 --eot-threshold")
    fast: bool = Field(default=True, description="VoxTurn 服务模式（合并 LoRA + CUDA Graph）")
    device: Literal["cuda", "cpu"] = "cuda"
    model_dir: str = Field(default="voxturn", description="相对 models.root 的 VoxTurn 权重目录")
    backbone_dir: str = Field(
        default="qwen3-asr-0.6b-hf",
        description="相对 models.root 的 Qwen3-ASR-0.6B 骨干目录",
    )

    @field_validator("model_dir", "backbone_dir")
    @classmethod
    def _expand(cls, value: str) -> str:
        expanded = _expand_path(value)
        assert expanded is not None
        return expanded


class ASRConfig(_Section):
    two_pass: Literal["none", "sensevoice", "paraformer"] = Field(
        default="none",
        description="等价于 --asr-2pass：判说完后用离线模型再识别一遍（none 表示只用流式）",
    )
    threads: int = Field(default=4, ge=1, le=16, description="等价于 --asr-2pass-threads")
    itn: bool | None = Field(
        default=None,
        description="等价于 --asr-2pass-itn / --no-asr-2pass-itn；null 表示按语言取默认（中文开、英语关）",
    )


class RawpipeConfig(_Section):
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    endpoint: EndpointConfig = Field(default_factory=EndpointConfig)
    eot: EOTConfig = Field(default_factory=EOTConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    splitter: SplitterConfig = Field(default_factory=SplitterConfig)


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
        return RawpipeConfig.model_validate(data)
    except ValidationError as exc:
        raise ValueError(f"配置文件不合法：{config_path}\n{exc}") from exc
