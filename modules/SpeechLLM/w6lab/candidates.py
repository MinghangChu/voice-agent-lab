"""W6 候选模型注册表：人工维护字段的唯一真相源。

动态字段（下载、点赞、参数、体积、许可标签、revision）由 hf_snapshot 采集，
不在这里手写。这里的架构/延迟/许可说明只记录模型卡、config、论文或官方仓库
能核实的内容，并附来源 URL。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[3]
HF_ENDPOINT = "https://hf-mirror.com"

Role = Literal["core", "engineering-reference"]
ModelForm = Literal["native-full-duplex", "streaming-s2s", "turn-based-s2s", "engineering-reference"]
CORE_FORMS = ("native-full-duplex", "streaming-s2s", "turn-based-s2s")


@dataclass(frozen=True)
class Source:
    url: str
    note: str


@dataclass(frozen=True)
class Assessment:
    score: float
    rationale: str


@dataclass(frozen=True)
class Variant:
    label: str
    repo_id: str
    format: str
    precisions: tuple[str, ...]
    usable_for_s2s: bool
    notes: str


@dataclass(frozen=True)
class Candidate:
    key: str
    display_name: str
    repo_id: str
    family: str
    role: Role
    languages: tuple[str, ...]
    chinese_speech_in: bool
    chinese_speech_out: bool
    form: ModelForm
    backbone: str
    audio_input: str
    audio_output: str
    codec: str
    duplex_mechanism: str
    text_supervision: str
    tool_calling: str
    latency_reported: str
    latency_condition: str
    runtime_vram_gb: float | None
    runtime_requirement_note: str
    license_notes: str
    sources: tuple[Source, ...]
    variants: tuple[Variant, ...] = ()
    architecture: Assessment | None = None
    latency: Assessment | None = None


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        key="minicpm-o-4.5",
        display_name="MiniCPM-o 4.5",
        repo_id="openbmb/MiniCPM-o-4_5",
        family="MiniCPM-o",
        role="core",
        languages=("zh", "en"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="native-full-duplex",
        backbone="Qwen3-8B + SigLip2 + Whisper-medium + CosyVoice2（9B 总参数）",
        audio_input="Whisper-medium 音频编码（config: audio_chunk_length=1.0s）；支持连续音视频流",
        audio_output="CosyVoice2 / s3tokenizer 流式语音解码（示例输出 24kHz）",
        codec="config: audio_tokenizer_type=s3tokenizer；streaming_audio_chunk_size=50、streaming_sliding_window_audio_frame_rate=50Hz",
        duplex_mechanism=(
            "原生全双工：TDM 把并行输入/输出流合并为小时间片；文本与语音 token 交错解码；"
            "1Hz 主动发言决策；streaming_prefill/streaming_generate 接口"
        ),
        text_supervision="文本与语音 token 交错生成（interleaved）；系统提示含文本与参考音频音色",
        tool_calling="模型卡未声明",
        latency_reported=(
            "模型卡效率表：int4 解码 212.3 tokens/s、TTFT 0.6s、显存 11.0GB；"
            "bf16 154.3 tokens/s、TTFT 0.6s、显存 19.0GB"
        ),
        latency_condition=(
            "模型卡效率表；未注明测试 GPU、batch 与输入长度；"
            "llama.cpp-omni 低资源 Nvidia GPU 路径要求 ≥12GB 显存"
        ),
        runtime_vram_gb=11.0,
        runtime_requirement_note=(
            "模型卡 int4 效率表 11.0GB；llama.cpp-omni 要求 ≥12GB GPU；PyTorch demo 要求 ≥28GB GPU"
        ),
        license_notes=(
            "Apache-2.0（HF 卡片与 README 声明）；HF 仓库本身不含 LICENSE 文件，"
            "README 链接指向 OpenBMB/MiniCPM-V 的 LICENSE"
        ),
        sources=(
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-4_5", "模型卡：架构、语言、效率表、部署要求、许可"),
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-4_5/blob/main/config.json", "config：音频/TTS/流式字段"),
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-4_5-gguf", "GGUF 量化仓与 llama.cpp-omni 说明"),
            Source("https://huggingface.co/papers/2604.27393", "技术报告"),
        ),
        variants=(
            Variant(
                "gguf", "openbmb/MiniCPM-o-4_5-gguf", "GGUF", ("int4", "int8", "bf16"), True,
                "Q4_K_M 约 5.03GB，另有 audio/token2wav/tts 组件；llama.cpp-omni 支持全双工",
            ),
        ),
        architecture=Assessment(
            5,
            "中英双语 + 原生全双工 TDM + 主动发言 + CosyVoice2 解码；Apache-2.0 与官方 GGUF 路径齐全，最贴合 W7 场景",
        ),
        latency=Assessment(
            4,
            "官方给出 int4 TTFT 0.6s 与 212 tokens/s；原生全双工，但未注明测试 GPU，本机 11GB 处于边界",
        ),
    ),
    Candidate(
        key="minicpm-o-2.6",
        display_name="MiniCPM-o 2.6",
        repo_id="openbmb/MiniCPM-o-2_6",
        family="MiniCPM-o",
        role="core",
        languages=("zh", "en"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="streaming-s2s",
        backbone="Qwen2.5-7B + SigLip-400M + Whisper-medium-300M + ChatTTS-200M（约 8B 总参数）",
        audio_input="Whisper-medium（config: chunk_input=True, audio_chunk_length=1.0s）",
        audio_output="ChatTTS 语音解码（config: tts_config.model_type=conditional_chattts）",
        codec="ChatTTS conditional tokenizer（config 未暴露帧率）",
        duplex_mechanism=(
            "在线流式输入/输出 + TDM（streaming_prefill/streaming_generate）；"
            "实时语音对话与多模态 live streaming；4.5 才把原生全双工列为新增能力"
        ),
        text_supervision="支持实时语音对话、ASR 与文本输出；模型卡未展开监督方式",
        tool_calling="模型卡未声明",
        latency_reported="未公开（模型卡无 TTFT/首音延迟数值）",
        latency_condition="config: audio_chunk_length=1.0s；流式接口 streaming_prefill/streaming_generate",
        runtime_vram_gb=9.0,
        runtime_requirement_note=(
            "模型卡称 int4 版约 7GB 显存，int4 仓 README 写约 9GB，取保守值 9GB；"
            "int4 依赖 AutoGPTQ 自定义分支，卡片要求 transformers==4.44.2"
        ),
        license_notes=(
            "Apache-2.0（HF 卡片与 README 声明）；HF 仓库本身不含 LICENSE 文件，"
            "README 链接指向 OpenBMB/MiniCPM-V 的 LICENSE"
        ),
        sources=(
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-2_6", "模型卡：架构、语言、流式接口与 int4 说明"),
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-2_6/blob/main/config.json", "config：音频块与 TTS 字段"),
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-2_6-int4", "int4 量化仓 README（显存与依赖）"),
            Source("https://hf-mirror.com/openbmb/MiniCPM-o-2_6-gguf", "GGUF 仓 README（当前仅支持 vision）"),
        ),
        variants=(
            Variant(
                "int4", "openbmb/MiniCPM-o-2_6-int4", "int4 (AutoGPTQ/GPTQ)", ("int4",), True,
                "int4 README 约 9GB 显存；需 AutoGPTQ 分支，官方称支持尚在提交",
            ),
            Variant(
                "gguf", "openbmb/MiniCPM-o-2_6-gguf", "GGUF", ("int4", "int8", "bf16"), False,
                "README 明确当前仅支持 vision 能力，语音/全模式未支持；不计入 S2S 本地路径",
            ),
        ),
        architecture=Assessment(
            4,
            "中英端到端流式语音对话、TDM、Apache-2.0；前代模型、非原生全双工，ChatTTS 解码",
        ),
        latency=Assessment(3, "提供流式推理接口与 1s 音频块；无官方延迟数字"),
    ),
    Candidate(
        key="step-audio-2-mini",
        display_name="Step-Audio 2 mini",
        repo_id="stepfun-ai/Step-Audio-2-mini",
        family="Step-Audio 2",
        role="core",
        languages=("zh", "en"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="turn-based-s2s",
        backbone="StepAudio2ForCausalLM：28 层/3584 hidden 文本骨干（8.32B 总参数）",
        audio_input="音频编码器 32 层/1280 hidden、n_mels=128、n_codebook_size=4096（config）；端到端音频理解",
        audio_output="端到端语音对话；README 依赖 s3tokenizer、diffusers、hyperpyyaml 等语音 token/解码组件",
        codec="config: audio_encoder n_codebook_size=4096；语音输出 codec 未在 config 展开",
        duplex_mechanism="端到端语音对话 + 工具调用/多模态 RAG；模型卡未声明流式或全双工接口（按回合式计）",
        text_supervision="文本与语音对话；支持工具调用与多模态 RAG（模型卡）",
        tool_calling="支持（模型卡列出 StepEval-Audio-Toolcall）",
        latency_reported="未公开",
        latency_condition="模型卡与 config 未给出流式/延迟指标",
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "模型卡未给出显存要求；HF 上未发现官方或常用量化仓（GGUF/int4/AWQ 均未找到），"
            "8.32B bf16 权重下限约 15.5GiB"
        ),
        license_notes=(
            "Apache-2.0（HF 卡片与 README 声明，官方 GitHub 标 Apache-2.0）；"
            "HF 仓库未附 LICENSE 文件，README 相对链接失效"
        ),
        sources=(
            Source("https://hf-mirror.com/stepfun-ai/Step-Audio-2-mini", "模型卡：架构、语言、工具调用/评测与许可"),
            Source("https://hf-mirror.com/stepfun-ai/Step-Audio-2-mini/blob/main/config.json", "config：文本与音频配置"),
            Source("https://arxiv.org/abs/2507.16632", "Step-Audio 2 技术报告"),
        ),
        architecture=Assessment(
            4,
            "端到端中英 S2S + 原生工具调用/多模态 RAG，功能最贴近售后助手；但未声明流式/全双工，非原生全双工",
        ),
        latency=Assessment(2, "无流式接口与公开延迟数字，回合式推理的首音等待不可控"),
    ),
    Candidate(
        key="qwen2.5-omni-3b",
        display_name="Qwen2.5-Omni-3B",
        repo_id="Qwen/Qwen2.5-Omni-3B",
        family="Qwen2.5-Omni",
        role="core",
        languages=("zh", "en"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="streaming-s2s",
        backbone="Qwen2.5-Omni Thinker–Talker：Thinker 36 层/2048 hidden + Talker 24 层/896 hidden（总参数 5.54B）",
        audio_input="Qwen2.5-Omni audio encoder 32 层；支持分块输入",
        audio_output="Talker + token2wav 流式语音生成（config: token2wav_config, position_id_per_seconds=25, seconds_per_chunk=2s）",
        codec="Talker 音频 token 率 25Hz（config position_id_per_seconds=25）；Talker vocab 8448",
        duplex_mechanism="Thinker–Talker 流式输出、分块输入（模型卡：chunked input and immediate output）；未声明原生全双工/打断",
        text_supervision="Thinker 生成文本表示，Talker 并行/流式生成语音 token（模型卡）",
        tool_calling="模型卡未声明",
        latency_reported="未公开具体 TTFT/首音数值（模型卡称 streaming / immediate output）",
        latency_condition="config: seconds_per_chunk=2s；未注明 GPU",
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "bf16 权重下限约 10.3GiB，接近 11GB 无余量；GGUF 仅文本/音频输入、Audio generation ❌，"
            "不能作为本地 S2S 路径；且许可为非商用"
        ),
        license_notes=(
            "Qwen Research License Agreement（HF LICENSE 明确仅限非商业研究/评估，"
            "商用需向阿里云另行申请许可）"
        ),
        sources=(
            Source("https://hf-mirror.com/Qwen/Qwen2.5-Omni-3B", "模型卡：Thinker–Talker 架构、流式/分块输入、中文评测"),
            Source("https://hf-mirror.com/Qwen/Qwen2.5-Omni-3B/blob/main/config.json", "config：Thinker/Talker/token2wav 字段"),
            Source("https://hf-mirror.com/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE", "Qwen Research License 原文"),
            Source("https://hf-mirror.com/ggml-org/Qwen2.5-Omni-3B-GGUF", "GGUF 仓 README：Audio generation ❌"),
        ),
        variants=(
            Variant(
                "gguf", "ggml-org/Qwen2.5-Omni-3B-GGUF", "GGUF", ("int4", "int8", "bf16"), False,
                "README 明确 Audio generation ❌，仅支持文本/音频输入；不计入 S2S 本地路径",
            ),
        ),
        architecture=Assessment(
            4,
            "Thinker–Talker 流式语音生成、支持中文输入/输出；但非原生全双工，且本地 GGUF 路径不支持语音输出",
        ),
        latency=Assessment(3, "流式 Talker（25Hz token、2s chunk 配置），但模型卡未给延迟数字"),
    ),
    Candidate(
        key="qwen2.5-omni-7b",
        display_name="Qwen2.5-Omni-7B",
        repo_id="Qwen/Qwen2.5-Omni-7B",
        family="Qwen2.5-Omni",
        role="core",
        languages=("zh", "en"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="streaming-s2s",
        backbone="Qwen2.5-Omni Thinker–Talker：Thinker 28 层/3584 hidden + Talker 24 层/896 hidden（总参数 10.73B）",
        audio_input="Qwen2.5-Omni audio encoder 32 层；支持分块输入",
        audio_output="Talker + token2wav 流式语音生成（config: token2wav_config, position_id_per_seconds=25, seconds_per_chunk=2s）",
        codec="Talker 音频 token 率 25Hz（config position_id_per_seconds=25）；Talker vocab 8448",
        duplex_mechanism="Thinker–Talker 流式输出、分块输入（模型卡：chunked input and immediate output）；未声明原生全双工/打断",
        text_supervision="Thinker 生成文本表示，Talker 并行/流式生成语音 token（模型卡）",
        tool_calling="模型卡未声明",
        latency_reported="未公开具体 TTFT/首音数值（模型卡称 streaming / immediate output）",
        latency_condition="config: seconds_per_chunk=2s；未注明 GPU",
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "bf16 权重下限约 20GiB，超过 11GB；GGUF 仓 README 明确 Audio generation ❌，"
            "无本地可用 S2S 路径"
        ),
        license_notes="Apache-2.0（HF 卡片 license_name 与仓库 LICENSE 原文确认）",
        sources=(
            Source("https://hf-mirror.com/Qwen/Qwen2.5-Omni-7B", "模型卡：Thinker–Talker 架构、流式/分块输入、中文评测"),
            Source("https://hf-mirror.com/Qwen/Qwen2.5-Omni-7B/blob/main/config.json", "config：Thinker/Talker/token2wav 字段"),
            Source("https://hf-mirror.com/Qwen/Qwen2.5-Omni-7B/blob/main/LICENSE", "Apache-2.0 LICENSE 原文"),
            Source("https://hf-mirror.com/ggml-org/Qwen2.5-Omni-7B-GGUF", "GGUF 仓 README：Audio generation ❌"),
        ),
        variants=(
            Variant(
                "gguf", "ggml-org/Qwen2.5-Omni-7B-GGUF", "GGUF", ("int4", "int8", "bf16"), False,
                "README 明确 Audio generation ❌，仅支持文本/音频输入；不计入 S2S 本地路径",
            ),
        ),
        architecture=Assessment(
            4,
            "Thinker–Talker 流式语音生成、支持中文输入/输出；但非原生全双工，本地无可用语音输出路径",
        ),
        latency=Assessment(3, "流式 Talker（25Hz token、2s chunk 配置），但模型卡未给延迟数字"),
    ),
    Candidate(
        key="qwen3-omni-30b-a3b",
        display_name="Qwen3-Omni-30B-A3B-Instruct",
        repo_id="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        family="Qwen3-Omni",
        role="core",
        languages=("zh", "en", "multilingual"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="streaming-s2s",
        backbone="Qwen3-Omni MoE Thinker–Talker：Thinker 48 层/2048 hidden、Talker 20 层/1024 hidden + MoE（总参数 35.26B）",
        audio_input="AuT 音频编码器 32 层（config）；支持 19 种语音输入语言",
        audio_output="Talker + 16 层多码本 code2wav（config: 1 语义码本 4096 + 15 声学码本 2048），支持 10 种语音输出语言",
        codec="code2wav config: num_quantizers=16（num_semantic_quantizers=1）；position_id_per_seconds=13、seconds_per_chunk=2s",
        duplex_mechanism="Thinker–Talker 低延迟流式输出、自然 turn-taking（模型卡）；未声明原生全双工",
        text_supervision="Thinker 文本 + Talker 语音；系统提示支持语音助手风格（模型卡示例）",
        tool_calling="模型卡未声明",
        latency_reported="模型卡仅称低延迟流式、multi-codebook drives latency to a minimum；无具体毫秒数",
        latency_condition="config: position_id_per_seconds=13、num_quantizers=16、seconds_per_chunk=2s",
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "仓库约 70.5GB，超过本机可用磁盘；MiniCPM-o 4.5 模型卡对比表列 int4 显存 20.3GB；"
            "本机 11GB 无法部署"
        ),
        license_notes="Apache-2.0（HF 卡片 license_name=apache-2.0；HF 仓库本身不含 LICENSE 文件）",
        sources=(
            Source("https://hf-mirror.com/Qwen/Qwen3-Omni-30B-A3B-Instruct", "模型卡：MoE Thinker–Talker、多语言、许可"),
            Source("https://hf-mirror.com/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/main/config.json", "config：code2wav/Talker 字段"),
            Source("https://hf-mirror.com/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF", "GGUF 仓（未声明语音输出）"),
        ),
        variants=(
            Variant(
                "gguf", "ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF", "GGUF", ("int4", "int8", "bf16"), False,
                "README 仅给 llama-server 用法，未声明语音输出；按不可用作 S2S 计；仓库体积 115.67GB",
            ),
        ),
        architecture=Assessment(
            4,
            "开源 SOTA 级多语言 omni、MoE Thinker–Talker + 16 层多码本低延迟设计；但非原生全双工、资源远超本机",
        ),
        latency=Assessment(3, "低延迟流式与多码本设计，但模型卡无具体延迟数字"),
    ),
    Candidate(
        key="moshi",
        display_name="Moshi (moshiko)",
        repo_id="kyutai/moshiko-pytorch-bf16",
        family="Moshi",
        role="core",
        languages=("en",),
        chinese_speech_in=False,
        chinese_speech_out=False,
        form="native-full-duplex",
        backbone="Helium 文本骨干（7B 级）+ Mimi 音频 codec + depformer；并行建模用户与自身两路音频流（模型卡）",
        audio_input="Mimi codec 12.5Hz（1 层语义 + 7 层声学常用，1.1kbps；W5 实测过 Mimi）",
        audio_output="Mimi 重建 24kHz 语音 + depformer 逐帧生成音频 token；Inner Monologue 文本 token 前缀",
        codec="Mimi 12.5Hz / 8 层常用 / 2048 码本 / 1.1kbps（W5 实测）；模型卡写约 12Hz",
        duplex_mechanism="原生全双工：用户与 Moshi 两路音频流并行建模，无显式回合切分；文本 token 作 audio token 前缀（Inner Monologue）",
        text_supervision="Inner Monologue：文本 token 与音频 token 时间对齐生成",
        tool_calling="不支持（模型卡：无法访问工具，复杂任务能力有限）",
        latency_reported="理论 160ms、实测约 200ms（模型卡）",
        latency_condition="模型卡声明；未注明测试硬件与输入条件；Mimi 12.5Hz 帧长 80ms",
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "bf16 权重下限约 14.3GiB，超 11GB；官方 q8 仓 8.39GB（权重下限约 7.2GiB），"
            "本机 11GB 边界需实测"
        ),
        license_notes=(
            "CC-BY-4.0（HF 卡片；需署名）；卡片 Out-of-Scope 明确建议仅研究用途、"
            "不推荐用于专业职责（声明非许可条款）"
        ),
        sources=(
            Source("https://hf-mirror.com/kyutai/moshiko-pytorch-bf16", "模型卡：架构、语言、延迟、许可与用途声明"),
            Source("https://hf-mirror.com/kyutai/moshiko-pytorch-q8", "官方 q8 仓与 config.json"),
            Source("https://kyutai.org/Moshi.pdf", "Moshi 论文"),
        ),
        variants=(
            Variant(
                "q8", "kyutai/moshiko-pytorch-q8", "q8 safetensors", ("int8",), True,
                "官方 q8 仓 8.39GB，含 config.json；8-bit 权重",
            ),
        ),
        architecture=Assessment(
            3,
            "原生全双工标杆（双流建模 + Inner Monologue）；但仅英文、无工具调用、卡片自述复杂任务能力有限",
        ),
        latency=Assessment(5, "模型卡给出理论 160ms / 实测约 200ms，叠加原生全双工与 12.5Hz Mimi，延迟最优"),
    ),
    Candidate(
        key="lfm3-omni-2b",
        display_name="LFM3-Omni-2B",
        repo_id="LiquidAI/LFM3-Omni-2B",
        family="LFM3",
        role="core",
        languages=("zh", "en", "multilingual"),
        chinese_speech_in=True,
        chinese_speech_out=True,
        form="turn-based-s2s",
        backbone="LFM3-1.7B 骨干（24 层/2048 hidden，conv+attention 混合）+ LFM3 音频编码器 + Liquid Audio Codec（2.17B 总参数）",
        audio_input="LFM3 causal audio encoder（16 层/768 hidden，n_mels=128）；16kHz 音频输入",
        audio_output="Liquid Audio Codec + depthformer（3 层/1024 hidden）+ 12 码本（codebook_size=2017）；24kHz 语音输出",
        codec="config: num_codebooks=12、codebook_size=2017；模型卡：24kHz 语音输出",
        duplex_mechanism=(
            "端到端文本/语音输入输出，文本与语音可交错；模型卡仅写 llama.cpp 提供 realtime speech server，"
            "未声明模型级流式或全双工接口（按回合式计，W7 核实）"
        ),
        text_supervision="文本与语音交错输出（模型卡：text and speech, interleaved）；支持工具调用（模板 tools）",
        tool_calling="支持（模型卡给出 spoken requests tool calling 示例）",
        latency_reported="未公开具体 TTFT/首音数值",
        latency_condition="模型卡：GGUF/llama.cpp realtime speech server；无延迟数字",
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "2.17B；bf16 权重下限约 4.0GiB；官方 GGUF/OpenVINO int4 量化，小到可在端侧运行（模型卡）"
        ),
        license_notes=(
            "LFM Open License v1.0（LICENSE Section 5：仅年营收低于 1000 万美元的实体可商用，"
            "超过阈值未授权；非营利组织研究用途不受阈值限制）"
        ),
        sources=(
            Source("https://hf-mirror.com/LiquidAI/LFM3-Omni-2B", "模型卡：架构、语言、输出形态、工具调用、许可"),
            Source("https://hf-mirror.com/LiquidAI/LFM3-Omni-2B/blob/main/config.json", "config：音频编码、codec、骨干字段"),
            Source("https://hf-mirror.com/LiquidAI/LFM3-Omni-2B/blob/main/LICENSE", "LFM Open License v1.0 原文"),
            Source("https://hf-mirror.com/LiquidAI/LFM3-Omni-2B-GGUF", "官方 GGUF 量化仓（Q4/F16/MMProj）"),
        ),
        variants=(
            Variant(
                "gguf", "LiquidAI/LFM3-Omni-2B-GGUF", "GGUF", ("int4", "int8", "bf16"), True,
                "Q4_K_M 约 1.10GB + mmproj 0.29GB；官方 llama.cpp realtime speech server；BF16 约 3.47GB",
            ),
        ),
        architecture=Assessment(
            3,
            "2B 端到端中英语音输入/24kHz 语音输出 + 工具调用、支持 GGUF 端侧；但非全双工、未声明流式，能力规模最小",
        ),
        latency=Assessment(
            2,
            "模型卡未给延迟数字或流式接口（llama.cpp realtime speech server 只是部署形态）；2B 体积有利于延迟但未实测",
        ),
    ),
    Candidate(
        key="rightnow-duplex-v0",
        display_name="RightNow Duplex v0（工程参照）",
        repo_id="RightNowAI/duplex-v0",
        family="RightNow Duplex",
        role="engineering-reference",
        languages=("en",),
        chinese_speech_in=False,
        chinese_speech_out=False,
        form="engineering-reference",
        backbone=(
            "不是独立大模型：在全双工包装层运行 Step-Audio R1.1（vLLM，Apache-2.0，不包含在仓库）"
            "+ Step-Audio-2-mini token2wav；自带 38.7M 流式音频编码器 + 89.0M 回合控制器检查点"
        ),
        audio_input="16kHz 单声道 80ms 帧；240ms 静音后用语音模型做 yes/no 回合判定（judge prompt v1）",
        audio_output="24kHz 单声道；Step-Audio 2 token2wav 解码；推测式回复 + lead-in 填沉默",
        codec="输入 16kHz/80ms 帧；输出 24kHz/80ms 帧（config.json）",
        duplex_mechanism=(
            "全双工包装：240ms 静音触发模型判断是否说完；提前启动回复但保持静音、用户续说则撤回；"
            "240ms 用户语音打断；可选小控制器区分附和与打断（README/RESULTS）"
        ),
        text_supervision="思维链（think-first）+ 文本先行，再进入语音；lead-in 话术",
        tool_calling="仓库未实现",
        latency_reported=(
            "100 题 Big Bench Audio 实测（2026-11-30）：首音中位 1.0s / P90 1.3s（lead-in）；"
            "完整回答中位 9.2s；误开口 2/100；语音回答 WER 1.4%"
        ),
        latency_condition=(
            "RightNowAI RESULTS.md，2026-11-30；100 题 Big Bench Audio；合成语音调用方；英文；"
            "Step-Audio R1.1 于其 vLLM 镜像，权重占 62.4GiB"
        ),
        runtime_vram_gb=None,
        runtime_requirement_note=(
            "依赖 Step-Audio R1.1（RESULTS 记录权重 62.4GiB）与 vLLM 镜像；"
            "本机 11GB 无法运行，仅作工程机制参照"
        ),
        license_notes=(
            "Apache-2.0（仓库含 LICENSE/NOTICE）；依赖的 Step-Audio R1.1 同为 Apache-2.0/MIT（README 声明），"
            "基础权重不包含在仓库"
        ),
        sources=(
            Source("https://hf-mirror.com/RightNowAI/duplex-v0", "README：全双工包装机制、限制与实测摘要"),
            Source("https://hf-mirror.com/RightNowAI/duplex-v0/blob/main/RESULTS.md", "RESULTS：延迟、并发、回合判定实测"),
            Source("https://hf-mirror.com/RightNowAI/duplex-v0/blob/main/config.json", "config：音视频帧、回合判定与依赖"),
        ),
    ),
)


def to_payload(candidate: Candidate) -> dict:
    return {
        "key": candidate.key,
        "display_name": candidate.display_name,
        "repo_id": candidate.repo_id,
        "family": candidate.family,
        "role": candidate.role,
        "languages": list(candidate.languages),
        "chinese_speech_in": candidate.chinese_speech_in,
        "chinese_speech_out": candidate.chinese_speech_out,
        "form": candidate.form,
        "architecture": {
            "backbone": candidate.backbone,
            "audio_input": candidate.audio_input,
            "audio_output": candidate.audio_output,
            "codec": candidate.codec,
            "duplex_mechanism": candidate.duplex_mechanism,
            "text_supervision": candidate.text_supervision,
            "tool_calling": candidate.tool_calling,
        },
        "latency": {
            "reported": candidate.latency_reported,
            "condition": candidate.latency_condition,
        },
        "runtime": {
            "official_vram_gb": candidate.runtime_vram_gb,
            "note": candidate.runtime_requirement_note,
        },
        "license_notes": candidate.license_notes,
        "assessments": {
            "architecture": None if candidate.architecture is None else {
                "score": candidate.architecture.score,
                "rationale": candidate.architecture.rationale,
            },
            "latency": None if candidate.latency is None else {
                "score": candidate.latency.score,
                "rationale": candidate.latency.rationale,
            },
        },
        "sources": [{"url": source.url, "note": source.note} for source in candidate.sources],
        "variants": [
            {
                "label": variant.label,
                "repo_id": variant.repo_id,
                "format": variant.format,
                "precisions": list(variant.precisions),
                "usable_for_s2s": variant.usable_for_s2s,
                "notes": variant.notes,
            }
            for variant in candidate.variants
        ],
    }


def validate_candidates(candidates: tuple[Candidate, ...] | list[Candidate]) -> None:
    keys = [candidate.key for candidate in candidates]
    if len(set(keys)) != len(keys):
        raise ValueError("候选 key 重复")
    for candidate in candidates:
        if candidate.role == "core":
            if candidate.form not in CORE_FORMS:
                raise ValueError(f"{candidate.key} 的 form 不合法: {candidate.form}")
            if candidate.architecture is None or candidate.latency is None:
                raise ValueError(f"{candidate.key} 缺少架构或延迟评分")
            for name, assessment in (("architecture", candidate.architecture), ("latency", candidate.latency)):
                if not 1 <= assessment.score <= 5:
                    raise ValueError(f"{candidate.key} 的 {name} 评分超出 1-5")
            if not candidate.sources:
                raise ValueError(f"{candidate.key} 缺少来源")
        elif candidate.role == "engineering-reference":
            if candidate.form != "engineering-reference":
                raise ValueError(f"{candidate.key} 的工程参照 form 不合法")
        else:
            raise ValueError(f"{candidate.key} 的角色不合法: {candidate.role}")
        if not candidate.license_notes.strip():
            raise ValueError(f"{candidate.key} 缺少许可说明")
        for source in candidate.sources:
            if not source.url.startswith("https://"):
                raise ValueError(f"{candidate.key} 的来源 URL 不合法: {source.url}")
        labels = [variant.label for variant in candidate.variants]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{candidate.key} 的 variant label 重复")
        for variant in candidate.variants:
            if not variant.precisions:
                raise ValueError(f"{candidate.key}/{variant.label} 缺少精度")
            if any(precision not in ("bf16", "int8", "int4") for precision in variant.precisions):
                raise ValueError(f"{candidate.key}/{variant.label} 精度不合法")
