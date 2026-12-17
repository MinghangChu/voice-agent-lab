# voice-agent-lab

[English](README.md) | 简体中文

用原生 asyncio 手写的实时语音助手，不依赖语音框架。链路的每个环节都有时间戳，全部模型在本地运行，不需要云 API 和密钥。

本项目仅用于个人学习研究。部分模型带非商业许可，见各组件的说明。

## 功能

- **级联链路（路线 1，默认）**：采集 → 流式识别 → 大模型 → 流式合成 → 播放，用户随时可以开口打断。
- **端点检测与打断**：四状态的会话状态机判断用户说完没有；助手回复时用户开口，就停掉正在进行的回复和播放。可选语义端点模型和二次识别。
- **三种助手**：通用聊天、带工具调用和知识库检索的售后客服、带人设、长期记忆和情绪共情的陪伴助手。
- **单工端到端语音模型（路线 2）**：由 MiniCPM-o 4.5 直接生成回复语音，端点检测和打断复用同一套会话层。
- **浏览器对话**：麦克风和扬声器在浏览器里，通过 WebSocket 连接服务器。
- **中文和英语**。

## 环境要求

- Linux，Python 3.10。
- 一块 CUDA 显卡。大模型加载在显卡上，本项目的实测都在 11GB 显存的 RTX 2080 Ti 上完成。
- `voice-agent-evals` 仓库提供的 `metrics` 包。`rawpipe` 的所有命令都会导入它，而该仓库目前没有公开，拿不到它时下面的命令无法运行。

## 快速开始

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e <voice-agent-evals 的路径>              # 内部依赖，见「环境要求」

export RAWPIPE_MODELS_DIR=/path/to/models           # 不设置时用 rawpipe/services/factory.py 里的默认值
python scripts/download_models.py --only asr --only llm --only vad --only tts-torch-v11-zh --only tts
```

模型通过 hf-mirror.com 和 ModelScope 下载。每个 `--only` 分组对应一个组件，完整分组见 `scripts/download_models.py`。

```bash
python -m rawpipe make-endpoint-set                 # 合成 30 句测试音频到 data/endpoint/
python -m rawpipe session data/endpoint/e01.wav     # 用一个 WAV 跑通整条链路
python -m rawpipe serve                            # 在浏览器里对话，见「浏览器对话」
```

`session` 也可以用自己的录音：任意采样率的 WAV，16 位整数或 32 位浮点都可以。

不下模型也能检查链路是否通：用假服务和能量 VAD。

```bash
python -m rawpipe session data/endpoint/e01.wav --fake --vad energy
python -m rawpipe serve --fake                     # 不加载模型，只提供网页
```

### 命令

`python -m rawpipe --help` 列出全部命令和参数。主要分为几组：

| 组 | 命令 | 作用 |
|---|---|---|
| 运行 | `session`、`replay`、`serve` | 一个 WAV、一批 WAV、浏览器会话 |
| 单项验证 | `check <模块>` | 单独测一个模块：`asr`、`llm`、`tts`、`vad` |
| 生成测试集 | `make-endpoint-set`、`make-bargein-set`、`make-questions` | 合成单项验证和评测用的音频 |
| 评测 | `eval-endpoint`、`eval-bargein`、`eval-echo`、`eval-sweep`、`eval-asr`、`eval-tools`、`eval-rag`、`eval-companion`、`eval-emotion` | 离线评测，一个测试集对应一条命令 |
| 记忆 | `memory` | 查看、删除、清空和重建陪伴助手的长期记忆 |

开发检查，使用假服务，不需要模型：

```bash
python -m pytest -q
python -m ruff check rawpipe tests
python -m mypy
```

## 架构

```
采集 ──► [上行队列] ──► VAD ──► 端点检测 ──► 识别 ──► [事件队列] ──► 状态机 ──► 大模型 ──► 切句 ──► 合成 ──► [下行队列] ──► 播放
(整个会话不停)                                     ▲                                                                        │
                                                  └────────── 用户开口：置标志位、取消回复和播放、清队列 ────────────────────────┘
```

上行音频是 16kHz、16 位、单声道，每帧 32ms。下行音频是 24kHz、16 位、单声道，每帧 20ms。

四个状态：听、用户在说、思考中、助手说。助手在「思考中」或「助手说」时检测到用户开口，就取消回复和播放，丢掉还没播的音频。
状态、迁移和防自打断的参数见 [docs/W2-打断状态机说明.md](docs/W2-打断状态机说明.md)。

### 路线

| | 路线 1，`--route cascade` | 路线 2，`--route e2e-simplex` | 路线 3，`--route e2e-duplex-gated` | 路线 4，`--route e2e-duplex` |
|---|---|---|---|---|
| 回合边界 | 外部判定：VAD，可选语义端点模型 | 与路线 1 相同 | 由全双工模型决定；VAD 只在播放及尾音窗口门控输入 | 由全双工模型决定；决策链路不用 VAD |
| 理解、回复与语音 | 流式识别 → 大模型 → 合成 | MiniCPM-o 4.5 单工端到端模型，由 `llama-omni-server` 提供服务 | EdgeIn-Omni-2B-INT8 全双工端到端 | 与路线 3 相同 |
| 打断 | 由会话层控制 | 与路线 1 相同 | 模型 `playback.stop_requested`；输入门控防回声/自打断 | 模型 `playback.stop_requested`；只靠设备侧 AEC |
| 助手 | `chat`、`support`、`companion` | `chat` | `chat` | `chat` |
| 语言 | 中文、英语 | 中文 | 中文 | 中文 |

路线 1、2 共用 `rawpipe/dialog/session.py`，路线 3、4 共用 `rawpipe/dialog/duplex_session.py`；差异收在 `rawpipe/dialog/` 与 `rawpipe/services/` 下的各个引擎里。

### 助手

| 助手 | 行为 |
|---|---|
| `chat`（默认） | 通用语音聊天 |
| `support`，`--profile support` | 售后客服，品牌是虚构的扫地机「小净」。大模型可以调用三个工具：查订单、建工单、转人工。知识问答在生成回复前从本地知识库检索一条资料。调用工具期间先播一句简短的等待话术。 |
| `companion`，`--profile companion` | 人设来自 `configs/personas/`。长期记忆存在 SQLite 里，每轮检索后拼进提示词，会话结束后更新。回复的共情方式和语速跟随用户情绪。 |

## 模型

| 组件 | 模型 | 大小 | 何时需要 | 下载分组 |
|---|---|---|---|---|
| 流式识别 | sherpa-onnx 流式 Zipformer int8，中文或英语，CPU | 中文 167MB，英语 74MB | 总是 | `asr`、`asr-en` |
| 大模型 | Qwen3-4B-Instruct-2507，fp16，显卡。也可以走 vLLM，包括 4-bit AWQ 版本 | 8.06GB | 总是 | `llm` |
| 合成 | Kokoro-82M，24kHz。两种后端：sherpa-onnx（CPU）或官方 PyTorch 实现（显卡）。`--tts-backend auto` 在 PyTorch 版权重存在时优先用它 | | 总是 | `tts`、`tts-torch-v11-zh`、`tts-torch`、`tts-en-voices` |
| VAD | Silero VAD 的 ONNX 模型，CPU，逐帧推理 | 2.2MB | 总是 | `vad` |
| 语义端点模型 | VoxTurn v1：Qwen3-ASR-0.6B 加 LoRA，约占 1.55GB 显存。CC BY-NC 4.0 | | `--eot-model voxturn` | 见 [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md) |
| 二次识别 | SenseVoice int8（中英日韩粤）或 Paraformer int8（中文），离线，CPU | 239MB、223MB | `--asr-2pass sensevoice` 或 `paraformer` | `asr-2pass-sensevoice`、`asr-2pass-paraformer` |
| 文本向量 | bge-small-zh-v1.5，CPU。知识库和长期记忆共用 | 95MB | `support` 和 `companion` | `kb-embedding` |
| 文本情绪 | `emotion-zh-bert`（BERT-base）或 `emotion-zh-deberta`（mDeBERTa-v3-base） | 409MB、1.1GB | `companion`，除非 `--emotion-model none` | `emotion-zh-bert`、`emotion-zh-deberta` |
| 语音情绪 | emotion2vec-plus-base，93M 参数，约占 0.38GB 显存 | 1.12GB | `companion`，除非 `--speech-emotion-model none` | `emotion2vec-base` |

## 配置

大部分命令行参数也可以写进 YAML 文件，用 `--config` 或环境变量 `RAWPIPE_CONFIG` 读入。命令行显式参数优先于配置文件，配置文件优先于 `rawpipe/core/config.py` 里的默认值。

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
```

字段对照和现成的配置文件见 [configs/README.md](configs/README.md)。

## 可选功能

### 语义端点模型

`--eot-model voxturn` 让模型判断用户说完没有，不再等固定的静音时长。默认关闭。
接入方式、实测、阈值选择和许可见 [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md)。
默认静音时长为什么是 2.0 秒、句尾像数字、邮箱、地址时为什么放宽，见 [docs/W10-端点阈值与实体保护.md](docs/W10-端点阈值与实体保护.md)。

### 二次识别

`--asr-2pass sensevoice` 或 `--asr-2pass paraformer` 在判定说完后，用离线模型把整句话重新识别一遍，用新的文本去回复。
每轮多花约 100–150ms。在真人录音上，英语词错误率从 39.3% 降到 14.0%，中文字错误率从 11.5% 降到 7.2%。
模型对比、耗时分布和 `eval-asr` 的数据集格式见 [docs/2-pass二次识别.md](docs/2-pass二次识别.md)。

### 英语模式

`--lang en` 把对话换成英语。这是全局参数，写在子命令前面。

```bash
python scripts/download_models.py --only asr-en --only tts-torch --only tts-en-voices
python -m rawpipe --lang en session 录音.wav --echo-db off
python -m rawpipe --lang en serve
```

和中文默认值的差别：

- 识别换成英语流式 Zipformer。
- 合成用 Kokoro v1.0 的英语音色：默认 `af_heart`，另有 `am_adam`、`bf_emma`。英语只支持 PyTorch 后端。
- 系统提示词和切句器按词计数，不按字。首句最长 16 个词。
- 英语合成需要 spaCy 的 `en-core-web-sm` 模型，它不在 PyPI 上，装法写在 `requirements.txt` 里。不装的话英语合成会在第一次运行时卡住。
- `check asr`、`check tts` 以及端点集和打断集仍然是中文的。

### GPU 合成

`--tts-backend torch` 让 Kokoro 在显卡上运行：在 RTX 2080 Ti 上每句 56–109ms，sherpa-onnx 在 CPU 上是 383–1694ms。
默认的 `--tts-backend auto` 在下过 PyTorch 版权重时自动使用它。`--tts-device` 选择设备。

```bash
python scripts/download_models.py --only tts-torch-v11-zh   # 100 个中文音色，默认 zf_001
python -m rawpipe check tts                                 # 生成每个音色的试听
python -m rawpipe --speaker zm_010 session data/endpoint/e01.wav
```

音色试听归档在 [`docs/tts-voices/v1_1_zh/`](docs/tts-voices/v1_1_zh/index.html)，用浏览器打开 `index.html`。
实测数据和与 CosyVoice3 的对比见 [docs/GPU-TTS实测与接入.md](docs/GPU-TTS实测与接入.md) 和 [docs/CosyVoice3-0.5B-本地试跑.md](docs/CosyVoice3-0.5B-本地试跑.md)。

### 售后客服

```bash
python scripts/download_models.py --only kb-embedding
python -m rawpipe --profile support session 录音.wav --asr-2pass sensevoice
python -m rawpipe --profile support serve --asr-2pass sensevoice
python -m rawpipe eval-tools
python -m rawpipe eval-rag
```

工具的参数按模型校验，订单号这类参数必须出自用户原话，模型编不出来。校验不通过的调用不会执行，错误交还给模型，由它向用户询问。

售后场景建议开 `--asr-2pass sensevoice`：流式识别会把订单号读成中文数字，第二遍的数字规整会把它变成阿拉伯数字。

设计取舍、评测结果和已知问题见 [docs/工具调用与知识库.md](docs/工具调用与知识库.md)。

### vLLM 后端

`--llm-backend vllm` 让大模型运行在独立的 vLLM 环境里，通过管道访问，不开 HTTP 服务。`RAWPIPE_VLLM_PYTHON` 指向那个环境的 Python。

```bash
export RAWPIPE_VLLM_PYTHON=/path/to/vllm-env/bin/python
python -m rawpipe --config configs/support.vllm.awq.yaml serve
```

AWQ 配置把 vLLM、语义端点模型和 GPU 合成同时打开，合计约 8.7GB 显存。
安装、基准和实测见 [docs/vLLM可行性验证.md](docs/vLLM可行性验证.md)。

### 陪伴助手

```bash
python scripts/download_models.py --only emotion-zh-bert
python scripts/download_models.py --only emotion2vec-base
python -m rawpipe --profile companion session 录音1.wav --user demo
python -m rawpipe --profile companion --config configs/companion.yaml serve
python -m rawpipe memory --user demo list
python -m rawpipe memory --user demo forget <id>
python -m rawpipe memory --user demo clear --yes
python -m rawpipe memory reindex
python -m rawpipe eval-companion --set data/companion
python -m rawpipe eval-emotion --set data/emotion
```

- 同一个 `--user` 跨会话共享记忆，不同用户互相隔离。浏览器页面把用户 id 存在 localStorage。
- `configs/companion.demo.yaml` 打开了助手主动开场，以及用户说话时的短附和。
- 换了向量模型以后运行 `memory reindex`。
- 用 `--fake` 时记忆只放在内存里，会话结束后不抽取记忆。

人设、记忆和已知限制见 [docs/陪伴助手-身份与记忆.md](docs/陪伴助手-身份与记忆.md)。情绪分类和共情策略见 [docs/陪伴助手-情绪与共情.md](docs/陪伴助手-情绪与共情.md)。演示流程见 [docs/演示脚本.md](docs/演示脚本.md)。

### 路线 2：单工端到端

```bash
python -m rawpipe --config configs/e2e-simplex.zh.yaml session data/endpoint/e01.wav --echo-db off
python -m rawpipe --config configs/e2e-simplex.zh.yaml serve
```

首期只支持 `chat` 和中文。`llama-omni-server` 的获取与启动、显存实测和限制见 [docs/路线2-单工端到端接入.md](docs/路线2-单工端到端接入.md)。

### 路线 3、4：全双工端到端

```bash
python -m rawpipe --config configs/e2e-duplex.zh.yaml replay data/questions/q1.wav --out runs/duplex
python -m rawpipe --config configs/e2e-duplex-gated.zh.yaml replay data/questions/q1.wav --out runs/duplex-gated
python -m rawpipe --config configs/e2e-duplex.zh.yaml serve
```

路线 4（`e2e-duplex`）把连续音频直接送给 EdgeIn-Omni-2B-INT8；路线 3（`e2e-duplex-gated`）只在播放期间加 VAD 输入门控。首期只支持 `chat`、中文、audio-only。运行时、权重和限制见 [docs/路线3-4-EdgeIn基线接入方案.md](docs/路线3-4-EdgeIn基线接入方案.md)。

### 浏览器对话

服务监听 `127.0.0.1:8000`，提供一个网页，负责采集麦克风和播放回复。在另一台电脑上通过 SSH 隧道访问。
启动步骤、参数和常见问题见 [docs/服务启动与配置.md](docs/服务启动与配置.md)。

## 运行记录

每次会话写出一个目录，包含：

- `trace.jsonl`：每轮一行，记录每个环节的时间戳。
- `session.json`：起止时间、结束原因、配置和代码版本。
- `mic.wav`：服务器实际收到的音频。
- `reply.wav`：实际播出的回复音频。

浏览器会话每轮多两个时间戳：`net_first_recv` 和 `play_begin`。
事件定义在 `rawpipe/core/tracing.py`，基于 `metrics` 包的 `TraceEvent`，评测仓库用它计算指标。

## 实测结果

在 RTX 2080 Ti 上用脚本合成的音频测得。机器没有声卡，播放按实时速度模拟。

| 测试 | 结果 |
|---|---|
| 用户没说完就被截断，30 句合成音，其中 11 句带句中停顿 | 0 / 30 |
| 静音期间误判说完，43 个静音区间 | 0 / 43 |
| 主动打断：回复播出 0.3–4.0 秒后插话 | 10 / 10 成功，203–315ms 内停播 |
| 回声导致自打断，回声 −30dB | 0 次；回声 −18dB 时会自打断 |
| 从判定完说到回复出声 | GPU 合成 736ms，sherpa-onnx CPU 1210ms |
| 从用户说完到回复出声 | GPU 合成 1441ms，sherpa-onnx CPU 1916ms |
| 工具调用，23 例 | 23 / 23 正确 |
| 知识问答，20 题 | 检索召回 20 / 20，答非所问 0 / 20 |

第二项延迟包含端点等待，默认是 2.0 秒。测试集、完整数据和已知问题见下面的文档。

## 目录结构

```
rawpipe/      管道实现
  core/       配置、模型目录名、埋点
  audio/      音频格式、输入输出、回声模拟麦克风
  endpointing/  VAD、端点检测器、语义端点模型
  services/   模型适配：识别、大模型、合成、VAD、向量、情绪，以及端到端引擎
  dialog/     会话状态机、回合引擎、提示词、工具、知识库
  companion/  人设、长期记忆、共情
  evals/      离线评测和指标
  cli/        命令行入口
  server/     WebSocket 服务和网页
configs/      YAML 配置文件和人设
scripts/      模型下载、vLLM 进程、ASR 清单生成
modules/      端到端语音模型的独立实验，不在管道里
data/         评测数据。脚本生成的测试集和记忆库不纳入版本管理
docs/         各主题的设计记录、实测和操作说明
tests/        单元测试，用假服务运行
runs/         每次运行的记录和回复音频，不纳入版本管理
```

## 文档

**链路与会话**

- [W1-实施步骤](docs/W1-实施步骤.md)、[W1-问题与解决方案](docs/W1-问题与解决方案.md)：第一条打通的链路，遇到的问题和解决办法。
- [端到端延迟分析优化记录](docs/端到端延迟分析优化记录.md)：延迟逐段拆解，以及各项优化的效果。
- [W2-实施步骤](docs/W2-实施步骤.md)、[W2-打断状态机说明](docs/W2-打断状态机说明.md)、[W2-问题与解决方案](docs/W2-问题与解决方案.md)：连续会话、状态机和打断。
- [W10-端点阈值与实体保护](docs/W10-端点阈值与实体保护.md)：端点等待时长，以及句尾数字、邮箱等内容的保护规则。
- [W11-语义端点接入](docs/W11-语义端点接入.md)、[2-pass二次识别](docs/2-pass二次识别.md)：可选的语义端点模型和二次识别。
- [GPU-TTS实测与接入](docs/GPU-TTS实测与接入.md)、[CosyVoice3-0.5B-本地试跑](docs/CosyVoice3-0.5B-本地试跑.md)：GPU 语音合成。

**助手**

- [W4-实施步骤](docs/W4-实施步骤.md)、[工具调用与知识库](docs/工具调用与知识库.md)：售后客服。
- [vLLM可行性验证](docs/vLLM可行性验证.md)：vLLM 后端。
- [陪伴助手-身份与记忆](docs/陪伴助手-身份与记忆.md)、[陪伴助手-情绪与共情](docs/陪伴助手-情绪与共情.md)：陪伴助手的人设、记忆和情绪处理。
- [演示脚本](docs/演示脚本.md)：陪伴助手的演示流程。
- [真机抽测记录](docs/真机抽测记录.md)：用真实麦克风和扬声器测试的结果。

**端到端语音模型**

- [W5-实施步骤](docs/W5-实施步骤.md)、[W5-audio-tokenizer笔记](docs/W5-audio-tokenizer笔记.md)、[W5-复现实验记录](docs/W5-复现实验记录.md)：音频 tokenizer。
- [W6-实施步骤](docs/W6-实施步骤.md)、[W6-模型选型对比](docs/W6-模型选型对比.md)：端到端语音模型的选型对比。
- [W7-实施步骤](docs/W7-实施步骤.md)、[W7-端到端模型实测记录](docs/W7-端到端模型实测记录.md)、[modules/SpeechLLM](modules/SpeechLLM/README.md)：在本地运行端到端模型。
- [路线2-单工端到端接入](docs/路线2-单工端到端接入.md)：路线 2 接入会话层。
- [W9-实施步骤](docs/W9-实施步骤.md)、[W9-级联vs端到端对比](docs/W9-级联vs端到端对比.md)：在同一测试集上对比路线 1 和路线 2 的计划和报告。
- [全双工端到端模型调研](docs/全双工端到端模型调研.md)：当前 2080 Ti 11GB 下可接入的路线 3、4 全双工端到端模型。
- [路线3-4-EdgeIn基线接入方案](docs/路线3-4-EdgeIn基线接入方案.md)：路线 3、4 采用 EdgeIn-Omni-2B-INT8 基线的接入设计。
- [路线3-4-全双工基线评测](docs/路线3-4-全双工基线评测.md)：EdgeIn-Omni-2B-INT8 在路线 3、4 上的 W9 评测结果。

**项目与代码**

- [服务启动与配置](docs/服务启动与配置.md)：浏览器对话服务。
- [代码结构优化](docs/代码结构优化.md)：代码结构的整理。
- [W3-实施步骤](docs/W3-实施步骤.md)：Pipecat 的笔记。这一步已跳过，功能在 `rawpipe/` 上继续扩展。
