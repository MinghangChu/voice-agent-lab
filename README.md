# voice-agent-lab

不用 Pipecat 等语音框架，用原生 asyncio 手写实时语音链路，每个环节埋时间戳。

- **W1**：最小级联闭环。上行、下行两个队列，打通「采集 → 流式 STT → 流式 LLM → 流式 TTS → 播放」。
- **W2**：在链路上加了 VAD 端点检测和打断状态机。「说完了」由静音时长判定，助手说话时用户插话可以打断。
- **W4**：售后助手场景。大模型可以调用查订单、建工单、转人工三个工具，知识问答在生成前先检索本地知识库；
  调用工具时播一句「好的，请稍等」。默认仍是通用聊天，`--profile support` 开启。
- **W11（可选）**：接入 VoxTurn 语义端点模型，停顿时由模型判断说完没有；默认关闭，行为与 W2 相同。
- **二次识别（2-pass，可选）**：流式识别边说边出 partial；判说完后用离线模型把整句话再认一遍，用它去回复。
  默认关闭（`--asr-2pass none`）。英语真人录音（CANDOR 216 条）词错误率 39.3% → 14.0%，
  中文真人朗读（FLEURS 400 条）字错误率 11.5% → 7.2%；代价是判说完后多约 100–150ms。
- **路线 2（单工端到端 + 外部端点，可选）**：`--route e2e-simplex` 把回合内识别、生成、合成换成
  MiniCPM-o 4.5 单工端到端模型（`llama-omni-server`），外部 VAD/VoxTurn 端点和打断复用同一套会话框架。
  首期只支持 `--profile chat`、中文，配置见 [`configs/e2e-simplex.zh.yaml`](configs/e2e-simplex.zh.yaml)，
  说明见 [docs/路线2-单工端到端接入.md](docs/路线2-单工端到端接入.md)。

三个模型（另有可选的端点模型、二次识别模型和知识库检索模型）全部跑在本机（RTX 2080 Ti + CPU），不需要云 API、不需要 key。

## 代码仓介绍

| 项 | 说明 |
|---|---|
| 对应计划 | `plan.xlsx` 的 W1–W4（阶段一：搭通实时语音链路） |
| ASR | sherpa-onnx 流式 Zipformer 中文 int8（167MB，CPU，流式） |
| ASR 二次识别（可选） | SenseVoice int8（239MB，中英日韩粤）或 Paraformer int8（223MB，中文），CPU 离线识别 |
| LLM | Qwen3-4B-Instruct-2507（8.06GB，fp16，GPU） |
| TTS | kokoro（24kHz）。两种后端：sherpa-onnx CPU（W1/W2 原来的默认）或官方 torch 实现 + GPU（`--tts-backend torch`，实测 56–109ms/句；auto 默认优先用它） |
| VAD（W2） | Silero VAD 的 ONNX 模型（2.2MB，CPU，逐帧推理） |
| 端点模型（W11，可选） | VoxTurn v1（Qwen3-ASR-0.6B + LoRA，约 1.55GB 显存；CC BY-NC 4.0，仅限非商业使用） |
| 知识库检索（W4，可选） | bge-small-zh-v1.5（95MB，CPU），只在 `--profile support` 时加载 |
| 长期记忆检索（陪伴，可选） | 同一个 bge-small-zh-v1.5（95MB，CPU），只在 `--profile companion` 时加载 |
| 情绪分类（陪伴，可选） | `emotion-zh-bert`（409MB，BERT-base）或 `emotion-zh-deberta`（1.1GB，mDeBERTa-v3-base），`download_models.py --only emotion-zh-bert` |
| 语音情绪（陪伴，可选） | `emotion2vec-plus-base`（93M 参数，权重 1.12GB，FunASR 离线加载，GPU 约 0.38GB），`download_models.py --only emotion2vec-base` |
| 运行环境 | Python 3.10，项目内独立虚拟环境 `.venv`；模型在 `/root/autodl-tmp/voice-agent-models/` |

```
voice-agent-lab/
├── rawpipe/                 管道实现
│   ├── core/                跨层基础
│   │   ├── config.py        会话参数和服务的构造参数；YAML 配置文件
│   │   ├── model_dirs.py    模型目录名
│   │   └── tracing.py       埋点与耗时表
│   ├── audio/               音频格式与输入输出
│   │   ├── format.py        音频格式、定长帧、WAV 读写、重采样、裁静音、电平
│   │   ├── sources.py       音频输入端接口
│   │   ├── sinks.py         音频输出端（文件版，按实时速度模拟播放）
│   │   └── sim.py           W2：回声模拟麦克风（本机没有声卡）
│   ├── endpointing/         端点检测（W2 / W10 / W11）
│   │   ├── vad.py           W2：VAD 接口 + 能量 VAD + Silero
│   │   ├── detector.py      W2：端点检测器（防抖）
│   │   ├── eot.py           W11：语义端点模型接口 + VoxTurn 封装（可选）
│   │   └── entity.py        W10：句尾实体保护
│   ├── services/            模型适配与服务工厂
│   │   ├── factory.py       服务的构造工厂：按参数建出识别、生成、合成、端点检测等服务
│   │   ├── embeddings.py    文本向量编码器；知识库和长期记忆共用
│   │   ├── emotion.py       文本情绪分类模型适配；标签归一化
│   │   ├── speech_emotion.py 语音情绪模型适配（emotion2vec_plus_base）
│   │   ├── stt.py           STT 接口 + 假实现 + sherpa 流式识别 + 离线二次识别
│   │   ├── llm.py           LLM 接口 + 假实现 + 本地 Qwen；工具调用的流式解析
│   │   ├── vllm_client.py   vLLM 管道后端
│   │   ├── omni_client.py   llama-omni-server HTTP/SSE 客户端（W7 与路线 2 共用）
│   │   ├── omni_server.py   llama-omni-server 子进程与健康检查（W7 与路线 2 共用）
│   │   ├── omni_engine.py   路线 2：单工端到端引擎（prefill/decode/TTS 取帧/打断）
│   │   └── tts.py           TTS 接口 + 假实现 + sherpa / torch 两种 kokoro + 调用工具时的话术
│   ├── companion/           陪伴助手：人设、长期记忆
│   │   ├── models.py        人设、记忆、会话结果类型
│   │   ├── store.py         SQLite 记忆库、检索快照、去重、reindex
│   │   ├── persona.py       人设 YAML 加载
│   │   ├── prompt.py        人设 + 关系 + 记忆提示词
│   │   ├── extract.py       会话结束抽取（remember 工具）
│   │   ├── empathy.py       情绪→共情策略、最小危机守卫
│   │   ├── emotion_fusion.py 文本/语音情绪融合规则
│   │   └── service.py       打开用户、每轮检索/情绪、会话结束整理
│   ├── dialog/              会话与回复编排
│   │   ├── session.py       W2：连续会话、状态机、打断；路线 1/2 共用
│   │   ├── engine.py        回合引擎接口（路线差异收在引擎里）
│   │   ├── cascade.py       路线 1：级联链路引擎（STT + Agent + TTS）
│   │   ├── conversation.py  按轮保存的对话历史
│   │   ├── prompt.py        每轮系统提示词来源（PromptSource）
│   │   ├── prompts.py       静态系统提示词
│   │   ├── sentence.py      流式切句器
│   │   ├── agent.py         W4：回复的编排（检索、工具循环）
│   │   ├── tools.py         W4：工具的定义方式（参数模型、校验、必须出自用户原话的参数）
│   │   ├── business.py      W4：假的售后后端 + 查订单、建工单、转人工三个工具
│   │   └── kb.py            W4：知识库检索（向量、分数门槛）
│   ├── evals/               离线评测
│   │   ├── session.py       W2：端点集、打断集、回声对照组
│   │   ├── asr.py           ASR 评测集（CER / WER）
│   │   ├── common.py        评测共用的小工具
│   │   ├── tools.py         W4：工具调用评测
│   │   ├── kb.py            W4：知识问答评测
│   │   ├── companion.py     陪伴：多会话记忆、隔离、情绪共情、人设
│   │   ├── emotion.py       情绪分类评测
│   │   ├── metrics.py       字错误率（中文）/ 词错误率（英语）
│   │   └── questions.py     5 段验收提问
│   ├── cli/                 命令行
│   │   ├── main.py          命令行入口：参数定义
│   │   ├── commands.py      各命令的实现与参数合并
│   │   ├── checks.py        各模块的单独验证
│   │   └── report.py        命令行报表
│   └── server/              浏览器通道
│       ├── websocket.py     WebSocket 服务，麦克风和扬声器在自己的电脑上
│       └── web/index.html   浏览器页面：采集、播放、显示状态和对话
├── pyproject.toml           代码风格和类型检查的配置
├── tests/                   单元测试（假服务，不需要模型）
├── scripts/download_models.py
├── docs/                    实施步骤、问题与解决方案、状态机说明
├── data/questions/          W1 的 5 段提问音频
├── data/endpoint/           W2 的端点测试集（30 句，脚本生成）
├── data/bargein/            W2 的打断测试集（10 例，脚本生成）
├── data/business/           W4 的订单数据（假的售后后端）
├── data/tools/              W4 的工具调用评测集（23 例）
├── data/kb/                 W4 的知识库条目和问答评测集（20 + 5 题）
├── data/companion/          陪伴评测场景；记忆库在运行时生成（已忽略）
├── data/emotion/            情绪分类评测集（6 类 × 8 句）
└── runs/                    每次运行的日志和回复音频
```

## 流程

W1 的单轮管道（`run` 命令）已经移除，会话是唯一的编排路径。W1 的流程、时间线和各列口径记录在
[W1-实施步骤](docs/W1-实施步骤.md)、[W1-问题与解决方案](docs/W1-问题与解决方案.md) 和
[端到端延迟分析优化记录](docs/端到端延迟分析优化记录.md)，对应的代码在提交 `bdf6ab5`。

上行：16kHz/16bit/单声道，每帧 512 点 = 32ms；下行：24kHz/16bit/单声道，每帧 20ms，按实时速度模拟播放。

### 连续会话、端点检测与打断

W2 里采集不停，一条音频里有几句话就回复几次：

```
采集 ──► [上行队列] ──► VAD ──► 端点检测 ──► STT ──► [事件队列] ──► 状态机 ──► LLM ──► 切句 ──► TTS ──► [下行队列] ──► 播放
(整个会话不停)                                    ▲                                                    │
                                                 └────────── 用户开口：置标志位、取消回复和播放、清队列 ──┘
```

四个状态：听、用户在说、思考中、助手说。助手在「思考中」或「助手说」的时候检测到用户开口，
就停下正在进行的回复：取消回复和播放、清掉没播的音频，然后处理用户接下来说的话。
详细说明见 [docs/W2-打断状态机说明.md](docs/W2-打断状态机说明.md)。

W2 的端到端从「判定说完」起算，和 W1 同口径。从用户真正说完到听到回复，还要加上端点等待
（`min_silence`，默认 2.0 秒；句尾像数字、邮箱、地址时放宽到 3.0 秒，见
[docs/W10-端点阈值与实体保护.md](docs/W10-端点阈值与实体保护.md)）。
开了 `--eot-model voxturn` 时，静音 0.2 秒后由模型判断说完没有，`min_silence` 退为兜底上限，
见 [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md)。

W2 的验收结果（2026-12-04，全部是脚本模拟，本机没有声卡）：

| 项目 | 结果 |
|---|---|
| 端点截断率（30 句合成音，其中 11 句带句中停顿） | 0/30 |
| 端点误断率（43 个静音区间） | 0/43 |
| 主动打断（回答播出 0.3–4.0 秒后插话） | 10/10 成功，停播 203–315ms（sherpa CPU 基线） |
| 自打断（回声 −30dB） | 0 次；回声 −18dB 时会自打断 |
| 端到端（判定说完 → 出声） | 均值 1210ms（sherpa CPU）；GPU TTS **736ms** |
| 从用户说完到出声 | 均值 1916ms（sherpa CPU）；GPU TTS **1441ms** |

GPU TTS 的 30 句严格对比（同一测试集）见
[端到端延迟分析优化记录](docs/端到端延迟分析优化记录.md) 第 6.4 节。

## 评测埋点契约（W12）

事件名与指标计算由 `/root/autodl-tmp/voice-agent-evals` 的 `metrics` 包提供，写入方和计算方共用一份
`metrics.events.TraceEvent`。虚拟环境需要安装一次（仓库移动后重装）：

```bash
.venv/bin/python -m pip install -e /root/autodl-tmp/voice-agent-evals
```

每次会话的输出目录（live 与录音回放一致）：

```
runs/live/<月日-时分秒>/ 或 <回放输出>/<录音名>/
├── trace.jsonl   每轮一行，含 session_start_ms、events_ms、tools
├── session.json  起止时间、结束原因、配置快照、代码版本
├── mic.wav       服务器实际收到的麦克风音频
└── reply.wav     实际播出的回复音频
```

浏览器会话还会在 trace 里写入 `net_first_recv`、`play_begin` 两个时刻，供评测仓库计算网络延迟、
播放缓冲和首响。字段与协议见 `/root/autodl-tmp/voice-agent-evals/docs/埋点方案.md`。

## 入口

```bash
cd /root/projects/voice-agent-lab
source .venv/bin/activate

python -m pytest -q                                # 只测管道，用假服务，不需要模型
python -m ruff check rawpipe tests                  # 代码风格检查（配置在 pyproject.toml）
python -m mypy                                      # 类型检查（配置在 pyproject.toml）

python -m rawpipe session data/endpoint/e01.wav      # W2：一句话的连续会话，真模型（约 20 秒）
python -m rawpipe replay <wav 或目录> --out runs/replay   # W12：录音回放，每个 WAV 一个会话目录
python -m rawpipe check vad                           # W2：单独验证 VAD
python -m rawpipe make-endpoint-set                   # W2：生成端点测试集
python -m rawpipe make-bargein-set                    # W2：生成打断测试集
python -m rawpipe eval-sweep                          # W2：离线扫参（不加载大模型，十几秒）
python -m rawpipe eval-endpoint                       # W2：端点集，约 6 分钟
python -m rawpipe eval-bargein                        # W2：打断集，约 8 分钟
python -m rawpipe eval-echo                           # W2：回声对照组
python -m rawpipe eval-asr --set <数据集目录>          # ASR 评测集：中文 CER / 英语 WER

python -m rawpipe serve                                # 浏览器实时对话：在自己的电脑上说话（见下面「浏览器实时对话」）

python -m rawpipe eval-tools                           # W4：工具调用评测（23 例，文本直接输入）
python -m rawpipe eval-rag                             # W4：知识问答评测（20 题范围内 + 5 题范围外）
python -m rawpipe eval-companion --set data/companion  # 陪伴：多会话记忆、隔离、情绪共情、人设
python -m rawpipe eval-emotion --set data/emotion      # 情绪分类：准确率、macro-F1、耗时
```

| 命令 | 作用 |
|---|---|
| `python -m rawpipe check asr` | 单独验证 ASR：首个 partial、字错误率、解码耗时；加 `--asr-2pass` 对比两遍 |
| `python -m rawpipe check llm` | 单独验证 LLM：首 token、每秒 token 数、显存 |
| `python -m rawpipe check tts` | 单独验证 TTS，并生成 8 个中文音色的试听音频 |
| `python -m rawpipe make-questions` | 用 kokoro 把 5 个问题合成 16k 音频 |
| `python -m rawpipe check vad` | W2：Silero 和能量 VAD 的对比，静音和噪声会不会误检 |
| `python -m rawpipe session <wav>` | W2：连续会话，打印每一次状态迁移和每轮耗时 |
| `python -m rawpipe replay <wav 或目录>` | W12：录音回放，每个 WAV 写一个会话目录；默认不放回声 |
| `python -m rawpipe eval-sweep` | W2：`min_silence` × 阈值的离线扫参表 |
| `python -m rawpipe eval-endpoint` | W2：截断率、误断率、端点延迟 |
| `python -m rawpipe eval-bargein` | W2：10 次主动打断，每次的停播时间、识别结果 |
| `python -m rawpipe eval-echo` | W2：只放回声不插话，看会不会自己打断自己；`--layers` 逐层关闭 |
| `python -m rawpipe eval-asr --set <目录>` | 数据集评测：中文算 CER、英语算 WER；加 `--asr-2pass` 两遍对比 |
| `python -m rawpipe serve` | 浏览器实时对话：一条连接就是一次会话；`--fake` 不加载模型，只试通道 |
| `python -m rawpipe eval-tools` | W4：工具调用评测，逐例检查该调的工具和参数 |
| `python -m rawpipe eval-rag` | W4：知识问答评测，检索召回、答非所问率、范围外的问题有没有编造 |
| `python -m rawpipe eval-companion` | 陪伴：多会话记忆召回、用户隔离、情绪共情、人设；用临时记忆库 |
| `python -m rawpipe eval-emotion` | 情绪分类：准确率、macro-F1、混淆矩阵、每句耗时 |

常用参数：

- `--first-max N --soft-min N`：调切句器的首句长度
- `--history-turns N`：发给模型的历史轮数（默认 8；vLLM 2048 上下文时建议 6）
- `--speaker zm_010`：换 kokoro 音色（中文默认 v1.1-zh 的 `zf_001`，共 100 个中文音色）
- `--tts-backend auto|sherpa|torch`：TTS 后端（默认 auto；全局参数，写在子命令前面）
- `--tts-device cuda|cpu|auto`：torch 后端的设备（默认 cuda，不可用时自动回退 CPU）
- `--llm-backend local|vllm`：生成后端（默认 local）；vllm 需要 `RAWPIPE_VLLM_PYTHON` 指向 vLLM 环境的 Python，
  见 [docs/vLLM可行性验证.md](docs/vLLM可行性验证.md)
- `RAWPIPE_MODELS_DIR`：换模型目录

### GPU 版 TTS（可选）

默认 `--tts-backend auto`：如果下过 torch 版模型，`session` / `serve` / `check tts` 会自动用 GPU；
模型目录不存在时保持 sherpa CPU。

中文默认用 **Kokoro-82M v1.1-zh**（100 个中文音色，默认 `zf_001`）；英语仍用 v1.0（`af_heart` 等）。
v1.1-zh 没下时会自动退回 v1.0 的 `zf_xiaoxiao`。100 个音色的试听音频归档在
`docs/tts-voices/v1_1_zh/`（浏览器打开 `index.html`）；CosyVoice3 对照实验见
`docs/CosyVoice3-0.5B-本地试跑.md`。

```bash
python scripts/download_models.py --only tts-torch-v11-zh   # 327MB 权重 + 100 个中文音色（394MB）
python scripts/download_models.py --only tts-torch --only tts-en-voices   # 英语模式用的 v1.0 权重和音色
python -m rawpipe check tts                                 # 生成全部音色试听，挑一个用 --speaker 固定
python -m rawpipe --tts-backend torch session data/endpoint/e01.wav            # 强制 GPU
python -m rawpipe --tts-backend torch --tts-device cpu session data/endpoint/e01.wav   # 强制 torch CPU（对照用）
```

torch 版每句原始输出前后有约 0.4s / 0.7s 的数字静音，`KokoroTorchTTS` 会用 `trim_silence` 裁掉；
不裁的话首字反而比 sherpa 慢。实测（2080 Ti）：3~33 字一句 56~109ms，sherpa CPU 是 383~1694ms；
和 Qwen3-4B 共驻多占约 0.6GB 显存，并发时 TTS 98→150ms、LLM 首 token 只慢 6ms。
v1.1-zh 的中英混排会额外接一个英语 G2P（`OK` 能读对，`Python` 仍不完美）；逐项数据见
`docs/GPU-TTS实测与接入.md`。

W1 每次运行输出到 `runs/<月日-时分秒>/`：`trace.jsonl`（每轮时间线）和 `reply_1.wav`…`reply_5.wav`。
W2 的会话输出到 `runs/session/<时间戳>/`，多一个 `mic.wav`（模拟麦克风听到的声音，含回声）。

W2 常用参数：

- `--vad silero|energy|fake`：`fake` 要配合 `--vad-script "1-3,6-8"`，指定哪几段是语音，不加载任何模型
- `--min-silence`：开口后连续无声多久算说完（默认 2.0 秒）
- `--eot-model voxturn --eot-threshold 0.8 --eot-pause 0.2`：W11 语义端点模型（默认关闭，需另外下模型，见下）
- `--asr-2pass sensevoice|paraformer`：二次识别（默认 `none`，需另外下模型，见下；paraformer 只有中文）
- `--entity-silence`：句尾像数字、邮箱、地址时，静音放宽到这个上限（默认 3.0 秒）；`--no-entity-hold` 关掉
- `--echo-db`：回声衰减，默认 `-30`；`off` 表示不放回声
- `--guard-min-speech`、`--guard-db`：播放期间的防抖和能量门槛

**换成自己的录音**：把自己的录音命名为 `q1.wav`…`q5.wav` 放进 `data/questions/`（任意采样率，
会自动转 16k 单声道）；`questions.json` 里是参考文本，`check asr` 用它算字错误率。

### 语义端点模型（可选，W11）

默认不开。开了之后，VAD 判定静音后不是直接等到 `--min-silence`，而是静音 0.2 秒就把这句话最近
8 秒的音频交给模型，问「用户这一轮说完了吗」：概率达到阈值立刻判说完，没达到就每 0.25 秒再问，
静音到 `--min-silence` 仍然结束（兜底，和不开时一样）。模型不生成文字，一次判断约 80ms（2080 Ti）。

```bash
export HF_ENDPOINT=https://hf-mirror.com
hf download AustinXiao/voxturn --local-dir $RAWPIPE_MODELS_DIR/voxturn          # 45MB
hf download Qwen/Qwen3-ASR-0.6B-hf --local-dir $RAWPIPE_MODELS_DIR/qwen3-asr-0.6b-hf  # 1.5GB
python -m rawpipe session data/endpoint/e01.wav --eot-model voxturn
python -m rawpipe eval-endpoint --eot-model voxturn   # 和不开模型的结果对比
```

这些参数也可以写在 YAML 里，入口用 `--config` 或 `RAWPIPE_CONFIG` 读，命令行显式参数优先：

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
python -m rawpipe eval-endpoint --config configs/voxturn.zh.yaml   # 也可以放在子命令后
```

示例配置在 `configs/`，字段对照见 `configs/README.md`。保守/激进/固定静音对照组都已经准备好。

- 权重和代码是 **CC BY-NC 4.0，仅限非商业使用**（训练数据里有三个非商业数据集）；骨干 Qwen3-ASR-0.6B 是 Apache-2.0。
- 显存：与 Qwen3-4B（8.06GB）、torch 版 TTS（约 0.6GB）同机时约多占 1.55GB，2080 Ti 的 11GB 比较紧张。
- 离线评估、阈值选择和已知问题见 [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md)。

### 二次识别（可选，2-pass）

流式识别负责边说边出 partial；判说完后，把这句话的完整音频（去掉句尾静音）交给一个离线模型再识别一遍，
用它返回的文本去回复。流式结果为空时不跑第二遍——离线模型会把纯静音凭空认成「没」「我」。

```bash
python scripts/download_models.py --only asr-2pass-sensevoice   # 239MB，中英日韩粤
python scripts/download_models.py --only asr-2pass-paraformer   # 223MB，只有中文
python -m rawpipe session data/endpoint/e01.wav --asr-2pass sensevoice
python -m rawpipe check asr --asr-2pass sensevoice               # 对比两遍的字错误率
```

- 代价：判说完到 LLM 首 token 之间多约 100–150ms（本机 4 线程，10 秒以内的话）。`trace.jsonl` 里
  `asr_1pass` 记第一遍的文本，`asr_2pass_ms` 和 `busy_ms.stt2` 记第二遍的耗时。
- 准确率：英语真人录音（CANDOR 216 条）词错误率 39.3% → 14.0%，ICC 55 条 29.0% → 9.1%；
  中文真人朗读（FLEURS 400 条）字错误率 11.5% → 7.2%；中文合成音（35 条）5.6% → 4.9%（SenseVoice）
  / 4.4%（Paraformer）。耗时分布和已知问题见 [docs/2-pass二次识别.md](docs/2-pass二次识别.md)。
- 数据集评测用 `eval-asr`：数据集目录下放一个 `manifest.json`，每项至少要有 `file` 和 `text`
  （`file` 相对数据集目录）。中文算 CER，英语算 WER；加 `--asr-2pass` 会同时跑两遍。
  `scripts/make_asr_manifest.py` 可以从 Full-Duplex-Bench 的子集生成清单。

  ```bash
  python -m rawpipe eval-asr --set <目录> --asr-2pass sensevoice --limit 20 --errors 10
  python scripts/make_asr_manifest.py <fdb 子集目录>
  python -m rawpipe --lang en eval-asr --set <fdb 子集目录> --asr-2pass sensevoice
  ```
- `--lang en` 时只能用 `sensevoice`；`paraformer` 只有中文模型。
- 许可：两个模型都来自 FunASR（下载目录里带 LICENSE，指回 FunASR 的许可说明），商用前请再核对模型页。

### 英语模式（`--lang en`）

对话语言可以换成英语，用来跑英语的评测集（Full-Duplex-Bench 等）。链路不变，只换四处：

| 环节 | 中文（默认） | 英语 |
|---|---|---|
| ASR | 流式 Zipformer 中文 int8 | 流式 Zipformer 英语 int8（2023-06-26，lookahead 64 帧） |
| TTS | kokoro v1.1-zh 中文音色，默认 `zf_001`（没下 v1.1 时 v1.0 的 `zf_xiaoxiao`） | kokoro v1.0 英语音色，默认 `af_heart`；可选 `am_adam`、`bf_emma` |
| 提示词 | 中文，不超过两句话 60 个字 | 英文，不超过两句话约 40 个词 |
| 切句器 | 按字数切，首句最长 24 字 | 按词数切，首句最长 16 个词，不会把一个词切开 |

```bash
python scripts/download_models.py --only asr-en --only tts-en-voices   # 英语识别模型 74MB + 3 个英语音色
python -m rawpipe --lang en session some_english.wav --echo-db off      # 全局参数，写在子命令前面
python -m rawpipe --lang en serve                                        # 浏览器对话也可以用英语
```

- 英语只支持 torch 版 kokoro（`--tts-backend` 为 `auto` 或 `torch`），英语音色没有 sherpa 版的配置。
- 英语合成第一次运行需要 spaCy 的英语模型 `en-core-web-sm`，它不在 PyPI 和阿里云镜像上，
  要单独装一次，装法见 `requirements.txt` 里的说明。不装的话英语合成会卡住。
- 英语识别的尾部静音从 0.5 秒加到了 1 秒：这个模型要看约 0.6 秒的「后面的音频」才出最后一个词，
  0.5 秒时句尾会被截掉（实测 hobby 识别成 hobb、Thursday 识别成 thur）。
- 输入的 WAV 现在也支持 32 位浮点采样（评测集多是这种格式），之前只支持 16 位整数。
- `check asr`、`check tts`、端点集和打断集这几个命令仍然是中文的，没有跟着换。

### 工具调用与知识库（W4）

`--profile support` 把通用聊天助手换成售后助手（虚构的扫地机品牌「小净」）：系统提示词要求涉及订单、工单、
转人工时先调用工具，知识问答在生成前从 `data/kb/entries.json` 检索一条最相关的资料放进提示词。
调用工具期间先播一句「好的，请稍等。」。默认的 `chat` 场景行为不变。

```
判说完
  │
  ├─ 检索：从知识库取最相关的一条（分数低于门槛按「没有资料」处理）
  ▼
组装消息：系统提示词 + 对话历史 + 参考资料 + 用户这句话（+ 三个工具的定义）
  │
  ▼
大模型生成 ──► 文字 ──► 切句 ──► 合成 ──► 下行队列 ──► 播放
  ▲
  └── 工具调用 ──► 执行工具 ──► 结果加回消息（最多 3 轮）
```

```bash
python scripts/download_models.py --only kb-embedding       # 知识库检索模型，95MB
python -m rawpipe --profile support session <wav> --asr-2pass sensevoice
python -m rawpipe --profile support serve --asr-2pass sensevoice
python -m rawpipe eval-tools
python -m rawpipe eval-rag
```

生成后端可以换成独立环境里的 vLLM（通过管道，不开 HTTP 服务）：

```bash
export RAWPIPE_VLLM_PYTHON=/root/autodl-tmp/venv-vllm/bin/python
python -m rawpipe --llm-backend vllm --profile support serve --asr-2pass sensevoice
```

实测工具调用一轮的端到端从 2777ms 降到 2158ms（写工具调用 1810→870ms），知识问答 1408→836ms；
启动多约 48 秒。fp16 模型放不下语义端点模型；要同时开 EOT 和 GPU 合成，用 4-bit AWQ：

```bash
# AWQ 权重 2.67GB，下载方式和校验见 docs/vLLM可行性验证.md 第 8 节
python -m rawpipe --config configs/support.vllm.awq.yaml serve
```

AWQ 实测（vLLM + EOT + GPU 合成同开，约 8.7GB）：工具调用 23/23、知识问答 0/20 答非所问，工具调用一轮端到端 2086ms，
EOT 有把握时端点等待 334ms。细节、权重来源和格式限制见 [docs/vLLM可行性验证.md](docs/vLLM可行性验证.md)。

- 售后场景建议开 `--asr-2pass sensevoice`：流式识别会把订单号读成中文数字，第二遍的数字规整能把
  「二零二六…」变成 2026…；模型编造的订单号会被「必须出自用户原话」的检查拦下，不会真的去查。
- 订单号、问题描述、转人工原因分别由三个工具的参数模型校验；参数不合法或工具不存在时调用不执行，
  错误交还给模型，由它向用户询问。
- 2026-12-11 实测：工具调用 23/23 正确；知识问答检索召回 20/20、答非所问 0/20，范围外 5 题里 2 题编造；
  换 vLLM 后工具调用一轮端到端 2158ms、知识问答 836ms、闲聊 646ms；换 4-bit AWQ 后可以同时开 EOT 和 GPU 合成。
  打断 10/10，停播 203–403ms。数据和已知问题见 [docs/工具调用与知识库.md](docs/工具调用与知识库.md)。

### 陪伴助手（人设与长期记忆）

`--profile companion` 把通用聊天助手换成有固定人设、跨会话记忆的陪伴助手。人设在
`configs/personas/*.yaml`，记忆在 SQLite（默认 `data/companion/memory.db`）。每轮按当前话题
检索记忆拼进系统提示词；会话结束后用同一个 LLM 抽取事实、偏好、事件、承诺和摘要。

```bash
python scripts/download_models.py --only emotion-zh-bert
python scripts/download_models.py --only emotion2vec-base
python -m rawpipe --profile companion session 你的录音1.wav --user demo
python -m rawpipe --profile companion session 你的录音2.wav --user demo
python -m rawpipe --profile companion --config configs/companion.yaml serve
python -m rawpipe serve --config configs/companion.demo.yaml   # 演示：AWQ + EOT + 主动开场 + 附和 + 语音情绪
python -m rawpipe memory --user demo list
python -m rawpipe memory --user demo forget <id>
python -m rawpipe memory --user demo clear --yes
python -m rawpipe memory reindex
python -m rawpipe eval-companion --set data/companion
python -m rawpipe eval-emotion --set data/emotion
```

- 同一个 `--user` 跨会话共享记忆；不同 `--user` 互相隔离。浏览器页面把 `user_id` 存在 localStorage。
- 每轮在回复前做文本情绪分类（`--emotion-model` 选模型，`none` 关闭）和语音情绪分类
  （`--speech-emotion-model` 选模型，`none` 关闭），两路结果融合后按情绪选共情策略和语速；
  显式自伤表达会切到危机策略。语音情绪见 [docs/陪伴助手-情绪与共情.md](docs/陪伴助手-情绪与共情.md)。
- 事件/承诺支持结构化 `event_date`，主动开场优先跟进临近日期；用户更正旧偏好时由抽取结果
  `supersedes` 替换旧记忆。记忆库 v1 打开时自动迁移，详见
  [docs/陪伴助手-身份与记忆.md](docs/陪伴助手-身份与记忆.md)。
- 演示配置打开主动开场和用户说话时的短附和（`proactive.*`）；普通配置默认关闭。
  演示步骤和验收清单见 [docs/演示脚本.md](docs/演示脚本.md)。
- `--fake` 时记忆库用内存、抽取关闭，不落盘。
- 抽取出错会记在会话的 `extract_status` 里并打印，不会写入半套记忆。
- 这一版的关系阶段由会话次数派生；声纹和情感 TTS 还没接。
- 换了记忆库的向量模型以后先运行 `memory reindex`；字段、流程和已知限制见
  [docs/陪伴助手-身份与记忆.md](docs/陪伴助手-身份与记忆.md)。

### 路线 2：单工端到端（可选）

`--route e2e-simplex` 使用外部 VAD / VoxTurn 端点，回合内由 MiniCPM-o 4.5 单工端到端模型直接生成语音；
`session` / `replay` / `serve` 都可用，首期只支持 `--profile chat`、中文。降显存配置（`ctx 2048` +
LLM 2 层放 CPU）可在 11GB 卡上与 VoxTurn 同卡运行。接入说明、显存实测和限制见
[docs/路线2-单工端到端接入.md](docs/路线2-单工端到端接入.md)。

```bash
python -m rawpipe --route e2e-simplex session data/endpoint/e01.wav --fake --vad energy --min-silence 0.6
python -m rawpipe --config configs/e2e-simplex.zh.yaml session data/endpoint/e01.wav --echo-db off
python -m rawpipe --config configs/e2e-simplex.zh.yaml serve
```

### 浏览器实时对话

服务器没有声卡，但可以在自己的电脑上用浏览器说话：麦克风和扬声器在本地，三个模型在服务器上跑。
`dialog/session.py` 没有改动，只是把输入、输出换成了 WebSocket（`rawpipe/server/websocket.py` 和 `rawpipe/server/web/index.html`）。

服务监听在 `127.0.0.1:8000`，本地电脑通过 SSH 隧道访问。启动步骤、参数、运行约定和常见问题见
[docs/服务启动与配置.md](docs/服务启动与配置.md)。

W12 起每次会话还会写 `session.json`；网页在会话开始时做 5 次对时探测，收到答案第一帧音频时把
`net_first_recv`、`play_begin` 发回服务器，写进这一轮的 `trace.jsonl`。断线、超时、出错也会留下已有的轨迹和会话记录。

## 文档

- [docs/W1-实施步骤.md](docs/W1-实施步骤.md)：W1 的实施步骤与选型记录
- [docs/W1-问题与解决方案.md](docs/W1-问题与解决方案.md)：遇到的问题、方案、效果、实测数据与遗留问题
- [docs/端到端延迟分析优化记录.md](docs/端到端延迟分析优化记录.md)：W1 延迟逐段拆解、GPU TTS 对比、优化效果与下一步方向
- [docs/W2-实施步骤.md](docs/W2-实施步骤.md)：W2 的实施步骤、已确认的决定、验收标准、初版学习路线
- [docs/W2-打断状态机说明.md](docs/W2-打断状态机说明.md)：W2 的状态、迁移、打断流程、停止开关、防自打断、参数
- [docs/W2-问题与解决方案.md](docs/W2-问题与解决方案.md)：W2 遇到的问题、方案、实测数据与遗留问题
- [docs/W10-端点阈值与实体保护.md](docs/W10-端点阈值与实体保护.md)：为什么把 min_silence 改到 2.0 秒、为什么当时没上语义端点模型、实体保护的规则
- [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md)：接入 VoxTurn 的方式、本机实测、离线评估与阈值、许可与已知问题
- [docs/2-pass二次识别.md](docs/2-pass二次识别.md)：二次识别的接入方式、模型对比、实测数据、许可与已知问题
- [docs/服务启动与配置.md](docs/服务启动与配置.md)：浏览器对话服务的启动步骤、参数与 YAML 配置、运行约定、输出和常见问题
- [docs/路线2-单工端到端接入.md](docs/路线2-单工端到端接入.md)：路线 2 的引擎结构、配置、显存实测与限制
- [docs/代码结构优化.md](docs/代码结构优化.md)：结构重构的问题清单、设计决定、实施步骤与验证记录
- [docs/W3-实施步骤.md](docs/W3-实施步骤.md)：W3 的计划和 Pipecat 源码笔记（已跳过，功能在 `rawpipe/` 上继续扩展）
- [docs/W4-实施步骤.md](docs/W4-实施步骤.md)：W4 的实施步骤、决定、验收记录
- [docs/W5-实施步骤.md](docs/W5-实施步骤.md)：W5 的实施步骤与决定（音频表征与 audio tokenizer）
- [docs/W5-audio-tokenizer笔记.md](docs/W5-audio-tokenizer笔记.md)：音频离散 token、VQ/RVQ、语义/声学/统一 token 的笔记
- [docs/W5-复现实验记录.md](docs/W5-复现实验记录.md)：EnCodec/Mimi/DAC/WavTokenizer 的重建、语义、码本与速度对比
- [docs/工具调用与知识库.md](docs/工具调用与知识库.md)：工具调用、知识库检索、话术的设计取舍、评测与延迟数据、已知问题
- [docs/陪伴助手-身份与记忆.md](docs/陪伴助手-身份与记忆.md)：陪伴助手的人设、身份、长期记忆、配置、已知限制与验证方式
- [docs/陪伴助手-情绪与共情.md](docs/陪伴助手-情绪与共情.md)：情绪分类、共情策略、最小危机守卫、评测与已知限制
- [docs/演示脚本.md](docs/演示脚本.md)：陪伴助手的演示流程、准备步骤、trace 检查与验收清单
- [docs/真机抽测记录.md](docs/真机抽测记录.md)：真机端点、打断、外放和售后助手的回填表格
- [docs/vLLM可行性验证.md](docs/vLLM可行性验证.md)：vLLM 后端的安装、基准、管道接入方式、接入后的实测与限制
