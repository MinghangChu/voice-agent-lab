# voice-agent-lab

不用 Pipecat 等语音框架，用原生 asyncio 手写实时语音链路，每个环节埋时间戳。

- **W1**：最小级联闭环。上行、下行两个队列，打通「采集 → 流式 STT → 流式 LLM → 流式 TTS → 播放」。
- **W2**：在链路上加了 VAD 端点检测和打断状态机。「说完了」由静音时长判定，助手说话时用户插话可以打断。

三个模型全部跑在本机（RTX 2080 Ti + CPU），不需要云 API、不需要 key。

## 代码仓介绍

| 项 | 说明 |
|---|---|
| 对应计划 | `plan.xlsx` 的 W1、W2（阶段一：搭通实时语音链路） |
| ASR | sherpa-onnx 流式 Zipformer 中文 int8（167MB，CPU，流式） |
| LLM | Qwen3-4B-Instruct-2507（8.06GB，fp16，GPU） |
| TTS | kokoro（24kHz）。两种后端：sherpa-onnx CPU（W1/W2 原来的默认）或官方 torch 实现 + GPU（`--tts-backend torch`，实测 56–109ms/句；auto 默认优先用它） |
| VAD（W2） | Silero VAD 的 ONNX 模型（2.2MB，CPU，逐帧推理） |
| 运行环境 | Python 3.10，项目内独立虚拟环境 `.venv`；模型在 `/root/autodl-tmp/voice-agent-models/` |

```
voice-agent-lab/
├── rawpipe/                 管道实现
│   ├── audio.py             音频格式、定长帧、WAV 读写、重采样
│   ├── tracing.py           埋点与耗时表
│   ├── sentence.py          流式切句器
│   ├── sources.py           音频输入端（文件版，按实时速度）
│   ├── sinks.py             音频输出端（文件版，按实时速度模拟播放）
│   ├── pipeline.py          核心：两个队列 + 四个 worker
│   ├── stt.py               STT 接口 + 假实现 + sherpa 流式识别
│   ├── llm.py               LLM 接口 + 假实现 + 本地 Qwen
│   ├── tts.py               TTS 接口 + 假实现 + sherpa / torch 两种 kokoro
│   ├── checks.py            各模块的单独验证
│   ├── cli.py               命令行入口
│   ├── vad.py               W2：VAD 接口 + 能量 VAD + Silero
│   ├── endpoint.py          W2：端点检测器（防抖）
│   ├── session.py           W2：连续会话、状态机、打断
│   ├── sim.py               W2：回声模拟麦克风（本机没有声卡）
│   ├── evals.py             W2：端点集、打断集、回声对照组
│   ├── server.py            浏览器通道：WebSocket 服务，麦克风和扬声器在自己的电脑上
│   └── web/index.html       浏览器页面：采集、播放、显示状态和对话
├── tests/                   单元测试（假服务，54 个用例：W1 的 22 个 + W2 的 24 个 + GPU TTS 3 个 + 浏览器通道 5 个）
├── scripts/download_models.py
├── docs/                    实施步骤、问题与解决方案、状态机说明
├── data/questions/          W1 的 5 段提问音频
├── data/endpoint/           W2 的端点测试集（30 句，脚本生成）
├── data/bargein/            W2 的打断测试集（10 例，脚本生成）
└── runs/                    每次运行的日志和回复音频
```

## 流程

四个 worker 并发运行，靠两个队列衔接：

```
FileSource ──put──► [上行队列] ──get──► STT ──final──► LLM ──token──► 切句 ──句──► TTS ──put──► [下行队列] ──get──► FileSink
 (采集 worker)                   (识别 worker)                                              (回复 worker)                     (播放 worker)

上行：16kHz/16bit/单声道，每帧 512 点 = 32ms，按实时速度送入
下行：24kHz/16bit/单声道，每帧 20ms，按实时速度模拟播放
```

一轮的时间线（W1 没有 VAD，一段音频放完就当用户说完了）：

```
frame_first ─► asr_partial_first ─► frame_last（说完了）─► asr_final ─► llm_first_token
            ─► sentence_first（第一句凑齐）─► tts_first_audio ─► play_first（听到第一个字）─► play_last
```

**端到端延迟 = `frame_last → play_first`**，即「用户说完，到听到回复的第一个字」。

每轮结束后输出分段耗时：ASR首字、上行尾包排队、ASR最终、LLM首token、切句等待、TTS首包、
下行排队、端到端、全程。各列口径见 [docs/W1-问题与解决方案.md](docs/W1-问题与解决方案.md)。

### W2：连续会话、端点检测与打断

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
（`min_silence`，默认 0.7 秒）。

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

## 入口

```bash
cd /root/projects/voice-agent-lab
source .venv/bin/activate

python -m pytest -q                                # 只测管道，用假服务，不需要模型
python -m rawpipe run --fake                       # 假服务跑一遍，看耗时表
python -m rawpipe run                              # 真模型，跑 5 轮
python -m rawpipe report runs/<时间戳>/trace.jsonl  # 从日志重新出表

python -m rawpipe session data/endpoint/e01.wav      # W2：一句话的连续会话，真模型（约 20 秒）
python -m rawpipe check vad                           # W2：单独验证 VAD
python -m rawpipe make-endpoint-set                   # W2：生成端点测试集
python -m rawpipe make-bargein-set                    # W2：生成打断测试集
python -m rawpipe eval-sweep                          # W2：离线扫参（不加载大模型，十几秒）
python -m rawpipe eval-endpoint                       # W2：端点集，约 6 分钟
python -m rawpipe eval-bargein                        # W2：打断集，约 8 分钟
python -m rawpipe eval-echo                           # W2：回声对照组

python -m rawpipe serve                                # 浏览器实时对话：在自己的电脑上说话（见下面「浏览器实时对话」）
```

| 命令 | 作用 |
|---|---|
| `python -m rawpipe check asr` | 单独验证 ASR：首个 partial、字错误率、解码耗时 |
| `python -m rawpipe check llm` | 单独验证 LLM：首 token、每秒 token 数、显存 |
| `python -m rawpipe check tts` | 单独验证 TTS，并生成 8 个中文音色的试听音频 |
| `python -m rawpipe make-questions` | 用 kokoro 把 5 个问题合成 16k 音频 |
| `python -m rawpipe check vad` | W2：Silero 和能量 VAD 的对比，静音和噪声会不会误检 |
| `python -m rawpipe session <wav>` | W2：连续会话，打印每一次状态迁移和每轮耗时 |
| `python -m rawpipe eval-sweep` | W2：`min_silence` × 阈值的离线扫参表 |
| `python -m rawpipe eval-endpoint` | W2：截断率、误断率、端点延迟 |
| `python -m rawpipe eval-bargein` | W2：10 次主动打断，每次的停播时间、识别结果 |
| `python -m rawpipe eval-echo` | W2：只放回声不插话，看会不会自己打断自己；`--layers` 逐层关闭 |
| `python -m rawpipe serve` | 浏览器实时对话：一条连接就是一次会话；`--fake` 不加载模型，只试通道 |

常用参数：

- `--no-realtime`：采集和播放不按实时速度（跑得快，但队列排队数据失真）
- `--first-max N --soft-min N`：调切句器的首句长度
- `--speaker zm_yunxi`：换 kokoro 音色
- `--tts-backend auto|sherpa|torch`：TTS 后端（默认 auto；全局参数，写在子命令前面）
- `--tts-device cuda|cpu|auto`：torch 后端的设备（默认 cuda，不可用时自动回退 CPU）
- `RAWPIPE_MODELS_DIR`：换模型目录

### GPU 版 TTS（可选）

默认 `--tts-backend auto`：如果下过 torch 版模型，`run` / `session` / `check tts` 会自动用 GPU；
模型目录不存在时保持 sherpa CPU。

```bash
python scripts/download_models.py --only tts-torch   # 327MB 权重 + 8 个中文音色
python -m rawpipe --tts-backend torch run            # 强制 GPU
python -m rawpipe --tts-backend torch --tts-device cpu run   # 强制 torch CPU（对照用）
```

torch 版用的是同一份 Kokoro-82M、同一套音色名。它每句原始输出前后有约 0.4s / 0.7s 的数字静音，
`KokoroTorchTTS` 会用 `trim_silence` 裁掉；不裁的话首字反而比 sherpa 慢。
实测（2080 Ti）：3~33 字一句 56~109ms，sherpa CPU 是 383~1694ms；和 Qwen3-4B 共驻多占约 0.6GB 显存，
并发时 TTS 98→150ms、LLM 首 token 只慢 6ms。逐项数据见 `docs/GPU-TTS实测与接入.md`。

W1 每次运行输出到 `runs/<月日-时分秒>/`：`trace.jsonl`（每轮时间线）和 `reply_1.wav`…`reply_5.wav`。
W2 的会话输出到 `runs/session/<时间戳>/`，多一个 `mic.wav`（模拟麦克风听到的声音，含回声）。

W2 常用参数：

- `--vad silero|energy|fake`：`fake` 要配合 `--vad-script "1-3,6-8"`，指定哪几段是语音，不加载任何模型
- `--min-silence`：开口后连续无声多久算说完（默认 0.7 秒）
- `--echo-db`：回声衰减，默认 `-30`；`off` 表示不放回声
- `--guard-min-speech`、`--guard-db`：播放期间的防抖和能量门槛

**换成自己的录音**：把自己的录音命名为 `q1.wav`…`q5.wav` 放进 `data/questions/`（任意采样率，
会自动转 16k 单声道）；`questions.json` 里是参考文本，`check asr` 用它算字错误率。

### 浏览器实时对话

服务器没有声卡，但可以在自己的电脑上用浏览器说话：麦克风和扬声器在本地，三个模型在服务器上跑。
`session.py` 没有改动，只是把输入、输出换成了 WebSocket（`rawpipe/server.py` 和 `rawpipe/web/index.html`）。

```bash
# 服务器上：起服务，加载模型约 20 秒。每次会话输出到 runs/live/<时间戳>/
python -m rawpipe serve                    # 默认监听 127.0.0.1:8000
python -m rawpipe serve --fake             # 不加载模型，只试通道（回复是一段哔声）

# 自己的电脑上：建 SSH 隧道。在云服务器控制台给的 ssh 命令上加 -L
ssh -L 8000:127.0.0.1:8000 -p <控制台给的端口> root@<控制台给的主机>
```

然后在本地浏览器打开 <http://localhost:8000/>，点「开始对话」。助手说话时直接开口就能打断，点「结束」后等手头的回复播完，这次会话才结束。

- **要走隧道**：浏览器只允许 `localhost` 或 `https` 的页面打开麦克风，云服务器自带的 `http` 服务地址不行。
  服务只监听 `127.0.0.1`，不会暴露到公网。本地 8000 被占用的话，把 `-L` 前面的端口换掉。
- **同一时刻只服务一个浏览器**：模型只加载一份。别人连上来会收到「服务器正在和另一个浏览器对话」。
- **一条连接是一次全新对话**：断开再连，LLM 的历史从空开始。
- **戴耳机**。页面上的「浏览器降噪 / 回声消除」默认开着，关掉就是未经处理的麦克风。
  这套链路自己没有回声消除，外放时回声过大会自己打断自己。
- **耗时表不含网络**：服务器上的「端到端」从判定说完算到把音频发给浏览器。
  网络传输和浏览器的 80ms 播放缓冲不在里面，实际听到的时刻还要更晚。

每次会话在 `runs/live/<时间戳>/` 下留三样东西：`trace.jsonl`（每轮时间线）、`reply.wav`（发给浏览器的全部音频，
被打断的部分也在里面）、`mic.wav`（服务器实际收到的麦克风声音，用来查端点和识别的问题）。

目前的验证情况：在服务器本机用无头浏览器、以一段提问录音充当麦克风走通过整条链路（识别正确、回复能播、
插话能停播、点结束能正常收尾）。经过真实网络的延迟、真人说话时的端点检测、外放时的表现都还没有测。

## 文档

- [docs/W1-实施步骤.md](docs/W1-实施步骤.md)：W1 的实施步骤与选型记录
- [docs/W1-问题与解决方案.md](docs/W1-问题与解决方案.md)：遇到的问题、方案、效果、实测数据与遗留问题
- [docs/端到端延迟分析优化记录.md](docs/端到端延迟分析优化记录.md)：W1 延迟逐段拆解、GPU TTS 对比、优化效果与下一步方向
- [docs/W2-实施步骤.md](docs/W2-实施步骤.md)：W2 的实施步骤、已确认的决定、验收标准、初版学习路线
- [docs/W2-打断状态机说明.md](docs/W2-打断状态机说明.md)：W2 的状态、迁移、打断流程、停止开关、防自打断、参数
- [docs/W2-问题与解决方案.md](docs/W2-问题与解决方案.md)：W2 遇到的问题、方案、实测数据与遗留问题
- [docs/W3-实施步骤.md](docs/W3-实施步骤.md)：W3 的实施步骤（计划，尚未开始）：迁移 Pipecat、已核实的事实、对照笔记的骨架、待确认的决定
- [study/W1-学习路线.md](study/W1-学习路线.md)、[study/W2-学习路线.md](study/W2-学习路线.md)：写完之后自己学一遍的路线
