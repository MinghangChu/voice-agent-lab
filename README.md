# voice-agent-lab

W1 阶段的代码仓：不用 Pipecat 等语音框架，用原生 asyncio 手写上行、下行两个队列，
打通「采集 → 流式 STT → 流式 LLM → 流式 TTS → 播放」，每个环节埋时间戳。

三个模型全部跑在本机（RTX 2080 Ti + CPU），不需要云 API、不需要 key。

## 代码仓介绍

| 项 | 说明 |
|---|---|
| 对应计划 | `plan.xlsx` 的 W1（阶段一：搭通实时语音链路） |
| ASR | sherpa-onnx 流式 Zipformer 中文 int8（167MB，CPU，流式） |
| LLM | Qwen3-4B-Instruct-2507（8.06GB，fp16，GPU） |
| TTS | kokoro-multi-lang-v1_0（约 370MB，CPU，24kHz） |
| 运行环境 | Python 3.10，项目内独立虚拟环境 `.venv`；模型在 `/root/autodl-tmp/voice-agent-models/` |

```
voice-agent-lab/
├── rawpipe/                 管道实现（约 1250 行）
│   ├── audio.py             音频格式、定长帧、WAV 读写、重采样
│   ├── tracing.py           埋点与耗时表
│   ├── sentence.py          流式切句器
│   ├── sources.py           音频输入端（文件版，按实时速度）
│   ├── sinks.py             音频输出端（文件版，按实时速度模拟播放）
│   ├── pipeline.py          核心：两个队列 + 四个 worker
│   ├── stt.py               STT 接口 + 假实现 + sherpa 流式识别
│   ├── llm.py               LLM 接口 + 假实现 + 本地 Qwen
│   ├── tts.py               TTS 接口 + 假实现 + kokoro
│   ├── checks.py            三个模块的单独验证
│   └── cli.py               命令行入口
├── tests/                   单元测试（假服务，22 个用例）
├── scripts/download_models.py
├── docs/                    实施步骤、问题与解决方案
├── data/questions/          5 段提问音频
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

## 入口

```bash
cd /root/projects/voice-agent-lab
source .venv/bin/activate

python -m pytest -q                                # 只测管道，用假服务，不需要模型
python -m rawpipe run --fake                       # 假服务跑一遍，看耗时表
python -m rawpipe run                              # 真模型，跑 5 轮
python -m rawpipe report runs/<时间戳>/trace.jsonl  # 从日志重新出表
```

| 命令 | 作用 |
|---|---|
| `python -m rawpipe check asr` | 单独验证 ASR：首个 partial、字错误率、解码耗时 |
| `python -m rawpipe check llm` | 单独验证 LLM：首 token、每秒 token 数、显存 |
| `python -m rawpipe check tts` | 单独验证 TTS，并生成 8 个中文音色的试听音频 |
| `python -m rawpipe make-questions` | 用 kokoro 把 5 个问题合成 16k 音频 |

常用参数：

- `--no-realtime`：采集和播放不按实时速度（跑得快，但队列排队数据失真）
- `--first-max N --soft-min N`：调切句器的首句长度
- `--speaker zm_yunxi`：换 kokoro 音色
- `RAWPIPE_MODELS_DIR`：换模型目录

每次运行输出到 `runs/<月日-时分秒>/`：`trace.jsonl`（每轮时间线）和 `reply_1.wav`…`reply_5.wav`。

**换成自己的录音**：把自己的录音命名为 `q1.wav`…`q5.wav` 放进 `data/questions/`（任意采样率，
会自动转 16k 单声道）；`questions.json` 里是参考文本，`check asr` 用它算字错误率。

## 文档

- [docs/W1-实施步骤.md](docs/W1-实施步骤.md)：W1 的实施步骤与选型记录
- [docs/W1-问题与解决方案.md](docs/W1-问题与解决方案.md)：遇到的问题、方案、效果、实测数据与遗留问题
- [docs/端到端延迟分析优化记录.md](docs/端到端延迟分析优化记录.md)：延迟逐段拆解、优化效果与下一步方向
