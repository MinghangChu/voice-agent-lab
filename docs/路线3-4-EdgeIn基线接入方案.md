# 路线 3/4 EdgeIn 基线接入方案

状态：**已接入**（2026-12-16）。基线来源与选择依据见
[全双工端到端模型调研](全双工端到端模型调研.md) 第 7 节；冒烟记录见同一文档第 5 节与
[edgein-smoke-20261216](../modules/SpeechLLM/results/edgein-smoke-20261216/)；同集评测结果见
[路线3-4-全双工基线评测](路线3-4-全双工基线评测.md)。

EdgeIn-Omni-2B-INT8 从一次性冒烟接入为可复现的路线 3/4 基线：接入 `rawpipe` 会话、
回放/浏览器入口和 `voice-agent-evals` 评测。首期只做 **`profile=chat`、中文、audio-only**；
不改路线 1/2 的行为，不纳入 Haru，不做 support/companion 和工具调用对接。

## 1. 路线定义

| route | 含义 | 输入与门控 | 回合/打断判定 |
|---|---|---|---|
| `e2e-duplex` | 路线 4：纯全双工端到端 | 连续 PCM 直接送模型；**不构造、不加载 VAD** | 全部由 EdgeIn 决定；停播靠模型事件 |
| `e2e-duplex-gated` | 路线 3：全双工端到端 + VAD 门控 | 同一 EdgeIn；播放/尾音保护窗口内由 `VadInputGate` 门控输入 | 仍全部由 EdgeIn 决定；VAD 不运行 `Endpointer`/`EOTModel`，不产生轮次边界 |

- 两条路线只差输入门控这一层，模型、配置、指标口径、测试集完全一致。
- 路线 4 的回声只能靠设备侧 AEC（浏览器 `echoCancellation`、耳机等）；基线本身**不**用 VAD
  处理回声。
- 路线 3 的门控复用现有 `rawpipe/endpointing/vad.py` 和 `rawpipe/core/config.py` 的
  `BargeGuard` 参数；门控只在助手播放期间及尾部保护窗口生效：
  - 用固定前瞻缓冲（`guard.min_speech_sec` 左右）暂存输入；确认是用户语音才把缓存帧按序放行，
    否则以同长度静音帧占位，保持输入流连续、输出时间轴不乱；
  - `guard.min_dbfs`、`guard.vad_threshold` 过滤回声/背景；`guard.tail_sec` 控制播放结束后的
    保护尾部；
  - 门控不产生 `speech_start`/`speech_stop`/`utterance_end`，也不调用端点检测或语义端点模型。

## 2. 代码结构

路线 1/2 的 `TurnEngine`/`EngineSession`（`rawpipe/dialog/engine.py`）以「外部端点 → 一轮
utterance → reply()」为前提；全双工模型是持续输入/持续输出，不强行塞进该接口。新增独立的
全双工协议与运行循环，复用输入输出端、音频格式、trace 和 WebSocket 服务壳。

| 模块 | 职责 |
|---|---|
| `rawpipe/dialog/duplex.py` | `DuplexEngine` / `DuplexSession` 协议与 `DuplexEvent` 类型（用户起停、决策、文本增量、音频帧、回复开始/完成、停播请求、错误）；`supports_proactive = False` |
| `rawpipe/dialog/duplex_session.py` | 全双工运行循环：`AudioSource → 可选 VadInputGate → session.feed()`，事件 → `AudioSink`/trace/浏览器事件；不经过 `dialog/session.py` 的状态机 |
| `rawpipe/endpointing/input_gate.py` | 路线 3 的 `VadInputGate`，仅门控 + 回声/自打断保护 |
| `rawpipe/services/edgein_launcher.py` | 子进程入口：设置 EdgeIn 运行环境，sm<8 时把 attention 回退到 math SDPA，再调用 `edgeinstant.server.app.main()`；不修改外部源码 |
| `rawpipe/services/process_server.py` | 子进程服务的公共管理层：进程启动、日志采集、健康检查、退出清理；`OmniServer` 与 `EdgeInServer` 共用 |
| `rawpipe/services/edgein_server.py` | EdgeIn 子进程生命周期、命令/环境构造、`/readyz` 健康检查与日志尾部 |
| `rawpipe/services/edgein_client.py` | lab 侧 `/v1/realtime` WebSocket 客户端，把 EdgeIn 事件翻译成 `DuplexEvent`；使用项目已有 `websockets` 依赖 |
| `rawpipe/services/edgein_engine.py` | `EdgeInDuplexEngine` / `EdgeInDuplexSession`：持有服务端进程和连接，`sample_rate=24000`，输入 `16000Hz`（通过 session.update 设置，避免 lab 侧重采样） |
| `rawpipe/services/factory.py` | 新路由的构造分支与 `build_duplex_services()`；路线 4 不建 VAD/EOT，路线 3 只建 VAD + 门控 |
| `rawpipe/core/config.py` | `ServicesConfig.route` 增加两个值；新增 `EdgeInSettings`（路径、端口、线程、超时等）；校验首期只允许 `chat`/`zh`、无主动开场/附和、路线 4 拒绝 `--eot-model` |
| `configs/e2e-duplex.zh.yaml`、`configs/e2e-duplex-gated.zh.yaml` | 两条路线配置；同模型/运行时参数，仅门控差异 |

复用但不改动：`rawpipe/audio/sources.py`、`sinks.py`、`sim.py`、`rawpipe/core/tracing.py`、
`rawpipe/server/websocket.py`。`cli/commands.py` 的 `session`/`replay`/`serve` 按 route 分派
`run_session` 或 `run_duplex_session`；浏览器协议在 `rawpipe/server/websocket.py` 上做最小映射
（`playback.stop_requested → stop`、回复完成/取消、连接关闭），页面默认启用 `echoCancellation`。

## 3. EdgeIn 运行时与 sm_75 兼容

- 固定权重 `EdgeIn-Omni-2B-INT8`（ModelScope，3.48GB，`MD5SUMS` 校验）位于
  `voice-agent-models/edgein-omni-2b-int8-ms/`（`EdgeInSettings.bundle_dir` 默认为
  `<models_root>/edgein-omni-2b-int8-ms`）；源码 sha256、依赖版本和权重校验值见调研文档第 5 节。
  启动前校验关键目录/文件缺失直接报错（见 `rawpipe/services/edgein_engine.py` 的 `EdgeInDuplexEngine.start()`）。
- `EdgeInSettings` 覆盖：`source_dir`、`deps_dir`、`bundle_dir`、`cuda_home`、`kernel_dir`、
  `python`、`host`、`port`、`threads`、`startup_timeout`。默认沿用当前隔离环境：
  `/root/autodl-tmp/edgein-src`、`edgein-deps`、`cuda-12.6`、`edgein-kernels`；不把模型和
  CUDA 工具链提交进仓库。
- `edgein_launcher.py` 在子进程内先安装 sm<8 的 math SDPA 回退（与冒烟脚本
  `launch_server.py` 等价），再启动 EdgeIn；保持外部源码只读、可随上游升级。
- 服务端启动耗时较长（内核首次编译约 3 分钟，缓存后约 15s 到 ready）；`gpu` 设备在
  2080 Ti 上需保证空闲显存（实测峰值约 5.6GB），单会话串行。

## 4. 轨迹与指标契约

复用 `rawpipe/core/tracing.py` 与 `voice-agent-evals/metrics/events.py` 的 `TraceEvent`，
不新增第二份事件枚举；全双工没有外部 ASR/端点，新增的文本字段写入 `TurnTrace.text`。

| EdgeIn 事件 | trace 映射 |
|---|---|
| `input_audio_buffer.speech_started` | 新一轮开始：`TURN_START`、`SPEECH_START`（时间取事件到达时刻） |
| `input_audio_buffer.speech_stopped` | `SPEECH_STOP`、`UTTERANCE_READY`——模型/运行时确认的输入段结束；不记 `ENDPOINT`（全双工无外部端点，端点等待指标记未采集） |
| 首个 `response.output_audio.delta` | `ANSWER_FIRST`、`PLAY_FIRST`（首个入下行队列的音频帧） |
| `response.output_audio_transcript.delta` / `.done` | `reply_raw`（完整文本），不写 `asr_text` |
| `response.done` | 完成记 `PLAY_LAST`、`TURN_END`；`cancelled` 关闭当前轮并保留已播 `frames_played` |
| `edgeinstant.playback.stop_requested` | `BARGE_IN`、`PLAY_STOP`；清空下行队列后记 `QUEUE_CLEARED`；对应旧轮记 `interrupted=true` |
| `response.created` | 新回复开始；上一条被取消后另起一条 `TurnTrace` |
| `edgeinstant.decision`（`action=ignore`、非播放中） | 模型判定不回复：记录 `TURN_END`、`no_reply=true`、`note=模型未回复`，不产生 PLAY 事件；连续语音段在决策前合并为一次发言 |
| `error` | 会话失败，写 `session.json` 的 `error`，不吞掉 |

- 全双工轨迹不写 turn-based `state_log`；播放、停播与清队列直接由 `events_ms` 表达。
- `speech_stop` 的时钟以本地收到 WS 事件的 `perf_counter` 为准；EdgeIn 事件的原始字段
  `audio_start_ms`、`audio_end_ms`、`sample_start`、`sample_end`、`played_samples`、
  `emitted_samples`、`response_status`、`response_reason`、`stop_reason`、`no_reply` 写入
  `TurnTrace.text` 便于复算（字段定义见 `rawpipe/core/tracing.py` 的 `TurnText`）。
- 被打断的旧轮在 `interrupt` 字段记录 `played_sec`、`dropped_frames`、`dropped_sec` 和本地停播处理
  `stop_ms`；`conversation.item.truncate` 使用本地实际播出的 20ms 帧数换算采样点发送。
- `metrics` 对全双工轨迹要能处理：`ENDPOINT` 缺失时 `endpoint_wait` 记未采集；
  `speech_to_audio` 用 `speech_stop → answer_first/play_first`；`reply_ready` 用
  `speech_stop → response.done`；`generation_rtf`/`tts_rtf` 按可采集字段给出或记未采集。

## 5. TDD 测试与验证

先写测试再实现，单元测试不加载真实模型：

1. **配置测试**：`tests/test_config.py` 覆盖两个新 route 的允许/拒绝组合、`EdgeInSettings`
   路径展开、route 4 不加载 VAD 的构造分支。
2. **协议与引擎假服务**：`tests/test_edgein_client.py` 用假 WebSocket 回放事件，验证
   `DuplexEvent` 翻译；`tests/test_edgein_server.py` 用假子进程/假 HTTP 验证命令、环境变量、
   就绪检查和失败日志；`tests/test_edgein_launcher.py` 验证 sm<8 选择 math 回退、sm>=8 保持
   原来的 attention 路径。
3. **全双工会话**：`tests/test_duplex_session.py` 用 `FakeDuplexEngine` + 模拟输入/文件输出，
   覆盖单轮、连续多轮、模型发 `stop_requested` 打断、取消后的新回复、队列清空、
   `session.json`/trace 字段；`replay --fake` 冒烟。
4. **路线 3 门控**：`tests/test_input_gate.py` 用合成音频/假 VAD 验证播放期回声被静音占位、
   真实插话经缓冲确认后按序放行、尾音窗口关闭、门控从不产生端点/utterance 事件；另测路线 4
   完全不实例化门控。
5. **真实冒烟**：通过 `EdgeInServer` 启动真实 INT8，`rawpipe replay` 跑
   `data/questions/q1.wav` 等 W9 音频、`rawpipe eval-bargein` 跑打断样例；`replay --echo-db -30`
   分别跑路线 3/4，记录回声/自打断行为。
6. **评测侧**：`voice-agent-evals/tests/test_w9.py` 覆盖全双工无 `ENDPOINT`/无 ASR 文本的轨迹评分。

现有测试索引：`tests/test_config.py`、`tests/test_edgein_client.py`、`tests/test_edgein_server.py`、
`tests/test_edgein_launcher.py`、`tests/test_duplex_session.py`、`tests/test_input_gate.py`、
`tests/test_duplex_evals.py`、`tests/test_replay.py`、`tests/test_server.py`、`tests/test_services.py`。

## 6. 同集评测计划

复用 `voice-agent-evals` 的 W9 固定 manifest（118 条：`endpoint` 30、`content` 30、
`emotion` 48、`bargein` 10）和 `scripts/e2e/w9/` 的评分口径，在 `ROUTES` 增加：

- `e2e-duplex`（路线 4）：配置 `configs/e2e-duplex.zh.yaml`
- `e2e-duplex-gated`（路线 3）：配置 `configs/e2e-duplex-gated.zh.yaml`

运行入口：`voice-agent-evals/scripts/e2e/w9/run_compare.py --route e2e-duplex|e2e-duplex-gated`；
单轮切片用 `rawpipe replay`（回放时麦克风保持到回复播完，回声对照组走 `--echo-db`），打断切片
用 `rawpipe eval-bargein`（`rawpipe/evals/duplex.py`）。

运行方式沿用 `rawpipe replay`（单轮切片）和 `rawpipe eval-bargein`/`replay --echo-db`
（打断与回声对照），结果写 `runs/e2e/w9/<run>/` 的标准会话目录，报告单独成文
（如 `docs/路线3-4-全双工基线评测.md`）并在 README 建索引。

对比口径：

- 路线 1/2 沿用 W9 结果；路线 3/4 用同一份 manifest 和相同输入条件跑，3 vs 4 只隔离
  VAD 门控/回声保护。
- 延迟：全双工不报 `endpoint_wait`（未采集）；报 `speech_stop → 首段音频`、`speech_stop →
  完整回复`、`play_done`；`generation_rtf`/`tts_rtf` 能算则算，否则未采集。
- 识别/理解：无 `asr_text`，按 W9 的答题正确率、关键实体保留率评 `reply_raw`；级联 CER 只作
  单独参考。
- 打断：触发率、停播响应、新回复完成/接得上、回声对照自打断；模型驱动的打断由
  `playback.stop_requested` 记录。
- 情绪：复用 W9 的回复共情适配规则与禁用语率，音频标签只作辅助。

验收：两路线 118 条无缺轨迹、结果可从原始会话复算；路线 3/4 与路线 1/2 的适用场景有数据
结论；失败例和无效例逐条列出。

## 7. 实施顺序与风险

1. 配置/协议/假引擎 + 测试（步骤 1–3）→ 2. 路线 4 真实 replay 冒烟 → 3. 路线 3 门控与
   回声对照冒烟 → 4. 浏览器 serve 最小映射 → 5. 扩 `voice-agent-evals` 并跑数出报告。

主要风险与对策：

- **sm_75 attention 回退**只写在冒烟脚本里，必须进入 `edgein_launcher.py` 并有测试；
  math 路径在 2080 Ti 的实际延迟需在 replay/评测中复测。
- **回声**：服务端没有 AEC；路线 4 依赖设备 AEC，路线 3 的 `BargeGuard` 阈值来自 W2 级联
  经验，可能压掉真人插话或漏回声，先用 `eval-bargein`/`eval-echo` 扫参再定默认值。
- **时钟与轨迹映射**：EdgeIn 自带输入时钟与事件顺序，`speech_stop` 到首音的毫秒数必须与 W9
  同口径可复算；原始事件时间字段保留。
- **外部依赖**：EdgeIn 发布仅一天，固定源码 sha256、权重 MD5/sha256 与依赖版本；失败时输出
  server log 尾部（同 `OmniServer`）。
- **磁盘**：`/root/autodl-tmp` 仅剩约 4GB，实施前先规划临时目录与清理；`out/`、内核缓存和
  评测产物不放仓库。

## 8. 明确不做

- 不把路线 3/4 塞进 `TurnEngine`/`EngineSession` 或 `dialog/session.py` 状态机。
- 不接入 `support`/`companion`、工具调用、主动开场、语义端点模型（EOT）和历史对话管理。
- 不为全双工改动路线 1/2 的评测口径；不改 W9 已有结果。
- 不把 Haru、Rush 或视觉输入纳入本次基线。
