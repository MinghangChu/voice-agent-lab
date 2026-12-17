# rawpipe 配置

入口在 `rawpipe.cli.main()`：先扫 `--config` 或环境变量 `RAWPIPE_CONFIG`，读 YAML，再和命令行合并
（`rawpipe/cli/main.py` 的 `session_config`、`services_config`）。YAML 只写要改的项，默认值在
`rawpipe/core/config.py` 的 `SessionConfig` 和 `ServicesConfig` 里。优先级：

```
命令行显式参数  >  --config / RAWPIPE_CONFIG  >  代码默认值
```

`--config` 可以放在子命令前，也可以放在 `session` / `serve` / `eval-*` 子命令后：

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
python -m rawpipe eval-endpoint --config configs/voxturn.zh.yaml
RAWPIPE_CONFIG=configs/voxturn.zh.yaml python -m rawpipe eval-endpoint
```

显式参数照样覆盖配置，例如：

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint --eot-threshold 0.75
```

## 字段

| 配置 | 对应 CLI | 默认 |
|---|---|---|
| `models.root` | `--models-dir` | `$RAWPIPE_MODELS_DIR` 或 `/root/autodl-tmp/voice-agent-models` |
| `general.lang` | `--lang` | `zh` |
| `general.fake` | `--fake` / `--no-fake` | `false` |
| `general.profile` | `--profile` | `chat`（`support` 是带工具和知识库的售后助手；`companion` 是带人设和长期记忆的陪伴助手） |
| `general.route` | `--route` | `cascade`（路线 1 级联）；`e2e-simplex` 路线 2 单工端到端 + 外部端点；`e2e-duplex` 路线 4 纯全双工；`e2e-duplex-gated` 路线 3 全双工 + VAD 门控（三条仅 chat/中文） |
| `e2e.binary` | — | `null`（默认 `<models.root>/w7/build/bin/llama-omni-server`） |
| `e2e.source_dir` | — | `null`（默认 `<models.root>/w7/src/llama.cpp-omni`） |
| `e2e.model_dir` | — | `null`（默认 `<models.root>/w7/models`） |
| `e2e.model_file` | — | `MiniCPM-o-4_5-Q4_K_M.gguf` |
| `e2e.ref_audio` | — | `null`（默认源码目录里的 `default_ref_audio.wav`） |
| `e2e.ctx_size` | — | `2048`（降显存档） |
| `e2e.n_gpu_layers` | — | `34`（LLM 最后 2 层在 CPU，给 VoxTurn 留显存；不开端点模型时可调高） |
| `e2e.tts_gpu_layers` | — | `100` |
| `e2e.token2wav_device` | — | `gpu:0`（`cpu` 实测 RTF > 5，不在主路径用） |
| `e2e.host` / `e2e.port` | — | `127.0.0.1` / `0`（自动挑空闲端口） |
| `e2e.startup_timeout` / `e2e.tts_timeout` | — | `180` / `120` 秒 |
| `e2e.extra_args` | — | `[]`（传给 llama-omni-server 的额外参数） |
| `edgein.source_dir` | — | `/root/autodl-tmp/edgein-src`（EdgeIn 源码目录） |
| `edgein.deps_dir` | — | `/root/autodl-tmp/edgein-deps`（隔离依赖目录） |
| `edgein.bundle_dir` | — | `null`（默认 `<models.root>/edgein-omni-2b-int8-ms`） |
| `edgein.cuda_home` | — | `/root/autodl-tmp/cuda-12.6`（nvcc/头文件工具链） |
| `edgein.kernel_dir` | — | `/root/autodl-tmp/edgein-kernels`（自定义内核缓存） |
| `edgein.python` | — | `null`（默认当前 rawpipe 解释器） |
| `edgein.host` / `edgein.port` | — | `127.0.0.1` / `0`（自动挑空闲端口） |
| `edgein.threads` | — | `4`（1–16） |
| `edgein.startup_timeout` | — | `300` 秒 |
| `llm.backend` | `--llm-backend` | `local`（`vllm` 走独立环境的管道，需要 `llm.python` 或 `RAWPIPE_VLLM_PYTHON`） |
| `llm.model_dir` | `--llm-model-dir` | `null`（默认 `llm-qwen3-4b-instruct-2507`；量化模型只能配合 vllm） |
| `llm.python` | —（环境变量 `RAWPIPE_VLLM_PYTHON`） | `null` |
| `llm.worker` | — | `scripts/vllm_worker.py` |
| `llm.max_model_len` | — | `2048` |
| `llm.gpu_memory_utilization` | — | `0.88`（本机 11GB 卡标定） |
| `llm.max_num_batched_tokens` | — | `2048` |
| `server.host` | `serve --host` | `127.0.0.1` |
| `server.port` | `serve --port` | `8000` |
| `server.out` | `serve --out` | `runs` |
| `tts.speaker` | `--speaker` | `null`（中文 `zf_001`，没下 v1.1-zh 时 `zf_xiaoxiao`；英语 `af_heart`） |
| `tts.backend` | `--tts-backend` | `auto` |
| `tts.device` | `--tts-device` | `cuda` |
| `splitter.first_max` | `--first-max` | `null`（中文 24，英语 16） |
| `splitter.soft_min` | `--soft-min` | `2` |
| `dialogue.history_turns` | `--history-turns` | `8`（发给模型的历史轮数） |
| `proactive.opener` | `--proactive-opener` | `false`（新会话开始时助手先开口） |
| `proactive.opener_delay_sec` | — | `0.6`（开场前等用户开口的秒数） |
| `proactive.backchannel` | `--backchannel` | `false`（用户说话期间播短附和） |
| `proactive.backchannel_after_sec` | — | `1.2` |
| `proactive.backchannel_interval_sec` | — | `2.5` |
| `companion.db` | `--memory-db` | `data/companion/memory.db`（SQLite 记忆库） |
| `companion.persona` | `--persona` | `xiaoman`（新用户第一次会话的默认人设） |
| `companion.persona_dir` | — | `configs/personas` |
| `companion.embedding_model` | — | `bge-small-zh-v1.5`（相对 models.root） |
| `companion.top_k` | — | `6` |
| `companion.min_score` | — | `0.35` |
| `companion.max_chars` | — | `600`（注入提示词的记忆字符上限） |
| `companion.max_pinned` | — | `8` |
| `companion.extract` | — | `true`（会话结束后抽取记忆） |
| `companion.dedupe_score` | — | `0.93` |
| `companion.extract_chars` | — | `12000`（交给抽取器的对话字符上限） |
| `companion.emotion.model` | `--emotion-model` | `emotion-zh-bert`（`none` 关闭） |
| `companion.emotion.device` | — | `cuda` |
| `companion.emotion.min_confidence` | — | `0.5`（低于它按中性处理） |
| `companion.emotion.secondary_threshold` | — | `0.25`（次要情绪门槛） |
| `companion.emotion.crisis_guard` | — | `true`（显式自伤表达切危机策略） |
| `companion.speech_emotion.model` | `--speech-emotion-model` | `emotion2vec-plus-base`（`none` 关闭） |
| `companion.speech_emotion.device` | — | `cuda`（`cpu` / `auto`） |
| `companion.speech_emotion.min_confidence` | — | `0.6`（低于它不覆盖文本情绪） |
| `companion.speech_emotion.margin` | — | `0.2`（主类至少要高出 neutral 这么多） |
| `companion.speech_emotion.max_seconds` | — | `10`（最多分析最近多少秒音频） |
| `endpoint.vad` | `--vad` | `silero` |
| `endpoint.vad_threshold` | `--threshold` | `0.5` |
| `endpoint.min_speech` | `--min-speech` | `0.12` |
| `endpoint.min_silence` | `--min-silence` | `2.0` |
| `endpoint.max_utterance` | `--max-utterance` | `30.0` |
| `endpoint.preroll` | `--preroll` | `1.0` |
| `endpoint.entity_silence` | `--entity-silence` | `3.0` |
| `endpoint.entity_hold` | `--entity-hold` / `--no-entity-hold` | `true` |
| `guard.min_speech` | `--guard-min-speech` | `0.2` |
| `guard.threshold` | `--guard-threshold` / `--no-threshold` | `0.5`（`null` 关掉这一层） |
| `guard.db` | `--guard-db` / `--no-energy` | `-35.0`（`null` 关掉这一层） |
| `guard.tail` | `--guard-tail` | `0.3` |
| `eot.model` | `--eot-model` | `none` |
| `eot.pause_sec` | `--eot-pause` | `0.2` |
| `eot.recheck_sec` | `--eot-recheck` | `0.25` |
| `eot.threshold` | `--eot-threshold` | `0.8` |
| `eot.fast` | `--eot-fast/--no-eot-fast` | `true` |
| `eot.device` | `--eot-device` | `cuda` |
| `eot.model_dir` | `--eot-model-dir` | `voxturn` |
| `eot.backbone_dir` | `--eot-backbone-dir` | `qwen3-asr-0.6b-hf` |
| `asr.two_pass` | `--asr-2pass` | `none`（可选 `sensevoice` / `paraformer`） |
| `asr.threads` | `--asr-2pass-threads` | `4` |
| `asr.itn` | `--asr-2pass-itn` / `--no-asr-2pass-itn` | `null`（中文开、英语关） |

`server` 段只对 `serve` 生效；`general.fake` 对带 `--fake` 的子命令生效（`run`、`session`、`serve`、`eval-endpoint`）。
`model_dir` / `backbone_dir` 支持相对 `models.root` 或绝对路径；`~` 和 `$VAR` 会展开。
未知字段、类型错误、超范围（比如 `threshold: 1.5`）会直接报错，不会静默忽略。

## 现有配置

| 文件 | 用途 |
|---|---|
| `voxturn.zh.yaml` | 中文默认：0.8 / 0.2 / 0.25 / 兜底 2.0 |
| `voxturn.en.yaml` | 英文默认 |
| `voxturn.zh.conservative.yaml` | 严苛集/长停顿：0.9 / 0.3 / 0.5 / 兜底 2.5 |
| `voxturn.zh.aggressive.yaml` | 简单集/短停顿：0.6 / 0.2 / 0.2 / 兜底 1.5 |
| `fixed-silence.yaml` | 不开端点模型，固定静音 2.0 秒的对照组 |
| `support.zh.yaml` | W4 售后助手：`general.profile: support`，二次识别建议开启 |
| `support.vllm.yaml` | 同上，再加 `llm.backend: vllm`（需要 vLLM 环境，见 docs/vLLM可行性验证.md） |
| `support.vllm.awq.yaml` | vLLM + 4-bit AWQ + 语义端点模型：vLLM、EOT、GPU 合成同时开（约 8.7GB 显存）；写出全部可配置项，可当完整模板 |
| `companion.yaml` | 陪伴助手：人设、SQLite 记忆库、历史窗口、文本/语音情绪模型 |
| `companion.demo.yaml` | 陪伴演示：vLLM AWQ + 语义端点 + 主动开场 + 附和 + 二次识别 + 语音情绪 |
| `e2e-simplex.zh.yaml` | 路线 2：单工端到端 + VoxTurn（降显存配置，11GB 卡与端点模型同卡） |
| `e2e-duplex.zh.yaml` | 路线 4：纯全双工端到端（EdgeIn-Omni-2B-INT8），不加载 VAD |
| `e2e-duplex-gated.zh.yaml` | 路线 3：全双工端到端 + VAD 输入门控；仅比路线 4 多 `endpoint`/`guard` 门控配置 |
| `compare-cascade.w9.yaml` | W9 对比：路线 1 级联（chat、vLLM AWQ、GPU TTS、VoxTurn、二次识别） |
| `compare-e2e.w9.yaml` | W9 对比：路线 2 端到端；与上一份共用端点/guard/EOT，`entity_hold` 两侧关闭 |
