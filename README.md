# voice-agent-lab

English | [简体中文](README.zh-CN.md)

A real-time voice assistant built on plain asyncio, without a voice framework. Every stage of the pipeline is timestamped, and all models run locally: no cloud API and no keys.

The project is for personal learning and research. Several of the models carry non-commercial licenses; the notes for each component list them.

## What it does

- **Cascaded pipeline (route 1, default)**: capture → streaming ASR → LLM → streaming TTS → playback, with user speech detected and the reply cancelled at any point.
- **Endpointing and barge-in**: a four-state session machine decides when the user has finished a turn, and stops a reply that is playing when the user speaks again. Optional add-ons are a semantic endpoint model and a second, offline recognition pass.
- **Three assistant profiles**: general chat, a customer-support agent with tool calls and knowledge-base retrieval, and a companion with a persona, long-term memory and emotion-aware replies.
- **Half-duplex end-to-end speech model (route 2)**: MiniCPM-o 4.5 produces the reply audio directly, behind the same endpointing and barge-in layer.
- **Browser client**: the microphone and speakers are in the browser, connected to the server over WebSocket.
- **Chinese and English**.

## Requirements

- Python 3.10 on Linux.
- A CUDA GPU for the real models. The LLM is loaded on the GPU; everything here was measured on an RTX 2080 Ti with 11 GB.
- The `metrics` package from the separate `voice-agent-evals` repository. Every `rawpipe` command imports it, and that repository is not public yet, so the commands below do not run without access to it.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e <path to voice-agent-evals>          # internal dependency, see Requirements

export RAWPIPE_MODELS_DIR=/path/to/models          # otherwise the default in rawpipe/services/factory.py is used
python scripts/download_models.py --only asr --only llm --only vad --only tts-torch-v11-zh --only tts
```

Downloads go through hf-mirror.com and ModelScope. Each `--only` group is one component; the full list is in `scripts/download_models.py`.

```bash
python -m rawpipe make-endpoint-set                 # synthesizes 30 test utterances into data/endpoint/
python -m rawpipe session data/endpoint/e01.wav     # one WAV file through the full pipeline
python -m rawpipe serve                            # talk from a browser, see Browser conversation
```

`session` also accepts your own recording: any WAV file, 16-bit or 32-bit float, at any sample rate.

To check the pipeline without downloading models, use fake services and the energy VAD:

```bash
python -m rawpipe session data/endpoint/e01.wav --fake --vad energy
python -m rawpipe serve --fake                     # serves the web page without loading models
```

### Commands

`python -m rawpipe --help` lists every command and its arguments. The main groups:

| Group | Commands | Purpose |
|---|---|---|
| Run | `session`, `replay`, `serve` | One WAV file, a batch of WAV files, or a browser session |
| Check | `check <module>` | Measure one module on its own: `asr`, `llm`, `tts`, `vad` |
| Test sets | `make-endpoint-set`, `make-bargein-set`, `make-questions` | Synthesize the audio that the checks and evaluations use |
| Evaluate | `eval-endpoint`, `eval-bargein`, `eval-echo`, `eval-sweep`, `eval-asr`, `eval-tools`, `eval-rag`, `eval-companion`, `eval-emotion` | Offline evaluations, one command per test set |
| Memory | `memory` | List, forget, clear and re-index the companion's long-term memory |

Development checks, which use fake services and need no models:

```bash
python -m pytest -q
python -m ruff check rawpipe tests
python -m mypy
```

## Architecture

```
capture ──► [uplink queue] ──► VAD ──► endpointing ──► STT ──► [event queue] ──► state machine ──► LLM ──► sentence splitter ──► TTS ──► [downlink queue] ──► playback
(continuous for the whole session)                            ▲                                                                        │
                                                              └────────── user speaks: set flag, cancel reply and playback, clear queues ───┘
```

Uplink audio is 16 kHz, 16-bit, mono, in 32 ms frames. Downlink audio is 24 kHz, 16-bit, mono, in 20 ms frames.

The four states are listening, user speaking, thinking and assistant speaking. When the user starts speaking while the assistant is thinking or speaking, the reply and the playback are cancelled and the audio still queued is dropped. The states, transitions and guard parameters are described in [docs/W2-打断状态机说明.md](docs/W2-打断状态机说明.md).

### Routes

| | Route 1, `--route cascade` | Route 2, `--route e2e-simplex` | Route 3, `--route e2e-duplex-gated` | Route 4, `--route e2e-duplex` |
|---|---|---|---|---|
| Turn boundary | External: VAD, optionally the semantic endpoint model | Same as route 1 | Full-duplex model decides; VAD only gates input during playback and its tail | Full-duplex model decides; no VAD in the decision path |
| Understanding, reply and speech | Streaming ASR → LLM → TTS | MiniCPM-o 4.5 half-duplex end-to-end model, served by `llama-omni-server` | EdgeIn-Omni-2B-INT8 full-duplex end-to-end | Same as route 3 |
| Barge-in | Controlled by the session layer | Same as route 1 | Model `playback.stop_requested`; input gate protects against echo/self-interrupt | Model `playback.stop_requested`; device AEC only |
| Profiles | `chat`, `support`, `companion` | `chat` | `chat` | `chat` |
| Languages | Chinese, English | Chinese | Chinese | Chinese |

Routes 1 and 2 share `rawpipe/dialog/session.py`; routes 3 and 4 share `rawpipe/dialog/duplex_session.py`. Engine differences live under `rawpipe/dialog/` and `rawpipe/services/`.

### Profiles

| Profile | Behavior |
|---|---|
| `chat` (default) | General voice conversation |
| `support`, `--profile support` | After-sales agent for a fictional robot-vacuum brand. The LLM can call three tools: look up an order, create a ticket and hand over to a human. Knowledge questions retrieve one entry from a local knowledge base before the reply is generated. While a tool runs, the assistant says a short holding phrase. |
| `companion`, `--profile companion` | A fixed persona from `configs/personas/`, long-term memory in SQLite that is retrieved for every turn and updated after each session, and replies whose empathy and speaking rate follow the user's emotion. |

## Models

| Component | Model | Size | Needed for | Download group |
|---|---|---|---|---|
| Streaming ASR | sherpa-onnx streaming Zipformer, int8, Chinese or English, CPU | 167 MB (zh), 74 MB (en) | Always | `asr`, `asr-en` |
| LLM | Qwen3-4B-Instruct-2507, fp16, GPU. Also runs through vLLM, including a 4-bit AWQ build | 8.06 GB | Always | `llm` |
| TTS | Kokoro-82M at 24 kHz. Two backends: sherpa-onnx on CPU, or the official PyTorch implementation on GPU. `--tts-backend auto` picks the GPU backend when its weights are present | | Always | `tts`, `tts-torch-v11-zh`, `tts-torch`, `tts-en-voices` |
| VAD | Silero VAD, ONNX, CPU, frame by frame | 2.2 MB | Always | `vad` |
| Semantic endpoint model | VoxTurn v1: Qwen3-ASR-0.6B with a LoRA adapter, about 1.55 GB of GPU memory. CC BY-NC 4.0 | | `--eot-model voxturn` | See [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md) |
| Second-pass ASR | SenseVoice int8 (Chinese, English, Japanese, Korean, Cantonese) or Paraformer int8 (Chinese), offline, CPU | 239 MB, 223 MB | `--asr-2pass sensevoice` or `paraformer` | `asr-2pass-sensevoice`, `asr-2pass-paraformer` |
| Text embeddings | bge-small-zh-v1.5, CPU. Shared by the knowledge base and the long-term memory | 95 MB | `support` and `companion` | `kb-embedding` |
| Text emotion | `emotion-zh-bert` (BERT-base) or `emotion-zh-deberta` (mDeBERTa-v3-base) | 409 MB, 1.1 GB | `companion`, unless `--emotion-model none` | `emotion-zh-bert`, `emotion-zh-deberta` |
| Speech emotion | emotion2vec-plus-base, 93M parameters, about 0.38 GB of GPU memory | 1.12 GB | `companion`, unless `--speech-emotion-model none` | `emotion2vec-base` |

## Configuration

Most command-line options can also be written in a YAML file, loaded with `--config` or the `RAWPIPE_CONFIG` environment variable. An explicit command-line option overrides the file, and the file overrides the defaults in `rawpipe/core/config.py`.

```bash
python -m rawpipe --config configs/voxturn.zh.yaml eval-endpoint
```

The field reference and the ready-made configuration files are listed in [configs/README.md](configs/README.md).

## Optional features

### Semantic endpoint model

`--eot-model voxturn` asks a model whether the user has finished, instead of waiting for a fixed silence timeout. Off by default. How it works, measurements, threshold selection and licensing are in [docs/W11-语义端点接入.md](docs/W11-语义端点接入.md). The reason the default timeout is 2.0 seconds, and the rule that extends it at the end of a sentence that looks like a number, e-mail or address, are in [docs/W10-端点阈值与实体保护.md](docs/W10-端点阈值与实体保护.md).

### Second-pass recognition

`--asr-2pass sensevoice` or `--asr-2pass paraformer` re-recognizes the whole utterance with an offline model once the turn has ended, and uses that text for the reply. It costs about 100–150 ms per turn. On real recordings it lowers the English word error rate from 39.3% to 14.0% and the Chinese character error rate from 11.5% to 7.2%. Model comparison, latency distribution and the dataset format for `eval-asr` are in [docs/2-pass二次识别.md](docs/2-pass二次识别.md).

### English mode

`--lang en` switches the conversation to English. It is a global option and goes before the subcommand.

```bash
python scripts/download_models.py --only asr-en --only tts-torch --only tts-en-voices
python -m rawpipe --lang en session recording.wav --echo-db off
python -m rawpipe --lang en serve
```

Compared with the Chinese default:

- ASR uses the English streaming Zipformer.
- TTS uses Kokoro v1.0 English voices: `af_heart` by default, with `am_adam` and `bf_emma` as alternatives. English works only with the PyTorch backend.
- The system prompt and the sentence splitter count words instead of characters. The first sentence is cut at 16 words.
- English synthesis needs the spaCy model `en-core-web-sm`, which is not on PyPI. `requirements.txt` says how to install it. Without it, English synthesis hangs on the first run.
- `check asr`, `check tts` and the endpoint and barge-in test sets are still Chinese.

### GPU TTS

`--tts-backend torch` runs Kokoro on the GPU: 56–109 ms per sentence on an RTX 2080 Ti, against 383–1694 ms with sherpa-onnx on the CPU. `--tts-backend auto`, the default, uses it when the weights have been downloaded. `--tts-device` selects the device.

```bash
python scripts/download_models.py --only tts-torch-v11-zh   # 100 Chinese voices, default voice zf_001
python -m rawpipe check tts                                 # writes a sample for every voice
python -m rawpipe --speaker zm_010 session data/endpoint/e01.wav
```

Voice samples are archived in [`docs/tts-voices/v1_1_zh/`](docs/tts-voices/v1_1_zh/index.html); open `index.html` in a browser. Measurements and the comparison with CosyVoice3 are in [docs/GPU-TTS实测与接入.md](docs/GPU-TTS实测与接入.md) and [docs/CosyVoice3-0.5B-本地试跑.md](docs/CosyVoice3-0.5B-本地试跑.md).

### Customer-support agent

```bash
python scripts/download_models.py --only kb-embedding
python -m rawpipe --profile support session recording.wav --asr-2pass sensevoice
python -m rawpipe --profile support serve --asr-2pass sensevoice
python -m rawpipe eval-tools
python -m rawpipe eval-rag
```

Tool arguments are validated against a schema, and an argument such as an order number must appear in what the user said, so the model cannot invent one. A tool call that fails validation is not executed; the error goes back to the model, which then asks the user.

The support profile works best with `--asr-2pass sensevoice`. Streaming recognition reads order numbers as Chinese numerals, and the second pass normalizes them to digits.

Design decisions, evaluation results and known issues are in [docs/工具调用与知识库.md](docs/工具调用与知识库.md).

### vLLM backend

`--llm-backend vllm` runs the LLM in a separate vLLM environment, reached through a pipe rather than an HTTP server. Set `RAWPIPE_VLLM_PYTHON` to the Python of that environment.

```bash
export RAWPIPE_VLLM_PYTHON=/path/to/vllm-env/bin/python
python -m rawpipe --config configs/support.vllm.awq.yaml serve
```

The AWQ configuration runs vLLM, the semantic endpoint model and GPU TTS together in about 8.7 GB of GPU memory. Installation, benchmarks and measurements are in [docs/vLLM可行性验证.md](docs/vLLM可行性验证.md).

### Companion assistant

```bash
python scripts/download_models.py --only emotion-zh-bert
python scripts/download_models.py --only emotion2vec-base
python -m rawpipe --profile companion session recording1.wav --user demo
python -m rawpipe --profile companion --config configs/companion.yaml serve
python -m rawpipe memory --user demo list
python -m rawpipe memory --user demo forget <id>
python -m rawpipe memory --user demo clear --yes
python -m rawpipe memory reindex
python -m rawpipe eval-companion --set data/companion
python -m rawpipe eval-emotion --set data/emotion
```

- The same `--user` shares memory across sessions; different users are isolated. The browser page keeps the user id in local storage.
- `configs/companion.demo.yaml` turns on an opening line from the assistant and short backchannels while the user speaks.
- Run `memory reindex` after changing the embedding model.
- With `--fake`, memory lives in memory only and nothing is extracted after the session.

Personas, memory and their limits: [docs/陪伴助手-身份与记忆.md](docs/陪伴助手-身份与记忆.md). Emotion classification and empathy strategies: [docs/陪伴助手-情绪与共情.md](docs/陪伴助手-情绪与共情.md). Demo walkthrough: [docs/演示脚本.md](docs/演示脚本.md).

### Route 2: half-duplex end-to-end

```bash
python -m rawpipe --config configs/e2e-simplex.zh.yaml session data/endpoint/e01.wav --echo-db off
python -m rawpipe --config configs/e2e-simplex.zh.yaml serve
```

The first release supports the `chat` profile and Chinese only. How to obtain and start `llama-omni-server`, memory measurements and limits are in [docs/路线2-单工端到端接入.md](docs/路线2-单工端到端接入.md).

### Routes 3 and 4: full-duplex end-to-end

```bash
python -m rawpipe --config configs/e2e-duplex.zh.yaml replay data/questions/q1.wav --out runs/duplex
python -m rawpipe --config configs/e2e-duplex-gated.zh.yaml replay data/questions/q1.wav --out runs/duplex-gated
python -m rawpipe --config configs/e2e-duplex.zh.yaml serve
```

Route 4 (`e2e-duplex`) streams continuous audio to EdgeIn-Omni-2B-INT8; route 3 (`e2e-duplex-gated`) adds playback-time VAD input gating only. First release supports `chat`, Chinese, audio-only. Runtime setup, weights and limits are in [docs/路线3-4-EdgeIn基线接入方案.md](docs/路线3-4-EdgeIn基线接入方案.md).

### Browser conversation

The server listens on `127.0.0.1:8000` and serves a web page that captures the microphone and plays the reply. Reach it from another computer through an SSH tunnel. Setup, options and troubleshooting are in [docs/服务启动与配置.md](docs/服务启动与配置.md).

## Traces

Every session writes a directory with:

- `trace.jsonl`: one line per turn, with the timestamps of every stage.
- `session.json`: start and end time, how the session ended, the configuration and the code version.
- `mic.wav`: the audio the server received.
- `reply.wav`: the reply audio that was actually played.

Browser sessions add two timestamps per turn, `net_first_recv` and `play_begin`. The events are defined in `rawpipe/core/tracing.py`, on top of `TraceEvent` from the `metrics` package, which the evaluation repository uses to compute the metrics.

## Results

Measured on scripted audio with an RTX 2080 Ti. The machine has no sound card, so playback was simulated at real-time speed.

| Test | Result |
|---|---|
| Turns cut off before the user finished, 30 synthesized utterances, 11 with a mid-sentence pause | 0 / 30 |
| Endpoints declared during silence, 43 silent intervals | 0 / 43 |
| Barge-in: the user interrupts 0.3–4.0 s after the reply starts | 10 / 10, playback stopped within 203–315 ms |
| Self-interruption from echoed playback, echo at −30 dB | 0 times; at −18 dB the assistant interrupts itself |
| Latency from the endpoint decision to the first sound of the reply | 736 ms with GPU TTS, 1210 ms with sherpa-onnx on the CPU |
| Latency from the end of user speech to the first sound of the reply | 1441 ms with GPU TTS, 1916 ms with sherpa-onnx on the CPU |
| Tool calls, 23 cases | 23 / 23 correct |
| Knowledge questions, 20 questions | Retrieval found the right entry in 20 / 20; 0 / 20 answers missed the point |

The second line of latency includes the endpoint wait, which is 2.0 seconds by default. The measurements, the test sets and the known issues are in the documents listed below.

## Repository layout

```
rawpipe/      The pipeline
  core/       Configuration, model directory names, tracing
  audio/      Audio format, input and output, simulated echo microphone
  endpointing/  VAD, endpoint detector, semantic endpoint model
  services/   Model adapters: ASR, LLM, TTS, VAD, embeddings, emotion, and the end-to-end engine
  dialog/     Session state machine, turn engines, prompts, tools, knowledge base
  companion/  Persona, long-term memory, empathy
  evals/      Offline evaluations and metrics
  cli/        Command-line entry point
  server/     WebSocket server and the web page
configs/      YAML configuration files and personas
scripts/      Model download, vLLM worker, ASR manifest helper
modules/      Standalone experiments on end-to-end speech models, kept out of the pipeline
data/         Evaluation sets. The generated test sets and the memory database are not tracked
docs/         Design notes, measurements and how-to guides for each topic
tests/        Unit tests, run with fake services
runs/         Traces and reply audio of each run, not tracked
```

## Documents

All documents are in Chinese.

**Pipeline and session**

- [W1-实施步骤](docs/W1-实施步骤.md), [W1-问题与解决方案](docs/W1-问题与解决方案.md): the first end-to-end pipeline, the problems met and their solutions.
- [端到端延迟分析优化记录](docs/端到端延迟分析优化记录.md): latency broken down by stage, and the effect of the optimizations.
- [W2-实施步骤](docs/W2-实施步骤.md), [W2-打断状态机说明](docs/W2-打断状态机说明.md), [W2-问题与解决方案](docs/W2-问题与解决方案.md): continuous sessions, the state machine and barge-in.
- [W10-端点阈值与实体保护](docs/W10-端点阈值与实体保护.md): the endpoint timeout and the protection of numbers, e-mail addresses and similar items at the end of a sentence.
- [W11-语义端点接入](docs/W11-语义端点接入.md), [2-pass二次识别](docs/2-pass二次识别.md): the optional endpoint model and second-pass recognition.
- [GPU-TTS实测与接入](docs/GPU-TTS实测与接入.md), [CosyVoice3-0.5B-本地试跑](docs/CosyVoice3-0.5B-本地试跑.md): GPU speech synthesis.
- [情感TTS选型](docs/情感TTS选型.md): expressive TTS model selection; not adopted on the 2080 Ti.

**Assistants**

- [W4-实施步骤](docs/W4-实施步骤.md), [工具调用与知识库](docs/工具调用与知识库.md): the customer-support agent.
- [vLLM可行性验证](docs/vLLM可行性验证.md): the vLLM backend.
- [陪伴助手-身份与记忆](docs/陪伴助手-身份与记忆.md), [陪伴助手-情绪与共情](docs/陪伴助手-情绪与共情.md): the companion's persona, memory and emotion handling.
- [陪伴助手-开发归档](docs/陪伴助手-开发归档.md): chronological record of the companion slices, decisions, problems and verification.
- [演示脚本](docs/演示脚本.md): a walkthrough of the companion demo.
- [真机抽测记录](docs/真机抽测记录.md): results from tests with a real microphone and speakers.

**End-to-end speech models**

- [W5-实施步骤](docs/W5-实施步骤.md), [W5-audio-tokenizer笔记](docs/W5-audio-tokenizer笔记.md), [W5-复现实验记录](docs/W5-复现实验记录.md): audio tokenizers.
- [W6-实施步骤](docs/W6-实施步骤.md), [W6-模型选型对比](docs/W6-模型选型对比.md): comparison of end-to-end speech models.
- [W7-实施步骤](docs/W7-实施步骤.md), [W7-端到端模型实测记录](docs/W7-端到端模型实测记录.md), [modules/SpeechLLM](modules/SpeechLLM/README.md): running the end-to-end models locally.
- [路线2-单工端到端接入](docs/路线2-单工端到端接入.md): route 2 in the session layer.
- [W9-实施步骤](docs/W9-实施步骤.md), [W9-级联vs端到端对比](docs/W9-级联vs端到端对比.md): the plan and the report of a comparison between route 1 and route 2 on the same test set.
- [全双工端到端模型调研](docs/全双工端到端模型调研.md): full-duplex end-to-end models that can run on the current 2080 Ti 11GB for routes 3 and 4.
- [路线3-4-EdgeIn基线接入方案](docs/路线3-4-EdgeIn基线接入方案.md): integration design for the EdgeIn-Omni-2B-INT8 baseline of routes 3 and 4.
- [Routes 3/4 full-duplex baseline evaluation](docs/路线3-4-全双工基线评测.md): W9 results for EdgeIn-Omni-2B-INT8 on routes 3 and 4.

**Project and code**

- [服务启动与配置](docs/服务启动与配置.md): the browser conversation service.
- [代码结构优化](docs/代码结构优化.md): the restructuring of the code.
- [W3-实施步骤](docs/W3-实施步骤.md): notes on Pipecat. This step was skipped, and the work continued on `rawpipe/`.
