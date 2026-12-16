# 情感 TTS 选型验证

目标：在保留「Qwen3-4B AWQ + VoxTurn + 文本/语音情绪」的 11GB 2080 Ti 演示链路里，
找比 Kokoro 固定音色更有情绪表达力的中文 TTS。这里的门槛是 **能实时共驻** 和 **首包足够快**，
不是单看音质。

## 结论

**暂不接入情感 TTS，保留 Kokoro v1.1-zh。**

本次实测的 `CosyVoice-300M-Instruct` 显存峰值约 2.7GB（reserved 3.06GB，GPU 内存分配口径），
替换 Kokoro（约 0.6GB）后演示链路会超出 11GB 预算；同时流式首包 2.7–3.7 秒、RTF 约 1.0，
即使考虑本次测量时同机 W9 对比任务占用了一部分 GPU 的影响，也达不到首包 <500ms、RTF <0.5 的门槛。
无竞争条件下的同系列 CosyVoice3-0.5B 实测也是 RTF 0.72–0.99、首包 1.8–3.6 秒
（见 [CosyVoice3-0.5B-本地试跑](CosyVoice3-0.5B-本地试跑.md)），验证了这类 LLM 自回归 TTS 在 2080 Ti 上
不具备实时替换 Kokoro 的条件。

情绪指令方面，`CosyVoice-300M-Instruct` 对语速指令有效（同一 15 字句子：慢速 7.35s，快速 3.47s），
但情绪指令用同一套 `emotion2vec` 检查时不稳定：中性/伤心/生气指令大多被判为 `angry`，
开心指令被判为 `neutral`；内容合成也有慢速重复尾句（CER 53.8%）等不稳定情况。

=> 当前硬件预算下不进入正式链路。等换卡（显存 >=16GB 或更强 GPU）或找到更轻的流式情感 TTS 再重新评估。

## 候选筛选

| 候选 | 模型规模 / 权重 | 情绪控制 | 结论 |
|---|---|---|---|
| `iic/CosyVoice-300M-Instruct` | 300M；本次下载所需文件约 2.2GB（`llm.pt` 1.24GB + `flow.pt` 0.40GB + `hift.pt` 0.08GB + `speech_tokenizer_v1.onnx` 0.50GB + `campplus.onnx` 0.03GB） | 内置 7 个音色 + 文本指令（官方 `instruct_list` 含开心/伤心/生气/语速等） | **实测，不接入**（见下） |
| `Fun-CosyVoice3-0.5B-2512` | 仓库 9.75GB；此前实测峰值显存 5.23GB | 指令/参考音频 | 已实测，RTF 0.72–0.99、首包 1.8–3.6s，无法与 Qwen3-4B 共驻 |
| `iic/CosyVoice2-0.5B` | 最小所需权重约 4.0GB（`llm.pt` 2.02GB + `CosyVoice-BlankEN` 0.99GB + `flow.pt` 0.45GB + tokenizer 0.50GB 等） | `inference_instruct2` 需要参考音频 | 权重和预估显存超预算，未实测 |
| `SparkAudio/Spark-TTS-0.5B` | 模型文件约 3.95GB（LLM 2.03GB + BiCodec 0.63GB） | 只有性别/音高/语速控制，没有情感指令 | 功能不匹配，未实测 |
| `SWivid/F5-TTS` | Base 权重约 1.35GB | 零样本参考音频克隆，没有文本情感指令 | 无法按情绪策略直接切换，暂不作为候选 |

## CosyVoice-300M-Instruct 实测

环境：RTX 2080 Ti 11GB，`fp16=True`（autocast），`speaker=中文女`，`text_frontend=False`，
pipeline 复用 `/root/autodl-tmp/cosyvoice-src` 和 `/root/cosy-env`。
试听与完整数据：`modules/tts/out/expressive_tts/cosyvoice300m-instruct/`（`index.html`、`manifest.json`、18 个 WAV）。
探针脚本：`modules/tts/expressive_tts_probe.py`、`modules/tts/expressive_tts_eval.py`。

> 测量说明：本次运行期间同机另一个 W9 对比任务占用了约 8.8GiB GPU，时序结果受 GPU 争用影响，
> 是偏保守的值；显存（PyTorch 分配）和音频内容/情绪评估不受该争用影响的结论仍成立。

### 资源与延迟

| 项 | 结果 |
|---|---|
| 加载耗时 | 10.3–10.6s |
| 采样率 | 22050Hz（与现有链路的 24kHz 不同，接入需重采样） |
| 加载后 PyTorch 显存 | 1.75GB（预热后 1.87GB） |
| 峰值显存 | allocated 2.69GB / reserved 3.06GB |
| 非流式（整句）总计 | 2.39–6.19s / 句；RTF 0.84–1.19 |
| 流式首块 | 2.71–3.68s / 句；RTF 1.06–1.37 |
| Kokoro v1.1-zh 对照 | 整句 110–125ms / 句；RTF 0.022–0.033；显存约 0.6GB（`modules/tts/out/kokoro-v11/manifest.json`） |

流式模式下还有内容不稳定：18 条里 3 条 CER > 10%（开心流式 CER 292% 出现重复、快速流式 CER 162%、
方案句流式 CER 71%），非流式内容 3 句 CER 为 0%、5%、0%。

### 情绪/语速指令效果

同一句「今天天气不错，我们出去走走吧。」换官方 `instruct_list` 里的情绪指令，用项目同款
`emotion2vec-plus-base` 检查合成音频（非流式）：

| 指令 | 音频时长 | SenseVoice CER | emotion2vec 结果 |
|---|---:|---:|---|
| 平静 | 2.55s | 0% | angry 1.00 |
| 非常开心 | 3.03s | 0% | neutral 0.67 / happy 0.33 |
| 非常伤心 | 4.44s | 15.4%（句首多出语气词） | angry 1.00 |
| 非常生气 | 2.14s | 0% | angry 1.00 |

同一句 15 字「别担心，慢慢来，我会一直陪着你。」：慢速指令 7.35s、快速指令 3.47s、快速 CER 0%，
但慢速合成重复了尾句「我会一直陪着你。」（CER 53.8%）。语速可控，情绪音色控制不稳定。

### 共驻与工程代价

- 11GB 卡实际可用约 10.75GiB。当前 demo 配置约 9.3GB（含 Kokoro 约 0.6GB）；
  把 Kokoro 换成该模型净增约 2.1–2.5GB，合计超过 11GB；即使把 vLLM 的
  `gpu_memory_utilization` 从 0.6 下调，也会压缩 LLM KV 缓存且余量很小。
- 输出 22050Hz，和现有 24kHz 下行/浏览器 `AudioContext({sampleRate: 24000})` 不一致，需要重采样
  或改网页采样率；项目现有 `rawpipe/audio/format.py` 的多相 FIR 重采样不适合 22050↔24000
  这种大互质比例（上采样 160–320 倍，卷积过慢），接入需要换更合适的重采样实现。
- 运行环境依赖 `/root/cosy-env` 和外部 `cosyvoice-src`；项目 `.venv` 的 setuptools 84 已移除
  `pkg_resources`，本次临时用 setuptools 80.9.0 的 `pkg_resources` 才跑通推理。

## 复现

```bash
# 权重已下载到 /root/autodl-tmp/voice-agent-models/tts-cosyvoice-300m-instruct/
PYTHONPATH=/tmp/cosy_pkgres:/root/cosy-env:/root/autodl-tmp/cosyvoice-src:/root/autodl-tmp/cosyvoice-src/third_party/Matcha-TTS \
  .venv/bin/python modules/tts/expressive_tts_probe.py
.venv/bin/python modules/tts/expressive_tts_eval.py modules/tts/out/expressive_tts/cosyvoice300m-instruct
```

`/tmp/cosy_pkgres` 是 setuptools 80.9.0 wheel 解压目录，仅用于补回 `pkg_resources`。
试听页面：`modules/tts/out/expressive_tts/cosyvoice300m-instruct/index.html`。
