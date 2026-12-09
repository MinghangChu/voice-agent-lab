# CosyVoice3-0.5B 本地试跑（保留权重，用于构造测试集）

2026-12-09。中文 TTS 切到 Kokoro v1.1-zh 的同时，用它做了对照。结论：**内容准确率最好，
但实时链路暂不接入**（2080 Ti 上 RTF 0.72~0.99、首块 1.8~3.6s、峰值显存 5.23GB，和 Qwen3-4B 不能共驻）。
权重**保留**在模型目录，后续可以用它离线合成测试集（不要求实时）。

## 目录与来源

| 内容 | 路径 | 说明 |
|---|---|---|
| 权重（5.4GB） | `/root/autodl-tmp/voice-agent-models/tts-cosyvoice3-0.5b` | ModelScope `FunAudioLLM/Fun-CosyVoice3-0.5B-2512`，Apache 2.0 |
| 官方源码 | `/root/autodl-tmp/cosyvoice-src` | `FunAudioLLM/CosyVoice@main`；`third_party/Matcha-TTS` 为 `shivammehta25/Matcha-TTS@main` |
| 依赖 | `/root/cosy-env` | `pip --target` 目录，不是 venv；torch 复用项目 `.venv` 的 2.7.1+cu126 |
| 探针脚本 | `modules/tts/cosy_voice_probe.py` | 6 句试听 + 流式/整句耗时 + 显存 |
| 试听产物 | `modules/tts/out/cosyvoice3/` | `cosy3_full_s*.wav`、`cosy3_stream_s*.wav`、`manifest.json` |

源码 tarball 与 GitHub codeload 官方副本逐字节一致：
`CosyVoice` sha256 `abb2a6247801c1ce943bf69bfef805641ca9e4e702a85a96d8888f18b3118208`，
`Matcha-TTS` sha256 `a596df64d9884b86aa8d2947b60633cfd11c96550d464071622e976928513775`。
运行的是第三方源码，路径和来源记在这里，重跑前先核对。

## 运行

```bash
cd /root/projects/voice-agent-lab
PYTHONPATH=/root/cosy-env:/root/autodl-tmp/cosyvoice-src:/root/autodl-tmp/cosyvoice-src/third_party/Matcha-TTS \
  .venv/bin/python modules/tts/cosy_voice_probe.py
```

- 脚本用仓库自带的 `asset/zero_shot_prompt.wav` 做零样本音色，句子见脚本里的 `TEXTS`。
- `fp16=True`：权重仍是 fp32，计算用 autocast；2080 Ti 不支持 bf16，不要改 bf16。
- 显存：单独运行峰值 **5.23GB**。和 Qwen3-4B（约 8.9GB）同时加载会 OOM，做测试集时先停掉实时链路。
- 文本前端：`wetext` 的 FST 资源要从 ModelScope 另外下，本机没装，脚本用 `text_frontend=False`。
  数字/日期仍能读对（CosyVoice3 自带文本归一化），但英文单词偶有读歪（`OK`→okK、`Python`→拍thon）。

环境是从零搭的，重装时容易踩的几个坑：

- `ruamel.yaml` 必须锁 `0.17.40`；0.19 与 `hyperpyyaml 1.2.3` 不兼容（`Loader` 没有 `max_depth`）。
- `numpy` 用 `1.26.4`、`transformers` 用 `4.51.3`、`conformer`、`diffusers 0.29`、`hydra-core`、
  `lightning 2.2.4`、`matplotlib`、`pyarrow`、`pyworld`、`gdown`、`wget`、`kaldifst` 都是推理路径上的导入；
  `openai-whisper` 的 sdist 在新 setuptools 下构建失败，直接拷 `whisper/` 包进 `cosy-env` 即可。
- `modelscope` 用了占位模块（只在本实验里），因为权重已经在本地，不会触发下载。

## 实测（RTX 2080 Ti，fp16 autocast）

| 句子 | 字数 | 整句耗时 | 音频 | RTF | 流式首块 |
|---|---:|---:|---:|---:|---:|
| 你好，我是一个语音助手，很高兴认识你。 | 19 | 3.58s | 3.88s | 0.92 | 1.77s |
| 今天是2026年12月8日…… | 27 | 5.18s | 5.88s | 0.88 | 3.65s |
| 好的，我已经帮你把会议改到明天下午三点半了。 | 22 | 4.37s | 4.44s | 0.98 | 2.97s |
| 这个方案的风险主要在于成本…… | 30 | 5.64s | 6.12s | 0.92 | 3.35s |
| 你可以直接说 OK，或者用 Python 写一个脚本。 | 27 | 3.87s | 4.20s | 0.92 | 2.77s |
| Sure. I can also switch to English if you prefer. | 49 | 2.61s | 3.56s | 0.73 | 3.07s |

SenseVoice 转写 CER：中文 5 句 0%、0%、5.0%（“三点半”→数字写法）、3.6%（“成本”→“全本”）、
13.6%（`Python` 读歪）；纯英文 0%。作为对照，Kokoro v1.1-zh 同批中文 CER 8.3%~12.7%、
纯英文不支持、混排 27.3%。

## 用途建议

- **适合**：离线构造测试集（同一音色批量合成大量句子）、需要音色克隆或中英混排的评测素材。
  合成速度约为实时的 1~1.4 倍（RTF 0.72~0.99），1000 句、每句 5 秒音频大约需要 1~1.5 小时。
- **不适合**：实时对话链路。首块 1.8~3.6s，且 5.23GB 显存无法和 Qwen3-4B 共驻。
- 若以后换更大的卡，可以再评估流式接入（官方称 150ms，但需要更好的 GPU 和 TensorRT/JIT 运行时）。
