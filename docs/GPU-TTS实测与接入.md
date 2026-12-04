# GPU 版 TTS：实测与接入

2026-12-04。目标：把 TTS 从 sherpa-onnx CPU 换到 GPU，压掉 W1/W2 里每句
0.4~1.7s 的合成时间。端到端对比见
[端到端延迟分析优化记录](端到端延迟分析优化记录.md) 第 6 节，优化方向见第 7 节。

## 结论

- **能。** 同一份 Kokoro-82M 权重，换官方 torch 实现，2080 Ti 上 3~33 字一句
  **56~109ms**，比 sherpa CPU 快 **7~16 倍**。
- 当前 sherpa-onnx 的 PyPI 包是 CPU-only 构建：`provider="cuda"` 会打印
  `Please compile with -DSHERPA_ONNX_ENABLE_GPU=ON` 并回退 CPU。官方 GPU 版只提供 GitHub
  release 的 396MB C++ tar（CUDA 12.x + cuDNN 9），本机到 GitHub 实测约 11KB/s，不实用。
- 代价：torch 版原始输出每句前后有约 **0.4s 前静音 + 0.7s 后静音**，必须裁掉；
  模型冷启动约 9~11.5s（CUDA 上下文已由 LLM 初始化后约 4s）；和 Qwen3-4B 共驻多占约 0.6GB 显存。
- 仍然是一句合成完才出音频（模型非自回归），句内打断要等 W8 的流式 TTS；
  但单句合成窗口从 sherpa 的 0.5~1.8s 降到 **0.06~0.11s**，打断时的最坏卡顿小很多。
- W2 30 句端点集：判完→出声 1210→**736ms**，说完→出声 1916→**1441ms**，
  TTS 首包 604→**127ms**；截断/误触发/自打断都没有变化。逐段数据见
  [端到端延迟分析优化记录](端到端延迟分析优化记录.md) 第 6.4 节。

## 实测

环境：RTX 2080 Ti 11GB，驱动 550，torch 2.7.1+cu126，kokoro 0.9.4，
`hexgrad/Kokoro-82M`，音色 `zf_xiaoxiao`。对照组 sherpa-onnx 2.0.3（8 线程）。
GPU 5 次、CPU 3 次均值。首包 = 整句合成完的时刻。

| 文本字数 | sherpa CPU | torch CPU | torch GPU | GPU 相对 sherpa |
|---:|---:|---:|---:|---:|
| 3 | 383 ms | 212 ms | **56 ms** | 6.8× |
| 7 | 558 ms | 324 ms | **67 ms** | 8.3× |
| 19 | 1217 ms | 534 ms | **82 ms** | 14.8× |
| 22 | 1193 ms | 685 ms | **89 ms** | 13.4× |
| 31 | 1678 ms | 972 ms | **107 ms** | 15.7× |
| 33 | 1694 ms | 866 ms | **109 ms** | 15.5× |

RTF（按裁剪后音频）：GPU **0.02~0.09**，torch CPU 0.11~0.14，sherpa 0.27~0.44。
即使不用 GPU，torch 版在 CPU 上也比 sherpa 快约 2 倍。

### 静音：必须裁

torch 版原始输出每句带约 **0.39~0.41s 前静音 + 0.69~0.81s 后静音**（实测电平约 -100dB，
是真正的数字静音）。不处理的话，首字实际听到的时间是：

- 不裁剪：**约 0.45~0.52s**，短句几乎和 sherpa 打平；
- 裁剪（-45dB 阈值、20ms 余量，耗时约 0.4ms）：**约 80~130ms**。

`rawpipe/tts.py` 的 `trim_silence()` 做这件事；`KokoroTorchTTS` 在 PCM 转换前调用它。
裁剪后音频长度也和 sherpa 接近：3 字 0.63s vs 0.88s，35 字 5.75s vs 6.38s。

### 和 LLM 共驻

| 状态 | 显存 |
|---|---:|
| Qwen3-4B 单独 | 8.11 GB allocated / 8.13 reserved |
| + Kokoro | 8.68 GB / 8.76 GB |
| 并发峰值 | 8.88 GB reserved（11GB 卡，余约 2.1GB） |

- 22 字句 TTS：LLM 空闲 **98ms**，LLM 正在生成时 **150ms**（+51ms）；
- LLM 首 token：单独 **68.3ms**，并发 TTS 时 **74.2ms**（+6ms）；36 token 总耗时 +2%。

### 中英混排

v1.0 的 legacy G2P 会把 `Python` / `OK` / `AI` 原样留在音素串里，不会转成英文 IPA，
发音可能不对；纯中文回复不受影响。要处理可以换 `Kokoro-82M-v1.1-zh`（音色名会变成
`zf_001` 这类），或额外做英文 G2P。

## 接入

- `rawpipe/tts.py` 新增 `KokoroTorchTTS`，接口和 `SherpaTTS` 一致：
  `sample_rate`、`synthesize()`、`synth_sync()`、`set_speaker()`，以及打断统计用的
  `synthesizing` / `generate_ends`。
- 模型目录 `tts-kokoro-82m-torch/`：`kokoro-v1_0.pth`、`config.json`、`voices/<音色>.pt`。
  下载：`python scripts/download_models.py --only tts-torch`（327MB + 8 个音色）。
- 构造时直接读本地 config / 权重 / 音色，不访问 HuggingFace；CUDA 不可用时自动回退 CPU。
- CLI 全局参数：
  - `--tts-backend auto|sherpa|torch`（默认 auto：有 torch 模型和依赖就用 GPU，否则 sherpa）
  - `--tts-device cuda|cpu|auto`（默认 cuda）
- `run` / `session` / `eval-*` 走 `build_services()`；`check tts` / `make-questions` 也支持
  同样两个参数。`make-endpoint-set` 和 `make-bargein-set` 仍固定用 sherpa 生成，
  避免已有 W2 测试集因为 TTS 换实现而变化。

```bash
python scripts/download_models.py --only tts-torch
python -m rawpipe --tts-backend torch check tts
python -m rawpipe --tts-backend torch run
```

## 已知限制

- 模型冷启动约 9~11.5s（sherpa 3.6s）；CUDA 上下文已由 LLM 初始化后约 4s。
  可以和 LLM/ASR 并行加载，或接受启动慢几秒。
- `kokoro` 依赖 `misaki[en]`，会带上 spacy 等依赖；中文路径实际只需要 misaki.zh、
  pypinyin、jieba、cn2an。
- 非自回归，停止开关只能在整句合成完后生效；单句 0.06~0.11s，实际影响很小。
- 音质还没有经过人耳判断。试听文件可用 `python -m rawpipe --tts-backend torch check tts` 生成。
