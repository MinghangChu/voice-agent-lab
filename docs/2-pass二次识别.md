# 二次识别（2-pass）

写于 2026-12-08。

**默认关闭。** 不给 `--asr-2pass` 时行为与之前完全相同：流式识别出什么就回复什么。

## 背景与结论

原来的链路只有一个流式 Zipformer：边说边出 partial，判说完时 `finish()` 的结果直接交给 LLM。
流式模型为了低延迟只看有限的右上下文，真人录音上的错误率不低。

2-pass 的做法：partial 仍然由流式模型出（实时字幕、实体保护要用）；判说完后，把这一句的完整音频
交给一个离线模型再识别一遍，用第二遍的文本去回复。

| 数据 | 条数 / 时长 | 第一遍（流式） | 第二遍（SenseVoice） |
|---|---|---|---|
| 英语真人，CANDOR 停顿子集（词错误率） | 216 条 / 43 分钟，中位 10 秒 | 39.3% | **14.0%** |
| 英语真人，ICC backchannel（词错误率） | 55 条 / 30 分钟，中位 29 秒 | 29.0% | **9.1%** |
| 中文真人，FLEURS cmn_hans_cn（字错误率） | 400 条 / 77 分钟，中位 11 秒 | 11.5% | **7.2%**（Paraformer 8.0%） |
| 中文合成音（字错误率） | 35 条 | 5.6% | 4.9%（Paraformer 4.4%） |

结论：

1. **收益取决于流式模型本身还有多少提升空间。** 英语流式模型是 2023 年的，真人对话上词错误率
   39.3%，离线模型能修到 14.0%（少 25 个百分点）。中文流式模型是 2025 年的，本来就强，
   真人朗读上 11.5% 修到 7.2%（少 4 个百分点）。英语这边看起来差距大，有一部分原因是
   CANDOR 是带口癖、起停的即兴对话，FLEURS 是朗读，后者对两个模型都更容易。
2. **合成音上收益很小。** 合成音干净、韵律规整，流式模型本来就发挥得好，35 条的 5.6% 里剩下的错误
   两个离线模型也修不动（「全双工」这类同音词）。所以不要拿合成音的数据去判断 2-pass 值不值。
3. **代价是判说完后多一次推理，本机 CPU 4 线程约 90–150ms**（10 秒以内的一句话）。partial、端点判断、
   实体保护都不受影响。

## 接入方式

```
VAD ──► 端点检测 ──► 流式 STT（partial，边说边出）──┐
                    │                                ├── 判说完 ──► 离线 STT（第二遍）──► LLM
                    └─ 整句音频（句尾静音最多留 0.3 秒）─┘
```

细节：

- **只替换文本，不参与端点判断。** 第二遍发生在 `utterance_end` 之后；说没说完仍然由 VAD / 语义端点模型决定。
  句尾实体保护（W10）看的还是流式的 partial——它必须在判说完之前起作用。
- **流式结果为空时不跑第二遍。** 实测离线模型会把纯静音凭空认成「没。」「我。」，噪声也认成「我。」。
  以流式结果非空为门槛，静音和噪声就不会凭空触发回复。
- **第二遍返回空时保留流式结果**，trace 里记 `asr_2pass_note`。
- **句尾静音最多留 0.3 秒。** `min_silence` 默认 2 秒，全喂进去既慢、合成音上还会让 SenseVoice 补出
  「耶」「影」这样的字；但裁得太干净也不好。FLEURS 真人数据（200 条）上：整段 7.12%、留 300ms 7.48%、
  只留 64ms 8.95%、首尾都裁 9.31%。所以只裁掉超过 0.3 秒的那部分，句首不动（`_utterance_start`
  已经保证从头几个有声帧开始）。
- **第二遍在状态机里跑，不在 `_listen` 里。** 等它的这 100ms 里 VAD 照常处理音频、新开口的 `speech_start`
  只是排在事件队列里，不会丢帧；代价是「续说」的合并处理最多晚 100ms。

代码位置：

| 文件 | 内容 |
|---|---|
| `rawpipe/services/stt.py` | `SherpaOfflineSTT`：SenseVoice / Paraformer 的离线封装，`recognize(pcm)` |
| `rawpipe/dialog/session.py` | `_listen` 攒整句音频（`utt_full`）；`run_session` 在 `utterance_end` 时跑第二遍 |
| `rawpipe/cli/main.py` | `--asr-2pass` / `--asr-2pass-threads` / `--asr-2pass-itn`，`build_stt2()` |
| `rawpipe/core/config.py` | YAML 的 `asr` 段（`two_pass` / `threads` / `itn`） |
| `rawpipe/cli/checks.py` | `cer()` / `wer()`；`check asr --asr-2pass`：同一段音频跑两遍，打印字错误率对比 |
| `rawpipe/evals/asr.py` | `eval_asr_set()`：数据集批量评测（CER/WER、两遍对比、结果落盘） |
| `rawpipe/cli/main.py` | `eval-asr` 命令 |
| `scripts/make_asr_manifest.py` | 从 Full-Duplex-Bench 子集生成评测清单 |
| `rawpipe/server/websocket.py` | 把 `two_pass` 传给会话（浏览器对话） |
| `tests/test_session.py`、`tests/test_server.py` | 替换文本、静音不跑第二遍、第二遍为空保留流式、网页收到第二遍文本 |

## 模型与下载

| 名称 | 目录 | 大小 | 语言 | 备注 |
|---|---|---|---|---|
| `sensevoice` | `asr-sensevoice-int8` | 239MB | 中英日韩粤 | 自动加标点；支持 ITN；默认选它 |
| `paraformer` | `asr-paraformer-zh-int8` | 223MB | 中文 | 更快一点，中文合成音上略好；没有英语模型 |

两个模型都是 sherpa-onnx 导出的 int8 ONNX，CPU 推理，不占显存，不和 LLM / TTS 抢 GPU。

```bash
python scripts/download_models.py --only asr-2pass-sensevoice
python scripts/download_models.py --only asr-2pass-paraformer
```

- 都来自 FunASR 系列；下载目录里的 `LICENSE` 指回 FunASR 的许可说明（MIT），商用前请再核对模型页。
- 英语（`--lang en`）只能用 `sensevoice`，代码会对 `paraformer` 直接报错。

## 本机实测

RTX 2080 Ti + CPU（12 核），`sherpa_onnx 2.0.3`，离线模型 4 线程。

### 中文合成音（`check asr` 的 5 段提问 + 端点集 30 句，共 35 条）

| 模型 | 字错误率（均值） | 单句耗时（均值 / P95） |
|---|---|---|
| 流式 Zipformer | 5.6% | 按帧增量解码，不是一次调用 |
| SenseVoice（4 线程，ITN 开） | 4.9% | 119ms / 170ms |
| Paraformer（4 线程） | **4.4%** | **94ms / 140ms** |

ITN 开关对中文影响很小（35 条上 4.9% 对 4.7%，差异在噪声范围内），默认开是为了数字更好读。
注意 `check asr` 喂的是整个文件（含首尾静音），会话里只喂这一句话，所以会话里的耗时比这张表略低。

### 真人英语（CANDOR / ICC）

输入是整段真人说话（含句中停顿），第一遍和第二遍都喂整段，测的是模型本身的差距：

| 子集 | 流式词错误率 | 离线词错误率 | 流式耗时 / P95 | 离线耗时 / P95 |
|---|---|---|---|---|
| CANDOR 停顿 216 条（中位 10 秒） | 39.3% | **14.0%** | 1005ms / 1687ms | 432ms / 778ms |
| ICC backchannel 55 条（中位 29 秒） | 29.0% | **9.1%** | 2679ms / 4541ms | 1379ms / 2822ms |

两遍都把整段喂进去，「离线耗时」包含了解码整段的时间；会话里只解码一句话，见下面的会话实测。
`language=auto` 与 `language=en` 的结果几乎一样（14.3% / 8.9%），代码里按 `--lang` 固定传 zh / en。

### 真人中文（FLEURS cmn_hans_cn test，前 400 条）

400 条朗读，76.5 分钟，中位 10.7 秒，最长 25.7 秒。第一遍喂整段，第二遍分别测整段和裁剪后的音频：

| 模型 | 字错误率 均值 / 中位 | 单句耗时 均值 / P95 |
|---|---|---|
| 流式 Zipformer（整段） | 11.5% / 7.9% | 1562ms / 2658ms |
| SenseVoice，ITN 开（整段） | **7.2% / 3.4%** | 422ms / 769ms |
| SenseVoice，ITN 关（整段） | 8.5% / 4.3% | 391ms / 642ms |
| SenseVoice，ITN 开（去首尾静音） | 9.6% / 6.2% | 289ms / 513ms |
| Paraformer（整段） | **8.0% / 3.9%** | 296ms / 477ms |
| Paraformer（去首尾静音） | 9.9% / 6.5% | 211ms / 362ms |

两点值得记下来：

1. **裁剪反而变差。** 用能量（−45dBFS）去掉首尾静音后，两个模型的字错误率都涨了约 2 个百分点。
   朗读样本的开头、结尾常有很轻的音，能量门槛会把它们切掉。会话里的策略改成只裁超过 0.3 秒的
   句尾静音，句首不动（见上一节的说明，200 条上复测 7.48%）。
2. **流式模型在真人中文上主要错在低频字和同音词**，离线模型能把「并不是」「暗物质」这类修回来，
   但对专有名词仍然无能为力。英语那边的差距大得多，是因为英语流式模型本身弱（见上一节）。

`check asr` 的 5 段中文合成音上，第二遍对整段文件反而略差（10.3% → 12.9%），原因就是上面第 1 点：
整段文件里有较长首尾静音，而会话里喂的是 VAD 截出来的一句话。看线上效果请用 `session` 或 `eval-*`。

### 会话实测

`python -m rawpipe session data/endpoint/e01.wav --asr-2pass sensevoice --min-silence 0.7`（真模型）：

| 项 | 数值 |
|---|---|
| 流式结果 | `你好请用一句话借绍一下你自己` |
| 第二遍结果 | `你好，请用一句话介绍一下你自己。` |
| 第二遍耗时（`asr_2pass_ms`） | 137ms |
| 「ASR最终」一列（判说完 → 可以交给 LLM） | 215ms |

### 复现

上面的数字都来自 `eval-asr`，数据集目录下放一个 `manifest.json`（每项 `file` + `text`，`file` 相对数据集目录）：

```bash
# 中文真人（FLEURS）
python -m rawpipe eval-asr \
    --set /root/autodl-tmp/voice-agent-evals/modules/asr/fleurs_cmn_hans_cn \
    --asr-2pass sensevoice --errors 20

# 英语真人（CANDOR）：先从前述子集生成清单
python scripts/make_asr_manifest.py $EVALS/fdb/v1_0/candor_pause_handling
python -m rawpipe --lang en eval-asr \
    --set $EVALS/fdb/v1_0/candor_pause_handling --asr-2pass sensevoice
```

`eval-asr` 把整段音频同时喂给两边，不跑 VAD；`--limit` 可以只跑前 N 条，`--errors N` 打印错误最多的 N 条。
结果（含每条的参考和识别文本）写在 `runs/asr/<时间戳>/result.json`。中文算 CER，英语算 WER；
WER 是小写、去标点、按空白切词后算编辑距离（`rawpipe/cli/checks.py`），有单元测试。

### 纯静音和噪声

| 输入 | SenseVoice（zh，ITN） |
|---|---|
| 1 秒静音 | `没。` |
| 3 秒静音 | `我。` |
| 噪声 −50dBFS | `我。` |
| 噪声 −35dBFS | `我。` |

这就是「流式结果非空才跑第二遍」这条门槛的依据。第二遍不参与端点判断，所以这些幻觉文本不会被回复。

## 参数

```bash
--asr-2pass none|sensevoice|paraformer    # 默认 none
--asr-2pass-threads 4                     # 离线模型的线程数
--asr-2pass-itn / --no-asr-2pass-itn      # 默认中文开、英语关
```

YAML：

```yaml
asr:
  two_pass: sensevoice
  threads: 4
  itn: null        # null = 按语言取默认
```

`session`、`serve`、`eval-endpoint`、`eval-bargein`、`eval-echo`、`check asr` 都支持。
W1 的单文件管道 `run` 没有接二次识别，它保留原来的口径，用来和 W1 的耗时数据做对比。

ITN 开的时候会把「二零二四」写成「2024」；英语开 ITN 会重写大小写和标点，还会多出个别错误
（实测 `becauseuse`、`my gosh`），所以英语默认关。

## 已知问题

1. **第二遍不改善实体保护。** 句尾像数字、邮箱、地址时放宽静音，用的仍然是流式 partial。
   如果流式在句尾识别错了，第二遍的修正来得太晚，不影响端点决策。
2. **`check asr` / `eval-asr` 的数字不能直接当成线上收益。** 它们喂整段音频（含首尾静音），
   会话里喂的是 VAD 截出来的一句话。模型对比用 `eval-asr`，线上口径用 `session` / `eval-endpoint` /
   `eval-bargein`。
3. **超过 `max_utterance`（默认 30 秒）会被端点强制截断。** 第二遍只看得到截断后的音频；
   本机只验证到 30 秒以内的一句话。
4. **静音门槛是一刀切。** 流式结果非空但其实是噪声时，第二遍照样会跑；第二遍可能给出一个错误的短句。
   目前没有用置信度或能量再做一层过滤。
5. **与语义端点模型同时开时，两个模型互不影响**，但 VoxTurn 占约 1.55GB 显存，SenseVoice 只占 CPU。
6. **CANDOR 结果引用要求**：报告 CANDOR 子集上的数字时，除了 Full-Duplex-Bench，还要引用
   Reece et al., 2023；CANDOR 音频不能转发或提交进仓库。FLEURS 是 CC BY 4.0，引用时注明 FLEURS
   （Conneau et al., 2022）。

## 下一步

- **用 Qwen3-ASR-0.6B 做第二遍。** 本机已经有它的 HF 权重（VoxTurn 的骨干），准确率大概率比 SenseVoice
  更好；但需要先导出 sherpa-onnx 的 ONNX（`conv_frontend / encoder / decoder / tokenizer`）。
  sherpa-onnx 2.0.3 的 `OfflineRecognizer.from_qwen3_asr` 已经在，只差模型文件。
- **按需跳过第二遍。** 例如流式 partial 很稳定、话很短时直接放行，省 100ms。
- **用第二遍的文本更新历史。** 目前 `llm.record` 用的就是第二遍的文本；被打断的历史只写实际播出去的部分。
- **实时字幕仍用 partial。** 如果之后要在网页上显示最终文本，`asr_text` 已经是第二遍的结果。
