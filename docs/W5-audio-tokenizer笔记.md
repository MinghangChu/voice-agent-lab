# W5 笔记：音频离散 token 与 audio tokenizer

状态：**已完成**（2026-12-14）。配套实验见 [W5 复现实验记录](W5-复现实验记录.md)，
代码在 `modules/SpeechLLM/`。

## 1. 音频为什么要离散化

语音 Agent 的 LLM 只吃离散 token。把连续波形压成离散 token 有两个直接收益：

- **压缩**：一段 24kHz/16bit 的单声道语音是 384kbps；codec token 通常 0.5–24kbps。
- **可建模**：离散 token 可以像文本一样做自回归/掩码建模，序列长度由 token 率决定。

典型流程：

```
波形 → 编码器（卷积/Transformer）→ 帧级 latent（每秒 T 帧）
     → 量化（VQ / RVQ）→ codes（q × T 个整数）
     → 解码器 → 重建波形
```

两个基本量：

- **token 率** = 帧率 × 量化层数（单流时还要乘码本数，如果多码本并行）。
- **裸码率** = token 率 × log2(码本大小)。实际码率可能因熵编码/算术编码更低。

例：Mimi 12.5Hz × 8 层 = 100 token/s；每层码本 2048（11bit），裸码率 1.1kbps。
EnCodec 75Hz × 8 层 = 600 token/s；码本 1024（10bit），裸码率 6kbps。
**同样的层数，帧率差 6 倍，token 数和 LLM 上下文长度就差 6 倍。**

## 2. VQ 与 RVQ

### 2.1 单层 VQ

编码器输出 `z_t ∈ R^D`，码本 `C = {c_1..c_K}`。量化就是找最近的码本向量：

```
k_t = argmin_k ||z_t - c_k||²
ẑ_t = c_{k_t}
```

训练目标通常包含重建损失和 commitment loss：

```
L = L_recon + ||z_t - sg(ẑ_t)||² + β||sg(z_t) - ẑ_t||²
```

`sg` 是 stop-gradient。常见问题：

- **码本坍缩**：少数码字吃掉大部分 token，其余码字收不到梯度。对策有 EMA 更新、dead-code 重启、k-means 初始化。
- **码本维度/大小**：码本越大，单 token 信息越多，但利用率更难做满；DAC 用低维投影 + L2 归一化（factorized codes）改善这一点。
- **利用率与困惑度**：利用率 = 用到的码字数/码本大小；困惑度 = `exp(熵)`。两者一起看，能发现“码本很大但只用了一小部分”的情况。

### 2.2 RVQ

RVQ 把残差逐层量化：

```
r_0 = z
k_i = Q_i(r_{i-1})
r_i = r_{i-1} - c_{i,k_i}
ẑ = Σ_i c_{i,k_i}
```

- 第 1 层捕捉主要能量，后面的层补细节；层数越多，码率越高、重建越好，但 token 序列越长。
- 解码可以只用前 q 层，天然支持可变码率；本实验的 EnCodec/Mimi/DAC 曲线就是这样得到的。
- RVQ 的层间有顺序依赖：第 2 层编码的是第 1 层的残差，不能随意换层。

### 2.3 语义 token、声学 token、统一 token

- **语义 token**：用自监督模型（HuBERT/w2v-BERT）的隐层做 k-means，token 更贴近音素/语义，但单独重建不出高质量波形。
- **声学 token**：EnCodec/DAC 这类 codec 的 RVQ token，重建好，但不保证语义对齐。
- **统一 token**：希望一套 token 同时保留语义和声学信息。常见做法：
  - 语义蒸馏到 RVQ 的第一层（SpeechTokenizer、Mimi）；
  - 共享码本/分层码本，语义层 + 声学残差（本实验的 Mimi 就是 1 层语义 + 7 层声学）；
  - 单码本大容量 VQ（WavTokenizer），用 4096 码本、40/75 token/s 把序列压短。

统一 token 的核心矛盾：**语义目标要求对说话人/信道不变，重建目标要求保留这些信息**。层间如何分配信息、帧率如何对齐、码本如何避免坍缩，是设计重点。

## 3. 本实验的四个 tokenizer

| 模型 | 结构 | 帧率 | 码本 | 典型码率 | 流式 | 关键取舍 |
|---|---|---|---|---|---|---|
| EnCodec | 声学 RVQ，SEANet + LSTM | 75Hz | 1024 | 1.5–24kbps | 因果 | 码率可伸缩、生态成熟 |
| Mimi | 1 层语义 + 声学 RVQ | 12.5Hz | 2048 | 1.1kbps@8 层 | 因果 | 为 LLM 压低 token 率 |
| DAC | 声学 RVQ，改进 RVQGAN | 75Hz | 1024 | 0.75–24kbps | 非因果 | 高保真、高码率 |
| WavTokenizer | 单码本 VQ + Vocos 解码 | 75Hz | 4096 | 0.9kbps | 非因果 | 单流、极低 token 率 |

几个容易混淆的点：

- **帧率和层数是两件事**。Mimi 的 12.5Hz 是帧率，8 是常用层数；WavTokenizer 的 75 是帧率，1 是层数，所以它只有 75 token/s。
- **码率低不等于 token 少**。Mimi 1.1kbps 但有 100 token/s；WavTokenizer 0.9kbps、75 token/s；EnCodec 6kbps、600 token/s。对 LLM 来说 token 数更直接。
- **因果性决定能不能逐帧流式**。EnCodec/Mimi 用因果卷积；DAC 和 WavTokenizer 的实现是非因果的，整句重建更合适，逐帧流式要额外处理。

## 4. 评测口径

| 指标 | 看什么 | 局限 |
|---|---|---|
| SI-SDR | 波形保真度，对增益不敏感 | 对相位/延迟敏感，必须先对齐 |
| STOI | 可懂度代理 | 只支持 10k/16k；对音色/情感不敏感 |
| log-mel L1 | 频谱包络差异 | 不直接对应听感 |
| ASR ΔCER/ΔWER | 重建后语音还能不能识别 | 受识别器本身影响，所以报相对原始音频的差值 |
| 码本利用率/困惑度 | 码本是否被充分利用 | 只反映 token 分布，不反映质量 |
| MOS/偏好 | 最终听感 | 成本高，W8/W14 再做 |

本实验的选择：SI-SDR + STOI + log-mel + ASR Δ + 码本统计 + 编解码 RTF/显存。
PESQ 在本机没有可复现的安装方式，未纳入；这不影响“重建质量对比”的结论方向，
但报告里要明确缺少感知质量指标。

## 5. 对 Speech LLM 的启示

1. **先看 token 率，再看码率**。全双工模型的上下文和延迟由 token 数决定；Mimi 的 100 token/s
   和 EnCodec 8 层的 600 token/s 是两个量级。
2. **语义层的位置很关键**。Mimi 把语义放在第一层，LM 可以先学语义、再补声学；纯声学 RVQ
   的第一层不一定语义对齐。
3. **单码本 vs 多流**。WavTokenizer 单流、75 token/s，序列短；RVQ 多流可以并行预测或按层展开，
   但 token 数随层数线性增长。
4. **流式能力是硬约束**。全双工要求低延迟、因果；非因果 codec 更适合离线重建或 TTS。
5. **评测要分两层**：重建质量（SI-SDR/STOI/MOS）和语义保留（ASR/下游任务）。只看其中一层会选错。

这些结论直接用于 W6/W7 的 S2S/全双工选型：候选模型用的 tokenizer 是什么、token 率多少、
是否因果、语义层怎么设计，比“重建 MOS 最高”更重要。

## 6. 实验索引

- 实现与命令：`modules/SpeechLLM/README.md`
- 逐条结果与聚合表：`modules/SpeechLLM/results/w5-<时间戳>/`
- 结果分析、局限与结论：[W5 复现实验记录](W5-复现实验记录.md)

## 7. 参考

- SoundStream: An End-to-End Neural Audio Codec（arXiv:2107.03312）
- EnCodec: High Fidelity Neural Audio Compression（arXiv:2210.13438）
- High-Fidelity Audio Compression with Improved RVQGAN（DAC，arXiv:2306.06546）
- WavTokenizer: an Efficient Acoustic Discrete Codec Tokenizer for Audio Language Modeling（arXiv:2408.16532）
- Mimi / Moshi: a speech-text foundation model for real-time dialogue（arXiv:2410.00037）
- SpeechTokenizer: Unified Speech Tokenizer for Speech Language Models（arXiv:2308.16692）
- AudioLM: a Language Modeling Approach to Audio Generation（arXiv:2209.03143）
- HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units（arXiv:2106.07447）
- w2v-BERT: Combining Contrastive Learning and Masked Language Modeling for Self-Supervised Speech Pre-Training（arXiv:2108.06209）
- EnCodec 官方仓库：https://github.com/facebookresearch/encodec
- DAC 官方仓库：https://github.com/descriptinc/descript-audio-codec
- WavTokenizer 官方仓库：https://github.com/jishengpeng/WavTokenizer
