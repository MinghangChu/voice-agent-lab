# W6 候选模型快照报表

自动生成，只放数据表；结论与分析见 `docs/W6-模型选型对比.md`。

## 候选总表

| key | 模型 | 角色 | 形态 | 参数(B) | 仓库(GB) | 许可 | 许可状态 | 资源档 | 有效权重下限(GiB) | 入选 | 排名 | 总分 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| minicpm-o-4.5 | MiniCPM-o 4.5 | core | native-full-duplex | 9.37 | 22.74 | Apache-2.0 | allowed | B | 4.364 | true | 1 | 4.266 |
| minicpm-o-2.6 | MiniCPM-o 2.6 | core | streaming-s2s | 8.67 | 17.43 | Apache-2.0 | allowed | B | 4.040 | true | 2 | 3.690 |
| step-audio-2-mini | Step-Audio 2 mini | core | turn-based-s2s | 8.32 | 17.88 | Apache-2.0 | allowed | C | 15.488 | false | — | 2.921 |
| qwen2.5-omni-3b | Qwen2.5-Omni-3B | core | streaming-s2s | 5.54 | 11.98 | Qwen Research License | non_commercial | B | 10.314 | false | — | 3.213 |
| qwen2.5-omni-7b | Qwen2.5-Omni-7B | core | streaming-s2s | 10.73 | 22.37 | Apache-2.0 | allowed | C | 19.990 | false | — | 3.253 |
| qwen3-omni-30b-a3b | Qwen3-Omni-30B-A3B-Instruct | core | streaming-s2s | 35.26 | 70.52 | Apache-2.0 | allowed | C | 65.677 | false | — | 3.257 |
| moshi | Moshi (moshiko) | core | native-full-duplex | 7.69 | 15.76 | CC-BY-4.0 | allowed | A | 7.160 | false | — | 4.200 |
| lfm3-omni-2b | LFM3-Omni-2B | core | turn-based-s2s | 2.17 | 4.50 | LFM Open License v1.0 | allowed_with_conditions | A | 1.009 | true | 3 | 3.415 |
| rightnow-duplex-v0 | RightNow Duplex v0（工程参照） | engineering-reference | engineering-reference | — | 0.51 | Apache-2.0 | allowed | — | — | — | — | — |

## 门槛与维度分

| key | 中文 | 许可 | S2S | 本地 | 架构 | 延迟 | 资源 | 许可分 | 社区 | 总分 |
|---|---|---|---|---|---|---|---|---|---|---|
| minicpm-o-4.5 | true | true | true | true | 5.0 | 4.0 | 3.0 | 5.0 | 4.441 | 4.266 |
| minicpm-o-2.6 | true | true | true | true | 4.0 | 3.0 | 3.0 | 5.0 | 4.268 | 3.690 |
| step-audio-2-mini | true | true | true | false | 4.0 | 2.0 | 1.0 | 5.0 | 3.476 | 2.921 |
| qwen2.5-omni-3b | true | false | true | true | 4.0 | 3.0 | 3.0 | 1.0 | 3.754 | 3.213 |
| qwen2.5-omni-7b | true | true | true | false | 4.0 | 3.0 | 1.0 | 5.0 | 4.021 | 3.253 |
| qwen3-omni-30b-a3b | true | true | true | false | 4.0 | 3.0 | 1.0 | 5.0 | 4.047 | 3.257 |
| moshi | false | true | true | true | 3.0 | 5.0 | 5.0 | 5.0 | 3.670 | 4.200 |
| lfm3-omni-2b | true | true | true | true | 3.0 | 2.0 | 5.0 | 4.0 | 4.102 | 3.415 |
| rightnow-duplex-v0 | — | — | — | — | — | — | — | — | — | — |

## 架构、延迟与来源

| key | 全双工/流式机制 | 延迟声明 | 许可文件 | 来源 |
|---|---|---|---|---|
| minicpm-o-4.5 | 原生全双工：TDM 把并行输入/输出流合并为小时间片；文本与语音 token 交错解码；1Hz 主动发言决策；streaming_prefill/streaming_generate 接口 | 模型卡效率表：int4 解码 212.3 tokens/s、TTFT 0.6s、显存 11.0GB；bf16 154.3 tokens/s、TTFT 0.6s、显存 19.0GB | false | https://hf-mirror.com/openbmb/MiniCPM-o-4_5 \| https://hf-mirror.com/openbmb/MiniCPM-o-4_5/blob/main/config.json \| https://hf-mirror.com/openbmb/MiniCPM-o-4_5-gguf \| https://huggingface.co/papers/2604.27393 |
| minicpm-o-2.6 | 在线流式输入/输出 + TDM（streaming_prefill/streaming_generate）；实时语音对话与多模态 live streaming；4.5 才把原生全双工列为新增能力 | 未公开（模型卡无 TTFT/首音延迟数值） | false | https://hf-mirror.com/openbmb/MiniCPM-o-2_6 \| https://hf-mirror.com/openbmb/MiniCPM-o-2_6/blob/main/config.json \| https://hf-mirror.com/openbmb/MiniCPM-o-2_6-int4 \| https://hf-mirror.com/openbmb/MiniCPM-o-2_6-gguf |
| step-audio-2-mini | 端到端语音对话 + 工具调用/多模态 RAG；模型卡未声明流式或全双工接口（按回合式计） | 未公开 | false | https://hf-mirror.com/stepfun-ai/Step-Audio-2-mini \| https://hf-mirror.com/stepfun-ai/Step-Audio-2-mini/blob/main/config.json \| https://arxiv.org/abs/2507.16632 |
| qwen2.5-omni-3b | Thinker–Talker 流式输出、分块输入（模型卡：chunked input and immediate output）；未声明原生全双工/打断 | 未公开具体 TTFT/首音数值（模型卡称 streaming / immediate output） | true | https://hf-mirror.com/Qwen/Qwen2.5-Omni-3B \| https://hf-mirror.com/Qwen/Qwen2.5-Omni-3B/blob/main/config.json \| https://hf-mirror.com/Qwen/Qwen2.5-Omni-3B/blob/main/LICENSE \| https://hf-mirror.com/ggml-org/Qwen2.5-Omni-3B-GGUF |
| qwen2.5-omni-7b | Thinker–Talker 流式输出、分块输入（模型卡：chunked input and immediate output）；未声明原生全双工/打断 | 未公开具体 TTFT/首音数值（模型卡称 streaming / immediate output） | true | https://hf-mirror.com/Qwen/Qwen2.5-Omni-7B \| https://hf-mirror.com/Qwen/Qwen2.5-Omni-7B/blob/main/config.json \| https://hf-mirror.com/Qwen/Qwen2.5-Omni-7B/blob/main/LICENSE \| https://hf-mirror.com/ggml-org/Qwen2.5-Omni-7B-GGUF |
| qwen3-omni-30b-a3b | Thinker–Talker 低延迟流式输出、自然 turn-taking（模型卡）；未声明原生全双工 | 模型卡仅称低延迟流式、multi-codebook drives latency to a minimum；无具体毫秒数 | false | https://hf-mirror.com/Qwen/Qwen3-Omni-30B-A3B-Instruct \| https://hf-mirror.com/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/main/config.json \| https://hf-mirror.com/ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF |
| moshi | 原生全双工：用户与 Moshi 两路音频流并行建模，无显式回合切分；文本 token 作 audio token 前缀（Inner Monologue） | 理论 160ms、实测约 200ms（模型卡） | false | https://hf-mirror.com/kyutai/moshiko-pytorch-bf16 \| https://hf-mirror.com/kyutai/moshiko-pytorch-q8 \| https://kyutai.org/Moshi.pdf |
| lfm3-omni-2b | 端到端文本/语音输入输出，文本与语音可交错；模型卡仅写 llama.cpp 提供 realtime speech server，未声明模型级流式或全双工接口（按回合式计，W7 核实） | 未公开具体 TTFT/首音数值 | true | https://hf-mirror.com/LiquidAI/LFM3-Omni-2B \| https://hf-mirror.com/LiquidAI/LFM3-Omni-2B/blob/main/config.json \| https://hf-mirror.com/LiquidAI/LFM3-Omni-2B/blob/main/LICENSE \| https://hf-mirror.com/LiquidAI/LFM3-Omni-2B-GGUF |
| rightnow-duplex-v0 | 全双工包装：240ms 静音触发模型判断是否说完；提前启动回复但保持静音、用户续说则撤回；240ms 用户语音打断；可选小控制器区分附和与打断（README/RESULTS） | 100 题 Big Bench Audio 实测（2026-11-30）：首音中位 1.0s / P90 1.3s（lead-in）；完整回答中位 9.2s；误开口 2/100；语音回答 WER 1.4% | true | https://hf-mirror.com/RightNowAI/duplex-v0 \| https://hf-mirror.com/RightNowAI/duplex-v0/blob/main/RESULTS.md \| https://hf-mirror.com/RightNowAI/duplex-v0/blob/main/config.json |

## 权重敏感性（±5 个百分点转移）

基线首位：minicpm-o-4.5；共 20 个转移场景，翻转 0 次。

无翻转。
