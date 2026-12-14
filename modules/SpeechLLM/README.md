# SpeechLLM 实验：W5 audio tokenizer / W6 S2S 与全双工选型

W5、W6 都不接入 `rawpipe/` 的会话链路，所有新代码都在本目录。

- **W5**：离线对比四个开源 audio tokenizer 的重建质量、语义保留、码本使用和速度。
  - 实施计划：[docs/W5-实施步骤.md](../../docs/W5-实施步骤.md)
  - 学习笔记：[docs/W5-audio-tokenizer笔记.md](../../docs/W5-audio-tokenizer笔记.md)
  - 实验记录：[docs/W5-复现实验记录.md](../../docs/W5-复现实验记录.md)
- **W6**：端到端 S2S / 全双工模型选型（架构、延迟、资源、许可证、社区对比）。
  - 实施计划：[docs/W6-实施步骤.md](../../docs/W6-实施步骤.md)
  - 选型对比：[docs/W6-模型选型对比.md](../../docs/W6-模型选型对比.md)
  - 结果目录：[results/w6-20261214-1736/comparison.md](results/w6-20261214-1736/comparison.md)

## W6 模型选型

候选注册表在 `w6lab/candidates.py`，hf-mirror 快照（元数据、config、LICENSE）和报表由
`run_w6.py` 生成；不下载权重、不跑推理。首选与 W7 交接见
[docs/W6-模型选型对比.md](../../docs/W6-模型选型对比.md)。

```bash
python -m pytest modules/SpeechLLM/tests -q
python modules/SpeechLLM/run_w6.py all --out modules/SpeechLLM/results/w6-<时间戳>
python modules/SpeechLLM/run_w6.py report --run modules/SpeechLLM/results/w6-20261214-1736
```

结果文件：`candidates.jsonl`（注册表 + 快照 + revision + 许可哈希 + config 摘要）、
`comparison.csv` / `comparison.md`（门槛、评分、敏感性）、`meta.json`（环境、约束、权重）。
最终运行：[results/w6-20261214-1736/comparison.md](results/w6-20261214-1736/comparison.md)。

## 模型

| key | 模型 | 帧率 | 码本 | 层数 | 说明 |
|---|---|---|---|---|---|
| `encodec` | EnCodec 24kHz | 75Hz | 1024 | 32 | 声学 RVQ 基线，1.5–24kbps |
| `mimi` | Mimi | 12.5Hz | 2048 | 32（常用 8） | 1 层语义 + 声学 RVQ，1.1kbps@8 层 |
| `dac` | DAC 24kHz | 75Hz | 1024 | 32 | 高保真声学 RVQ |
| `wavtokenizer` | WavTokenizer small 75token | 75Hz | 4096 | 1 | 单码本 VQ，0.9kbps |

EnCodec/Mimi/DAC 走 `transformers`；WavTokenizer 用官方 `jishengpeng/WavTokenizer`
固定 commit 的 `decoder/`、`encoder/` 代码，下载到模型目录，不复制进仓库。

## 评测集

| 分层 | 条数 | 来源 |
|---|---|---|
| `fleurs_zh_16k` | 12 | FLEURS 中文测试集，等距取样 |
| `candor_en_16k` | 12 | CANDOR pause_handling，等距取样 |
| `kokoro_zh_24k` | 8 | `docs/tts-voices/v1_1_zh`，zf/zm 各 4 个 |

选择规则在 `w5lab/eval_set.py`，同一份数据重复生成结果一致。CANDOR 受原始许可限制，
manifest 只保留文本哈希，仓库里不保存它的音频、重建音频或转写。

## 运行

```bash
source .venv/bin/activate
pip install -r modules/SpeechLLM/requirements.txt

python modules/SpeechLLM/download_models.py                 # 约 2.3GB
python -m pytest modules/SpeechLLM/tests -q                 # 单元测试，不加载模型

python modules/SpeechLLM/run_w5.py prepare --out /tmp/w5-manifest
python modules/SpeechLLM/run_w5.py run --limit 4 --save-audio
python modules/SpeechLLM/run_w5.py run --out modules/SpeechLLM/results/w5-<时间戳>
python modules/SpeechLLM/run_w5.py report --run modules/SpeechLLM/results/w5-<时间戳>
```

`run` 依次做：生成清单 → 原始音频 ASR 基线 → 每个模型 encode 一次 → 逐 q decode →
算 SI-SDR/STOI/log-mel/ASR Δ → 码本统计 → 写 `results.jsonl`、`summary.csv`、`summary.md`、
`codebook.csv`、`meta.json`。`--save-audio` 只保存 FLEURS/Kokoro 的少量样例到 `out/`。

## 目录

```
modules/SpeechLLM/
├── w5lab/audio_tokenizers.py   适配器契约 + 四个模型 + 注册表
├── w5lab/quality_metrics.py    SI-SDR / STOI / log-mel / 延迟对齐 / ASR / 码本统计
├── w5lab/eval_set.py           三层评测集的确定性选择、清单、读写
├── w5lab/experiment.py         矩阵执行、计时、结果落盘
├── w5lab/report.py             聚合与报表
├── w6lab/candidates.py         候选注册表：人工维护事实与来源 URL
├── w6lab/hf_snapshot.py        hf-mirror 元数据/config/LICENSE 采集与许可归一化
├── w6lab/resources.py          权重显存下限与 A/B/C 本地分档
├── w6lab/score.py              硬门槛、加权评分、权重敏感性
├── w6lab/report.py             comparison.csv/md、candidates.jsonl、meta.json
├── run_w5.py                   W5：prepare / run / report
├── run_w6.py                   W6：collect / report / all
├── download_models.py          W5 权重与 WavTokenizer 官方代码
├── tests/                      单元测试（模型无关、W6 不联网）
├── results/                    最终运行产物（提交，不含音频/权重）
└── out/                        中间产物（gitignore）
```

`meta.json` 记录模型 revision、环境版本、GPU、数据条数和运行命令；逐条结果在
`results.jsonl`，聚合表在 `summary.csv`，码本逐层统计在 `codebook.csv`。

最终运行：[results/w5-20261214-1622/summary.md](results/w5-20261214-1622/summary.md)。
本地试听样例（FLEURS 2 条 × 4 个模型）在 `out/listen/audio/`，`out/` 不进仓库。
