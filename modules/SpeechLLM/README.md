# W5：音频表征与 audio tokenizer

离线对比四个开源 audio tokenizer 的重建质量、语义保留、码本使用和速度。W5 不接入
`rawpipe/` 的会话链路，所有新代码都在本目录。

- 实施计划：[docs/W5-实施步骤.md](../../docs/W5-实施步骤.md)
- 学习笔记：[docs/W5-audio-tokenizer笔记.md](../../docs/W5-audio-tokenizer笔记.md)
- 实验记录：[docs/W5-复现实验记录.md](../../docs/W5-复现实验记录.md)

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
├── run_w5.py                   prepare / run / report
├── download_models.py          权重与 WavTokenizer 官方代码
├── tests/                      单元测试（模型无关）
├── results/                    最终运行产物（提交，不含音频）
└── out/                        中间产物（gitignore）
```

`meta.json` 记录模型 revision、环境版本、GPU、数据条数和运行命令；逐条结果在
`results.jsonl`，聚合表在 `summary.csv`，码本逐层统计在 `codebook.csv`。

最终运行：[results/w5-20261214-1622/summary.md](results/w5-20261214-1622/summary.md)。
本地试听样例（FLEURS 2 条 × 4 个模型）在 `out/listen/audio/`，`out/` 不进仓库。
