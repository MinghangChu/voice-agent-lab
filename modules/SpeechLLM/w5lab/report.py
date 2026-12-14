"""把逐条结果聚合成 summary.csv / summary.md 和码本统计表。"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ("si_sdr_db", "stoi", "log_mel", "asr_delta")
STRATUM_LANGUAGE = {"fleurs_zh_16k": "zh", "candor_en_16k": "en", "kokoro_zh_24k": "zh"}


def _mean_std(rows: list[dict], key: str) -> tuple[float, float]:
    values = [float(row[key]) for row in rows
              if row.get(key) is not None and math.isfinite(float(row[key]))]
    if not values:
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values))


def _group(rows: list[dict], keys: tuple[str, ...]) -> dict[tuple, list[dict]]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def aggregate_summary(results: list[dict]) -> list[dict]:
    rows = []
    for (model, q, stratum), group in sorted(_group(results, ("model", "q", "stratum")).items()):
        row = {"model": model, "q": q, "stratum": stratum, "n": len(group)}
        for metric in METRICS:
            mean, std = _mean_std(group, metric)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_std"] = std
        row["decode_rtf_mean"], _ = _mean_std(group, "decode_rtf")
        rows.append(row)
    return rows


def write_summary_csv(rows: list[dict], path: Path) -> None:
    fieldnames = ["model", "q", "stratum", "n"]
    for metric in METRICS:
        fieldnames += [f"{metric}_mean", f"{metric}_std"]
    fieldnames.append("decode_rtf_mean")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float, digits: int = 3) -> str:
    if value is None or not math.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}"


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _summary_row(model: str, q: int, group: list[dict]) -> list[str]:
    zh = [row for row in group if row["language"] == "zh"]
    en = [row for row in group if row["language"] == "en"]
    d_zh, _ = _mean_std(zh, "asr_delta")
    d_en, _ = _mean_std(en, "asr_delta")
    first = group[0]
    return [
        model, str(q), f"{first['token_rate']:.1f}", f"{first['bitrate_kbps']:.2f}",
        _fmt(_mean_std(group, "si_sdr_db")[0], 2),
        _fmt(_mean_std(group, "stoi")[0]),
        _fmt(_mean_std(group, "log_mel")[0]),
        _fmt(d_zh, 3) if zh else "—",
        _fmt(d_en, 3) if en else "—",
    ]


def _overall_rows(results: list[dict], model_order: list[str]) -> list[list[str]]:
    grouped = _group(results, ("model", "q"))
    rows = []
    for model in model_order:
        for q in sorted(q for (m, q) in grouped if m == model):
            rows.append(_summary_row(model, q, grouped[(model, q)]))
    return rows


def _representative_rows(results: list[dict], model_order: list[str]) -> list[list[str]]:
    grouped = _group(results, ("model", "q"))
    rows = []
    for model in model_order:
        points = sorted(q for (m, q) in grouped if m == model)
        q = min(8, points[-1])
        rows.append(_summary_row(model, q, grouped[(model, q)]))
    return rows


def _stratum_rows(results: list[dict], model_order: list[str]) -> list[list[str]]:
    rows = []
    grouped = _group(results, ("model", "q", "stratum"))
    for model in model_order:
        points = sorted({q for (m, q, _) in grouped if m == model})
        for q in points:
            for stratum in STRATUM_LANGUAGE:
                group = grouped.get((model, q, stratum))
                if not group:
                    continue
                rows.append([
                    model, str(q), stratum, group[0]["language"],
                    _fmt(_mean_std(group, "si_sdr_db")[0], 2),
                    _fmt(_mean_std(group, "stoi")[0]),
                    _fmt(_mean_std(group, "log_mel")[0]),
                    _fmt(_mean_std(group, "asr_delta")[0], 3),
                ])
    return rows


def _codebook_summary(codebook: list[dict], model_order: list[str]) -> list[list[str]]:
    rows = []
    for model in model_order:
        layers = [row for row in codebook if row["model"] == model]
        if not layers:
            continue
        layers.sort(key=lambda row: row["layer"])
        mean_util = np.mean([row["utilization"] for row in layers])
        mean_ppl = np.mean([row["perplexity"] for row in layers])
        rows.append([
            model, str(len(layers)),
            _fmt(layers[0]["utilization"]), _fmt(layers[0]["perplexity"], 1),
            _fmt(layers[-1]["utilization"]), _fmt(layers[-1]["perplexity"], 1),
            _fmt(mean_util), _fmt(mean_ppl, 1),
        ])
    return rows


def write_summary_md(results: list[dict], meta: dict, codebook: list[dict],
                     path: Path) -> None:
    model_order = list(meta["models"])
    specs = meta["models"]
    spec_rows = [[
        key, specs[key]["spec"]["name"], str(specs[key]["spec"]["frame_rate_hz"]),
        str(specs[key]["spec"]["codebook_size"]), str(specs[key]["spec"]["max_quantizers"]),
        "是" if specs[key]["spec"]["causal"] else "否",
        specs[key]["spec"]["license"],
    ] for key in model_order]
    speed_rows = [[
        key,
        str(specs[key].get("representative_q", 8)),
        f"{specs[key]['load_s']:.2f}",
        _fmt(specs[key]["encode_rtf"], 3),
        _fmt(specs[key].get("decode_rtf_8", float("nan")), 3),
        _fmt(specs[key]["peak_gb"], 2),
        str(specs[key].get("revision", "—")),
    ] for key in model_order]

    text = [
        "# W5 audio tokenizer 对比实验",
        "",
        f"- run: `{meta['run_id']}`",
        f"- 时间: {meta['created_at']}",
        f"- 设备: {meta['gpu']} ({meta['device']})",
        f"- 片段: {meta['clips']} 条；结果: {len(results)} 条",
        f"- git: `{meta['git_commit']}`；transformers {meta['versions']['transformers']}；"
        f"torch {meta['versions']['torch']}；torchaudio {meta['versions']['torchaudio']}",
        "",
        "## 模型",
        "",
        _md_table(["key", "名称", "帧率", "码本", "最大层", "因果", "许可"], spec_rows),
        "",
        "## 代表工作点（RVQ q=8，WavTokenizer q=1）",
        "",
        _md_table(["模型", "q", "token/s", "裸kbps", "SI-SDR", "STOI", "log-mel",
                   "ΔCER(zh)", "ΔWER(en)"], _representative_rows(results, model_order)),
        "",
        "## 总体质量与码率",
        "",
        _md_table(["模型", "q", "token/s", "裸kbps", "SI-SDR", "STOI", "log-mel",
                   "ΔCER(zh)", "ΔWER(en)"], _overall_rows(results, model_order)),
        "",
        "## 分语料",
        "",
        _md_table(["模型", "q", "分层", "语言", "SI-SDR", "STOI", "log-mel", "ASR Δ"],
                  _stratum_rows(results, model_order)),
        "",
        "## 码本使用",
        "",
        _md_table(["模型", "层数", "首层利用率", "首层困惑度", "末层利用率", "末层困惑度",
                   "平均利用率", "平均困惑度"], _codebook_summary(codebook, model_order)),
        "",
        "## 速度与显存",
        "",
        _md_table(["模型", "代表q", "加载s", "encode RTF", "decode RTF(代表q)",
                   "峰值显存GB", "revision"], speed_rows),
        "",
        "## 说明",
        "",
        "- 裸码率 = 帧率 × q × log2(码本大小)，不含熵编码；标称码率见模型配置。",
        "- Δ 为重建音频的 CER/WER 减去原始音频的 CER/WER；负值表示重建后更好识别。",
        "- 16kHz 语料先重采样到 24kHz 编码；SI-SDR/log-mel 在原生采样率上算，STOI/ASR 在 16kHz 上算。",
        "- WavTokenizer 是单码本，只有 q=1；它不参与 RVQ 层数曲线。",
        "- CANDOR 只保留指标，仓库里没有它的音频或重建音频。",
        "",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def write_codebook_csv(codebook: list[dict], path: Path) -> None:
    if not codebook:
        path.write_text("model,layer,tokens,utilization,perplexity\n", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(codebook[0]))
        writer.writeheader()
        writer.writerows(codebook)


def regenerate(run_dir: str | Path) -> None:
    run_dir = Path(run_dir)
    results = [json.loads(line) for line in
               (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if line]
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    codebook_path = run_dir / "codebook.csv"
    codebook = []
    if codebook_path.is_file():
        with open(codebook_path, newline="", encoding="utf-8") as f:
            codebook = list(csv.DictReader(f))
        for row in codebook:
            row["layer"] = int(row["layer"])
            row["tokens"] = int(row["tokens"])
            row["utilization"] = float(row["utilization"])
            row["perplexity"] = float(row["perplexity"])
    write_summary_csv(aggregate_summary(results), run_dir / "summary.csv")
    write_summary_md(results, meta, codebook, run_dir / "summary.md")
