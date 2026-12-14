"""把候选快照评分并写成 comparison.csv / comparison.md / meta.json。"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from .resources import LocalConstraints
from .score import WEIGHTS, score_records, weight_sensitivity

FIELDNAMES = [
    "key",
    "display_name",
    "role",
    "form",
    "languages",
    "params_b",
    "storage_gb",
    "license_id",
    "license_status",
    "license_file_found",
    "local_tier",
    "effective_floor_gib",
    "bf16_floor_gib",
    "int8_floor_gib",
    "int4_floor_gib",
    "usable_variants",
    "disk_fits",
    "runtime_vram_gb",
    "gate_chinese_s2s",
    "gate_license_commercial",
    "gate_s2s_form",
    "gate_local_deployable",
    "eligible",
    "architecture_score",
    "latency_score",
    "resource_score",
    "license_score",
    "community_score",
    "weighted_score",
    "rank",
    "duplex_mechanism",
    "latency_reported",
    "sources",
]


def _flag(value: bool | None) -> str:
    if value is None:
        return ""
    return "true" if value else "false"


def _num(value, digits: int = 2) -> str:
    if value is None:
        return ""
    return f"{float(value):.{digits}f}"


def _row(record: dict, derived: dict | None) -> dict:
    primary = record["snapshot"]["primary"]
    license_info = record["snapshot"]["license"]
    normalized = license_info["normalized"]
    params = primary.get("params")
    row = {
        "key": record["key"],
        "display_name": record["display_name"],
        "role": record["role"],
        "form": record["form"],
        "languages": ",".join(record.get("languages", [])),
        "params_b": _num(params / 1e9 if params else None),
        "storage_gb": _num(primary.get("storage_gb")),
        "license_id": normalized["id"],
        "license_status": normalized["commercial_status"],
        "license_file_found": _flag(license_info["file"].get("found")),
        "duplex_mechanism": record["architecture"]["duplex_mechanism"],
        "latency_reported": record["latency"]["reported"],
        "sources": " | ".join(source["url"] for source in record.get("sources", [])),
    }
    if derived is None:
        row.update({
            "local_tier": "",
            "effective_floor_gib": "",
            "bf16_floor_gib": "",
            "int8_floor_gib": "",
            "int4_floor_gib": "",
            "usable_variants": "",
            "disk_fits": "",
            "runtime_vram_gb": "",
            "gate_chinese_s2s": "",
            "gate_license_commercial": "",
            "gate_s2s_form": "",
            "gate_local_deployable": "",
            "eligible": "",
            "architecture_score": "",
            "latency_score": "",
            "resource_score": "",
            "license_score": "",
            "community_score": "",
            "weighted_score": "",
            "rank": "",
        })
        return row
    resources = derived["resources"]
    scores = derived["scores"]
    gates = derived["gates"]
    row.update({
        "local_tier": resources["local_tier"],
        "effective_floor_gib": _num(resources["effective_floor_gib"], 3),
        "bf16_floor_gib": _num(resources["floors_gib"]["bf16"], 3),
        "int8_floor_gib": _num(resources["floors_gib"]["int8"], 3),
        "int4_floor_gib": _num(resources["floors_gib"]["int4"], 3),
        "usable_variants": ",".join(resources["usable_variants"]),
        "disk_fits": _flag(resources["disk_fits"]),
        "runtime_vram_gb": _num(resources["runtime_vram_gb"], 2),
        "gate_chinese_s2s": _flag(gates["chinese_s2s"]),
        "gate_license_commercial": _flag(gates["license_commercial"]),
        "gate_s2s_form": _flag(gates["s2s_form"]),
        "gate_local_deployable": _flag(gates["local_deployable"]),
        "eligible": _flag(derived["eligible"]),
        "architecture_score": _num(scores["architecture"], 1),
        "latency_score": _num(scores["latency"], 1),
        "resource_score": _num(scores["resource"], 1),
        "license_score": _num(scores["license"], 1),
        "community_score": _num(scores["community"], 3),
        "weighted_score": _num(derived["weighted_score"], 3),
        "rank": "" if derived["rank"] is None else str(derived["rank"]),
    })
    return row


def build_report(records: list[dict],
                 constraints: LocalConstraints = LocalConstraints()) -> dict:
    scored = {row["key"]: row for row in score_records(records, constraints)}
    rows = [_row(record, scored.get(record["key"])) for record in records]
    scenarios = weight_sensitivity(records, constraints=constraints)
    baseline_top = next((row["key"] for row in rows if row["rank"] == "1"), None)
    sensitivity = {
        "delta": 0.05,
        "baseline_top": baseline_top,
        "scenario_count": len(scenarios),
        "flips": [
            {"from": scenario["from"], "to": scenario["to"], "top_key": scenario["top_key"]}
            for scenario in scenarios if scenario["top_changed"]
        ],
    }
    return {
        "rows": rows,
        "weights": dict(WEIGHTS),
        "sensitivity": sensitivity,
    }


def write_comparison_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _cell(value) -> str:
    if value is None or value == "":
        return "—"
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def _table(headers: list[str], rows: list[list]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(value) for value in row) + " |")
    return lines


def write_comparison_md(rows: list[dict], sensitivity: dict, path: Path) -> None:
    lines = ["# W6 候选模型快照报表", "", "自动生成，只放数据表；结论与分析见 `docs/W6-模型选型对比.md`。", ""]
    lines += ["## 候选总表", ""]
    lines += _table(
        ["key", "模型", "角色", "形态", "参数(B)", "仓库(GB)", "许可", "许可状态", "资源档",
         "有效权重下限(GiB)", "入选", "排名", "总分"],
        [[row["key"], row["display_name"], row["role"], row["form"], row["params_b"],
          row["storage_gb"], row["license_id"], row["license_status"], row["local_tier"],
          row["effective_floor_gib"], row["eligible"], row["rank"], row["weighted_score"]]
         for row in rows],
    )
    lines += ["", "## 门槛与维度分", ""]
    lines += _table(
        ["key", "中文", "许可", "S2S", "本地", "架构", "延迟", "资源", "许可分", "社区", "总分"],
        [[row["key"], row["gate_chinese_s2s"], row["gate_license_commercial"],
          row["gate_s2s_form"], row["gate_local_deployable"], row["architecture_score"],
          row["latency_score"], row["resource_score"], row["license_score"],
          row["community_score"], row["weighted_score"]]
         for row in rows],
    )
    lines += ["", "## 架构、延迟与来源", ""]
    lines += _table(
        ["key", "全双工/流式机制", "延迟声明", "许可文件", "来源"],
        [[row["key"], row["duplex_mechanism"], row["latency_reported"],
          row["license_file_found"], row["sources"]]
         for row in rows],
    )
    lines += ["", "## 权重敏感性（±5 个百分点转移）", ""]
    lines.append(f"基线首位：{_cell(sensitivity.get('baseline_top'))}；"
                 f"共 {sensitivity.get('scenario_count', 0)} 个转移场景，"
                 f"翻转 {len(sensitivity.get('flips', []))} 次。")
    lines.append("")
    flips = sensitivity.get("flips", [])
    if flips:
        lines += _table(
            ["转出维度", "转入维度", "新首位"],
            [[item["from"], item["to"], item["top_key"]] for item in flips],
        )
    else:
        lines.append("无翻转。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_candidates(records: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_candidates(path: Path) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def write_meta(meta: dict, path: Path) -> None:
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def regenerate_report(run_dir: Path, constraints: LocalConstraints = LocalConstraints()) -> None:
    run_dir = Path(run_dir)
    records = load_candidates(run_dir / "candidates.jsonl")
    report = build_report(records, constraints)
    write_comparison_csv(report["rows"], run_dir / "comparison.csv")
    write_comparison_md(report["rows"], report["sensitivity"], run_dir / "comparison.md")
    meta_path = run_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    meta.update({
        "weights": report["weights"],
        "constraints": constraints.to_dict(),
        "sensitivity": report["sensitivity"],
        "candidate_count": len(records),
        "core_count": sum(1 for record in records if record["role"] == "core"),
        "reference_count": sum(1 for record in records if record["role"] != "core"),
        "report_generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    })
    write_meta(meta, meta_path)
