#!/usr/bin/env python3
"""W6 端到端 S2S / 全双工模型选型的元数据采集与报表入口。

    python modules/SpeechLLM/run_w6.py all --out modules/SpeechLLM/results/w6-<时间戳>
    python modules/SpeechLLM/run_w6.py collect --out modules/SpeechLLM/results/w6-<时间戳>
    python modules/SpeechLLM/run_w6.py report --run modules/SpeechLLM/results/w6-<时间戳>
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

from w6lab.candidates import CANDIDATES, HF_ENDPOINT, REPO_ROOT  # noqa: E402
from w6lab.hf_snapshot import HttpFetcher, snapshot_candidate  # noqa: E402
from w6lab.report import regenerate_report, write_candidates, write_meta  # noqa: E402
from w6lab.resources import LocalConstraints  # noqa: E402


def _default_out() -> Path:
    return HERE / "results" / f"w6-{datetime.now():%Y%m%d-%H%M%S}"


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _constraints(args: argparse.Namespace) -> LocalConstraints:
    return LocalConstraints(vram_gb=args.vram_gb, disk_free_gb=args.disk_free_gb)


def _add_collect_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--endpoint", default=HF_ENDPOINT)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--delay", type=float, default=0.25)
    parser.add_argument("--vram-gb", type=float, default=11.0)
    parser.add_argument("--disk-free-gb", type=float, default=29.0)


def collect(args: argparse.Namespace) -> Path:
    out = args.out or _default_out()
    out.mkdir(parents=True, exist_ok=True)
    constraints = _constraints(args)
    fetcher = HttpFetcher(cache_dir=args.cache_dir, delay_seconds=args.delay)
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records = []
    for candidate in CANDIDATES:
        print(f"[collect] {candidate.key} <- {candidate.repo_id}", flush=True)
        records.append(snapshot_candidate(candidate, fetcher, endpoint=args.endpoint,
                                          fetched_at=fetched_at))
    write_candidates(records, out / "candidates.jsonl")
    write_meta({
        "collected_at": fetched_at,
        "endpoint": args.endpoint,
        "git_commit": _git_commit(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "constraints": constraints.to_dict(),
    }, out / "meta.json")
    return out


def report(run_dir: Path) -> None:
    meta_path = run_dir / "meta.json"
    constraints = LocalConstraints()
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "constraints" in meta:
            constraints = LocalConstraints(**meta["constraints"])
    regenerate_report(run_dir, constraints)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    collect_parser = sub.add_parser("collect", help="采集 hf-mirror 元数据、config 和 LICENSE 快照")
    _add_collect_options(collect_parser)

    all_parser = sub.add_parser("all", help="采集并生成对比报表")
    _add_collect_options(all_parser)

    report_parser = sub.add_parser("report", help="从已有 candidates.jsonl 离线重生成报表")
    report_parser.add_argument("--run", type=Path, required=True)

    args = parser.parse_args()
    if args.command == "report":
        report(args.run)
        print(args.run / "comparison.md")
        return
    out = collect(args)
    if args.command == "all":
        report(out)
        print(out / "comparison.md")
    else:
        print(out / "candidates.jsonl")


if __name__ == "__main__":
    main()
