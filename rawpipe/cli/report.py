"""命令行的报表格式化：ASR 评测表和打断评测表的列。"""

from pathlib import Path

from ..core.tracing import render_table


def opt(x, fmt="{:.0f}"):
    return "-" if x is None else fmt.format(x)


def case_line(r: dict) -> str:
    if not r["success"]:
        return "失败：" + "；".join(r["fail"])
    heard = (f"识别 {r['asr_text']!r}（字错误率 {r['cer']:.0%}）"
             if r.get("cer") is not None else "无 ASR 文本")
    return f"停播 {r['stop_ms']}ms，清掉 {r['dropped_sec']}s，{heard}，新回复 {r['played_sec']}s 播完"


def case_row(r: dict) -> tuple:
    return (r["id"], r["offset"], opt(r.get("detect_ms")), opt(r.get("stop_ms")),
            opt(r.get("dropped_sec"), "{:.1f}"), opt(r.get("cer"), "{:.0%}"),
            opt(r.get("llm_stop_ms")), opt(r.get("tts_stop_ms")),
            "是" if r["success"] else "否", "；".join(r["fail"]) or "-")



def show_file(path: str) -> str:
    """表里只显示路径的最后两段，绝对路径太长会把表撑开（result.json 里保留完整路径）。"""
    p = Path(path)
    return "/".join(p.parts[-2:]) if p.is_absolute() else path


def asr_table(result: dict, metric_label: str) -> str:
    two = result["two_pass"] is not None
    header = ["序号", "文件", "时长s", f"流式{metric_label}", "流式ms"]
    if two:
        header += [f"二次{metric_label}", "二次ms"]
    body = []
    for i, row in enumerate(result["rows"], 1):
        cells = [str(i), show_file(row["file"]), f"{row['seconds']:.1f}",
                 f"{row['error']:.1%}", f"{row['ms']:.0f}"]
        if two:
            cells += [f"{row['error2']:.1%}", f"{row['ms2']:.0f}"]
        body.append(cells)
    return render_table(header, body)


def asr_summary(result: dict, metric_label: str) -> str:
    lines = []
    for label, key in (("流式", "stream"), ("二次", "two_pass")):
        stats = result.get(key)
        if stats is None:
            continue
        lines.append(f"n={result['n']}  {label}{metric_label} 均值 {stats['error_mean']:.1%}  "
                     f"中位 {stats['error_median']:.1%}  "
                     f"耗时均值 {stats['ms_mean']:.0f}ms  P95 {stats['ms_p95']:.0f}ms")
    return "\n".join(lines)
