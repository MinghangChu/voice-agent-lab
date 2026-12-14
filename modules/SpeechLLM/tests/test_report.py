import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w5lab.report import _representative_rows, _stratum_rows, aggregate_summary


def _rows():
    rows = []
    for model in ("encodec", "mimi"):
        for q in (1, 8):
            for stratum, language in (("fleurs_zh_16k", "zh"), ("candor_en_16k", "en")):
                for i in range(2):
                    rows.append({
                        "model": model, "q": q, "stratum": stratum,
                        "language": language, "clip_id": f"{stratum}{i}",
                        "token_rate": 75.0 * q, "bitrate_kbps": 0.75 * q,
                        "si_sdr_db": 1.0, "stoi": 0.8, "log_mel": 1.0,
                        "asr_delta": 0.1, "decode_rtf": 0.01,
                    })
    return rows


def test_aggregate_and_stratum_rows_do_not_duplicate():
    rows = _rows()
    summary = aggregate_summary(rows)
    assert len(summary) == 2 * 2 * 2
    assert all(row["n"] == 2 for row in summary)

    stratum_rows = _stratum_rows(rows, ["encodec", "mimi"])
    assert len(stratum_rows) == 2 * 2 * 2
    assert len({tuple(row[:3]) for row in stratum_rows}) == len(stratum_rows)


def test_representative_rows_pick_q8_or_single_point():
    rows = _rows()
    representative = _representative_rows(rows, ["encodec", "mimi"])
    assert [row[1] for row in representative] == ["8", "8"]
