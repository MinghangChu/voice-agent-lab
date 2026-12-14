import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w5lab.quality_metrics import align_waveforms, codebook_stats, log_mel_distance, si_sdr, stoi_score

SR = 16000


def _tone(seconds=2.0, seed=0):
    t = np.arange(int(SR * seconds)) / SR
    x = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)
    noise = np.random.default_rng(seed).normal(0, 0.03, len(x))
    return x.astype(np.float32), (x + noise).astype(np.float32)


def test_si_sdr_rewards_fidelity_and_ignores_gain():
    x, noisy = _tone()
    assert si_sdr(x, x) > 60
    assert abs(si_sdr(x, 0.5 * x) - si_sdr(x, x)) < 5
    assert si_sdr(x, noisy) < 30


def test_stoi_and_log_mel_detect_noise():
    x, noisy = _tone()
    assert stoi_score(x, x, SR) > 0.99
    assert stoi_score(x, noisy, SR) < 0.5
    assert log_mel_distance(x, x, SR) < 1e-3
    assert log_mel_distance(x, noisy, SR) > 0.1


def test_align_waveforms_compensates_delay():
    x, _ = _tone()
    delayed = np.concatenate([np.zeros(8, dtype=np.float32), x[:-8]])
    aligned_ref, aligned_est, lag = align_waveforms(x, delayed, SR)
    assert lag == 8
    assert si_sdr(aligned_ref, aligned_est) > 60
    assert si_sdr(*_tone()) > 0       # 未延迟的输入不受影响


def test_codebook_stats_known_distribution():
    codes = np.array([[0, 0, 1, 1],
                      [0, 1, 2, 3]], dtype=np.int64)
    stats = codebook_stats([codes], codebook_size=4)
    assert stats[0]["tokens"] == 4
    assert stats[0]["utilization"] == pytest.approx(0.5)
    assert stats[0]["perplexity"] == pytest.approx(2.0)
    assert stats[1]["utilization"] == pytest.approx(1.0)
    assert stats[1]["perplexity"] == pytest.approx(4.0)


def test_codebook_stats_rejects_inconsistent_layers():
    with pytest.raises(ValueError):
        codebook_stats([np.zeros((2, 4), dtype=np.int64),
                        np.zeros((1, 4), dtype=np.int64)], 4)
