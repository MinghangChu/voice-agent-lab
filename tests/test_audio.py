import wave

import numpy as np

from rawpipe.audio import (FRAME_BYTES, SAMPLE_RATE, WaveWriter, iter_frames, read_wav_16k_mono,
                           resample)


def write_wav(path, samples: np.ndarray, rate: int) -> None:
    w = wave.open(str(path), "wb")
    w.setnchannels(1 if samples.ndim == 1 else samples.shape[1])
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(samples.astype(np.int16).tobytes())
    w.close()


def test_resample_keeps_duration():
    x = (10000 * np.sin(2 * np.pi * 220 * np.arange(24000) / 24000)).astype(np.int16)   # 1 秒 24k
    y = resample(x, 24000, 16000)
    assert abs(len(y) - 16000) <= 2


def test_resample_removes_high_frequency():
    """降采样前的 7kHz 分量在 16k 下会混叠，应该被滤掉。"""
    t = np.arange(48000) / 48000
    x = (10000 * np.sin(2 * np.pi * 7000 * t)).astype(np.int16)
    y = resample(x, 48000, 16000)
    assert np.abs(y[200:-200]).max() < 300


def test_read_wav_converts_rate_and_channels(tmp_path):
    stereo_24k = np.stack([np.full(24000, 500, np.int16), np.full(24000, 500, np.int16)], axis=1)
    write_wav(tmp_path / "s.wav", stereo_24k, 24000)
    pcm = read_wav_16k_mono(tmp_path / "s.wav")
    assert len(pcm) // 2 == 16000
    # 中间部分应该还原成原来的 500；首尾各一小段受滤波器过渡影响，不检查
    mid = np.frombuffer(pcm, np.int16)[2000:-2000]
    assert np.abs(mid.astype(int) - 500).max() <= 1


def test_iter_frames_last_frame_may_be_short():
    pcm = bytes(FRAME_BYTES * 2 + 100)
    frames = list(iter_frames(pcm))
    assert [len(f) for f in frames] == [FRAME_BYTES, FRAME_BYTES, 100]


def test_wave_writer_round_trip(tmp_path):
    w = WaveWriter(tmp_path / "o.wav", SAMPLE_RATE)
    w.write(bytes(FRAME_BYTES * 10))
    w.close()
    assert w.seconds == 10 * FRAME_BYTES / 2 / SAMPLE_RATE
    assert len(read_wav_16k_mono(tmp_path / "o.wav")) == FRAME_BYTES * 10
