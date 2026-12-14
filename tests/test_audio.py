import struct
import wave

import numpy as np
import pytest

from rawpipe.audio.format import (
    FRAME_BYTES,
    FRAME_SEC,
    SAMPLE_RATE,
    WaveWriter,
    frames_for,
    iter_frames,
    read_wav_16k_mono,
    resample,
    rms_db,
    trim_silence,
    write_wav,
)


def write_int16_wav(path, samples: np.ndarray, rate: int) -> None:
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
    write_int16_wav(tmp_path / "s.wav", stereo_24k, 24000)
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


def write_wav_float32(path, samples: np.ndarray, rate: int) -> None:
    """标准库的 wave 写不了浮点 WAV，手工拼一个 RIFF 文件（格式码 3）。"""
    data = samples.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + (8 + len(fmt)) + (8 + len(data))) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(data)) + data)


def test_read_wav_accepts_float32(tmp_path):
    # 评测集的音频常是 32bit 浮点、采样率也不是 16k：要能读，并且和同一段 16bit 整数读出来一致
    t = np.arange(24000) / 24000
    write_wav_float32(tmp_path / "f.wav", 0.5 * np.sin(2 * np.pi * 440 * t), 24000)
    write_int16_wav(tmp_path / "i.wav", np.round(16383 * np.sin(2 * np.pi * 440 * t)), 24000)
    a = np.frombuffer(read_wav_16k_mono(tmp_path / "f.wav"), np.int16)[500:-500]
    b = np.frombuffer(read_wav_16k_mono(tmp_path / "i.wav"), np.int16)[500:-500]
    assert len(a) == 16000 - 1000
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 1


def test_read_wav_rejects_other_widths(tmp_path):
    w = wave.open(str(tmp_path / "x.wav"), "wb")
    w.setnchannels(1)
    w.setsampwidth(4)
    w.setframerate(16000)
    w.writeframes(np.zeros(160, np.int32).tobytes())
    w.close()
    with pytest.raises(ValueError, match="32bit 整数"):
        read_wav_16k_mono(tmp_path / "x.wav")


def test_frames_for_rounds_and_never_returns_zero():
    assert frames_for(FRAME_SEC) == 1
    assert frames_for(0.64) == 20
    assert frames_for(0.0001) == 1


def test_rms_db_of_silence_and_full_scale():
    assert rms_db(bytes(FRAME_BYTES)) == -180.0
    assert rms_db(b"") == -180.0
    loud = np.full(FRAME_BYTES // 2, 32767, np.int16).tobytes()
    assert -0.1 < rms_db(loud) < 0.1


def test_write_wav_round_trips(tmp_path):
    pcm = (np.arange(1600, dtype=np.int16) % 1000).tobytes()
    write_wav(tmp_path / "a.wav", pcm)
    assert read_wav_16k_mono(tmp_path / "a.wav") == pcm


def test_trim_silence_keeps_speech_and_margin():
    sr = SAMPLE_RATE
    x = np.zeros(sr, dtype=np.float32)
    x[sr // 2:sr // 2 + sr // 4] = 0.3
    y = trim_silence(x, sr, threshold_db=-45.0, margin_sec=0.02)
    assert abs(len(y) - (sr // 4 + 2 * int(0.02 * sr))) <= 2


def test_trim_silence_all_silence_returns_empty():
    assert trim_silence(np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE).size == 0


def test_trim_silence_short_input_is_returned_as_is():
    x = np.zeros(5, dtype=np.float32)
    assert trim_silence(x, SAMPLE_RATE).size == x.size


def test_trim_silence_pcm_wrapper_returns_pcm():
    from rawpipe.evals.common import trim_silence as trim_pcm

    pcm = np.zeros(SAMPLE_RATE, np.int16).tobytes()
    loud = (np.ones(SAMPLE_RATE // 4, np.int16) * 3000).tobytes()
    out = trim_pcm(pcm[:SAMPLE_RATE * 2] + loud + pcm[:SAMPLE_RATE * 2])
    assert len(out) < len(pcm[:SAMPLE_RATE * 2] + loud + pcm[:SAMPLE_RATE * 2])
    assert len(out) >= len(loud)
