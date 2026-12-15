import json
import subprocess
import sys
import wave
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]


def make_wav(path: Path, seconds: float = 4.0) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))


def replay(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "rawpipe", "replay", *args, "--fake", "--vad", "fake",
         "--vad-script", "0.2-1.2", "--min-silence", "0.3"],
        cwd=LAB, capture_output=True, text=True, timeout=60,
    )


def test_replay_writes_a_complete_session_directory(tmp_path):
    wav = tmp_path / "call.wav"
    make_wav(wav)
    out = tmp_path / "out"

    result = replay(str(wav), "--out", str(out))

    assert result.returncode == 0, result.stderr
    session = out / "call"
    assert {p.name for p in session.iterdir()} == {"trace.jsonl", "session.json", "mic.wav", "reply.wav"}
    trace = json.loads((session / "trace.jsonl").read_text(encoding="utf-8"))
    assert trace["turn"] == 1 and trace["session_start_ms"] >= 0
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    assert meta["end_reason"] == "capture_eof" and meta["turns"] == 1
    assert meta["config"]["services"]["fake"] is True


def test_replay_skips_an_existing_trace(tmp_path):
    wav = tmp_path / "call.wav"
    make_wav(wav, seconds=2.0)
    out = tmp_path / "out"
    assert replay(str(wav), "--out", str(out)).returncode == 0

    result = replay(str(wav), "--out", str(out))

    assert result.returncode == 0, result.stderr
    assert "跳过 call.wav" in result.stdout
    assert len((out / "call" / "trace.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_companion_session_runs_with_fake_services(tmp_path):
    """陪伴 profile 的 CLI 路径：打开人设、跑完会话、结束后走到记忆整理（假服务下禁用抽取）。"""
    wav = tmp_path / "call.wav"
    make_wav(wav)
    out = tmp_path / "out"
    result = subprocess.run(
        [sys.executable, "-m", "rawpipe", "--profile", "companion", "session", str(wav),
         "--out", str(out), "--fake", "--vad", "fake", "--vad-script", "0.2-1.2",
         "--min-silence", "0.3", "--echo-db", "off", "--user", "u1"],
        cwd=LAB, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "[记忆] disabled" in result.stdout
