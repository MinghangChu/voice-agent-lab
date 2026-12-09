"""单独验证三个模块（不经过管道）：python -m rawpipe check asr|llm|tts。

每个模块各自加载、各自计时，先确认它们能在这台机器上跑起来、数字是多少，
再去接管道。出了问题能立刻知道是模型的问题还是管道的问题。
"""

import asyncio
import json
import re
from pathlib import Path

import numpy as np

from .audio import FRAME_SEC, WaveWriter, iter_frames, read_wav_16k_mono, resample
from .endpoint import segments_from_flags
from .questions import QUESTIONS
from .tracing import now


def cer(ref: str, hyp: str) -> float:
    """字错误率（先去掉标点和空白再算编辑距离）。"""
    strip = lambda s: re.sub(r"[\s，。、！？!?；;：:,.]", "", s)
    ref, hyp = strip(ref), strip(hyp)
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i                  # prev = 左上角那一格（对角线）
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1,               # 删
                      d[j - 1] + 1,           # 插
                      prev + (r != h))        # 对角线：相同则 0，不同则替换
            prev, d[j] = d[j], cur
    return d[len(hyp)] / max(len(ref), 1)


def wer(ref: str, hyp: str) -> float:
    """词错误率：小写、去标点、按空白切词后算编辑距离（英语用）。

    保留词内部的撇号（don't 和 dont 算错一个词），和常见的 WER 评分口径一致。
    """
    norm = lambda s: re.sub(r"[^a-z0-9' ]+", " ", s.lower()).split()
    ref, hyp = norm(ref), norm(hyp)
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(len(ref), 1)


async def check_asr(root: Path, questions_dir: Path, realtime: bool, stt2=None) -> None:
    """3a：按实时速度喂 5 段提问，看 partial 什么时候出来、最终文本对不对。

    给了 stt2（--asr-2pass）时，再用离线模型把同一段音频识别一遍，打印两遍的字错误率和耗时对比。
    这里喂的是整个文件（含首尾静音），和会话里只喂这一句话相比会略慢一点。
    """
    from .stt import SherpaSTT

    t0 = now()
    stt = SherpaSTT(root / "asr-zipformer-zh-int8")
    print(f"ASR 加载 {now() - t0:.2f}s（CPU，2 线程）")
    manifest = json.loads((questions_dir / "questions.json").read_text(encoding="utf-8"))
    errors = []
    errors2 = []
    for item in manifest:
        pcm = read_wav_16k_mono(questions_dir / item["file"])
        duration = len(pcm) / 2 / 16000
        stt.reset()
        t0, last, updates, busy, first_partial = now(), "", 0, 0.0, None
        for i, frame in enumerate(iter_frames(pcm)):
            s = now()
            text = await stt.feed(frame)
            busy += now() - s
            if text != last:
                updates += 1
                last = text
                if first_partial is None and text:
                    first_partial = now() - t0
            if realtime:
                await asyncio.sleep(max(0, t0 + (i + 1) * FRAME_SEC - now()))
        s = now()
        final = await stt.finish()
        busy += now() - s
        errors.append(cer(item["text"], final))
        second, second_ms = None, None
        if stt2 is not None:
            s = now()
            second = await stt2.recognize(pcm)
            second_ms = (now() - s) * 1000
            errors2.append(cer(item["text"], second))
        print(f"\n{item['file']}  {duration:.1f}s")
        print(f"  参考：{item['text']}")
        print(f"  识别：{final}")
        if second is not None:
            print(f"  二次：{second}")
        print(f"  首个 partial @{first_partial if first_partial is None else round(first_partial, 2)}s"
              f"｜partial 更新 {updates} 次｜解码总耗时 {busy:.2f}s（RTF {busy / duration:.3f}）")
        if second_ms is not None:
            print(f"  二次识别耗时 {second_ms:.0f}ms｜字错误率 {errors2[-1]:.1%}")
    if errors2:
        print(f"\n5 段平均字错误率：流式 {np.mean(errors):.1%}，二次识别 {np.mean(errors2):.1%}")
    else:
        print(f"\n5 段平均字错误率：{np.mean(errors):.1%}")


async def check_llm(root: Path) -> None:
    """3b：流式生成，测首 token 延迟和每秒 token 数。"""
    from .llm import LocalQwenLLM

    t0 = now()
    llm = LocalQwenLLM(root / "llm-qwen3-4b-instruct-2507")
    print(f"LLM 加载 {now() - t0:.1f}s，权重显存 {llm.vram_gb:.2f}GB")
    try:
        import torch
        torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        torch = None
    for i, q in enumerate(QUESTIONS[:2], 1):
        t0, first, n = now(), None, 0
        text = ""
        async for chunk in llm.stream(q):
            if first is None:
                first = now()
            n += 1
            text += chunk
        total = now() - t0
        gen = total - (first - t0)
        print(f"\n问：{q}\n答：{text}")
        print(f"  首 token {1000 * (first - t0):.0f}ms｜{n} 段 / {gen:.2f}s ≈ {n / gen:.1f} 段/s")
    if torch is not None:
        print(f"\n峰值显存：{torch.cuda.max_memory_allocated() / 1e9:.2f}GB")


async def check_tts(root: Path, speaker: str, out: Path,
                    backend: str = "sherpa", device: str = "cuda",
                    tts_dir: str = "tts-kokoro-82m-torch") -> None:
    """3c：合成几句，测合成耗时和速度；顺便把当前模型的全部音色各合成一句供试听。"""
    from .tts import KokoroTorchTTS, SherpaTTS

    t0 = now()
    if backend == "torch":
        tts = KokoroTorchTTS(root / tts_dir, speaker=speaker, device=device)
        print(f"TTS 加载 {now() - t0:.1f}s，采样率 {tts.sample_rate}Hz，设备 {tts.device}")
    else:
        tts = SherpaTTS(root / "tts-kokoro-multi-lang-v1_0", speaker=speaker)
        print(f"TTS 加载 {now() - t0:.1f}s，采样率 {tts.sample_rate}Hz，线程数 {tts.num_threads}")
    out.mkdir(parents=True, exist_ok=True)
    for text in ["你好，我是一个语音助手。", *QUESTIONS]:
        t0 = now()
        pcm = tts.synth_sync(text)
        sec = now() - t0
        audio = len(pcm) / 2 / tts.sample_rate
        print(f"  {len(text):2d}字 合成 {sec * 1000:6.0f}ms → 音频 {audio:4.1f}s（RTF {sec / audio:.3f}） {text[:14]}…")
    names = tts.list_speakers()
    print(f"\n{len(names)} 个音色（同一句话），请试听后选一个：")
    text = "你好，我是一个语音助手，很高兴认识你。"
    for name in names:
        tts.set_speaker(name)
        pcm = tts.synth_sync(text)
        w = WaveWriter(out / f"voice_{name}.wav", tts.sample_rate)
        w.write(pcm)
        w.close()
        print(f"  {out / f'voice_{name}.wav'}")


def make_questions(root: Path, speaker: str, out: Path,
                   backend: str = "sherpa", device: str = "cuda",
                   tts_dir: str = "tts-kokoro-82m-torch") -> None:
    """用 kokoro 把 5 个问题合成 16k 单声道 WAV，当作用户说的话。"""
    from .tts import KokoroTorchTTS, SherpaTTS

    if backend == "torch":
        tts = KokoroTorchTTS(root / tts_dir, speaker=speaker, device=device)
    else:
        tts = SherpaTTS(root / "tts-kokoro-multi-lang-v1_0", speaker=speaker)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, text in enumerate(QUESTIONS, 1):
        pcm = tts.synth_sync(text)
        x = np.frombuffer(pcm, np.int16)
        x16 = np.round(resample(x, tts.sample_rate, 16000)).astype(np.int16)
        w = WaveWriter(out / f"q{i}.wav", 16000)
        for frame in iter_frames(x16.tobytes()):
            w.write(frame)
        w.close()
        manifest.append({"file": f"q{i}.wav", "text": text, "seconds": round(w.seconds, 2)})
        print(f"  {out / f'q{i}.wav'}  {w.seconds:.1f}s  {text}")
    (out / "questions.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_vad(root: Path, wavs: list[Path]) -> None:
    """W2：单独验证 VAD。两个实现各跑一遍，对比检出的语音段；再看静音、噪声、单帧耗时。"""
    from .vad import EnergyVAD, SileroVAD, vad_cost

    t0 = now()
    silero = SileroVAD(root / "vad-silero" / "model.onnx")
    print(f"Silero 加载 {now() - t0:.2f}s（CPU）")
    for wav in wavs:
        pcm = read_wav_16k_mono(wav)
        frames = list(iter_frames(pcm))
        out = {}
        for name, vad in (("Silero", silero), ("能量", EnergyVAD())):
            vad.reset()
            out[name] = segments_from_flags([vad.feed(f) for f in frames])
        print(f"\n{wav.name}  {len(pcm) / 32000:.2f}s")
        print(f"  Silero：{out['Silero']}")
        print(f"  能量  ：{out['能量']}")
        a, b = out["Silero"], out["能量"]
        if a and b:
            print(f"  起点相差 {abs(a[0][0] - b[0][0]) * 1000:.0f}ms，"
                  f"终点相差 {abs(a[-1][1] - b[-1][1]) * 1000:.0f}ms")

    print("\n不该检出的：")
    rng = np.random.default_rng(0)
    cases = [("纯静音 3s", bytes(16000 * 3 * 2))]
    for amp in (30, 300, 3000):
        cases.append((f"白噪声 3s（幅度 ±{amp}）", rng.integers(-amp, amp, 16000 * 3).astype(np.int16).tobytes()))
    for label, pcm in cases:
        row = []
        for name, vad in (("Silero", silero), ("能量", EnergyVAD())):
            vad.reset()
            flags = [vad.feed(f) for f in iter_frames(pcm)]
            row.append(f"{name} 有声 {sum(flags)}/{len(flags)} 帧")
        print(f"  {label}：" + "，".join(row))
    pcm = read_wav_16k_mono(wavs[0])
    print(f"\n单帧耗时：Silero {vad_cost(silero, pcm) * 1000:.2f}ms，能量 {vad_cost(EnergyVAD(), pcm) * 1000:.3f}ms（一帧是 32ms）")
