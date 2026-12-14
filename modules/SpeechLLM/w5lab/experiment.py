"""执行 W5 对比矩阵，落盘逐条结果、码本统计和元信息。"""

from __future__ import annotations

import gc
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .audio_tokenizers import REGISTRY, SAMPLE_RATE, default_models_dir, load_tokenizer, quantizer_steps, resolve_device
from .eval_set import REPO_ROOT, Clip, build_eval_set, load_audio, resample_audio, write_manifest
from .quality_metrics import SpeechRecognizer, align_waveforms, codebook_stats, log_mel_distance, si_sdr, stoi_score
from .report import aggregate_summary, write_codebook_csv, write_summary_csv, write_summary_md

ASR_16K = 16000


@dataclass
class RunOptions:
    out_dir: Path
    models: tuple[str, ...] = tuple(REGISTRY)
    limit: int | None = None
    device: str = "auto"
    models_dir: Path = field(default_factory=default_models_dir)
    eval_root: Path | None = None
    tts_root: Path | None = None
    save_audio: bool = False


def prepare(options: RunOptions) -> list[Clip]:
    clips = build_eval_set(options.eval_root, options.tts_root)
    if options.limit is not None:
        clips = clips[:options.limit]
    options.out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(clips, options.out_dir / "manifest.csv")
    return clips


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _seconds(wav: np.ndarray, sample_rate: int) -> float:
    return len(wav) / sample_rate


def _models_lock(models_dir: Path) -> dict:
    path = models_dir / "models.lock.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("models", {})


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
            check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _gpu_name() -> str:
    if not torch.cuda.is_available():
        return "CPU"
    return torch.cuda.get_device_name(0)


def _representative_q(name: str) -> int:
    return min(8, REGISTRY[name].spec.max_quantizers)


def _save_sample(out_dir: Path, clip: Clip, model: str, q: int,
                 reference: np.ndarray, reconstruction: np.ndarray) -> None:
    """参考和重建都按 24kHz 保存，方便直接 A/B。"""
    directory = out_dir / "audio" / clip.id
    directory.mkdir(parents=True, exist_ok=True)
    sf.write(directory / "reference.wav", reference, SAMPLE_RATE)
    sf.write(directory / f"{model}_q{q}.wav", reconstruction, SAMPLE_RATE)


def run(options: RunOptions) -> Path:
    clips = prepare(options)
    if not clips:
        raise ValueError("评测集为空")
    if not options.models:
        raise ValueError("至少选择一个 tokenizer")
    device = resolve_device(options.device)
    lock = _models_lock(options.models_dir)
    asr = {lang: SpeechRecognizer(lang) for lang in sorted({clip.language for clip in clips})}
    baseline = {}
    for clip in clips:
        wav16 = load_audio(clip, ASR_16K)
        baseline[clip.id] = asr[clip.language].error(clip.text, asr[clip.language].recognize(wav16))

    sample_ids = ([clip.id for clip in clips if clip.stratum == "fleurs_zh_16k"][:2]
                  + [clip.id for clip in clips if clip.stratum == "kokoro_zh_24k"][:1])
    results_path = options.out_dir / "results.jsonl"
    rows: list[dict] = []
    codebook_rows: list[dict] = []
    model_meta: dict[str, dict] = {}

    with open(results_path, "w", encoding="utf-8") as results_file:
        for model in options.models:
            spec = REGISTRY[model].spec
            started = time.perf_counter()
            tokenizer = load_tokenizer(model, options.models_dir, str(device))
            load_s = time.perf_counter() - started
            steps = quantizer_steps(model)

            # 预热：WavTokenizer 首次 forward 有约 1.6s 的初始化开销
            warm = load_audio(clips[0], SAMPLE_RATE)[:SAMPLE_RATE]
            tokenizer.decode(tokenizer.encode(warm), steps[-1])
            _sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            codes_per_clip: list[np.ndarray] = []
            encode_rtfs: list[float] = []
            decode_rtfs: dict[int, list[float]] = {q: [] for q in steps}
            for index, clip in enumerate(clips, 1):
                wav24 = load_audio(clip, SAMPLE_RATE)
                ref_native = load_audio(clip, clip.sample_rate)
                ref16 = load_audio(clip, ASR_16K)

                _sync(device)
                started = time.perf_counter()
                codes = tokenizer.encode(wav24)
                _sync(device)
                encode_s = time.perf_counter() - started
                codes_per_clip.append(codes)
                encode_rtfs.append(encode_s / _seconds(wav24, SAMPLE_RATE))

                for q in steps:
                    _sync(device)
                    started = time.perf_counter()
                    recon24 = tokenizer.decode(codes, q)
                    _sync(device)
                    decode_s = time.perf_counter() - started
                    decode_rtfs[q].append(decode_s / _seconds(recon24, SAMPLE_RATE))

                    recon_native = resample_audio(recon24, SAMPLE_RATE, clip.sample_rate)
                    recon16 = resample_audio(recon24, SAMPLE_RATE, ASR_16K)
                    ref_native_aligned, recon_native_aligned, delay = align_waveforms(
                        ref_native, recon_native, clip.sample_rate)
                    ref16_aligned, recon16_aligned, _ = align_waveforms(
                        ref16, recon16, ASR_16K)
                    hypothesis = asr[clip.language].recognize(recon16)
                    error = asr[clip.language].error(clip.text, hypothesis)
                    row = {
                        "model": model,
                        "q": q,
                        "clip_id": clip.id,
                        "stratum": clip.stratum,
                        "language": clip.language,
                        "duration_s": round(_seconds(wav24, SAMPLE_RATE), 3),
                        "token_rate": round(spec.token_rate * q, 2),
                        "bitrate_kbps": round(spec.bitrate_kbps(q), 3),
                        "si_sdr_db": round(si_sdr(ref_native_aligned, recon_native_aligned), 4),
                        "stoi": round(stoi_score(ref16_aligned, recon16_aligned, ASR_16K), 4),
                        "log_mel": round(log_mel_distance(
                            ref_native_aligned, recon_native_aligned, clip.sample_rate), 4),
                        "delay_samples": delay,
                        "asr_baseline": round(baseline[clip.id], 4),
                        "asr_error": round(error, 4),
                        "asr_delta": round(error - baseline[clip.id], 4),
                        "encode_ms": round(encode_s * 1000, 2),
                        "decode_ms": round(decode_s * 1000, 2),
                        "encode_rtf": round(encode_s / _seconds(wav24, SAMPLE_RATE), 4),
                        "decode_rtf": round(decode_s / _seconds(recon24, SAMPLE_RATE), 4),
                    }
                    rows.append(row)
                    results_file.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if options.save_audio and clip.id in sample_ids and q == _representative_q(model):
                        _save_sample(options.out_dir, clip, model, q, wav24, recon24)
                print(f"[{model} {index}/{len(clips)}] {clip.id} q={steps} "
                      f"encode={encode_s * 1000:.0f}ms", flush=True)

            stats = codebook_stats(codes_per_clip, spec.codebook_size)
            codebook_rows += [{"model": model, **row} for row in stats]
            peak_gb = (torch.cuda.max_memory_allocated(device) / 1e9
                       if device.type == "cuda" else 0.0)
            lock_entry = lock.get(model, {})
            model_meta[model] = {
                "spec": asdict(spec),
                "revision": lock_entry.get("revision", "—"),
                "code_revision": lock_entry.get("code_revision"),
                "representative_q": _representative_q(model),
                "load_s": round(load_s, 3),
                "encode_rtf": round(float(np.mean(encode_rtfs)), 4),
                "decode_rtf_8": round(float(np.mean(decode_rtfs[
                    _representative_q(model)])), 4),
                "peak_gb": round(peak_gb, 3),
            }
            del tokenizer
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    write_codebook_csv(codebook_rows, options.out_dir / "codebook.csv")
    versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "torchaudio": __import__("torchaudio").__version__,
    }
    meta = {
        "run_id": options.out_dir.name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "device": str(device),
        "gpu": _gpu_name(),
        "versions": versions,
        "clips": len(clips),
        "data": {stratum: sum(1 for c in clips if c.stratum == stratum)
                 for stratum in sorted({c.stratum for c in clips})},
        "command": " ".join(sys.argv),
        "models": model_meta,
    }
    (options.out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_summary_csv(aggregate_summary(rows), options.out_dir / "summary.csv")
    write_summary_md(rows, meta, codebook_rows, options.out_dir / "summary.md")
    return options.out_dir
