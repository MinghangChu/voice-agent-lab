#!/usr/bin/env python3
"""下载本地模型，并记录 sha256。

- ASR / TTS / VAD：hf-mirror.com（HuggingFace 镜像）
- LLM：ModelScope

用法:
    python scripts/download_models.py            # 默认全下（asr / tts / llm / vad / tts-torch / tts-torch-v11-zh）
    python scripts/download_models.py --only tts-torch
    python scripts/download_models.py --only tts-torch-v11-zh
    python scripts/download_models.py --only kb-embedding      # W4：知识库检索模型，95MB
    python scripts/download_models.py --only emotion-zh-bert   # 陪伴：中文情绪分类（BERT-base，409MB）
    python scripts/download_models.py --only emotion-zh-deberta # 陪伴：中文情绪分类（mDeBERTa，1.1GB）
    python scripts/download_models.py --only emotion2vec-base    # 陪伴：中文语音情绪（emotion2vec+ base，1.1GB）
环境变量 RAWPIPE_MODELS_DIR 可改存放目录（默认 /root/autodl-tmp/voice-agent-models）。

已下载且大小一致的文件会跳过，中断后重跑即可续传。
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

MODELS_DIR = Path(os.environ.get("RAWPIPE_MODELS_DIR", "/root/autodl-tmp/voice-agent-models"))
HF = "https://hf-mirror.com"
MS = "https://www.modelscope.cn"

ASR_REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30"
ASR_EN_REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"   # 英语流式识别（--lang en）
# 二次识别（2-pass）：判说完之后，把这句话的音频整个交给离线模型重新识别（--asr-2pass）
ASR2_SENSEVOICE_REPO = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
ASR2_PARAFORMER_REPO = "csukuangfj/sherpa-onnx-paraformer-zh-2023-03-28"
TTS_REPO = "csukuangfj/kokoro-multi-lang-v1_0"
LLM_REPO = "Qwen/Qwen3-4B-Instruct-2507"
VAD_REPO = "onnx-community/silero-vad"
TORCH_TTS_REPO = "hexgrad/Kokoro-82M"       # 官方 torch 版 kokoro（GPU）
TORCH_TTS_VOICES = ("zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
                    "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang")
TORCH_TTS_EN_VOICES = ("af_heart", "am_adam", "bf_emma")     # 美式女声 / 美式男声 / 英式女声
TORCH_TTS_V11_REPO = "hexgrad/Kokoro-82M-v1.1-zh"   # 中文专项：100 个中文音色 + 3 个英语女声
BGE_REPO = "BAAI/bge-small-zh-v1.5"                 # W4：知识库检索用的中文向量模型（CPU）
EMOTION_BERT_REPO = "LXDaugh/chinese-6-emotion-model"        # 陪伴：中文 6 类文本情绪（BERT-base，409MB）
EMOTION_DEBERTA_REPO = "Johnson8187/Chinese-Emotion-Small"   # 陪伴：中文 8 类语调（mDeBERTa-v3-base，1.1GB）
EMOTION2VEC_REPO = "emotion2vec/emotion2vec_plus_base"       # 陪伴：语音情绪（FunASR，model.pt 1.1GB）

# 名称 -> (存放子目录, [(远端路径, 下载地址)])
GROUPS = {
    "asr": ("asr-zipformer-zh-int8", lambda p: f"{HF}/{ASR_REPO}/resolve/main/{p}"),
    "asr-en": ("asr-zipformer-en-int8", lambda p: f"{HF}/{ASR_EN_REPO}/resolve/main/{p}"),
    "asr-2pass-sensevoice": ("asr-sensevoice-int8", lambda p: f"{HF}/{ASR2_SENSEVOICE_REPO}/resolve/main/{quote(p)}"),
    "asr-2pass-paraformer": ("asr-paraformer-zh-int8", lambda p: f"{HF}/{ASR2_PARAFORMER_REPO}/resolve/main/{quote(p)}"),
    "tts-en-voices": ("tts-kokoro-82m-torch", lambda p: f"{HF}/{TORCH_TTS_REPO}/resolve/main/{quote(p)}"),
    "tts": ("tts-kokoro-multi-lang-v1_0", lambda p: f"{HF}/{TTS_REPO}/resolve/main/{quote(p)}"),
    "llm": ("llm-qwen3-4b-instruct-2507", lambda p: f"{MS}/models/{LLM_REPO}/resolve/master/{p}"),
    "vad": ("vad-silero", lambda p: f"{HF}/{VAD_REPO}/resolve/main/onnx/{p}"),   # W2：2.2MB
    # W3：torch 版 kokoro。权重 327MB + 8 个中文音色（每个约 0.5MB）
    "tts-torch": ("tts-kokoro-82m-torch", lambda p: f"{HF}/{TORCH_TTS_REPO}/resolve/main/{quote(p)}"),
    # 中文默认音色（v1.1-zh）：权重 327MB + 100 个中文音色，共约 394MB
    "tts-torch-v11-zh": ("tts-kokoro-v1_1-zh", lambda p: f"{HF}/{TORCH_TTS_V11_REPO}/resolve/main/{quote(p)}"),
    # W4：知识库检索模型，95MB。只要 safetensors 权重和分词器，不要仓库里的旧版 pytorch_model.bin
    "kb-embedding": ("bge-small-zh-v1.5", lambda p: f"{HF}/{BGE_REPO}/resolve/main/{quote(p)}"),
    "emotion-zh-bert": ("emotion-zh-bert", lambda p: f"{HF}/{EMOTION_BERT_REPO}/resolve/main/{quote(p)}"),
    "emotion-zh-deberta": ("emotion-zh-deberta", lambda p: f"{HF}/{EMOTION_DEBERTA_REPO}/resolve/main/{quote(p)}"),
    "emotion2vec-base": (
        "emotion2vec-plus-base",
        lambda p: f"{HF}/{EMOTION2VEC_REPO}/resolve/main/{quote(p)}?download=true",
    ),
}


def http_json(url, tries: int = 8):
    """GET 一个 JSON 接口。hf-mirror 请求太频繁会返回 429，所以退避重试。"""
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == tries:
                raise
            print(f"  接口返回 {e.code}，{attempt * 5}s 后重试", flush=True)
            time.sleep(attempt * 5)


def hf_files(repo, prefix=""):
    """递归列出 HF 仓库里的文件: [(路径, 大小)]。"""
    out = []
    for item in http_json(f"{HF}/api/models/{repo}/tree/main/{prefix}".rstrip("/")):
        if item["type"] == "directory":
            out += hf_files(repo, item["path"])
        elif item.get("size", 0) > 0 and not item["path"].startswith(".git"):
            out.append((item["path"], item["size"]))
    return out


def ms_files(repo):
    data = http_json(f"{MS}/api/v1/models/{repo}/repo/files?Recursive=true")
    return [(f["Path"], f["Size"]) for f in data["Data"]["Files"]
            if f["Type"] == "blob" and f["Size"] > 0]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, size):
    """curl 断点续传下载到 dest.part，完成后改名。"""
    if dest.exists() and dest.stat().st_size == size:
        return "skip"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    t0 = time.time()
    # --speed-limit/--speed-time：20 秒内平均速度低于 1KB/s 就当作挂起，断开后续传重试
    cmd = ["curl", "-fL", "-sS", "-C", "-", "--retry", "30", "--retry-delay", "2",
           "--retry-all-errors", "--speed-limit", "1000", "--speed-time", "20",
           "--connect-timeout", "15", "-o", str(part), url]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # 服务器不支持续传或 .part 损坏时，删掉重下一次
        if proc.returncode == 33 or (part.exists() and part.stat().st_size != size):
            part.unlink(missing_ok=True)
            proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"下载失败 {url}: {proc.stderr.strip()[-200:]}")
    if part.stat().st_size != size:
        raise RuntimeError(f"大小不符 {dest}: {part.stat().st_size} != {size}")
    part.rename(dest)
    mb = size / 1e6
    print(f"  {dest.name:48s} {mb:9.1f}MB  {mb / max(time.time() - t0, 0.1):6.1f}MB/s", flush=True)
    return "ok"


def list_files(name: str) -> list[tuple[str, int]]:
    """列出某个模型的全部文件。清单缓存在本地，重跑时不用再调目录接口（会被限流）。"""
    cache = MODELS_DIR / f".listing-{name}.json"
    if cache.exists():
        return [tuple(x) for x in json.loads(cache.read_text())]
    if name == "llm":
        listing = ms_files(LLM_REPO)
    elif name == "vad":
        # 只要 fp32 的 model.onnx，不要 fp16 / 量化版
        listing = [(Path(p).name, s) for p, s in hf_files(VAD_REPO, "onnx") if p == "onnx/model.onnx"]
    elif name == "tts-torch":
        # 只要模型、config 和 8 个中文音色，不要仓库里其他语言的几十个音色
        wanted = {"config.json", "kokoro-v1_0.pth"}
        wanted |= {f"voices/{v}.pt" for v in TORCH_TTS_VOICES}
        listing = [(p, s) for p, s in hf_files(TORCH_TTS_REPO) if p in wanted]
    elif name == "tts-torch-v11-zh":
        # 只要模型、config 和 voices/ 下的音色（100 个中文 + 3 个英语），不要 samples 和 README
        listing = [(p, s) for p, s in hf_files(TORCH_TTS_V11_REPO)
                   if p in ("config.json", "kokoro-v1_1-zh.pth")
                   or (p.startswith("voices/") and p.endswith(".pt"))]
    elif name == "tts-en-voices":
        # 和 tts-torch 放在同一个目录，只多下几个英语音色
        listing = [(p, s) for p, s in hf_files(TORCH_TTS_REPO) if p in {f"voices/{v}.pt" for v in TORCH_TTS_EN_VOICES}]
    elif name == "kb-embedding":
        wanted = {"config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json",
                  "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
                  "1_Pooling/config.json", "model.safetensors"}
        listing = [(p, s) for p, s in hf_files(BGE_REPO) if p in wanted]
    elif name == "emotion-zh-bert":
        wanted = {"config.json", "id2label.json", "model.safetensors",
                  "tokenizer.json", "tokenizer_config.json", "top_level_summary.json"}
        listing = [(p, s) for p, s in hf_files(EMOTION_BERT_REPO) if p in wanted]
    elif name == "emotion-zh-deberta":
        wanted = {"added_tokens.json", "config.json", "model.safetensors", "spm.model",
                  "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"}
        listing = [(p, s) for p, s in hf_files(EMOTION_DEBERTA_REPO) if p in wanted]
    elif name == "emotion2vec-base":
        wanted = {"model.pt", "config.yaml", "configuration.json", "tokens.txt", "example/test.wav"}
        listing = [(p, s) for p, s in hf_files(EMOTION2VEC_REPO) if p in wanted]
    elif name in ("asr-2pass-sensevoice", "asr-2pass-paraformer"):
        # 只要 int8 的离线模型、词表和许可证，不要 fp32 的 model.onnx（860MB 以上）
        repo = ASR2_SENSEVOICE_REPO if name == "asr-2pass-sensevoice" else ASR2_PARAFORMER_REPO
        listing = [(p, s) for p, s in hf_files(repo) if p in ("model.int8.onnx", "tokens.txt", "LICENSE")]
    elif name == "asr-en":
        # 只要 int8 的流式模型和词表。left-64 / left-128 是两种 lookahead，本机实测准确率相当
        # （同一测试集词错误率 20.2% 对 19.8%），取延迟更短的 left-64
        listing = [(p, s) for p, s in hf_files(ASR_EN_REPO)
                   if p == "tokens.txt" or p.endswith("left-64.int8.onnx")]
    else:
        listing = hf_files(ASR_REPO if name == "asr" else TTS_REPO)
    # 只下模型需要的文件
    listing = [(p, s) for p, s in listing if not p.startswith("test_wavs") and p != "README.md"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(listing))
    return listing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(GROUPS), action="append")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    lock_path = MODELS_DIR / "models.lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {}

    for name in args.only or list(GROUPS):
        subdir, url_of = GROUPS[name]
        root = MODELS_DIR / subdir
        listing = list_files(name)
        total = sum(s for _, s in listing)
        print(f"== {name}: {len(listing)} 个文件, {total / 1e9:.2f}GB -> {root}", flush=True)
        root.mkdir(parents=True, exist_ok=True)

        def job(ps):
            path, size = ps
            try:
                return (path, size, fetch(url_of(path), root / path, size), None)
            except Exception as e:  # noqa: BLE001
                return (path, size, "fail", str(e))

        with ThreadPoolExecutor(args.jobs) as ex:
            results = list(ex.map(job, listing))

        failed = [r for r in results if r[2] == "fail"]
        for path, size, _, err in failed:
            print(f"  FAIL {path}: {err}", file=sys.stderr)
        if failed:
            sys.exit(1)

        # 全部到位后再算校验值，写进 lock 文件
        for path, size, status, _ in results:
            key = f"{subdir}/{path}"
            if lock.get(key, {}).get("size") != size or "sha256" not in lock.get(key, {}):
                print(f"  sha256 {path}", flush=True)
                lock[key] = {"size": size, "sha256": sha256(root / path)}
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n")
        print(f"== {name}: 完成", flush=True)


if __name__ == "__main__":
    main()
