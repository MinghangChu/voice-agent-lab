#!/usr/bin/env python3
"""下载 W5 的四个 tokenizer，并记录 revision 与文件大小。

    HF_ENDPOINT=https://hf-mirror.com python modules/SpeechLLM/download_models.py
    python modules/SpeechLLM/download_models.py --only wavtokenizer

默认落到 $RAWPIPE_MODELS_DIR/w5-codecs/。WavTokenizer 的官方代码按固定 commit
取到 wavtokenizer-small-75/code/，不在仓库里复制第三方源码。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from huggingface_hub import HfApi, snapshot_download  # noqa: E402

ENDPOINT = os.environ["HF_ENDPOINT"]
MODELS_ROOT = Path(os.environ.get("RAWPIPE_MODELS_DIR", "/root/autodl-tmp/voice-agent-models"))
W5_DIR = MODELS_ROOT / "w5-codecs"
WAVTOKENIZER_REPO = "jishengpeng/WavTokenizer"
WAVTOKENIZER_COMMIT = "5cf440d91ac420ca338f117b7003a77450d64730"
WAVTOKENIZER_FILES = (
    "WavTokenizer_small_320_24k_4096.ckpt",
    "wavtokenizer_smalldata_frame75_3s_nq1_code4096_dim512_kmeans200_attn.yaml",
)

HF_MODELS = {
    "encodec": ("facebook/encodec_24khz", "encodec-24khz", ("*.json", "*.safetensors")),
    "mimi": ("kyutai/mimi", "mimi", ("*.json", "*.safetensors")),
    "dac": ("descript/dac_24khz", "dac-24khz", ("*.json", "*.safetensors")),
    "wavtokenizer": ("novateur/WavTokenizer", "wavtokenizer-small-75", WAVTOKENIZER_FILES),
}


def _files(target: Path) -> dict[str, int]:
    return {
        str(path.relative_to(target)): path.stat().st_size
        for path in sorted(target.rglob("*"))
        if path.is_file() and ".cache" not in path.parts
    }


def _download_wavtokenizer_code(target: Path) -> None:
    code_dir = target / "code"
    if (code_dir / "decoder").is_dir() and (code_dir / "encoder").is_dir():
        return
    archive = target / "wavtokenizer-src.tar.gz"
    url = (f"https://codeload.github.com/{WAVTOKENIZER_REPO}/tar.gz/"
           f"{WAVTOKENIZER_COMMIT}")
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["curl", "-fL", "--retry", "5", "--retry-all-errors", "--connect-timeout", "15",
         "-o", str(archive), url],
        check=True,
    )
    code_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            parts = PurePosixPath(member.name).parts
            if len(parts) < 2 or not parts[0].startswith("WavTokenizer-"):
                continue
            relative = Path(*parts[1:])
            if relative.parts[0] not in ("decoder", "encoder") and relative.name != "LICENSE":
                continue
            destination = code_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, open(destination, "wb") as output:
                shutil.copyfileobj(source, output)
    archive.unlink()
    for cache in code_dir.rglob("__pycache__"):
        shutil.rmtree(cache)


def download(name: str) -> dict:
    repo, directory, patterns = HF_MODELS[name]
    target = W5_DIR / directory
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, local_dir=target, allow_patterns=list(patterns),
                      endpoint=ENDPOINT)
    if name == "wavtokenizer":
        _download_wavtokenizer_code(target)
    info = HfApi(endpoint=ENDPOINT).model_info(repo)
    result = {
        "repo": repo,
        "revision": info.sha,
        "dir": directory,
        "files": _files(target),
    }
    if name == "wavtokenizer":
        result["code_repo"] = WAVTOKENIZER_REPO
        result["code_revision"] = WAVTOKENIZER_COMMIT
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=sorted(HF_MODELS), action="append")
    args = parser.parse_args()
    names = args.only or list(HF_MODELS)
    W5_DIR.mkdir(parents=True, exist_ok=True)
    lock_path = W5_DIR / "models.lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else {"models": {}}
    for name in names:
        print(f"下载 {name} -> {W5_DIR / HF_MODELS[name][1]}", flush=True)
        lock["models"][name] = download(name)
    lock_path.write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    print(f"完成：{lock_path}")


if __name__ == "__main__":
    main()
