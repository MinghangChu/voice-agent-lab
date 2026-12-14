"""hf-mirror 快照采集：模型元数据、config、LICENSE 和许可归一化。"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .candidates import HF_ENDPOINT, Candidate, to_payload

CONFIG_KEYS = {
    "model_type",
    "architectures",
    "hidden_size",
    "num_hidden_layers",
    "vocab_size",
    "num_experts",
    "num_experts_per_tok",
    "num_codebooks",
    "codebook_size",
    "num_quantizers",
    "num_semantic_quantizers",
    "semantic_codebook_size",
    "seconds_per_chunk",
    "position_id_per_seconds",
    "audio_chunk_length",
    "chunk_input",
    "audio_tokenizer_type",
    "audio_tokenizer_sample_rate",
    "streaming_audio_chunk_size",
    "streaming_sliding_window_audio_frame_rate",
    "n_mels",
    "n_codebook_size",
    "bits",
    "quant_method",
    "dim",
    "num_layers",
    "n_q",
    "dep_q",
    "card",
    "text_card",
    "causal",
    "context",
    "codebook_dim",
    "num_attention_heads",
    "num_key_value_heads",
}


class SnapshotError(RuntimeError):
    pass


class HttpFetcher:
    def __init__(self, *, timeout: float = 30.0, retries: int = 4, retry_base_seconds: float = 2.0,
                 delay_seconds: float = 0.25, cache_dir: Path | None = None):
        self.timeout = timeout
        self.retries = retries
        self.retry_base_seconds = retry_base_seconds
        self.delay_seconds = delay_seconds
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._last_request = 0.0
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / (hashlib.sha256(url.encode("utf-8")).hexdigest() + ".body")

    def _fetch_text(self, url: str) -> str | None:
        cache_path = self._cache_path(url)
        if cache_path is not None and cache_path.is_file():
            return cache_path.read_text(encoding="utf-8")
        last_error: Exception | None = None
        for attempt in range(self.retries):
            if self.delay_seconds:
                wait = self.delay_seconds - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
            self._last_request = time.monotonic()
            request = urllib.request.Request(url, headers={"User-Agent": "voice-agent-lab-w6"})
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    body = response.read().decode("utf-8")
                if body.strip() == "Entry not found":
                    return None
                if cache_path is not None:
                    cache_path.write_text(body, encoding="utf-8")
                return body
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return None
                if exc.code not in (429, 500, 502, 503, 504):
                    raise SnapshotError(f"HTTP {exc.code}: {url}") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = exc
            if attempt + 1 < self.retries:
                time.sleep(self.retry_base_seconds * (2 ** attempt))
        raise SnapshotError(f"请求失败: {url}: {last_error}")

    def get_json(self, url: str) -> dict:
        text = self._fetch_text(url)
        if text is None:
            raise SnapshotError(f"资源不存在: {url}")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise SnapshotError(f"JSON 解析失败: {url}") from exc

    def get_text(self, url: str) -> str | None:
        return self._fetch_text(url)


def parse_repo_metadata(meta: dict) -> dict:
    card = meta.get("cardData") or {}
    siblings = meta.get("siblings") or []
    files = []
    for sibling in siblings:
        name = sibling.get("rfilename")
        if name is None:
            continue
        size = sibling.get("size")
        files.append({
            "name": name,
            "size_gb": round(size / 1e9, 2) if isinstance(size, (int, float)) else None,
        })
    license_files = [
        entry["name"] for entry in files
        if Path(entry["name"]).name.lower() in {"license", "license.txt", "license.md", "notice", "notice.txt"}
    ]
    gguf_files = [entry for entry in files if entry["name"].lower().endswith(".gguf")]
    tags = meta.get("tags") or []
    declared_license = card.get("license")
    if declared_license is None:
        for tag in tags:
            if isinstance(tag, str) and tag.startswith("license:"):
                declared_license = tag.split(":", 1)[1]
                break
    used_storage = meta.get("usedStorage")
    params = (meta.get("safetensors") or {}).get("total")
    return {
        "repo_id": meta.get("id"),
        "revision": meta.get("sha"),
        "created_at": meta.get("createdAt"),
        "last_modified": meta.get("lastModified"),
        "downloads": meta.get("downloads"),
        "likes": meta.get("likes"),
        "params": params,
        "storage_gb": round(used_storage / 1e9, 2) if used_storage is not None else None,
        "declared_license": declared_license,
        "declared_license_name": card.get("license_name"),
        "license_link": card.get("license_link"),
        "license_files": license_files,
        "gguf_files": gguf_files,
        "file_count": len(files),
    }


def normalize_license(declared: str | None, license_name: str | None, license_text: str | None) -> dict:
    raw = (declared or "").strip().lower()
    name = (license_name or "").strip().lower()
    text = (license_text or "").lower()
    if name == "qwen-research" or "qwen research license" in text:
        license_id = "Qwen Research License"
        status = "non_commercial"
        allowed = False
        notes = "Qwen Research License（第 2 条：仅限非商业研究/评估；商用需另行申请许可）"
    elif name == "lfm1.0" or "lfm open license" in text:
        license_id = "LFM Open License v1.0"
        status = "allowed_with_conditions"
        allowed = True
        notes = "LFM Open License v1.0（Section 5：年营收低于 1000 万美元（$10 million）的实体可商用；超过阈值未授权）"
    elif raw == "apache-2.0" or name == "apache-2.0":
        license_id = "Apache-2.0"
        status = "allowed"
        allowed = True
        notes = "Apache-2.0：允许商用、修改、分发，需保留声明"
    elif raw == "mit" or name == "mit":
        license_id = "MIT"
        status = "allowed"
        allowed = True
        notes = "MIT：允许商用、修改、分发，需保留声明"
    elif raw == "cc-by-4.0" or name == "cc-by-4.0":
        license_id = "CC-BY-4.0"
        status = "allowed"
        allowed = True
        notes = "CC-BY-4.0：允许商用，需署名"
    elif "nc" in raw or "-nc" in name:
        license_id = "CC-BY-NC-4.0" if "4.0" in raw else "CC-BY-NC"
        status = "non_commercial"
        allowed = False
        notes = "非商业许可，不能用于商业链路"
    else:
        license_id = "Unknown"
        status = "unknown"
        allowed = None
        notes = f"许可未知或缺失（declared={declared!r}, license_name={license_name!r}），需要人工核对"
    return {
        "id": license_id,
        "declared": declared,
        "declared_name": license_name,
        "commercial_status": status,
        "commercial_allowed": allowed,
        "notes": notes,
    }


def summarize_config(config: dict) -> dict:
    summary: dict[str, object] = {}

    def walk(node: dict, prefix: str) -> None:
        for key, value in node.items():
            path = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                walk(value, path)
            elif key in CONFIG_KEYS and isinstance(value, (str, int, float, bool)):
                summary[path] = value

    walk(config, "")
    return summary


def _pick_license_file(repo_metadata: dict) -> str | None:
    for wanted in ("license", "license.txt", "license.md"):
        for name in repo_metadata.get("license_files", []):
            if Path(name).name.lower() == wanted:
                return name
    for name in repo_metadata.get("license_files", []):
        if Path(name).name.lower().startswith("license"):
            return name
    return None


def snapshot_candidate(candidate: Candidate, fetcher, endpoint: str = HF_ENDPOINT,
                       fetched_at: str | None = None) -> dict:
    fetched_at = fetched_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    primary_meta = fetcher.get_json(f"{endpoint}/api/models/{candidate.repo_id}?blobs=true")
    primary = parse_repo_metadata(primary_meta)

    variant_metas = {}
    for variant in candidate.variants:
        meta = fetcher.get_json(f"{endpoint}/api/models/{variant.repo_id}?blobs=true")
        parsed = parse_repo_metadata(meta)
        variant_metas[variant.label] = parsed

    license_file = _pick_license_file(primary)
    license_text = None
    license_info = {"found": False, "name": None, "sha256": None, "url": None}
    if license_file is not None:
        url = f"{endpoint}/{candidate.repo_id}/resolve/{primary['revision']}/{license_file}"
        license_text = fetcher.get_text(url)
        if license_text is not None:
            license_info = {
                "found": True,
                "name": license_file,
                "sha256": hashlib.sha256(license_text.encode("utf-8")).hexdigest(),
                "url": url,
            }
        else:
            license_info.update({"name": license_file, "url": url})

    normalized = normalize_license(primary.get("declared_license"),
                                   primary.get("declared_license_name"), license_text)

    config_info = {"found": False, "source_repo_id": None, "sha256": None, "summary": {}, "url": None}
    config_sources = [(candidate.repo_id, primary)] + [
        (variant.repo_id, variant_metas[variant.label]) for variant in candidate.variants
    ]
    for repo_id, repo_meta in config_sources:
        url = f"{endpoint}/{repo_id}/resolve/{repo_meta['revision']}/config.json"
        text = fetcher.get_text(url)
        if text is None:
            continue
        try:
            config = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SnapshotError(f"config.json 解析失败: {url}") from exc
        config_info = {
            "found": True,
            "source_repo_id": repo_id,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "summary": summarize_config(config),
            "url": url,
        }
        break

    record = to_payload(candidate)
    record["snapshot"] = {
        "fetched_at": fetched_at,
        "endpoint": endpoint,
        "primary": primary,
        "variants": variant_metas,
        "license": {
            "declared": primary.get("declared_license"),
            "declared_name": primary.get("declared_license_name"),
            "normalized": normalized,
            "file": license_info,
        },
        "config": config_info,
    }
    return record
