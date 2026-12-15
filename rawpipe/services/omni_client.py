"""llama-omni-server 的 HTTP/SSE 客户端（W7 与 rawpipe 路线 2 共用）。"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


class ClientError(RuntimeError):
    """服务端返回错误或响应不符合协议。"""


@dataclass(frozen=True)
class DecodeEvent:
    content: str = ""
    is_listen: bool = False
    stop: bool = False
    end_of_turn: bool = False
    raw: dict = field(default_factory=dict)


@dataclass
class OmniClient:
    base_url: str
    init_timeout: float = 600.0
    prefill_timeout: float = 120.0
    decode_timeout: float = 600.0

    def omni_init(
        self,
        *,
        media_type: int,
        duplex_mode: bool,
        output_dir: Path,
        voice_audio: Path | None = None,
        use_tts: bool = True,
        tts_gpu_layers: int = 100,
        token2wav_device: str = "gpu:0",
    ) -> dict:
        payload = {
            "media_type": media_type,
            "use_tts": use_tts,
            "duplex_mode": duplex_mode,
            "output_dir": str(output_dir),
            "tts_gpu_layers": tts_gpu_layers,
            "token2wav_device": token2wav_device,
        }
        if voice_audio is not None:
            payload["voice_audio"] = str(voice_audio)
        return self._post_json("/v1/stream/omni_init", payload, self.init_timeout)

    def prefill(
        self,
        audio_path: Path,
        *,
        cnt: int,
        img_path: Path | None = None,
        text: str | None = None,
        max_slice_nums: int = -1,
    ) -> dict:
        payload: dict = {
            "audio_path_prefix": str(audio_path),
            "cnt": cnt,
        }
        if img_path is not None:
            payload["img_path_prefix"] = str(img_path)
        if text is not None:
            payload["text"] = text
        if max_slice_nums >= 0:
            payload["max_slice_nums"] = max_slice_nums
        return self._post_json("/v1/stream/prefill", payload, self.prefill_timeout)

    def interrupt(self) -> dict:
        """让服务端正在进行的单工生成停下（break_event）。"""
        return self._post_json("/v1/stream/interrupt", {}, 30.0)

    def decode(
        self,
        *,
        round_idx: int | None = None,
        debug_dir: Path | None = None,
    ) -> Iterator[DecodeEvent]:
        payload = {
            "debug_dir": str(debug_dir) if debug_dir is not None else "",
            "round_idx": round_idx if round_idx is not None else -1,
        }
        request = self._request("/v1/stream/decode", payload)
        try:
            response = urllib.request.urlopen(request, timeout=self.decode_timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ClientError(f"decode HTTP {exc.code}: {detail}") from exc
        try:
            for raw_line in response:
                line = raw_line.decode("utf-8").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    event = json.loads(data)
                except ValueError as exc:
                    raise ClientError(f"invalid decode event: {line!r}") from exc
                yield DecodeEvent(
                    content=event.get("content", ""),
                    is_listen=bool(event.get("is_listen", False)),
                    stop=bool(event.get("stop", False)),
                    end_of_turn=bool(event.get("end_of_turn", False)),
                    raw=event,
                )
        finally:
            response.close()

    def _request(self, path: str, payload: dict) -> urllib.request.Request:
        return urllib.request.Request(
            self.base_url + path,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        request = self._request(path, payload)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ClientError(f"{path} HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise ClientError(f"{path} request failed: {exc}") from exc
        try:
            parsed = json.loads(body)
        except ValueError as exc:
            raise ClientError(f"{path} returned non-JSON: {body[:200]!r}") from exc
        if isinstance(parsed, dict) and parsed.get("success") is False:
            raise ClientError(f"{path} failed: {parsed}")
        return parsed
