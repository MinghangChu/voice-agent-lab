"""STT：流式语音识别。

接口（三个方法）：
    reset()            一轮开始前调用，清掉上一轮的状态
    feed(frame) -> str 喂一帧音频（16k、16bit、单声道、32ms），返回当前的 partial 文本（没有就返回空串）
    finish() -> str    本轮音频喂完了，返回最终文本

sherpa-onnx 的识别是同步的 CPU 计算，直接在事件循环里调用会把其他协程卡住，
所以每个方法都丢到线程里执行（asyncio.to_thread）。
"""

import asyncio
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import SAMPLE_RATE, pcm_to_float


class STT(Protocol):
    def reset(self) -> None: ...

    async def feed(self, frame: bytes) -> str: ...

    async def finish(self) -> str: ...


class FakeSTT:
    """不加载模型的假实现，用来测管道。喂到第 partial_after 帧后开始返回 partial。"""

    def __init__(self, text: str = "你好，请用一句话介绍一下你自己。",
                 partial_after: int = 8, cost_per_frame: float = 0.001):
        self.text = text
        self.partial_after = partial_after
        self.cost_per_frame = cost_per_frame
        self.n = 0

    def reset(self) -> None:
        self.n = 0

    async def feed(self, frame: bytes) -> str:
        await asyncio.sleep(self.cost_per_frame)
        self.n += 1
        return self.text[:5] if self.n >= self.partial_after else ""

    async def finish(self) -> str:
        await asyncio.sleep(0.05)
        return self.text


class SherpaSTT:
    """流式 Zipformer（sherpa-onnx，CPU）。

    用法是「喂一点、解一点」：
        stream.accept_waveform() 把音频追加进流里
        recognizer.is_ready()   攒够一个解码块了没
        recognizer.decode_stream()  解一个块
        recognizer.get_result() 当前已识别出的文本（partial）
    最后 stream.input_finished() 表示没有更多音频了，再把剩下的解完就是最终结果。

    结束前要补一小段静音（tail_sec）：流式模型靠「后面的音频」来判断当前这个字是什么，
    不补的话句尾会丢字（本机实测字错误率 18.2% → 10.3%）。
    """

    def __init__(self, model_dir: str | Path, num_threads: int = 2, tail_sec: float | None = None,
                 lang: str = "zh"):
        if tail_sec is None:
            # 英语模型要看约 0.6 秒的「后面的音频」才肯出当前这个字，0.5 秒不够：
            # Full-Duplex-Bench 的英语句子上实测句尾会被截掉（hobby -> hobb、Thursday -> thur）
            tail_sec = 0.5 if lang == "zh" else 1.0
        self.tail_sec = tail_sec
        import sherpa_onnx  # 延迟导入：用假实现时不需要装它

        d = Path(model_dir)
        if lang == "en":
            # 英语模型的文件名带 epoch 和 lookahead（left-64），和中文模型不一样
            p = "epoch-99-avg-1-chunk-16-left-64.int8.onnx"
            files = {"encoder": f"encoder-{p}", "decoder": f"decoder-{p}", "joiner": f"joiner-{p}"}
        else:
            files = {"encoder": "encoder.int8.onnx", "decoder": "decoder.onnx", "joiner": "joiner.int8.onnx"}
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=str(d / files["encoder"]),
            decoder=str(d / files["decoder"]),
            joiner=str(d / files["joiner"]),
            num_threads=num_threads,
            provider="cpu",
            decoding_method="greedy_search",
            enable_endpoint_detection=False,     # 端点检测是 W2 的内容，W1 由外部告诉它「说完了」
        )
        self._stream = None
        self.reset()
        self._finish_sync()   # 预热：第一次解码有初始化开销（实测 ~90ms，之后 ~45ms）
        self.reset()

    def reset(self) -> None:
        self._stream = self._rec.create_stream()

    def _feed_sync(self, frame: bytes) -> str:
        s = self._stream
        s.accept_waveform(SAMPLE_RATE, pcm_to_float(frame))
        while self._rec.is_ready(s):
            self._rec.decode_stream(s)
        return self._rec.get_result(s)

    def _finish_sync(self) -> str:
        s = self._stream
        s.accept_waveform(SAMPLE_RATE, np.zeros(int(self.tail_sec * SAMPLE_RATE), dtype=np.float32))
        s.input_finished()
        while self._rec.is_ready(s):
            self._rec.decode_stream(s)
        return self._rec.get_result(s)

    async def feed(self, frame: bytes) -> str:
        return await asyncio.to_thread(self._feed_sync, frame)

    async def finish(self) -> str:
        return await asyncio.to_thread(self._finish_sync)
