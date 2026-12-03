"""TTS：把一句话合成语音。

接口：
    sample_rate                 下行音频的采样率
    synthesize(text) -> AsyncIterator[bytes]
        传入一句文本，逐帧吐出 PCM16 单声道音频（每帧 PLAY_FRAME_SEC 秒）。

W1 的「流式」是句子级的：一句话送进来，合成完先把这句的音频吐出去；
LLM 还在生成后面的句子时，前面的已经在播了。
"""

import asyncio
import re
from pathlib import Path
from typing import AsyncIterator, Protocol

import numpy as np

from .audio import PLAY_FRAME_SEC, SAMPLE_RATE, float_to_pcm, iter_frames

# kokoro-multi-lang-v1_0 的中文音色（编号见 sherpa-onnx 文档）
KOKORO_ZH_SPEAKERS = {
    "zf_xiaobei": 45, "zf_xiaoni": 46, "zf_xiaoxiao": 47, "zf_xiaoyi": 48,
    "zm_yunjian": 49, "zm_yunxi": 50, "zm_yunxia": 51, "zm_yunyang": 52,
}
DEFAULT_SPEAKER = "zf_xiaoxiao"

# kokoro 读不了、会报警并跳过的符号。LLM 偶尔还是会输出它们，送进 TTS 前先去掉
UNPRONOUNCEABLE = str.maketrans("", "", "“”‘’\"'《》「」『』【】()（）[]—…~`*#|\\<>")


def clean_for_tts(text: str) -> str:
    """把 LLM 的文本整理成 kokoro 能读的：去掉读不出来的符号，把 20% 改写成 百分之20。"""
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"百分之\1", text)
    return text.translate(UNPRONOUNCEABLE).strip()


class TTS(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> AsyncIterator[bytes]: ...


class FakeTTS:
    """不加载模型的假实现：等一会儿（模拟合成耗时），然后吐出一段 440Hz 的哔声。"""

    sample_rate = SAMPLE_RATE

    def __init__(self, synth_delay: float = 0.12, sec_per_char: float = 0.2):
        self.synth_delay = synth_delay
        self.sec_per_char = sec_per_char

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        await asyncio.sleep(self.synth_delay)
        n = int(SAMPLE_RATE * PLAY_FRAME_SEC)
        frame = float_to_pcm(0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / SAMPLE_RATE))
        for _ in range(max(1, int(len(text) * self.sec_per_char / PLAY_FRAME_SEC))):
            yield frame


class SherpaTTS:
    """kokoro（sherpa-onnx，CPU）。一句合成完再按帧吐出。

    合成耗时和线程数关系很大（本机实测同一句 12 字：2 线程 1193ms，8 线程 548ms），
    所以默认给 8 线程，剩下的核留给 ASR。
    """

    def __init__(self, model_dir: str | Path, speaker: str = DEFAULT_SPEAKER,
                 num_threads: int = 8, speed: float = 1.0):
        import sherpa_onnx

        d = Path(model_dir)
        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                kokoro=sherpa_onnx.OfflineTtsKokoroModelConfig(
                    model=str(d / "model.onnx"),
                    voices=str(d / "voices.bin"),
                    tokens=str(d / "tokens.txt"),
                    data_dir=str(d / "espeak-ng-data"),
                    lexicon=",".join(str(d / f"lexicon-{x}.txt") for x in ("zh", "us-en", "gb-en")),
                    dict_dir=str(d / "dict"),
                    lang="cmn",
                ),
                num_threads=num_threads,
                provider="cpu",
            ),
            # 数字、日期、电话号码的读法规则。不配的话所有数字都会被静默跳过
            # （本机实测「今天是 2026 年 12 月 3 日」会读成「今天是年月日」）
            rule_fsts=",".join(str(d / f) for f in ("phone-zh.fst", "date-zh.fst", "number-zh.fst")),
            max_num_sentences=1,
        )
        self._tts = sherpa_onnx.OfflineTts(config)
        self.sample_rate = self._tts.sample_rate
        self.sid = KOKORO_ZH_SPEAKERS[speaker]
        self.speed = speed

    def synth_sync(self, text: str) -> bytes:
        """同步合成整句，返回 PCM16。"""
        audio = self._tts.generate(clean_for_tts(text), sid=self.sid, speed=self.speed)
        return float_to_pcm(np.asarray(audio.samples, dtype=np.float32))

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        pcm = await asyncio.to_thread(self.synth_sync, text)
        frame_bytes = int(self.sample_rate * PLAY_FRAME_SEC) * 2
        for frame in iter_frames(pcm, frame_bytes):
            yield frame
