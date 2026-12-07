"""TTS：把一句话合成语音。

接口：
    sample_rate                 下行音频的采样率
    synthesize(text, should_stop=None) -> AsyncIterator[bytes]
        传入一句文本，逐帧吐出 PCM16 单声道音频（每帧 PLAY_FRAME_SEC 秒）。
        should_stop 是 W2 加的停止开关：合成线程取消不了，sherpa-onnx 的 callback 返回 0
        可以让 generate 提前返回；返回之后是否真的少合成，取决于 callback 被调用的粒度。
        实测 kokoro 合成一句话只调 1~3 次 callback（一句话 12~33 个字），所以停不到句子中间，
        正在合成的那一句还是会合成完（0.5~1.8 秒），只是合成完之后的音频会被丢掉。

W1 的「流式」是句子级的：一句话送进来，合成完先把这句的音频吐出去；
LLM 还在生成后面的句子时，前面的已经在播了。

两个真实现：
    SherpaTTS       sherpa-onnx 的 kokoro，CPU（W1/W2 原来的默认）
    KokoroTorchTTS  官方 torch 实现的 Kokoro-82M，默认 GPU；同一份权重，实测快 7~16 倍。
                    torch 版原始输出前后有约 0.4s / 0.7s 数字静音，合成后要 trim_silence。
"""

import asyncio
import json
import re
import warnings
from pathlib import Path
from typing import AsyncIterator, Protocol

import numpy as np

from .audio import PLAY_FRAME_SEC, SAMPLE_RATE, float_to_pcm, iter_frames
from .tracing import now

# kokoro-multi-lang-v1_0 的中文音色（编号见 sherpa-onnx 文档）
KOKORO_ZH_SPEAKERS = {
    "zf_xiaobei": 45, "zf_xiaoni": 46, "zf_xiaoxiao": 47, "zf_xiaoyi": 48,
    "zm_yunjian": 49, "zm_yunxi": 50, "zm_yunxia": 51, "zm_yunyang": 52,
}
DEFAULT_SPEAKER = "zf_xiaoxiao"
# 英语音色（--lang en，只有 torch 版）：美式女声 / 美式男声 / 英式女声。值是 KPipeline 的 lang_code
KOKORO_EN_SPEAKERS = {"af_heart": "b", "am_adam": "b", "bf_emma": "a"}
DEFAULT_SPEAKER_EN = "af_heart"

# torch 版 kokoro（GPU）的模型文件，由 scripts/download_models.py 下到 tts-kokoro-82m-torch/
KOKORO_TORCH_REPO = "hexgrad/Kokoro-82M"
KOKORO_TORCH_MODEL = "kokoro-v1_0.pth"
KOKORO_TORCH_SAMPLE_RATE = 24000

# kokoro 读不了、会报警并跳过的符号。LLM 偶尔还是会输出它们，送进 TTS 前先去掉
UNPRONOUNCEABLE = str.maketrans("", "", "“”‘’\"'《》「」『』【】()（）[]—…~`*#|\\<>")
# 英语要留下撇号：删掉的话 don't、I'm 会被读错。其他符号照删
UNPRONOUNCEABLE_EN = str.maketrans("", "", "“”‘’\"《》「」『』【】()（）[]—…~`*#|\\<>")


def default_speaker(lang: str) -> str:
    return DEFAULT_SPEAKER_EN if lang == "en" else DEFAULT_SPEAKER


def clean_for_tts(text: str, lang: str = "zh") -> str:
    """把 LLM 的文本整理成 kokoro 能读的：去掉读不出来的符号，把 20% 改写成读得出来的写法。"""
    if lang == "en":
        text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", text)
        return text.translate(UNPRONOUNCEABLE_EN).strip()
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"百分之\1", text)
    return text.translate(UNPRONOUNCEABLE).strip()


class TTS(Protocol):
    sample_rate: int

    def synthesize(self, text: str, should_stop=None) -> AsyncIterator[bytes]: ...


class FakeTTS:
    """不加载模型的假实现：等一会儿（模拟合成耗时），然后吐出一段 440Hz 的哔声。"""

    sample_rate = SAMPLE_RATE

    def __init__(self, synth_delay: float = 0.12, sec_per_char: float = 0.2):
        self.synth_delay = synth_delay
        self.sec_per_char = sec_per_char

    async def synthesize(self, text: str, should_stop=None) -> AsyncIterator[bytes]:
        await asyncio.sleep(self.synth_delay)
        n = int(SAMPLE_RATE * PLAY_FRAME_SEC)
        frame = float_to_pcm(0.1 * np.sin(2 * np.pi * 440 * np.arange(n) / SAMPLE_RATE))
        for _ in range(max(1, int(len(text) * self.sec_per_char / PLAY_FRAME_SEC))):
            if should_stop and should_stop():
                return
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
        self.num_threads = num_threads
        self.callback_calls = 0            # 最近一次合成里 callback 被调用了几次（看停止开关的粒度）
        self.generate_ends: list[float] = []       # 合成线程每次返回的时刻
        self.synthesizing = False                  # 合成线程此刻是不是还在跑。由线程自己维护

    def set_speaker(self, name: str) -> None:
        self.sid = KOKORO_ZH_SPEAKERS[name]

    def synth_sync(self, text: str, should_stop=None) -> bytes:
        """同步合成整句，返回 PCM16。should_stop 返回 True 时让 generate 提前返回。"""
        calls = [0]

        def callback(samples, progress):
            calls[0] += 1
            return 0 if should_stop and should_stop() else 1

        self.synthesizing = True
        try:
            audio = self._tts.generate(clean_for_tts(text), sid=self.sid, speed=self.speed,
                                       callback=callback if should_stop else None)
        finally:
            self.callback_calls = calls[0]
            self.generate_ends.append(now())
            self.synthesizing = False
        return float_to_pcm(np.asarray(audio.samples, dtype=np.float32))

    async def synthesize(self, text: str, should_stop=None) -> AsyncIterator[bytes]:
        pcm = await asyncio.to_thread(self.synth_sync, text, should_stop)
        frame_bytes = int(self.sample_rate * PLAY_FRAME_SEC) * 2
        for frame in iter_frames(pcm, frame_bytes):
            yield frame


def trim_silence(x: np.ndarray, sample_rate: int, threshold_db: float = -45.0,
                 margin_sec: float = 0.02) -> np.ndarray:
    """裁掉首尾的数字静音，首尾各保留 margin_sec 的余量。

    torch 版 kokoro 每句会带约 0.4s 前静音 + 0.7s 后静音（实测电平约 -100dB）。
    不裁的话首字反而比 sherpa 慢；裁完 3 字句从 1.67s 降到约 0.63s。
    有声/无声按 10ms 一帧的 RMS 判断，阈值默认 -45dB（语音约 -18dB，余量很大）。
    """
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    frame = max(1, int(sample_rate * 0.01))
    n = x.size // frame
    if n == 0:
        return x
    frames = x[:n * frame].reshape(n, frame).astype(np.float64)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-12)
    voiced = np.flatnonzero(db > threshold_db)
    if voiced.size == 0:
        return x[:0]                       # 整句都是静音：不吐音频，交给状态机按「没播的音频」处理
    start = max(0, int(voiced[0] * frame - margin_sec * sample_rate))
    end = min(x.size, int((voiced[-1] + 1) * frame + margin_sec * sample_rate))
    return x[start:end]


class KokoroTorchTTS:
    """Kokoro-82M 的官方 torch 实现，默认放在 GPU 上。一句合成完再按帧吐出。

    和 SherpaTTS 用的是同一份 Kokoro-82M 权重、同一套中文音色名（zf_xiaoxiao 等），
    区别是走 torch + CUDA：
      - 实测 3~33 字一句 56~109ms（2080 Ti），比 sherpa CPU 快 7~16 倍；
      - 非自回归，整句一次前向，所以停止开关也只能在一句合成完之后生效；
        不过一句只要约 0.1s，比 sherpa 的 0.5~1.8s 短很多；
      - 原始输出前后各有约 0.4s / 0.7s 的数字静音，必须裁掉（trim_silence）；
      - 和本项目的 Qwen3-4B 共驻约多占 0.6GB 显存，实测并发时 TTS 98→150ms，
        LLM 首 token 只慢 6ms。

    模型目录（tts-kokoro-82m-torch/）需要包含 kokoro-v1_0.pth、config.json 和
    voices/<音色>.pt；scripts/download_models.py --only tts-torch 会下齐 8 个中文音色。
    """

    sample_rate = KOKORO_TORCH_SAMPLE_RATE

    def __init__(self, model_dir: str | Path, speaker: str = DEFAULT_SPEAKER,
                 device: str = "cuda", speed: float = 1.0,
                 trim_db: float | None = -45.0, trim_margin: float = 0.02,
                 warmup: bool = True, lang: str = "zh"):
        import torch
        from kokoro import KModel, KPipeline

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            print("[TTS] CUDA 不可用，Kokoro 回退到 CPU", flush=True)
            device = "cpu"

        d = Path(model_dir)
        config = json.loads((d / "config.json").read_text(encoding="utf-8"))
        self._torch = torch
        self._model_dir = d
        self.device = device
        self.speed = speed
        self.trim_db = trim_db
        self.trim_margin = trim_margin
        # config 直接传 dict、model 传本地路径：这样构造时不访问 HuggingFace
        with warnings.catch_warnings():
            # kokoro 的模型定义在 torch 2.7 上会报这两条已知警告，不影响结果
            warnings.filterwarnings("ignore", message="dropout option adds dropout after all but last recurrent layer")
            warnings.filterwarnings("ignore", message="`torch.nn.utils.weight_norm` is deprecated")
            try:
                self._model = KModel(repo_id=KOKORO_TORCH_REPO, config=config,
                                     model=str(d / KOKORO_TORCH_MODEL)).to(device).eval()
            except torch.cuda.OutOfMemoryError as e:
                raise RuntimeError(
                    "Kokoro 上 GPU 时显存不足；用 --tts-device cpu，或先给显存腾位置") from e
        self.lang = lang
        # 英语走 misaki 的英语 G2P（美式 b / 英式 a，按音色定），中文走 z
        self._pipeline = KPipeline(lang_code="z", repo_id=KOKORO_TORCH_REPO, model=self._model)
        self._voice = None
        self.speaker = ""
        self.set_speaker(speaker)
        self.callback_calls = 0     # torch 版没有 callback；这里记最近一次合成被切成几段
        self.generate_ends: list[float] = []       # 合成线程每次返回的时刻
        self.synthesizing = False                  # 合成线程此刻是不是还在跑。由线程自己维护
        if warmup:
            # 第一次前向要做 CUDA kernel 初始化，jieba 词表也要先建好；
            # 不预热的话第一轮对话会背这几百毫秒
            self.synth_sync("你好。" if lang == "zh" else "Hello.")

    def set_speaker(self, name: str) -> None:
        table = KOKORO_EN_SPEAKERS if self.lang == "en" else KOKORO_ZH_SPEAKERS
        if name not in table:
            raise ValueError(f"未知的 kokoro {'英' if self.lang == 'en' else '中'}语音色 {name!r}；"
                             f"可选：{', '.join(table)}")
        if self.lang == "en":
            from kokoro import KPipeline

            # 音色决定口音：美式音色用 b，英式音色用 a
            self._pipeline = KPipeline(lang_code=table[name], repo_id=KOKORO_TORCH_REPO, model=self._model)
        path = self._model_dir / "voices" / f"{name}.pt"
        if not path.is_file():
            raise FileNotFoundError(
                f"找不到音色文件 {path}；先运行 python scripts/download_models.py --only tts-torch")
        voice = self._torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(voice, self._torch.Tensor):
            raise ValueError(f"音色文件格式不对：{path}")
        self._voice = voice
        self.speaker = name

    def synth_sync(self, text: str, should_stop=None) -> bytes:
        """同步合成整句，返回 PCM16。should_stop 为 True 时丢掉还没吐出的音频。"""
        text = clean_for_tts(text, self.lang)
        if not text:
            return b""
        if should_stop and should_stop():
            return b""
        chunks = []
        calls = 0
        self.synthesizing = True
        try:
            for result in self._pipeline(text, voice=self._voice, speed=self.speed):
                calls += 1
                if should_stop and should_stop():
                    break
                if result.audio is not None:
                    chunks.append(result.audio.detach().cpu().float().numpy())
        finally:
            self.callback_calls = calls
            self.generate_ends.append(now())
            self.synthesizing = False
        if not chunks:
            return b""
        x = np.concatenate(chunks)
        if self.trim_db is not None:
            x = trim_silence(x, self.sample_rate, self.trim_db, self.trim_margin)
        return float_to_pcm(x)

    async def synthesize(self, text: str, should_stop=None) -> AsyncIterator[bytes]:
        pcm = await asyncio.to_thread(self.synth_sync, text, should_stop)
        frame_bytes = int(self.sample_rate * PLAY_FRAME_SEC) * 2
        for frame in iter_frames(pcm, frame_bytes):
            if should_stop and should_stop():
                return
            yield frame
