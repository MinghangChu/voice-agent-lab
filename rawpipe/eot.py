"""语义端点模型：判断「用户这一轮说完了吗」（VoxTurn v1）。

和 endpoint.py 的关系：
    endpoint.py   只看 VAD 的有声 / 无声，静音达到 min_silence 就判说完。它不知道停顿是「想一下」还是「说完了」
    eot.py        静音达到 pause_sec 后，把这句话最近 8 秒的音频交给模型，返回「说完了」的概率。
                  达到阈值立刻判说完，没达到就继续等（每 recheck_sec 再问一次），静音上限仍然是 endpoint.py 的 min_silence

VoxTurn（https://huggingface.co/AustinXiao/voxturn，CC BY-NC 4.0，仅限非商业使用）：
    骨干是 Qwen3-ASR-0.6B（Apache-2.0），外加经门控训练的适配层、LoRA 和打分头，可训练参数约 11.8M。
    不生成文字：把问题和选项写进输入，用打分头给每个选项最后一个位置的隐状态打分，取 softmax。
    提示词只有中文和英文两种；音频本身可以是任意语言（其他语言是用英文提示词迁移得到的）。

模型文件（两个目录都要有，缺了会提示怎么下）：
    <models>/voxturn/                 权重、questions.json、voxturn.py（官方的推理代码）
    <models>/qwen3-asr-0.6b-hf/       骨干模型
"""

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path

from .audio import SAMPLE_RATE, pcm_to_float

WINDOW_SEC = 8                      # 模型只看最近 8 秒
WINDOW_SAMPLES = WINDOW_SEC * SAMPLE_RATE
WINDOW_BYTES = WINDOW_SAMPLES * 2   # int16


@dataclass
class EOTPolicy:
    """什么时候问模型、概率多高算说完。

    pause_sec     静音达到这么久才第一次问。VoxTurn 作者给的 LiveKit 接入是在 200 毫秒静音处问第一次
    recheck_sec   没达到阈值时，隔多久再问一次。停顿越久模型越有把握，所以要反复问而不是只问一次
    threshold     「说完了」的概率达到多少就判说完。VoxTurn 论文的默认值是 0.8；
                  调低响应更快、更容易打断，调高更稳、但更多的话要等到静音上限
    """

    pause_sec: float = 0.2
    recheck_sec: float = 0.25
    threshold: float = 0.8


class EOTModel:
    """端点模型的接口。session._listen 只用到 prob_end_of_turn 这一个方法。"""

    def prob_end_of_turn(self, pcm: bytes, lang: str) -> float:
        """pcm 是 16k、16bit、单声道的 PCM（只取最近 8 秒）。返回「这一轮说完了」的概率。"""
        raise NotImplementedError


class VoxTurnEOT(EOTModel):
    def __init__(self, model_dir: Path, backbone_dir: Path, device: str = "cuda", fast: bool = True):
        if not (model_dir / "voxturn-v1.safetensors").is_file() or not (model_dir / "voxturn.py").is_file():
            raise FileNotFoundError(f"{model_dir} 下没有 VoxTurn 的权重或推理代码")
        if not (backbone_dir / "config.json").is_file():
            raise FileNotFoundError(f"{backbone_dir} 下没有骨干模型 Qwen3-ASR-0.6B")

        # 官方推理代码是一个单独的 voxturn.py，按文件路径加载，不往 sys.path 里加目录
        spec = importlib.util.spec_from_file_location("rawpipe_voxturn", model_dir / "voxturn.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with open(model_dir / "questions.json", encoding="utf-8") as f:
            questions = json.load(f)

        # 官方的 from_pretrained 会联网下载骨干；这里两个目录都在本地，所以直接构造
        model = mod.VoxTurn(questions, backbone=str(backbone_dir))
        from safetensors.torch import load_file
        missing, unexpected = model.load_state_dict(load_file(str(model_dir / "voxturn-v1.safetensors")), strict=False)
        trained = {n for n, p in model.named_parameters() if "lora_" in n or n.startswith(("adapter.", "head."))}
        assert not unexpected, unexpected[:5]
        assert not trained & set(missing), sorted(trained & set(missing))[:5]
        model = model.to(device).eval().requires_grad_(False)
        self.device = device
        if device != "cuda":
            model.float()
        elif fast:
            model.make_fast()          # 合并 LoRA 并录制 CUDA Graph，单次判断快约 4 倍
        self.model = model
        self.fast = fast and device == "cuda"
        # 这个模型自己的权重占用（不把同一张卡上的 LLM、TTS 算进来）
        self.vram_gb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2 ** 30
        if self.fast:
            # 先用一段静音跑一次，把 CUDA Graph 录下来。不预热的话，第一次判断要 ~0.9 秒
            # （实测：会话第一轮第一次 eot_check 862ms，之后每次 82ms）
            self.prob_end_of_turn(b"\x00\x00" * SAMPLE_RATE, "zh")

    def prob_end_of_turn(self, pcm: bytes, lang: str) -> float:
        cut = max(0, len(pcm) - WINDOW_BYTES) & ~1       # 截取点对齐到采样（2 字节），奇数长度的 PCM 也能切
        x = pcm_to_float(pcm[cut:])
        out = self.model.predict(x, questions=("eot",), lang="zh" if lang == "zh" else "en")
        return float(out["eot"]["yes"])


def build_eot(
    model: str | None,
    models_root: Path,
    device: str = "cuda",
    *,
    fast: bool = True,
    model_dir: str = "voxturn",
    backbone_dir: str = "qwen3-asr-0.6b-hf",
) -> EOTModel | None:
    """按 --eot-model / 配置建模型。None 或 "none" 表示不用，返回 None。

    model_dir / backbone_dir 可以是相对 models_root 的目录，也可以是绝对路径。
    """
    if not model or model == "none":
        return None
    if model != "voxturn":
        raise ValueError(f"未知的端点模型 {model}")
    return VoxTurnEOT(
        models_root / model_dir,
        models_root / backbone_dir,
        device=device,
        fast=fast,
    )
