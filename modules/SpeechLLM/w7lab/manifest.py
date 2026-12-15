"""W7 的固定事实：模型文件、校验值、源码 commit 与默认路径。

只在这里维护版本与文件清单；下载、构建和运行模块都从这里派生，不重复手写。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

MODELSCOPE_BASE = "https://modelscope.cn/models"
HF_MIRROR_BASE = "https://hf-mirror.com"
SUPPORTED_MODEL_SOURCES = ("modelscope", "hf-mirror")


@dataclass(frozen=True)
class ModelFile:
    """模型仓库里的一个文件，大小与 sha256 来自 ModelScope 文件 API（2026-12-14）。"""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ModelArtifact:
    key: str
    repo_id: str
    revision: str
    files: tuple[ModelFile, ...]

    def file(self, path: str) -> ModelFile:
        for item in self.files:
            if item.path == path:
                return item
        raise KeyError(f"{self.key}: unknown model file {path}")

    def total_size(self) -> int:
        return sum(item.size for item in self.files)

    def resolve_url(self, source: str, path: str) -> str:
        if source == "modelscope":
            return f"{MODELSCOPE_BASE}/{self.repo_id}/resolve/master/{path}"
        if source == "hf-mirror":
            return (
                f"{HF_MIRROR_BASE}/{self.repo_id}/resolve/{self.revision}/{path}"
            )
        raise ValueError(f"unsupported model source: {source}")


@dataclass(frozen=True)
class SourceArtifact:
    repo_id: str
    commit: str

    @property
    def top_dir_name(self) -> str:
        return f"{self.repo_id.rsplit('/', 1)[-1]}-{self.commit}"

    @property
    def archive_name(self) -> str:
        return f"{self.repo_id.rsplit('/', 1)[-1]}-{self.commit[:8]}.tar.gz"

    @property
    def tarball_url(self) -> str:
        return f"https://codeload.github.com/{self.repo_id}/tar.gz/{self.commit}"


MINICPM_O_45_GGUF = ModelArtifact(
    key="minicpm-o-4.5-gguf",
    repo_id="openbmb/MiniCPM-o-4_5-gguf",
    revision="47eeee5b877167846601d816a192f9a2ee62fc25",
    files=(
        ModelFile(
            path="MiniCPM-o-4_5-Q4_K_M.gguf",
            size=5_026_714_400,
            sha256="1237a97ee081b8abebc47aa7dad565701e8f5f904cdc92f6723ac4281bbc0932",
        ),
        ModelFile(
            path="audio/MiniCPM-o-4_5-audio-F16.gguf",
            size=660_167_904,
            sha256="d5b188ac7feaf98e17175c3f9bd14bf269301bfd187439fdaa3e3a494fc32ef7",
        ),
        ModelFile(
            path="tts/MiniCPM-o-4_5-tts-F16.gguf",
            size=1_157_244_416,
            sha256="c7be3748a863dd6966ae7eed42600b7f41ca67affb03729ff245247f0e5ea088",
        ),
        ModelFile(
            path="tts/MiniCPM-o-4_5-projector-F16.gguf",
            size=14_948_640,
            sha256="4b1b5b377358a5e594a304ff6ea5d52df606a9ba7d886c4299d232f0c67dd1fd",
        ),
        ModelFile(
            path="token2wav-gguf/encoder.gguf",
            size=151_339_008,
            sha256="7f8d265da594eaf5e1de2db8f5f1867dbcb0bb75ef5878fadf2952347116f4d0",
        ),
        ModelFile(
            path="token2wav-gguf/flow_matching.gguf",
            size=458_250_240,
            sha256="eda6069f3edeb5dd3a87fbf2aedb2ddd1b46f3273926c4fcf09b24476a39cab8",
        ),
        ModelFile(
            path="token2wav-gguf/flow_extra.gguf",
            size=13_663_328,
            sha256="c67611aa7d02500fe395a7798bf0bfdfb55c74d37ba93934ca74d82b4e63f78d",
        ),
        ModelFile(
            path="token2wav-gguf/hifigan2.gguf",
            size=83_242_816,
            sha256="1b8b3bf5d8d3066aeee4324fdcdd41aefce170d0ee907645858de408d82835c2",
        ),
        ModelFile(
            path="token2wav-gguf/prompt_cache.gguf",
            size=211_613_152,
            sha256="81fe6f541ebe0b67db06a1e395df928da47991dc9637c2cf47d6c59d5b979f2c",
        ),
        ModelFile(
            path="vision/MiniCPM-o-4_5-vision-F16.gguf",
            size=1_095_113_184,
            sha256="1453678cc4e4fe18de241952962e234f265cb8dda780773526103ab8ba82f421",
        ),
    ),
)

SOURCE_ARTIFACT = SourceArtifact(
    repo_id="tc-mb/llama.cpp-omni",
    commit="76819dd4b11132bc73cb0a5c0855571a6ea3999f",
)


def models_root() -> Path:
    return Path(os.environ.get("RAWPIPE_MODELS_DIR", "/root/autodl-tmp/voice-agent-models"))


def w7_root() -> Path:
    return models_root() / "w7"


def default_model_dir() -> Path:
    return w7_root() / "models"


def default_source_dir() -> Path:
    return w7_root() / "src"


def default_build_dir() -> Path:
    return w7_root() / "build"


def default_results_dir() -> Path:
    return REPO_ROOT / "modules" / "SpeechLLM" / "results"
