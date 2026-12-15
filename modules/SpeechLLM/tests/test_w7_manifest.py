import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.manifest import (
    HF_MIRROR_BASE,
    MINICPM_O_45_GGUF,
    MODELSCOPE_BASE,
    SOURCE_ARTIFACT,
    SUPPORTED_MODEL_SOURCES,
    default_build_dir,
    default_model_dir,
    default_source_dir,
)


def test_gguf_manifest_is_complete_and_unique():
    paths = [item.path for item in MINICPM_O_45_GGUF.files]
    assert len(paths) == len(set(paths)) == 10
    assert MINICPM_O_45_GGUF.total_size() == 8_872_297_088
    assert all(len(item.sha256) == 64 for item in MINICPM_O_45_GGUF.files)
    assert all(item.size > 0 for item in MINICPM_O_45_GGUF.files)
    assert MINICPM_O_45_GGUF.file("MiniCPM-o-4_5-Q4_K_M.gguf").size == 5_026_714_400


def test_gguf_manifest_has_canonical_revision_and_sources():
    assert MINICPM_O_45_GGUF.revision == "47eeee5b877167846601d816a192f9a2ee62fc25"
    assert SUPPORTED_MODEL_SOURCES == ("modelscope", "hf-mirror")
    assert MINICPM_O_45_GGUF.resolve_url(
        "modelscope", "audio/MiniCPM-o-4_5-audio-F16.gguf"
    ) == (
        f"{MODELSCOPE_BASE}/{MINICPM_O_45_GGUF.repo_id}/resolve/master/"
        "audio/MiniCPM-o-4_5-audio-F16.gguf"
    )
    assert MINICPM_O_45_GGUF.resolve_url(
        "hf-mirror", "audio/MiniCPM-o-4_5-audio-F16.gguf"
    ) == (
        f"{HF_MIRROR_BASE}/{MINICPM_O_45_GGUF.repo_id}/resolve/"
        f"{MINICPM_O_45_GGUF.revision}/audio/MiniCPM-o-4_5-audio-F16.gguf"
    )


def test_source_artifact_is_pinned():
    assert SOURCE_ARTIFACT.commit == "76819dd4b11132bc73cb0a5c0855571a6ea3999f"
    assert SOURCE_ARTIFACT.tarball_url == (
        "https://codeload.github.com/tc-mb/llama.cpp-omni/tar.gz/"
        "76819dd4b11132bc73cb0a5c0855571a6ea3999f"
    )
    assert SOURCE_ARTIFACT.top_dir_name.endswith(SOURCE_ARTIFACT.commit)
    assert SOURCE_ARTIFACT.archive_name.endswith(".tar.gz")


def test_default_paths_are_under_one_root(monkeypatch, tmp_path):
    monkeypatch.setenv("RAWPIPE_MODELS_DIR", str(tmp_path))
    assert default_model_dir() == tmp_path / "w7" / "models"
    assert default_source_dir() == tmp_path / "w7" / "src"
    assert default_build_dir() == tmp_path / "w7" / "build"
