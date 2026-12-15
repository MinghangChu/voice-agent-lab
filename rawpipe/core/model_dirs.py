"""模型目录名，都相对模型根目录。

和 scripts/download_models.py 的分组一一对应，由 tests/test_services.py 核对。
"""

ASR = {"zh": "asr-zipformer-zh-int8", "en": "asr-zipformer-en-int8"}
ASR_TWO_PASS = {"sensevoice": "asr-sensevoice-int8", "paraformer": "asr-paraformer-zh-int8"}
LLM = "llm-qwen3-4b-instruct-2507"
VAD = "vad-silero"
TTS_SHERPA = "tts-kokoro-multi-lang-v1_0"
TTS_TORCH = "tts-kokoro-82m-torch"
TTS_TORCH_ZH = "tts-kokoro-v1_1-zh"
KB_EMBEDDING = "bge-small-zh-v1.5"
EMOTION_ZH_BERT = "emotion-zh-bert"
EMOTION_ZH_DEBERTA = "emotion-zh-deberta"
SPEECH_EMOTION = "emotion2vec-plus-base"


def all_directories() -> list[str]:
    return [*ASR.values(), *ASR_TWO_PASS.values(), LLM, VAD, TTS_SHERPA, TTS_TORCH, TTS_TORCH_ZH,
            KB_EMBEDDING, EMOTION_ZH_BERT, EMOTION_ZH_DEBERTA, SPEECH_EMOTION]
