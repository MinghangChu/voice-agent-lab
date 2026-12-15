import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w7lab.inputs import make_dialogue_inputs


def test_make_dialogue_inputs_writes_wavs_and_script(tmp_path):
    def fake_synth(text: str):
        return np.zeros(1600 * len(text) // 10, dtype=np.int16), 16000

    audio_paths, script_path = make_dialogue_inputs(
        tmp_path / "inputs",
        texts=("你好", "谢谢"),
        synth=fake_synth,
    )

    assert [path.name for path in audio_paths] == ["user_01.wav", "user_02.wav"]
    for path in audio_paths:
        assert sf.info(path).samplerate == 16000
    script = json.loads(script_path.read_text(encoding="utf-8"))
    assert [turn["text"] for turn in script["turns"]] == ["你好", "谢谢"]
    assert Path(script["turns"][0]["audio"]).is_absolute()
    assert script_path == tmp_path / "dialogue_zh.json"
