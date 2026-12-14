import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from w5lab.audio_tokenizers import QUANTIZER_STEPS, REGISTRY, TokenizerSpec, TorchTokenizer, quantizer_steps


class FakeTokenizer(TorchTokenizer):
    spec = TokenizerSpec(
        name="Fake", frame_rate_hz=20.0, codebook_size=8, max_quantizers=4,
        causal=True, license="test", weights_mb=0)

    def _load(self):
        return torch.nn.Identity()

    def _encode(self, wav):
        return torch.zeros(4, 10, dtype=torch.long)

    def _decode(self, codes):
        return torch.zeros(16000)


def test_bitrate_is_derived_from_frame_rate_and_codebook():
    assert REGISTRY["encodec"].spec.bitrate_kbps(2) == pytest.approx(1.5)
    assert REGISTRY["encodec"].spec.bitrate_kbps(8) == pytest.approx(6.0)
    assert REGISTRY["mimi"].spec.bitrate_kbps(8) == pytest.approx(1.1)
    assert REGISTRY["dac"].spec.bitrate_kbps(1) == pytest.approx(0.75)
    assert REGISTRY["wavtokenizer"].spec.bitrate_kbps(1) == pytest.approx(0.9)


def test_bitrate_rejects_out_of_range_quantizers():
    with pytest.raises(ValueError):
        REGISTRY["encodec"].spec.bitrate_kbps(0)
    with pytest.raises(ValueError):
        REGISTRY["wavtokenizer"].spec.bitrate_kbps(2)


def test_quantizer_steps_follow_each_model_limit():
    assert quantizer_steps("encodec") == QUANTIZER_STEPS
    assert quantizer_steps("wavtokenizer") == (1,)


def test_fake_adapter_contract_and_validation():
    tokenizer = FakeTokenizer("/nonexistent", device="cpu")
    wav = np.zeros(24000, dtype=np.float32)
    codes = tokenizer.encode(wav)
    assert codes.shape == (4, 10)
    assert codes.dtype == np.int64

    assert tokenizer.decode(codes, 2).shape == (16000,)
    with pytest.raises(ValueError):
        tokenizer.decode(codes, 5)
    with pytest.raises(ValueError):
        tokenizer.decode(codes[:1], 2)
    with pytest.raises(ValueError):
        tokenizer.decode(np.full((2, 10), 8, dtype=np.int64), 1)
    with pytest.raises(ValueError):
        tokenizer.encode(np.zeros(100, dtype=np.float32))
