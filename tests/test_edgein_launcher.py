"""EdgeIn 子进程入口的 sm_75 attention 回退选择，不导入真的 EdgeIn。"""

import sys
import types

from rawpipe.services import edgein_launcher as launcher


class FakeTensor:
    def __init__(self, *, cuda=True, mask_shape=None):
        self.is_cuda = cuda
        self.device = "cuda" if cuda else "cpu"
        self.dtype = FakeTorch.bool
        self.shape = mask_shape
        self.filled = None

    def __invert__(self):
        return ("not", self)

    def new_zeros(self, shape):
        return FakeTensor(cuda=True, mask_shape=shape)

    def masked_fill_(self, mask, value):
        self.filled = (mask, value)
        return self


class FakeTorch:
    bool = "bool"
    inf = float("inf")

    def __init__(self, cap=(7, 5)):
        self.cap = cap
        self.math_calls = []
        self.ops = types.SimpleNamespace(aten=types.SimpleNamespace(
            _scaled_dot_product_attention_math=self._math))
        self.cuda = types.SimpleNamespace(get_device_capability=lambda device: self.cap)

    def _math(self, query, key, value, bias, dropout_p, is_causal, **kwargs):
        self.math_calls.append((query, key, value, bias, dropout_p, is_causal, kwargs))
        return (("math", bias),)


def test_sm75_uses_math_sdpa_and_keeps_original_on_newer_gpus():
    torch = FakeTorch(cap=(7, 5))
    calls = []
    def original(q, k, v, mask=None, dropout_p=0.0, is_causal=False, **kw):
        calls.append((q, k, v, mask, kw))
        return "original"
    attention = launcher.attention_with_fallback(original, torch)
    q = FakeTensor(cuda=True)
    out = attention(q, "k", "v", None, 0.0, False, scale=1.0, enable_gqa=False)
    assert out == ("math", None)
    assert torch.math_calls and torch.math_calls[0][5] is False
    assert calls == []

    torch.cap = (8, 6)
    out = attention(q, "k", "v", None, 0.0, False, scale=1.0, enable_gqa=False)
    assert out == "original" and len(calls) == 1

    cpu_q = FakeTensor(cuda=False)
    out = attention(cpu_q, "k", "v", None, 0.0, False)
    assert out == "original" and len(calls) == 2


def test_sm75_converts_boolean_mask_to_additive_bias():
    torch = FakeTorch(cap=(7, 5))
    attention = launcher.attention_with_fallback(lambda *a, **k: "original", torch)
    mask = FakeTensor(mask_shape=(1, 2))
    out = attention(FakeTensor(cuda=True), "k", "v", mask, 0.0, False)
    assert out[0] == "math"
    bias = out[1]
    assert bias.filled is not None
    assert bias.filled[1] == -torch.inf


def test_install_sm75_fallback_replaces_attention_on_runtime_module(monkeypatch):
    torch = FakeTorch(cap=(7, 5))
    calls = []
    cuda_execution = types.ModuleType("edgeinstant.runtime.cuda_execution")
    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "original"
    cuda_execution.attention = original
    runtime = types.ModuleType("edgeinstant.runtime")
    edgeinstant = types.ModuleType("edgeinstant")
    edgeinstant.__path__ = []
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "edgeinstant", edgeinstant)
    monkeypatch.setitem(sys.modules, "edgeinstant.runtime", runtime)
    monkeypatch.setitem(sys.modules, "edgeinstant.runtime.cuda_execution", cuda_execution)
    assert "edgeinstant.server.app" not in sys.modules

    launcher.install_sm75_fallback()
    assert cuda_execution.attention is not original
    q = FakeTensor(cuda=True)
    assert cuda_execution.attention(q, "k", "v") == ("math", None)
    assert calls == []


def test_main_installs_fallback_then_calls_edgein_server_main(monkeypatch):
    events = []
    monkeypatch.setattr(launcher, "install_sm75_fallback", lambda: events.append("install"))
    module = types.ModuleType("edgeinstant.server.app")
    module.main = lambda: events.append("main")
    package = types.ModuleType("edgeinstant")
    package.__path__ = []
    server_pkg = types.ModuleType("edgeinstant.server")
    server_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "edgeinstant", package)
    monkeypatch.setitem(sys.modules, "edgeinstant.server", server_pkg)
    monkeypatch.setitem(sys.modules, "edgeinstant.server.app", module)
    launcher.main()
    assert events == ["install", "main"]
