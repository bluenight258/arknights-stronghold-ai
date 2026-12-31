"""Exercise the GPU boundary without the optional bundle, credentials, or a physical GPU."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent import gpu_settings as gpu
from agent import uabq_gpu as kernels


def synthetic_tensors(kind):
    template = Path(kernels.__file__).with_name("uabq_graphs") / (kind + ".json")
    doc = json.loads(template.read_bytes())
    tensors = {}
    for _, name, shape, _ in doc["chunks"]:
        tensors[name] = np.zeros(shape, dtype=np.float32)
    return tensors


@pytest.mark.parametrize("kind", ["econ", "place", "head"])
def test_templates_require_valid_tensors(kind):
    sd = synthetic_tensors(kind)
    assert kernels._graph(kind, sd)
    first = next(iter(sd))
    sd[first].flat[0] = np.nan
    with pytest.raises(ValueError):
        kernels._graph(kind, sd)
    sd[first] = np.zeros(1, dtype=np.float32)
    with pytest.raises(ValueError):
        kernels._graph(kind, sd)


@pytest.mark.parametrize("kind,limit", [("econ", 128), ("place", 69)])
def test_encoder_masks_real_and_padded_positions(monkeypatch, kind, limit):
    k = kernels.Kernel(kind, {})
    x = np.ones((2, 4, 192), np.float32)
    pad = np.array([[False, False, True, True], [False, True, False, True]])
    relative = np.full((2, 6, 4, 4), 0.25, np.float32) if kind == "econ" else None

    def run(dims, **inputs):
        assert dims == dict(B=2, T=limit)
        bias = inputs["bias"]
        assert np.all(bias[0, :, :, 2:] == -1e9)
        assert np.all(bias[1, :, :, 1] == -1e9)
        assert np.all(bias[1, :, :, 3:] == -1e9)
        assert np.all(bias[1, :, :4, 2] == (0.25 if kind == "econ" else 0))
        assert not np.any(inputs["x"][:, 4:])
        return inputs["x"]

    monkeypatch.setattr(k, "run", run)
    np.testing.assert_array_equal(k.encode(x, pad, relative), x)


def test_tile_and_direction_order_and_output_slice(monkeypatch):
    k = kernels.Kernel("head", {"dd_emb.weight": np.eye(4, 128, dtype=np.float32)})
    geo = np.arange(2 * 3 * 5 * 4 * 18, dtype=np.float32).reshape(2, 3, 5, 4, 18)
    adj = np.arange(2 * 5 * 4 * 128, dtype=np.float32).reshape(2, 5, 4, 128)
    tv = np.arange(2 * 5 * 128, dtype=np.float32).reshape(2, 5, 128)

    def run(dims, **inputs):
        assert dims == dict(B=2, P=10, T=192)
        for d in range(4):
            np.testing.assert_array_equal(inputs["tv"][:, 0, d:20:4], tv)
            np.testing.assert_array_equal(inputs["adj"][:, 0, d:20:4], adj[:, :, d])
            assert np.all(inputs["dd"][0, 0, d::4, d] == 1)
        return inputs["geo"][..., :1]

    monkeypatch.setattr(k, "run", run)
    score = k.score(np.zeros((2, 3, 128), np.float32), tv, geo, adj, np.zeros((2, 128), np.float32))
    np.testing.assert_array_equal(score, geo[..., 0])


def test_same_dispatch_lock_and_finite_outputs(monkeypatch):
    k = kernels.Kernel("head", {})
    k.dims = {"B": 1}
    reports = []

    def run(outputs, inputs):
        assert gpu.DML_RUN_LOCK.locked()
        return [inputs["x"]]

    monkeypatch.setattr(gpu, "report", lambda key, msg: reports.append((key, msg)))
    k.session = SimpleNamespace(run=run)
    for _ in range(2):
        k.run(k.dims, x=np.ones(1))
    assert k.calls == 2 and len(reports) == 1
    with pytest.raises(ValueError):
        k.run(k.dims, x=np.array([np.inf]))
    assert not gpu.DML_RUN_LOCK.locked() and k.calls == 2


@pytest.mark.parametrize("kind", ["econ", "place", "head"])
def test_weight_free_graph_can_run_with_synthetic_parameters(monkeypatch, kind):
    ort = pytest.importorskip("onnxruntime")

    def make_session(data, options):
        options.intra_op_num_threads = 1
        return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])

    monkeypatch.setattr(gpu, "runtime", lambda: ort)
    monkeypatch.setattr(gpu, "dml_session", make_session)
    monkeypatch.setattr(gpu, "report", lambda *args: None)
    sd = synthetic_tensors(kind)
    if kind == "head":
        sd["ph4.bias"].fill(0.75)
        sd["dd_emb.weight"] = np.zeros((4, 128), np.float32)
        shapes = [(1, 3, 128), (1, 5, 128), (1, 3, 5, 4, 18), (1, 5, 4, 128), (1, 128)]
        z = kernels.Kernel(kind, sd).score(*(np.zeros(s, np.float32) for s in shapes))
        np.testing.assert_array_equal(z, np.full((1, 3, 5, 4), 0.75, np.float32))
    else:
        sd["norm.weight"].fill(1)
        x = np.random.default_rng(2).normal(size=(1, 4, 192)).astype(np.float32)
        y = kernels.Kernel(kind, sd).encode(x, np.zeros((1, 4), dtype=bool))
        expected = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        np.testing.assert_allclose(y, expected, atol=2e-6, rtol=2e-6)
