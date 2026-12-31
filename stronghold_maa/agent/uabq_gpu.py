"""DirectML kernels for the bundled 0.6 networks. Reuse the verified NPZ tensors."""
from base64 import b64decode
from pathlib import Path

import numpy as np

from . import gpu_settings as gpu
from .gpu_assets import UABQ_TEMPLATES, _json


def _graph(name, sd):
    path = Path(__file__).with_name("uabq_graphs") / (name + ".json")
    template = _json(path, UABQ_TEMPLATES[name])
    data = bytearray()
    for chunk, key, shape, part in template["chunks"]:
        data.extend(b64decode(chunk))
        x = sd[key]
        if list(x.shape) != shape or not np.isfinite(x).all():
            raise ValueError(f"啊噗噜派张量异常 {key}")
        if part is not None:
            x = np.split(x, 3)[part]
        data.extend(x.T.astype("<f4", copy=False).tobytes())
    data.extend(b64decode(template["tail"]))
    return bytes(data)


class Kernel:
    """The runtime's model lock serializes each network. Compile on first inference."""
    def __init__(self, name, sd):
        self.name = name
        self.sd = sd
        self.session = None
        self.dims = None
        self.calls = 0

    def run(self, dims, **feeds):
        key = "uabq_" + self.name
        try:
            if self.dims != dims:
                options = gpu.runtime().SessionOptions()
                for axis, n in dims.items():
                    options.add_free_dimension_override_by_name(axis, n)
                self.session = gpu.dml_session(_graph(self.name, self.sd), options)
                self.dims = dims
            with gpu.DML_RUN_LOCK:
                out = self.session.run(None, feeds)[0]
            if not np.isfinite(out).all():
                raise ValueError("啊噗噜派 GPU 输出异常")
        except Exception as exc:
            gpu.report(key, "推理失败 · " + type(exc).__name__)
            raise
        if not self.calls:
            gpu.report(key, "DirectML · FP32 已执行")
        self.calls += 1
        return out

    def encode(self, x, pad_mask, rel=None):
        b, t, d = x.shape
        # Constant sequence lengths allow DirectML to fuse all four layers.
        econ = self.name == "econ"
        size = max(t, 128 if econ else 69)
        seq = np.zeros((b, size, d), np.float32)
        seq[:, :t] = x
        bias = np.zeros((b, 6, size, size) if econ else (b, 1, 1, size), np.float32)
        if rel is not None:
            bias[:, :, :t, :t] = rel
        bias[:, :, :, :t] = np.where(pad_mask[:, None, None, :], np.float32(-1e9), bias[:, :, :, :t])
        bias[:, :, :, t:] = -1e9
        return self.run(dict(B=b, T=size), x=seq, bias=bias)[:, :t]

    def score(self, pu, tv, geo, adj, gc):
        # Fold tile and direction together. Keep each summand in the original order.
        b, p, t, directions, width = geo.shape
        n = directions*t
        slots, span = max(p, 10), max(n, 48*4)
        pieces = np.zeros((b, slots, 1, 128), np.float32)
        tiles = np.zeros((b, 1, span, 128), np.float32)
        neighbours = np.zeros_like(tiles)
        pairs = np.zeros((b, slots, span, width), np.float32)
        pieces[:, :p, 0] = pu
        tiles[:, 0, :n] = np.repeat(tv, directions, axis=1)
        neighbours[:, 0, :n] = adj.reshape(b, n, 128)
        pairs[:, :p, :n] = geo.reshape(b, p, n, width)
        dd = np.tile(self.sd["dd_emb.weight"], (1, 1, span // directions, 1))
        logits = self.run(dict(B=b, P=slots, T=span), pu=pieces, tv=tiles, geo=pairs,
                          dd=dd, adj=neighbours, gc=gc[:, None, None, :])
        return logits[:, :p, :n, 0].reshape(b, p, t, directions)
