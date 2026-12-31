"""Optional local encoder for the three unified Rust economic policy architectures."""
from pathlib import Path

from . import engine_profiles as profiles
from . import gpu_settings as gpu
from .gpu_assets import encoder


def paths(folder, key):
    version = profiles.switches(key)["econ"]
    if version in ("siracusa-v23", "victoria-v1"):
        return folder / (version + ".bin"), folder / (version + ".json")
    name = "cur" if version == "0.3.1-cond" else "econ-v" + version
    return folder / name, folder / (name + ".json")


def graph(folder, key):
    return encoder(gpu.GPU, *paths(Path(folder), key), profiles.switches(key)["activation"])


def select(folder, key):
    if not gpu.enabled("native"):
        return None
    try:
        return Bridge(graph(folder, key))
    except Exception as exc:
        gpu.report("native", "CPU 回退 · " + type(exc).__name__)
        return None


class Bridge:
    def __init__(self, model):
        self.count = 0
        self.ready = False
        self.session = gpu.dml_session(model)
        _, self.limit, self.dim = self.session.get_inputs()[0].shape
        if self.limit != 128 or self.dim not in (128, 192):
            raise ValueError("编码器维度不符")

    def handle(self, line, stream, reply):
        if line in (b"ENC1 ready\n", b"ENC1 mismatch\n"):
            self.ready = line == b"ENC1 ready\n"
            gpu.report("native", "DirectML · 首次对照通过" if self.ready else "CPU 回退 · 编码结果偏差")
            return
        import numpy as np
        _, tokens, width = line.split()
        n, d = int(tokens), int(width)
        if not (1 <= n <= self.limit and d == self.dim):
            raise ValueError("原生模型输入规格不符")
        buf = stream.read(n*d*4)
        if len(buf) != n*d*4:
            raise ValueError("原生模型输入不完整")
        try:
            x = np.zeros((1,self.limit,d), np.float32)
            x[0,:n] = np.frombuffer(buf, '<f4').reshape(n,d)
            bias = np.zeros((1,1,1,self.limit), np.float32)
            bias[:,:,:,n:] = -1e9
            with gpu.DML_RUN_LOCK:
                out = self.session.run(None, {"x":x,"bias":bias})[0][0,:n]
            if out.shape != (n,d) or not np.isfinite(out).all():
                raise ValueError("编码结果异常")
            frame = b"\x01" + out.astype('<f4',copy=False).tobytes()
            self.count += 1
        except Exception as exc:
            gpu.report("native", "CPU 回退 · " + type(exc).__name__)
            frame = b"\x00"
        reply.write(frame)
        reply.flush()
