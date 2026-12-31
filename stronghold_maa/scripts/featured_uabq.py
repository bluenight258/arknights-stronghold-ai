"""Connect DirectML to the three pinned Python modules supplied by the full edition.

Keep the original CPU computations, including the feature and legality code, in
the supply archive. The builder checks the input before editing and the final
file against featured_files.json. Never import code from the supply archive.
"""
from __future__ import annotations

from textwrap import indent


RUNTIME = "stronghold_maa/agent/uabq_gf_runtime.py"
ECON = "stronghold_rl_ai/uabq_gf/numpy_infer.py"
PLACE = "stronghold_rl_ai/uabq_gf/place_ar_v8.py"
ORIGINAL = {
    RUNTIME: "fc1de318e4fd7f95e2d580a861b0778876c8c407b5ae18523afc4d456e915d47",
    ECON: "ca426e52046f8c6993c739d437cc128db3910410e3fce39b97548fc7c972f1e6",
    PLACE: "54e2b7f70c94e2c1f1f0a8b4437ae8829f868ad29fbc089c85eaefb3a45b26fe",
}


def _dispatch(kernel: str, call: str, cpu: str) -> str:
    return (f"        if self.{kernel} is not None:\n"
            f"            {call}\n"
            "        else:\n" + indent(cpu, "    "))


def enable_gpu(name: str, raw: bytes) -> bytes:
    source = raw.decode("utf8")
    if name == RUNTIME:
        # Both sets of local weights have passed the existing loader here.
        pos = source.index("                self._place_net, self._place_cfg,")
        setup = """                if self.variant == UABQ_GF_ID:
                    from . import gpu_settings
                    if gpu_settings.enabled("policy"):
                        from .uabq_gpu import Kernel
                        self._econ_net.gpu_encoder = Kernel("econ", self._econ_net.sd)
                        p_net.gpu_encoder = Kernel("place", p_net.sd)
                        p_net.gpu_head = Kernel("head", p_net.sd)
"""
        return (source[:pos] + setup + source[pos:]).encode("utf8")
    if name not in (ECON, PLACE):
        raise ValueError("未登记的推理模块")

    econ = name == ECON
    cls = "NumpySteerableEconNet" if econ else "NumpyAutoregressivePlaceNetV8"
    pos = source.index("        self.sd:", source.index("class " + cls + ":"))
    defaults = "self.gpu_encoder = None" if econ else "self.gpu_encoder = self.gpu_head = None"
    source = source[:pos] + f"        {defaults}\n" + source[pos:]
    start = source.index("        h = x\n" if econ else "        h = seq\n", pos)
    end = source.index("\n\n", start) + 1
    args = "x, pad_mask, rel_attn_bias" if econ else "seq, pad_mask"
    enc = _dispatch("gpu_encoder", f"h = self.gpu_encoder.encode({args})", source[start:end])
    source = source[:start] + enc + source[end:]
    if not econ:
        start = source.index("        gg = _linear(g_cat,")
        end = source.index("        pl_logits = np.where(", start)
        # Keep the original legal mask after both branches.
        cpu = "".join(line.partition("#")[0].rstrip() + "\n"
                      for line in source[start:end].splitlines() if line.strip())
        head = _dispatch("gpu_head", "pl_logits = self.gpu_head.score(pu, tv, g_cat, fr_g + bh_g, gc)", cpu)
        source = source[:start] + head + source[end:]
    return source.encode("utf8")
