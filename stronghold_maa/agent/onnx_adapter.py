"""Bind supported policy tensors by role for both installation and live inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .model_catalog import require


# Observation encoders and action semantics already implemented by the brain.
POLICY_DIMS = {(879, 28): "V6", (1227, 56): "V7", (2119, 56): "V8"}
_MASK_TYPES = {
    "tensor(bool)": np.bool_,
    "tensor(uint8)": np.uint8,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(float)": np.float32,
}


def ordered_dims(first: int, second: int) -> tuple[int, int]:
    # Unknown legacy models retain their original ordering.
    return (second, first) if (second, first) in POLICY_DIMS else (first, second)


def _width(node) -> int:
    shape = node.shape
    return shape[1] if shape and len(shape) == 2 and isinstance(shape[1], int) else 0


def _single_batch(node) -> bool:
    return bool(node.shape) and (not isinstance(node.shape[0], int) or node.shape[0] == 1)


class PolicySession:
    """Expose the brain's standard obs/mask and logits/value contract."""

    def __init__(self, session):
        inputs, outputs = session.get_inputs(), session.get_outputs()
        require(len(inputs) == len(outputs) == 2, "策略需要观测、动作掩码两个输入和动作分数、价值两个输出")
        first, second = map(_width, inputs)
        dims = ordered_dims(first, second)
        require(dims in POLICY_DIMS, f"不兼容的输入和动作维度 {first}/{second}")
        self.obs_dim, self.num_actions = dims
        self.obs, self.mask = inputs if first == self.obs_dim else inputs[::-1]
        require(self.obs.type == "tensor(float)" and self.mask.type in _MASK_TYPES,
                "观测必须是 float32，动作掩码必须是 bool、uint8、int32、int64 或 float32")
        require(all(_single_batch(x) for x in inputs + outputs), "模型需要支持单条推理")
        require(all(x.type == "tensor(float)" for x in outputs), "动作分数和价值必须是 float32")
        self.logits, self.value = outputs if _width(outputs[0]) == self.num_actions else outputs[::-1]
        require(_width(self.logits) == self.num_actions
                and (len(self.value.shape) == 1 or _width(self.value) == 1),
                "输出需要每个动作的分数和一个价值估计")
        self._session = session

    def get_inputs(self):
        return [self.obs, self.mask]

    def get_outputs(self):
        return [self.logits, self.value]

    def run(self, output_names, inputs):
        require(output_names is None, "策略推理需要同时读取动作分数和价值")
        legal = np.asarray(inputs["action_mask"], dtype=np.bool_)
        scores, values = self._session.run(
            [self.logits.name, self.value.name],
            {self.obs.name: inputs["obs"], self.mask.name: legal.astype(_MASK_TYPES[self.mask.type], copy=False)},
        )
        batch = legal.shape[0]
        require(scores.shape == (batch, self.num_actions) and values.shape in ((batch,), (batch, 1)),
                "推理结果形状异常")
        # Some exporters use -inf to suppress illegal actions.
        require(np.isfinite(scores[legal]).all() and np.isfinite(values).all(), "合法动作分数或价值包含无效数值")
        return scores, values.reshape(batch)

    def check(self) -> dict:
        self.run(None, {
            "obs": np.zeros((1, self.obs_dim), dtype=np.float32),
            "action_mask": np.ones((1, self.num_actions), dtype=np.bool_),
        })
        return {
            "encoder": POLICY_DIMS[self.obs_dim, self.num_actions],
            "obs_dim": self.obs_dim, "num_actions": self.num_actions,
            "mask_dtype": np.dtype(_MASK_TYPES[self.mask.type]).name,
            "inputs": [self.obs.name, self.mask.name],
            "outputs": [self.logits.name, self.value.name],
        }


def load_policy(path: Path, default_obs: int, default_actions: int):
    """Use the validated adapter for known shapes, retain the legacy V5 loader."""
    import onnxruntime as ort

    try:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    except Exception:
        # Some Windows builds cannot open Unicode paths through the C++ API.
        session = ort.InferenceSession(path.read_bytes(), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    first = _width(inputs[0])
    second = _width(inputs[1]) if len(inputs) > 1 else 0
    if ordered_dims(first, second) in POLICY_DIMS and hasattr(session, "get_outputs"):
        bound = PolicySession(session)
        return bound, bound.obs_dim, bound.num_actions
    return session, first or default_obs, second or default_actions
