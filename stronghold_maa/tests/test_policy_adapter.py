"""Real CPU inference with tiny, weightless policy graphs generated in memory."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.model_catalog import ModelError, RUNNERS
from agent.model_library import ModelLibrary
from agent.model_registry import (
    NATIVE_IDS, NATIVE_PROFILES, UNIVERSAL_ALPHAARK_IDS, native_intent, package_profiles,
)
from agent.onnx_adapter import PolicySession, load_policy
from policy_fixture import policy_bytes


def test_native_catalog_profiles_are_complete_and_stay_code_owned():
    profile_ids = [r["id"] for key in RUNNERS for r in package_profiles(key, "alphaark")]
    assert sorted(profile_ids) == sorted(UNIVERSAL_ALPHAARK_IDS)
    assert set(NATIVE_IDS) - set(profile_ids) == {"alphaark_damaztic"}
    assert len(package_profiles("unified_metav3", "alphaark")) == 2
    assert not package_profiles("invented", "alphaark")
    assert not package_profiles("alphaark", "invented")
    for key in NATIVE_PROFILES:
        assert native_intent(key)
        assert native_intent("models/coop/" + key.upper() + ".onnx")
        assert native_intent(key + ":extra")
    assert not native_intent("models/local_test.onnx")


@pytest.mark.parametrize("obs,actions,encoder", [(879, 28, "V6"), (1227, 56, "V7"), (2119, 56, "V8")])
@pytest.mark.parametrize("dtype,label", [(9, "bool"), (2, "uint8"), (6, "int32"), (7, "int64"), (1, "float32")])
def test_import_and_live_adapter_agree(tmp_path, dtype, label, obs, actions, encoder):
    pytest.importorskip("onnxruntime")
    from web_ui import _read_onnx_input_dims_fast

    path = tmp_path / "模型.onnx"
    path.write_bytes(policy_bytes(obs, actions, dtype, columns=dtype != 9))
    library = ModelLibrary(tmp_path / "app")
    library.import_onnx(path, "test", "v1", "通用模型")
    row = library.list()["models"][0]
    assert row["interface"] == {
        "encoder": encoder, "obs_dim": obs, "num_actions": actions, "mask_dtype": label,
        "inputs": ["state", "legal"], "outputs": ["scores", "critic"],
    }
    assert row["profiles"] == [{"id": "models/local_test.onnx", "label": "选用"}]
    installed = library.models / "local_test.onnx"
    assert _read_onnx_input_dims_fast(installed) == (obs, actions)
    session, width, count = load_policy(installed, 0, 0)
    assert (width, count) == (obs, actions)
    mask = (np.arange(actions) % 2 == 0)[None, :]
    state = np.ones((1, obs), dtype=np.float32)
    scores, value = session.run(None, {"obs": state, "action_mask": mask})
    np.testing.assert_array_equal(scores, mask.astype(np.float32))
    np.testing.assert_array_equal(value, [obs])


@pytest.mark.parametrize("bad", [
    {"obs": 879}, {"actions": 28}, {"batch": 2}, {"dtype": 11}, {"obs": 56}, {"actions": 1},
])
def test_incompatible_graph_never_activated(tmp_path, bad):
    pytest.importorskip("onnxruntime")
    path = tmp_path / "bad.onnx"
    path.write_bytes(policy_bytes(**bad))
    lib = ModelLibrary(tmp_path / "app")
    with pytest.raises(ModelError):
        lib.import_onnx(path, "test", "1", "测试")
    assert not lib.models.exists()
    assert not lib.onnx_entries()


def test_adapter_rejects_ambiguous_or_nonfinite_results():
    from types import SimpleNamespace as Node
    from unittest.mock import Mock

    def tensor(name, width):
        return Node(name=name, type="tensor(float)", shape=[1, width])

    raw = Mock()
    raw.get_inputs.return_value = [tensor("obs", 2119), tensor("legal", 56)]
    raw.get_outputs.return_value = [tensor("first", 56), tensor("second", 56)]
    with pytest.raises(ModelError, match="分数"):
        PolicySession(raw)
    raw.get_outputs.return_value = [tensor("policy", 56), tensor("critic", 1)]
    scores = np.zeros((1, 56), dtype=np.float32)
    scores[0, 3] = np.nan
    raw.run.return_value = [scores, np.array([1.0], dtype=np.float32)]
    with pytest.raises(ModelError, match="无效数值"):
        PolicySession(raw).check()
