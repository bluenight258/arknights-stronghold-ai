"""Catalog metadata must follow the actual sidecar, even when the actor is unchanged."""
import sys
import threading
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import web_ui
from facing_policy import FacingPolicy, _shapes


def test_facing_catalog_detects_absent_valid_and_broken_weights(tmp_path, monkeypatch):
    ui = web_ui.StrongholdWebController.__new__(web_ui.StrongholdWebController)
    ui._model_inspect_cache = {}
    ui._lock = threading.RLock()
    ui.root_dir = tmp_path
    monkeypatch.setattr(web_ui, "_read_onnx_input_dims_fast", lambda _: (2119, 56))
    models = tmp_path/"models"
    models.mkdir()
    base = models/"solo20_tiny3_facing.onnx"
    base.write_bytes(b"actor")
    head = base.with_suffix(".facing.npz")
    assert not ui.inspect_model(base)["model_facing"]
    policy = FacingPolicy({k: np.zeros(shape, np.float32) for k,shape in _shapes().items()})
    policy.save(head, base_path=base)
    info = ui.inspect_model(base)
    assert info["id"] == "models/solo20_tiny3_facing.onnx"
    assert info["model_facing"] and "自主朝向" in info["display_name"]
    assert "自主朝向" in info["arch_label"]
    head.write_bytes(b"PK\x03\x04broken")
    info = ui.inspect_model(base)
    assert not info["model_facing"] and "规则" in info["display_name"]
    assert "自主朝向" not in info["arch_label"]


def test_catalog_requires_compatible_base_facing_and_item_weights(tmp_path, monkeypatch):
    from item_head import ItemHead, N_FEATURES, N_ITEMS

    ui = web_ui.StrongholdWebController.__new__(web_ui.StrongholdWebController)
    ui._model_inspect_cache = {}
    ui._lock = threading.RLock()
    ui.root_dir = tmp_path
    monkeypatch.setattr(web_ui, "_read_onnx_input_dims_fast", lambda _: (2119, 56))
    models = tmp_path/"models"
    models.mkdir()
    base = models/"solo20_tiny3_recruit.onnx"
    base.write_bytes(b"V8")
    face, item = base.with_suffix(".facing.npz"), base.with_suffix(".item.npz")
    policy = FacingPolicy({k: np.zeros(shape, np.float32) for k,shape in _shapes().items()})
    policy.save(face,base_path=base)
    info = ui.inspect_model(base)
    assert info["model_facing"] and not info["model_items"]
    assert "原采购" in info["display_name"]
    net = ItemHead(arch="linear", candidate="test",
                   weights={"w1":np.zeros((N_FEATURES,1),np.float32),"b1":np.zeros(1,np.float32)},
                   feat_mean=np.zeros(N_FEATURES,np.float32), feat_std=np.ones(N_FEATURES,np.float32),
                   item_bias=np.zeros(N_ITEMS,np.float32), item_active=np.ones(N_ITEMS,np.uint8),
                   item_train_counts=np.full(N_ITEMS,100,np.int64))
    net.save(item,base_path=base,facing_path=face)
    info = ui.inspect_model(base)
    assert info["model_items"] and info["model_facing"] and "检索采购" in info["display_name"]
    assert "检索采购" in info["arch_label"] and info["preferred_strategies"] == []
    policy.weights["b1"][0] = 1
    policy.save(face,base_path=base)
    assert ui.inspect_model(base)["model_facing"]
    assert not ui.inspect_model(base)["model_items"]
    item.write_bytes(b"PK\x03\x04broken-item")
    assert not ui.inspect_model(base)["model_items"]
    face.unlink()
    info=ui.inspect_model(base)
    assert not info["model_facing"] and not info["model_items"]
    assert "规则朝向" in info["display_name"]
