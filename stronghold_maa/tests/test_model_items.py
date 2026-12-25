"""
===============================================================================
工作台独立 V8 模型定向检索采购头（ItemHead sidecar）接入离线单元测试
===============================================================================
全部在 CPU 端使用临时配套权重 / 假网络运行，不依赖未安装的真实模型或实机。
覆盖：
  1. solo20_tiny3_recruit.onnx + .facing.npz + .item.npz 真实 ItemHead.save/load SHA-256 校验与加载契约；
  2. 新增头损坏/错配仅回退原采购，绝不丢朝向；缺朝向/V7/V6/pivot/纯规则/切模型/丢 session 全生命周期隔离；
  3. 仅刷新/结束时单次调用 opportunity + score(>0 才买)，人事部记录返回 0 保持原动作，非有限/异常安全回退并留痕；
  4. 优先级与约束：免费升本、伊桑、预设、禁用/避开阵营、手动锁装备/商店、原有必要纠正，且绝不破坏 mask；
  5. 实盘 main.py（execute_rest_turn 与 _preview_rest_turn）正例（含既有即时穿装与重扫不重放）与反例守卫、上下文还原、fork 共享；
  6. 原有无 .item.npz 的 ONNX 模型与纯规则模式行为完全不变。
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import onnx_brain as brain_module
from agent.main import _PurchaseReceipt, _ShopPurchase
from agent.onnx_brain import OnnxStrongholdBrain
from agent.vision import DetailPanelReading, ShopSlotReading
from env import (
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_END_TURTLE,
    ACT_EQUIP_DPS,
    ACT_REFRESH,
    ACT_UPGRADE,
    NUM_ACTIONS,
    OBS_DIM,
    SHOP_SLOTS,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    V8_NUM_ACTIONS,
    V8_OBS_DIM,
    EquipInst,
    ShopCard,
    UnitInst,
)
from item_head import ItemHead, N_FEATURES
from test_live_guards import CFG, game, screen, simulate_drag_drawer


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("agent.main.time.sleep", lambda _: None)


class _FakeInput:
    def __init__(self, shape: list[Any]) -> None:
        self.shape = shape


class _ScriptedOnnxSession:
    """按指定动作输出高分 logit 的假 ONNX 会话，并统计调用次数。"""

    def __init__(
        self,
        *,
        preferred_action: int = ACT_REFRESH,
        obs_dim: int = V8_OBS_DIM,
        num_actions: int = V8_NUM_ACTIONS,
        fail_on_run: bool = False,
    ) -> None:
        self.preferred_action = preferred_action
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.fail_on_run = fail_on_run
        self.run_calls = 0

    def get_inputs(self) -> list[_FakeInput]:
        return [
            _FakeInput(["batch", self.obs_dim]),
            _FakeInput(["batch", self.num_actions]),
        ]

    def run(self, _outputs: Any, inputs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        self.run_calls += 1
        if self.fail_on_run:
            raise RuntimeError("fake ort session failed")
        mask = np.asarray(inputs["action_mask"], dtype=np.bool_)
        n_act = mask.shape[1]
        logits = np.full((1, n_act), -10.0, dtype=np.float32)
        if 0 <= self.preferred_action < n_act and bool(mask[0, self.preferred_action]):
            logits[0, self.preferred_action] = 5.0
        else:
            legal = np.flatnonzero(mask[0])
            if len(legal) > 0:
                logits[0, int(legal[0])] = 5.0
        return logits, np.array([0.42], dtype=np.float32)


class _DummyFacingPolicy:
    def orient(self, map_data: Any, placed: Any, **kwargs: Any) -> Any:
        return tuple(placed)


class _RecordingItemHead:
    """可控打分并记录事件调用次数的假检索采购头。"""

    def __init__(self, score_fn: Any) -> None:
        self.score_fn = score_fn
        self.events: list[dict[str, Any]] = []

    def score(self, event: Any) -> Any:
        self.events.append(dict(event))
        return self.score_fn(event)


def _install_fake_ort(monkeypatch: pytest.MonkeyPatch, factory: Any) -> None:
    fake_ort = types.SimpleNamespace(InferenceSession=lambda path_or_bytes, providers=None: factory(path_or_bytes))
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)


def _build_real_item_head(
    *,
    comm_bias: float = 1.5,
    pager_bias: float = -0.8,
    hr_active: int = 0,
) -> ItemHead:
    return ItemHead(
        arch="linear",
        candidate="test_linear",
        weights={
            "w1": np.zeros((N_FEATURES, 1), dtype=np.float32),
            "b1": np.zeros((1,), dtype=np.float32),
        },
        feat_mean=np.zeros((N_FEATURES,), dtype=np.float32),
        feat_std=np.ones((N_FEATURES,), dtype=np.float32),
        item_bias=np.array([comm_bias, pager_bias, 0.0], dtype=np.float32),
        item_active=np.array([1, 1, hr_active], dtype=np.uint8),
        item_train_counts=np.array([320, 210, 12], dtype=np.int64),
    )


def _write_bound_v8_bundle(
    tmp_path: Path,
    *,
    model_name: str = "solo20_tiny3_recruit.onnx",
    with_facing: bool = True,
    with_item: bool = True,
    head: ItemHead | None = None,
) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    base = tmp_path / model_name
    facing = base.with_suffix(".facing.npz")
    item_path = base.with_suffix(".item.npz")
    base.write_bytes(b"fake-solo20-tiny3-v8-onnx")
    if with_facing:
        facing.write_bytes(b"fake-facing-weights")
    if with_item:
        h = head or _build_real_item_head()
        # 仅当 facing 存在时写正式绑定权重；否则写占位文件测试无朝向分支
        if facing.is_file():
            h.save(item_path, base_path=base, facing_path=facing)
        else:
            item_path.write_bytes(b"orphan-item-head")
    return base, facing, item_path


def _make_v8_brain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    preferred_action: int = ACT_REFRESH,
    obs_dim: int = V8_OBS_DIM,
    num_actions: int = V8_NUM_ACTIONS,
    model_name: str = "solo20_tiny3_recruit.onnx",
    with_facing: bool = True,
    with_item: bool = True,
    real_head: ItemHead | None = None,
    fake_head: _RecordingItemHead | None = None,
    fail_on_run: bool = False,
) -> tuple[OnnxStrongholdBrain, _ScriptedOnnxSession, list[tuple[Path, Path, Path]]]:
    base, _facing, _item_path = _write_bound_v8_bundle(
        tmp_path,
        model_name=model_name,
        with_facing=with_facing,
        with_item=with_item,
        head=real_head,
    )
    sess = _ScriptedOnnxSession(
        preferred_action=preferred_action,
        obs_dim=obs_dim,
        num_actions=num_actions,
        fail_on_run=fail_on_run,
    )
    _install_fake_ort(monkeypatch, lambda _p: sess)

    class _FakeFacingCls:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            return _DummyFacingPolicy()

    monkeypatch.setattr(brain_module, "FacingPolicy", _FakeFacingCls)

    load_calls: list[tuple[Path, Path, Path]] = []
    if fake_head is not None:
        class _FakeItemHeadCls:
            @classmethod
            def load(cls, sidecar_path: Path, *, base_path: Path, facing_path: Path) -> Any:
                load_calls.append((sidecar_path, base_path, facing_path))
                return fake_head

        monkeypatch.setattr(brain_module, "ItemHead", _FakeItemHeadCls)
    else:
        orig_load = ItemHead.load

        class _SpyRealItemHead:
            @classmethod
            def load(cls, sidecar_path: Path, *, base_path: Path, facing_path: Path) -> Any:
                load_calls.append((sidecar_path, base_path, facing_path))
                return orig_load(sidecar_path, base_path=base_path, facing_path=facing_path)

        monkeypatch.setattr(brain_module, "ItemHead", _SpyRealItemHead)

    brain = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=base)
    return brain, sess, load_calls


def _set_shop_and_board(
    brain: OnnxStrongholdBrain,
    *,
    item_name: str = "简易通讯机",
    slot: int = 5,
    board_ops: tuple[str, ...] = ("凯瑟琳",),
    money: int = 10,
    level: int = 4,
    round_num: int = 6,
    upgrade_cost: int = 8,
    extra_cards: dict[int, ShopCard] | None = None,
) -> None:
    env = brain.env
    env.round_num = round_num
    env.level = level
    env.money = money
    env.upgrade_cost = upgrade_cost
    env.refresh_cost = 2
    env.free_refreshes = 0
    env.frozen = False
    env._saved_shop_before_promo = None
    env.in_placement_phase = False
    env.in_strategy_pick = False
    env.done = False
    env.equip_bag = []
    env.pending_recruitment_items = []
    env.bench = []
    env.board = [UnitInst(env.catalog.operators[nm], elite=False) for nm in board_ops]
    shop = [ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(SHOP_SLOTS)]
    eq_spec = env.catalog.equipments[item_name]
    shop[slot] = ShopCard(
        slot=slot,
        kind="equipment",
        name=eq_spec.name,
        tier=eq_spec.tier,
        price=int(eq_spec.price),
        bought=False,
        eq_spec=eq_spec,
    )
    if extra_cards:
        for s_idx, card in extra_cards.items():
            shop[s_idx] = card
    env.shop = shop


# =============================================================================
# 1. 加载契约、真实 SHA-256 绑定、损坏仅回退原采购不丢朝向、生命周期隔离
# =============================================================================


def test_real_item_head_roundtrip_loads_for_standalone_v8_with_facing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    brain, _sess, load_calls = _make_v8_brain(
        monkeypatch, tmp_path, model_name="solo20_tiny3_recruit.onnx", with_facing=True, with_item=True
    )
    base = tmp_path / "solo20_tiny3_recruit.onnx"
    facing = base.with_suffix(".facing.npz")
    item_path = base.with_suffix(".item.npz")

    assert brain.uses_model_facing()
    assert brain.uses_model_items()
    assert brain.item_head_error == ""
    assert load_calls == [(item_path, base, facing)]
    assert "自主朝向" in brain.active_engine_name
    assert "检索采购" in brain.active_engine_name


def test_bad_item_head_falls_back_to_original_buying_without_losing_facing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, facing, item_path = _write_bound_v8_bundle(tmp_path, with_facing=True, with_item=True)
    # 篡改主模型字节导致 ItemHead.load SHA-256 校验失败
    base.write_bytes(b"tampered-base-onnx-bytes")

    sess = _ScriptedOnnxSession(preferred_action=ACT_END_BALANCED)
    _install_fake_ort(monkeypatch, lambda _p: sess)

    class _FakeFacingCls:
        @classmethod
        def load(cls, sidecar_path: Path, *, base_path: Path) -> Any:
            return _DummyFacingPolicy()

    monkeypatch.setattr(brain_module, "FacingPolicy", _FakeFacingCls)
    monkeypatch.setattr(brain_module, "ItemHead", ItemHead)

    brain = OnnxStrongholdBrain(brain_mode="onnx", decision_mode="assisted", model_path=base)
    out = capsys.readouterr().out
    assert brain.session is not None
    assert brain.uses_model_facing()
    assert not brain.uses_model_items()
    assert "自主朝向" in brain.active_engine_name
    assert "检索采购" not in brain.active_engine_name
    assert "different base ONNX" in brain.item_head_error
    assert "加载检索采购模型失败" in out

    # 回退到原有采购逻辑（原回合末正期望救援仍会买简易通讯机）
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, money=10)
    act, _ = brain.predict_action()
    assert act == ACT_BUY_START + 5
    assert "检索采购" not in brain.last_decision["reason"]


def test_item_head_skipped_without_loaded_facing_or_on_v7_v6_rule_pivot_and_switch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1) 独立 V8 缺 .facing.npz -> 绝不调用 ItemHead.load，留下可见错误
    brain_no_f, _s, calls_no_f = _make_v8_brain(
        monkeypatch, tmp_path / "no_facing", with_facing=False, with_item=True
    )
    assert not brain_no_f.uses_model_facing()
    assert not brain_no_f.uses_model_items()
    assert calls_no_f == []
    assert brain_no_f.item_head_error
    assert "跳过加载检索采购模型" in capsys.readouterr().out

    # 2) V7 模型即便有 .facing.npz 和 .item.npz，也不加载 ItemHead
    brain_v7, _s7, calls_v7 = _make_v8_brain(
        monkeypatch,
        tmp_path / "v7",
        obs_dim=V7_OBS_DIM,
        num_actions=V7_NUM_ACTIONS,
        model_name="solo_v7.onnx",
        with_facing=True,
        with_item=True,
    )
    assert brain_v7.uses_model_facing()
    assert not brain_v7.uses_model_items()
    assert calls_v7 == []
    assert "检索采购" not in brain_v7.active_engine_name

    # 3) V6 模型不加载
    brain_v6, _s6, calls_v6 = _make_v8_brain(
        monkeypatch,
        tmp_path / "v6",
        obs_dim=OBS_DIM,
        num_actions=NUM_ACTIONS,
        model_name="solo_v6.onnx",
        with_facing=True,
        with_item=True,
    )
    assert not brain_v6.uses_model_facing()
    assert not brain_v6.uses_model_items()
    assert calls_v6 == []

    # 4) 切模型、传 .item.npz 当主模型、丢 session 均清理 _item_head
    brain_ok, _sok, _ = _make_v8_brain(monkeypatch, tmp_path / "switch", with_facing=True, with_item=True)
    assert brain_ok.uses_model_items()
    sim = brain_ok.fork_for_preview()
    assert sim._item_head is brain_ok._item_head
    assert sim.uses_model_items()

    # 切到无 sidecar 的另一个 V8 模型 -> 清理
    plain_v8 = tmp_path / "switch" / "plain_v8.onnx"
    plain_v8.write_bytes(b"plain-v8")
    brain_ok._try_load_onnx(plain_v8)
    assert brain_ok.session is not None
    assert not brain_ok.uses_model_facing()
    assert not brain_ok.uses_model_items()
    assert brain_ok._item_head is None

    # 误传 .item.npz 当主模型 -> 拒绝并清理
    item_npz = (tmp_path / "switch" / "solo20_tiny3_recruit.onnx").with_suffix(".item.npz")
    brain_ok._try_load_onnx(item_npz)
    assert brain_ok.session is None
    assert not brain_ok.uses_model_items()

    # 5) session 推理异常丢会话 -> 同步清理 _item_head
    brain_err, _serr, _ = _make_v8_brain(
        monkeypatch, tmp_path / "err", with_facing=True, with_item=True, fail_on_run=True
    )
    assert brain_err.uses_model_items()
    brain_err.predict_action()
    assert brain_err.session is None
    assert brain_err._item_head is None
    assert not brain_err.uses_model_items()


@pytest.mark.parametrize("mode", ["rule", "astra", "nana", "teacher"])
def test_rule_and_pivot_modes_never_load_or_call_item_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str
) -> None:
    base, _f, _i = _write_bound_v8_bundle(tmp_path, with_facing=True, with_item=True)

    class _ForbidItemHead:
        @classmethod
        def load(cls, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("规则/转型模式绝不应加载 ItemHead")

    _install_fake_ort(monkeypatch, lambda _p: _ScriptedOnnxSession())
    monkeypatch.setattr(brain_module, "ItemHead", _ForbidItemHead)
    brain = OnnxStrongholdBrain(brain_mode=mode, model_path=base)
    assert not brain.uses_model_items()
    _set_shop_and_board(brain)
    brain.predict_action()
    assert "检索采购" not in brain.last_decision.get("reason", "")


def test_pivot_mode_never_activates_item_head(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    _write_bound_v8_bundle(models_dir, model_name="ursus_v8.onnx", with_facing=True, with_item=True)

    class _ForbidItemHead:
        @classmethod
        def load(cls, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("pivot 模式绝不应加载 ItemHead")

    _install_fake_ort(monkeypatch, lambda _p: _ScriptedOnnxSession())
    monkeypatch.setattr(brain_module, "ItemHead", _ForbidItemHead)
    monkeypatch.setattr(brain_module, "FACTION_TO_SOLO_ONNX", {"乌萨斯": "models/ursus_v8.onnx"})

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=models_dir / "pivot_solo")
    assert brain._load_pivot_faction_session("乌萨斯") is True
    assert not brain.uses_model_items()
    assert "检索采购" not in brain.active_engine_name


# =============================================================================
# 2. 评分策略、人事部记录保持原动作、非有限/异常回退与不重复推理/不破 mask
# =============================================================================


@pytest.mark.parametrize("orig_action", [ACT_REFRESH, ACT_END_BALANCED])
def test_positive_score_buys_item_once_and_annotates_decision_without_mutating_mask(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, orig_action: int
) -> None:
    rec_head = _RecordingItemHead(lambda ev: 1.25 if ev["item"] == "简易通讯机" else -0.5)
    brain, sess, _ = _make_v8_brain(
        monkeypatch, tmp_path, preferred_action=orig_action, fake_head=rec_head
    )
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10)
    mask_before = brain.env.action_mask().copy()

    act, _ = brain.predict_action()

    assert act == ACT_BUY_START + 5
    assert sess.run_calls == 1
    assert len(rec_head.events) == 1
    assert rec_head.events[0]["item"] == "简易通讯机"
    assert rec_head.events[0]["action"] == orig_action
    assert np.array_equal(brain.env.action_mask(), mask_before)
    assert "检索采购" in brain.last_decision["reason"]
    assert brain.action_name(orig_action) in brain.last_decision["reason"]


def test_negative_or_zero_score_and_hr_record_keep_original_action_even_on_end_round14(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1) 寻呼模块实测得负分 -> 即使模型准备结束回合也不得被旧救援硬买
    brain, sess, _ = _make_v8_brain(
        monkeypatch,
        tmp_path / "neg",
        preferred_action=ACT_END_BALANCED,
        real_head=_build_real_item_head(comm_bias=1.0, pager_bias=-0.5, hr_active=0),
    )
    _set_shop_and_board(brain, item_name="寻呼模块", slot=5, board_ops=("凯瑟琳",), money=10, round_num=14)
    act, _ = brain.predict_action()
    assert act == ACT_END_BALANCED
    assert sess.run_calls == 1
    assert "检索采购" not in brain.last_decision["reason"]

    # 2) 人事部记录在真实 ItemHead（item_active[2]==0）下返回 0.0 -> 保持原动作，绝不另加硬编码偏好
    _set_shop_and_board(brain, item_name="人事部记录", slot=5, board_ops=("凯瑟琳",), money=10, round_num=14)
    act_hr, _ = brain.predict_action()
    assert act_hr == ACT_END_BALANCED
    assert "检索采购" not in brain.last_decision["reason"]


@pytest.mark.parametrize("bad_return", [float("nan"), float("inf"), float("-inf"), "bad", RuntimeError("boom")])
def test_non_finite_or_exception_score_keeps_original_action_with_visible_reason(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_return: Any
) -> None:
    def _bad_score(_ev: Any) -> Any:
        if isinstance(bad_return, Exception):
            raise bad_return
        return bad_return

    rec_head = _RecordingItemHead(_bad_score)
    brain, _sess, _ = _make_v8_brain(
        monkeypatch, tmp_path, preferred_action=ACT_REFRESH, fake_head=rec_head
    )
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10)

    act, _ = brain.predict_action()

    assert act == ACT_REFRESH
    assert len(rec_head.events) == 1
    assert brain.last_item_score_error
    assert "检索采购评分异常" in brain.last_decision["reason"]
    assert "检索采购评分异常" in capsys.readouterr().out


# =============================================================================
# 3. 优先级与自由推理约束：免费升本、伊桑、预设、禁用阵营、非离开动作
# =============================================================================


def test_existing_guards_and_constraints_take_priority_over_item_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rec_head = _RecordingItemHead(lambda _ev: 2.0)
    brain, _sess, _ = _make_v8_brain(
        monkeypatch, tmp_path, preferred_action=ACT_REFRESH, fake_head=rec_head
    )

    # A) 0 元免费升本优先，不调 item_head
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10, upgrade_cost=0)
    act_upg, _ = brain.predict_action()
    assert act_upg == ACT_UPGRADE
    assert rec_head.events == []

    # B) 模型本身选了非刷新/结束动作（例如买干员）时，不调 item_head
    op_spec = brain.env.catalog.operators["慕斯"]
    extra_op = ShopCard(slot=0, kind="operator", name=op_spec.name, tier=op_spec.tier, price=1, bought=False, op_spec=op_spec)
    brain2, _s2, _ = _make_v8_brain(
        monkeypatch, tmp_path / "non_leave", preferred_action=ACT_BUY_START + 0, fake_head=rec_head
    )
    _set_shop_and_board(brain2, item_name="简易通讯机", slot=5, extra_cards={0: extra_op})
    assert brain2.predict_action()[0] == ACT_BUY_START + 0
    assert rec_head.events == []

    # C) 唯一在场干员的第一盟约被禁用/避开 -> opportunity 返回 None，不调 item_head
    first_bond = brain.env.catalog.operators["凯瑟琳"].all_covenants[0]
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10, upgrade_cost=8)
    brain.set_avoid_covenants({first_bond})
    assert brain.predict_action()[0] == ACT_REFRESH
    assert rec_head.events == []
    brain.set_avoid_covenants(set())

    # D) 严格手动预设阵容约束不得突破
    brain.set_custom_preset(
        {
            "name": "严格维多利亚",
            "mode": "strict",
            "units": [{"name": "风笛", "col": 3, "row": 1, "facing": "right", "priority": "must"}],
        }
    )
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10, level=6, upgrade_cost=8)
    assert brain.predict_action()[0] == ACT_REFRESH
    assert rec_head.events == []
    brain.set_custom_preset(None)

    # E) 手动锁 equip_bag / shop 跳过 item_head
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10, upgrade_cost=8)
    brain._override_locked_fields.add("equip_bag")
    assert brain.predict_action()[0] == ACT_REFRESH
    assert rec_head.events == []
    brain._override_locked_fields.clear()

    # F) 回合末背包已有未穿装备 -> 先穿装（原有必要纠正优先于 item_head）
    brain_end, _se, _ = _make_v8_brain(
        monkeypatch, tmp_path / "end_bag", preferred_action=ACT_END_BALANCED, fake_head=rec_head
    )
    _set_shop_and_board(brain_end, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10)
    brain_end.env.equip_bag = [EquipInst(spec=brain_end.env.catalog.equipments["坚守盾牌"], elite=False)]
    assert brain_end.predict_action()[0] in (ACT_EQUIP_DPS, 20)
    assert rec_head.events == []


# =============================================================================
# 4. 实盘 main.py 授权正例（含既有即时穿装重扫）与锁定/关闭/不确定等反例
# =============================================================================


def _setup_live_board_unit(ctrl: Any, brain: OnnxStrongholdBrain, cell: tuple[int, int], name: str, *, uncertain: bool = False) -> None:
    ctrl.board_unit_records[cell] = name
    ctrl.occupied_board_cells.add(cell)
    ctrl.board_unit_meta[cell] = {
        "name": name,
        "elite": False,
        "facing": "right",
        "equips": [],
        "equip_items": [],
        "source": "test",
        "confidence": 1.0,
        "uncertain": uncertain,
        "inspect_status": "failed" if uncertain else "confirmed",
    }
    spec = brain.env.catalog.operators[name]
    brain.env.board.append(UnitInst(spec=spec, elite=False))


def _attach_v8_item_brain(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ctrl: Any,
    *,
    preferred_action: int = ACT_END_BALANCED,
    score_val: float = 1.5,
) -> tuple[OnnxStrongholdBrain, _RecordingItemHead]:
    rec_head = _RecordingItemHead(lambda _ev: score_val)
    brain, _sess, _ = _make_v8_brain(
        monkeypatch, tmp_path, preferred_action=preferred_action, fake_head=rec_head
    )
    ctrl._brains.clear()
    ctrl._brain = brain
    monkeypatch.setattr(ctrl, "_get_brain", lambda *a, **kw: brain)
    return brain, rec_head


def test_live_execute_rest_turn_buys_item_via_item_head_and_triggers_existing_immediate_use(
    game: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctrl, _old_brain, device = game
    simulate_drag_drawer(ctrl, device)
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[10:30, 10:30] = 200
    device.image = img

    brain, rec_head = _attach_v8_item_brain(monkeypatch, tmp_path, ctrl, preferred_action=ACT_END_BALANCED, score_val=1.6)
    brain.env.board.clear()
    _setup_live_board_unit(ctrl, brain, (2, 2), "凯瑟琳")

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": True})
    ctrl._last_turn_round = 4
    ctrl._last_observed_ocr_round = 4
    ctrl._repair_after_board_verify = Mock(return_value=({}, True, []))
    ctrl._verify_operated_board_cells = Mock(return_value={})
    ctrl.vision.has_facing_prompt = Mock(return_value=False)
    ctrl.vision.is_sell_overlay_visible.return_value = False
    ctrl.vision.detect_occupied_bench_slots.return_value = []

    item_price = int(brain.env.catalog.equipments["简易通讯机"].price)
    card_comm = ShopSlotReading(slot=5, name="简易通讯机", kind="equipment", bought=False, price=item_price, confidence=1.0)
    money_box = {"money": 10}
    bought = {"done": False}

    ctrl.vision.detect_occupied_equip_slots.side_effect = lambda *a, **kw: (
        [] if (not bought["done"] or device.swipes) else [4]
    )
    ctrl.vision.read_state = Mock(
        side_effect=lambda *a, **kw: screen(
            round_num=4,
            money=money_box["money"],
            remaining_deploy=7,
            raw_ready="准备就绪",
            shop_cards={} if device.swipes else {5: card_comm},
        )
    )

    orig_commit = _ShopPurchase.commit
    commits: list[tuple[str, int | None]] = []

    def fake_run(self: _ShopPurchase) -> _PurchaseReceipt:
        rc = _PurchaseReceipt(confirmed=True, debit=True, new_slot=4, occupied=frozenset({4}))
        money_box["money"] -= int(self.price or 0)
        bought["done"] = True
        return rc

    def spy_commit(self: _ShopPurchase, receipt: _PurchaseReceipt, br: OnnxStrongholdBrain) -> None:
        orig_commit(self, receipt, br)
        commits.append((self.card.name, self.recorded_equip_slot))

    monkeypatch.setattr(_ShopPurchase, "run", fake_run)
    monkeypatch.setattr(_ShopPurchase, "late_receipt", lambda self, f, s: None)
    monkeypatch.setattr(_ShopPurchase, "commit", spy_commit)

    ctrl.execute_rest_turn(object(), device, {**CFG, "auto_ready": False, "max_actions_per_round": 4})

    # 1) item_head 仅被调用一次并触发买卡位#5 简易通讯机，无重放购买
    assert len(rec_head.events) == 1
    assert rec_head.events[0]["item"] == "简易通讯机"
    assert commits == [("简易通讯机", 4)]
    # 2) 既有即时穿装立即拖到确认在场干员 (2, 2)，且仅 1 次拖拽
    assert len(device.swipes) == 1
    origin = ctrl.geo.equip_slot_point(4, 1280, 720, shop_expanded=False)
    assert device.swipes[0][:2] == (origin.x, origin.y)
    # 3) 调用后本步上下文彻底还原，绝不残留
    assert brain._live_item_head_enabled is None
    assert brain._live_item_head_units is None
    assert brain._live_item_head_blocked_slots == frozenset()


@pytest.mark.parametrize(
    "case",
    [
        "no_confirmed_board_even_with_shadow_board",
        "uncertain_board_unit",
        "summon_only_board",
        "auto_equip_off",
        "locked_equip_bag",
        "locked_shop",
        "uncertain_shop_card",
        "upgrade_pending",
        "in_promo_pick",
        "no_money",
    ],
)
def test_live_preview_skips_item_head_on_all_safety_blocks_and_restores_context(
    game: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, case: str
) -> None:
    ctrl, _old_brain, _device = game
    brain, rec_head = _attach_v8_item_brain(
        monkeypatch, tmp_path / case, ctrl, preferred_action=ACT_END_BALANCED, score_val=2.0
    )
    brain.env.board.clear()

    if case == "no_confirmed_board_even_with_shadow_board":
        # 影子环境有干员，但实盘 board_unit_records 为空 -> 必须跳过
        brain.env.board.append(UnitInst(brain.env.catalog.operators["凯瑟琳"], elite=False))
    elif case == "uncertain_board_unit":
        _setup_live_board_unit(ctrl, brain, (2, 2), "凯瑟琳", uncertain=True)
    elif case == "summon_only_board":
        _setup_live_board_unit(ctrl, brain, (2, 2), "凯瑟琳")
        ctrl.summon_board_cells[(2, 2)] = "召唤物"
    else:
        _setup_live_board_unit(ctrl, brain, (2, 2), "凯瑟琳")

    ctrl._write_manual_control({**ctrl.DEFAULT_MANUAL_CONTROL, "auto_equip": case != "auto_equip_off"})
    if case == "locked_equip_bag":
        ctrl._override_locked_fields.add("equip_bag")
    elif case == "locked_shop":
        ctrl._override_locked_fields.add("shop")

    item_price = int(brain.env.catalog.equipments["简易通讯机"].price)
    card = ShopSlotReading(
        slot=5,
        name="简易通讯机",
        kind="equipment",
        bought=False,
        price=item_price,
        confidence=1.0,
        uncertain=(case == "uncertain_shop_card"),
    )
    st = screen(
        round_num=4,
        money=0 if case == "no_money" else 10,
        remaining_deploy=6,
        raw_ready="准备就绪",
        shop_cards={5: card},
        in_promo_pick=(case == "in_promo_pick"),
        upgrade_pending=(case == "upgrade_pending"),
        uncertain_shop_slots=[5] if case == "uncertain_shop_card" else [],
    )
    brain.sync_live_state(st)
    if case == "in_promo_pick":
        brain.env._saved_shop_before_promo = list(brain.env.shop)
    if case == "locked_shop":
        _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10)

    res = ctrl._preview_rest_turn(
        brain, st, posture="blue_turtle", ui_scale=1.0, max_steps=2, blocked=set()
    )

    assert rec_head.events == []
    if case == "in_promo_pick":
        assert "检索采购" not in (res["preview"]["decision"].get("reason") or "")
    else:
        assert res["preview"]["purchased_slots"] == []
    assert brain._live_item_head_enabled is None
    assert brain._live_item_head_units is None
    assert brain._live_item_head_blocked_slots == frozenset()


def test_live_item_head_context_restores_on_exception(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    brain, _sess, _ = _make_v8_brain(monkeypatch, tmp_path, with_facing=True, with_item=True)
    with pytest.raises(RuntimeError, match="boom"):
        with brain.live_item_head_context(enabled=False, units=[], blocked_slots={5}):
            assert brain._live_item_head_enabled is False
            assert brain._live_item_head_units == []
            assert brain._live_item_head_blocked_slots == frozenset({5})
            raise RuntimeError("boom")
    assert brain._live_item_head_enabled is None
    assert brain._live_item_head_units is None
    assert brain._live_item_head_blocked_slots == frozenset()


def test_legacy_onnx_without_item_sidecar_behavior_unchanged(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    brain, _sess, calls = _make_v8_brain(
        monkeypatch, tmp_path, preferred_action=ACT_END_BALANCED, with_facing=True, with_item=False
    )
    assert brain.uses_model_facing()
    assert not brain.uses_model_items()
    assert calls == []
    assert "检索采购" not in brain.active_engine_name
    _set_shop_and_board(brain, item_name="简易通讯机", slot=5, board_ops=("凯瑟琳",), money=10)
    act, _ = brain.predict_action()
    # 原有回合末救援仍买简易通讯机，且不打检索采购标签
    assert act == ACT_BUY_START + 5
    assert "检索采购" not in brain.last_decision["reason"]
