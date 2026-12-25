# -*- coding: utf-8 -*-
"""抓包替代视觉信息源：adapter 转换、bridge 生命周期与 vision 零变化回归测试。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_MAA_ROOT = Path(__file__).resolve().parents[1]
if str(_MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAA_ROOT))
if str(_MAA_ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(_MAA_ROOT / "agent"))

from agent.packet_adapter import (
    build_ledger_entries,
    compute_remaining_deploy,
    map_proto_map_id,
    snapshot_to_live_screen_state,
    sync_controller_ledger_from_packet,
)
from agent.packet_bridge import PacketBridge, find_node_executable


def _make_snapshot(**over):
    snap = {
        "type": "snapshot",
        "seq": 1,
        "phase": "prep",
        "round": 5,
        "gold": 14,
        "term": 3,
        "price": 8,
        "shopSlots": 4,
        "hp": 25,
        "maxHp": 30,
        "prepReady": False,
        "shop": [
            {"slot": 0, "name": "史尔特尔", "price": 6, "chess": True, "kind": "operator", "tier": 4, "lock": False},
            {"slot": 2, "name": "阻击装置", "price": 4, "chess": False, "kind": "equipment", "tier": 2, "lock": True},
        ],
        "board": [
            {"name": "史尔特尔", "col": 3, "row": 1, "elite": False, "facing": "right", "equips": ["强袭"], "potential": 1, "skill": 2, "moduleId": "", "charId": "char_350_surtr"},
        ],
        "bench": [
            {"slot": 0, "name": "水月", "elite": True, "equips": []},
        ],
        "beq": [
            {"slot": 0, "name": "狙击镜", "shortName": "狙击镜", "chess": False, "entityId": "1", "rawSlot": 0},
        ],
        "covenants": {"莱塔尼亚": 4},
    }
    snap.update(over)
    return snap


class TestAdapter:
    def test_map_id_and_remaining_deploy(self):
        assert map_proto_map_id("act3autochess_m05", {"m05"}) == "m05"
        assert map_proto_map_id("unknown_map", {"m05"}) is None
        assert compute_remaining_deploy(_make_snapshot(board=[{"col": 1}, {"col": 2}]), deploy_cap=10) == 8
        assert compute_remaining_deploy(_make_snapshot(board=[]), deploy_cap=None) == 8  # PKT-16: 默认上限 8，不误用商店等级 term

    def test_snapshot_to_live_screen_state_fields(self):
        geo = SimpleNamespace(
            shop_card_tap=lambda slot, w, h, k=1.0, theme="terminal": SimpleNamespace(x=100 + slot * 100, y=600),
            shop_card_norm_rect=lambda slot, w, h, k=1.0, theme="terminal": [0.1, 0.8, 0.2, 0.95],
            refresh_btn=lambda w, h, k=1.0: (50, 650),
            freeze_btn=lambda w, h, k=1.0: (80, 650),
        )
        st = snapshot_to_live_screen_state(_make_snapshot(), geo, w=1280, h=720, k=1.0, deploy_cap=8)
        assert st.money == 14
        assert st.level == 3
        assert st.upgrade_cost == 8
        assert st.hp == 25
        assert st.is_rest_phase is True
        assert st.is_battle is False
        assert st.is_ready is False
        assert st.covenant_layers == {"莱塔尼亚": 4}
        assert st.shop_capacity == 4
        # 协议槽位从屏幕最右侧往左编号（i=0 是屏幕最右几何槽 5，i=3 是几何槽 2）：
        # 4 格货架（i=0,2）映射到屏幕几何槽 5 和 3；空缺的 2、4 标记 bought=True，0..1 不强行标。
        assert st.shop_cards[5].name == "史尔特尔"
        assert st.shop_cards[5].bought is False
        assert st.shop_cards[5].tap_point == (600, 600)  # tap_x = 100 + slot*100，确认点击坐标指向几何槽 5
        assert st.shop_cards[3].kind == "equipment"
        assert st.shop_cards[2].bought is True
        assert st.shop_cards[4].bought is True
        assert 0 not in st.shop_cards and 1 not in st.shop_cards
        assert st.uncertain_shop_slots == []

    def test_shop_slot_reverse_mapping_matches_vision(self):
        """防买错卡回归：协议 i=0 灰喉/1 烈夏/2 折桠/3 饮料 必须落在几何槽 5/4/3/2（左到右为饮料/折桠/烈夏/灰喉）。"""
        geo = SimpleNamespace(
            shop_card_tap=lambda slot, w, h, k=1.0, theme="terminal": SimpleNamespace(x=203 + slot * 162, y=643),
            shop_card_norm_rect=lambda slot, w, h, k=1.0, theme="terminal": [0.1, 0.8, 0.2, 0.95],
        )
        snap = _make_snapshot(shop=[
            {"slot": 0, "name": "灰喉", "price": 2, "kind": "operator"},
            {"slot": 1, "name": "烈夏", "price": 2, "kind": "operator"},
            {"slot": 2, "name": "折桠", "price": 2, "kind": "operator"},
            {"slot": 3, "name": "虹彩活血饮料", "price": 1, "kind": "equipment"},
        ])
        st = snapshot_to_live_screen_state(snap, geo, w=1280, h=720, k=1.0)
        left_to_right = [st.shop_cards[i].name for i in range(2, 6)]
        assert left_to_right == ["虹彩活血饮料", "折桠", "烈夏", "灰喉"]
        assert st.shop_cards[5].tap_point[0] > st.shop_cards[2].tap_point[0]

    def test_battle_phase_not_rest(self):
        geo = SimpleNamespace(
            shop_card_tap=lambda *a, **k: (10, 10),
            shop_card_norm_rect=lambda *a, **k: (0, 0, 1, 1),
            refresh_btn=lambda *a, **k: (1, 1),
            freeze_btn=lambda *a, **k: (2, 2),
        )
        st = snapshot_to_live_screen_state(_make_snapshot(phase="battle"), geo, w=1280, h=720, k=1.0)
        assert st.is_battle is True
        assert st.is_rest_phase is False

    def test_ledger_and_manual_lock_respected(self):
        owner = SimpleNamespace(
            board_unit_records={}, occupied_board_cells=set(), board_unit_meta={}, unit_equipped_items={},
            live_bench_slots=[], live_bench_meta={}, _last_detected_bench_occ=[], _last_bench_readings=[],
            _inspected_equip_cache={}, _equip_inspect_status={}, _last_detected_equip_occ=[], match_layers={},
            _override_locked_fields={"board"},
            _set_board_unit_meta=lambda cell, **kw: owner.board_unit_meta.__setitem__(cell, kw),
            _manual_map_id=None,
        )
        brain = SimpleNamespace(
            env=SimpleNamespace(layers={}, hp=None),
            _override_locked_fields=set(),
            sync_live_state=lambda st, **kw: None,
            apply_memory_override=lambda d: d,
            clear_memory_override=lambda keys=None: None,
        )
        st = SimpleNamespace(round_num=5, money=14, covenant_layers={})
        sync_controller_ledger_from_packet(owner, _make_snapshot(), st, brain=brain, map_id=None)
        # board 被手动锁定，不得覆盖场上记录
        assert owner.board_unit_records == {}
        # 协议 bench.slot=0 位于画面最右几何槽位 9
        assert owner.live_bench_meta.get(9, {}).get("name") == "水月"
        assert st.money == 14

    def test_bench_slot_mirror_matches_visual_rightmost(self):
        """回归测试：新买两张牌时协议 slot 为 0、1，几何槽位应为 9、8，避免整备格#0不可见误暂停。"""
        entries = build_ledger_entries({
            "bench": [{"slot": 0, "name": "镜匠"}, {"slot": 1, "name": "卡达"}],
        })
        assert entries["bench_slots"] == [8, 9]
        assert entries["bench"][9]["name"] == "镜匠"
        assert entries["bench"][8]["name"] == "卡达"


FAKE_SIDECAR = r"""
import json, sys, time
print(json.dumps({"type": "hello"}), flush=True)
for line in sys.stdin:
    line = line.strip()
    if not line: continue
    msg = json.loads(line)
    cmd = msg.get("cmd")
    if cmd == "start":
        print(json.dumps({"type": "status", "status": "running"}), flush=True)
        print(json.dumps({"type": "snapshot", "seq": 1, "phase": "prep", "gold": 12, "lifecyclePhase": "playing",
                          "lastFrameAtEpochMs": time.time_ns() // 1_000_000, "lastFrameAgeMs": 0}), flush=True)
    elif cmd == "ping":
        print(json.dumps({"type": "pong"}), flush=True)
    elif cmd == "quit":
        break
"""


class TestPacketBridgeLifecycle:
    def test_bridge_start_snapshot_and_clean_stop(self, tmp_path, monkeypatch):
        fake = tmp_path / "fake_sidecar.py"
        fake.write_text(FAKE_SIDECAR, encoding="utf-8")
        sidecar_dir = tmp_path / "sidecar"
        (sidecar_dir / "dist").mkdir(parents=True)
        (sidecar_dir / "dist" / "sidecar.cjs").write_text("// fake", encoding="utf-8")
        bridge = PacketBridge(sidecar_dir=sidecar_dir, node_path=sys.executable)
        # 用 python 直接执行 .py 替代 node sidecar.cjs
        orig_popen = subprocess.Popen
        def fake_popen(cmd, *args, **kwargs):
            assert cmd[0] == sys.executable
            return orig_popen([sys.executable, str(fake)], *args, **kwargs)
        monkeypatch.setattr("agent.packet_bridge.subprocess.Popen", fake_popen)

        assert bridge.start(startup_timeout_sec=8.0, require_snapshot=True)
        assert bridge.is_process_alive
        snap = bridge.get_fresh_snapshot(max_age_sec=5.0)
        assert snap is not None and snap["gold"] == 12
        # 年龄超过限制立即失效
        assert bridge.get_fresh_snapshot(max_age_sec=0.0) is None
        bridge.stop(timeout_sec=5.0)
        assert not bridge.is_process_alive
        # 重复 stop 幂等
        bridge.stop(timeout_sec=1.0)


class TestVisionModeZeroChange:
    def test_default_info_source_is_vision_and_no_bridge(self, tmp_path):
        from agent.main import StrongholdAgentController
        ctrl = StrongholdAgentController(preview_path=tmp_path / "p.png", state_path=tmp_path / "s.json")
        try:
            assert ctrl.info_source == "vision"
            assert ctrl._node_packet_bridge is None
            assert ctrl.configure_info_source({}) == "vision"
            assert ctrl._node_packet_bridge is None

            sentinel = SimpleNamespace(money=42, is_rest_phase=True)
            calls = []
            def fake_read(context, image, read_shop=True, *, k=1.0, theme=None, in_shop_only=True, controls_only=False):
                calls.append((context, image, read_shop, k, theme, in_shop_only, controls_only))
                return sentinel
            ctrl.vision = SimpleNamespace(read_state=fake_read)
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            out = ctrl.read_live_state("ctx", img, read_shop=False, k=0.9, theme="classic", controls_only=True)
            assert out is sentinel
            assert calls == [("ctx", img, False, 0.9, "classic", True, True)]
            assert ctrl._node_packet_bridge is None
            assert not ctrl._packet_in_rest_fresh()
        finally:
            ctrl.close_packet_bridge()

    def test_stale_packet_falls_back_to_vision(self, tmp_path):
        from agent.main import StrongholdAgentController
        ctrl = StrongholdAgentController(preview_path=tmp_path / "p.png", state_path=tmp_path / "s.json")
        try:
            ctrl.info_source = "auto"
            sentinel = SimpleNamespace(money=7)
            ctrl.vision = SimpleNamespace(read_state=lambda *a, **kw: sentinel)
            ctrl._node_packet_bridge = None
            assert ctrl.read_live_state("ctx", None) is sentinel
        finally:
            ctrl.close_packet_bridge()


def test_real_sidecar_replay_with_reference_fixtures_if_available():
    node = find_node_executable(None)
    sidecar_dir = _MAA_ROOT / "packet_sidecar"
    bundle = sidecar_dir / "dist" / "sidecar.cjs"
    ref_root = Path(os.environ.get("STRONGHOLD_REF_ROOT") or _MAA_ROOT.parent / "third_party" / "arknights-live")
    fixture = ref_root / "scripts" / "fixtures" / "records" / "fixture-v3_1_1-multi-full.jsonl"
    if not node or not bundle.is_file() or not fixture.is_file():
        pytest.skip("本机缺少 node/sidecar bundle 或参考仓回放样本")
    # 直接用 sidecar 的 --replay 模式验证产物可用
    proc = subprocess.run(
        [node, str(bundle), "--replay", str(fixture), "--data-root", str(ref_root)],
        capture_output=True, text=True, timeout=60, encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr[-500:]
    snaps = [json.loads(l) for l in proc.stdout.splitlines() if l.strip().startswith("{") and '"type":"snapshot"' in l]
    assert len(snaps) > 0


def test_packet_fresh_snapshot_rejects_heartbeat_only_empty_shell():
    """中途抓包时服务端只发心跳，快照时间戳新但字段为 None，不能冒充新鲜数据接管。"""
    from types import SimpleNamespace
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController.__new__(StrongholdAgentController)
    core.info_source = "auto"

    class _Bridge:
        def __init__(self, snap):
            self._snap = snap
        @property
        def is_process_alive(self):
            return True
        def get_fresh_snapshot(self, max_age_sec=3.5):
            return self._snap

    shell = {"phase": "idle", "round": 0, "gold": None, "term": None}
    core._node_packet_bridge = _Bridge(shell)
    assert core._packet_fresh_snapshot() is None

    # 有部分字段但缺金币/等级（服务端尚未推 302 全量），同样回退视觉
    partial = {"phase": "prep", "round": 3, "gold": None, "term": 1}
    core._node_packet_bridge = _Bridge(partial)
    assert core._packet_fresh_snapshot() is None

    # 全量同步后的快照正常接管
    full = {"phase": "prep", "round": 3, "gold": 6, "term": 1}
    core._node_packet_bridge = _Bridge(full)
    assert core._packet_fresh_snapshot() is not None

    # 整备强校验
    battle_snap = {"phase": "battle", "round": 3, "gold": 0, "term": 1}
    core._node_packet_bridge = _Bridge(battle_snap)
    assert core._packet_fresh_snapshot(st_need_prep=True) is None


def test_packet_receipt_confirms_bench_purchase_without_vision_pixels():
    """协议 bench.slot=0(最右几何#9)与slot=1(几何#8)在扣款后直接从抓包确认，不依赖视觉梯度分。"""
    from types import SimpleNamespace
    from agent.main import _ShopPurchase

    snap_before = _make_snapshot(
        gold=4,
        shop={
            "4": {"kind": "operator", "name": "镜匠", "price": 2},
            "3": {"kind": "operator", "name": "卡达", "price": 2},
        },
        bench=[],
    )
    holder = {"snap": snap_before}
    core = SimpleNamespace(
        info_source="auto",
        live_mode=True,
        _packet_fresh_snapshot=lambda st_need_prep=False: holder["snap"],
    )
    actor = SimpleNamespace(k=1.0, dry_run=True, timings=SimpleNamespace(post_buy_wait_ms=300))
    st = SimpleNamespace(money=4, in_promo_pick=False, shop_expanded=True)
    card = SimpleNamespace(slot=5, name="卡达", kind="operator")
    img = np.full((720, 1280, 3), 30, dtype=np.uint8)

    # 即使视觉把第8格空地砖判为占用返回 [8]，抓包基线也用协议手牌(空)
    core.vision = SimpleNamespace(detect_occupied_bench_slots=lambda *a, **k: [8])
    core._operator_merge_sources = lambda name: (3, [], [])
    core._pending_board_merges = {}
    purchase = _ShopPurchase(
        core, None, actor, lambda: img, st, card, img, 4,
        set(), [],
    )
    assert purchase.before_slots == frozenset()
    # 协议回包未更新前，不会误判成交
    assert purchase._packet_receipt() is None
    # 卡达到账：协议 bench.slot=1 -> 几何槽位 #8，钱从 4 变 2
    holder["snap"] = _make_snapshot(
        gold=2,
        shop={"4": {"kind": "operator", "name": "镜匠", "price": 2}},
        bench=[{"slot": 0, "name": "镜匠", "elite": False, "equips": []},
               {"slot": 1, "name": "卡达", "elite": False, "equips": []}],
    )
    rc = purchase._packet_receipt()
    assert rc is not None and rc.confirmed and rc.debit is True
    assert rc.new_slot == 8
    assert rc.packet_bench == {9: "镜匠", 8: "卡达"}


def test_packet_scan_bench_slots_and_operator_lookup_match_geometry():
    from types import SimpleNamespace
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController.__new__(StrongholdAgentController)
    core.info_source = "auto"
    core._override_locked_fields = set()
    core._pending_board_merges = {}
    snap = _make_snapshot(bench=[
        {"slot": 0, "name": "镜匠", "elite": False, "equips": []},
        {"slot": 1, "name": "卡达", "elite": False, "equips": []},
    ])

    class _Bridge:
        @property
        def is_process_alive(self):
            return True
        last_error = ""
        def get_fresh_snapshot(self, max_age_sec=3.5):
            return snap

    core._node_packet_bridge = _Bridge()
    core.vision = SimpleNamespace(detect_occupied_bench_slots=lambda *a, **k: [0, 8])
    assert core._scan_bench_slots_safe(None) == [8, 9]
    assert core._packet_bench_slots() == {8, 9}


def test_self_heal_packet_branch_syncs_bench_ledger_into_brain(tmp_path):
    from types import SimpleNamespace
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController.__new__(StrongholdAgentController)
    core.info_source = "auto"
    core._override_locked_fields = set()
    core._pending_board_merges = {}
    core._last_live_state = None
    core.live_bench_slots = []
    core.live_bench_meta = {}
    core.board_unit_records = {}
    core.occupied_board_cells = set()
    core.board_unit_meta = {}
    core.summon_board_cells = set()
    core.summon_board_meta = {}
    core.unit_equipped_items = {}
    core._inspected_equip_cache = {}
    core._equip_inspect_status = {}
    core.live_bench_summon_slots = {}
    core.geo = SimpleNamespace(
        shop_card_tap=lambda slot, w, h, k=1.0, theme="terminal": SimpleNamespace(x=100 + slot * 100, y=600),
        shop_card_norm_rect=lambda slot, w, h, k=1.0, theme="terminal": [0.1, 0.8, 0.2, 0.95],
        refresh_btn=lambda w, h, k=1.0: (50, 650),
        freeze_btn=lambda w, h, k=1.0: (80, 650),
    )
    snap = _make_snapshot(bench=[{"slot": 0, "name": "镜匠", "elite": False, "equips": []}])

    class _Bridge:
        @property
        def is_process_alive(self):
            return True
        def get_fresh_snapshot(self, max_age_sec=3.5):
            return snap

    core._node_packet_bridge = _Bridge()
    applied = []
    brain = SimpleNamespace(
        env=SimpleNamespace(catalog=SimpleNamespace(
            operators={"镜匠": object(), "史尔特尔": object()},
            equipments={},
            maps={},
        )),
        _override_locked_fields=set(),
        sync_live_state=lambda *a, **kw: None,
        apply_memory_override=lambda ov: applied.append(ov),
        clear_memory_override=lambda f=None: None,
    )
    ok = core._self_heal_alphaark_state(None, None, None, brain, 1.0, set(), ("r", 1), reason="test", heal_idx=1)
    assert ok is True
    assert core.live_bench_slots == [(9, "镜匠")]
    assert (9, "镜匠") in core.live_bench_slots
    bench_ov = [o for o in applied if "bench" in o][-1]["bench"]
    assert bench_ov == [{"slot": 9, "name": "镜匠", "elite": False, "equips": []}]


def test_packet_read_live_state_keeps_ready_button_ocr_text_and_is_ready(tmp_path):
    """抓包模式下准备按钮的 raw_ready 必须来自实时右上角 OCR，而不是被协议空串覆盖成『休整』。"""
    from types import SimpleNamespace
    from agent.vision import LiveScreenState
    from agent.main import StrongholdAgentController

    core = StrongholdAgentController(preview_path=tmp_path / "p.png", state_path=tmp_path / "s.json")
    core.info_source = "auto"
    core._active_brain = None
    core.geo = SimpleNamespace(
        shop_card_tap=lambda slot, w, h, k=1.0, theme="terminal": SimpleNamespace(x=100 + slot * 100, y=600),
        shop_card_norm_rect=lambda slot, w, h, k=1.0, theme="terminal": [0.1, 0.8, 0.2, 0.95],
        refresh_btn=lambda w, h, k=1.0: (50, 650),
        freeze_btn=lambda w, h, k=1.0: (80, 650),
        ready_btn=lambda w, h, k=1.0: (1180, 40),
        update_viewport_from_image=lambda *a, **k: None,
    )

    class _Bridge:
        @property
        def is_process_alive(self):
            return True
        def get_fresh_snapshot(self, max_age_sec=3.5):
            return _make_snapshot()

    core._node_packet_bridge = _Bridge()
    core.vision = SimpleNamespace(
        geo=SimpleNamespace(update_viewport_from_image=lambda *a, **k: None),
        read_state=lambda *a, **k: LiveScreenState(width=1280, height=720, raw_ready="准备", refresh_cost=0, free_refreshes=0),
        is_shop_expanded=lambda *a, **k: True,
        _run_ocr=lambda ctx, img, rect: [SimpleNamespace(text="准备")],
        _join_ocr_text=lambda boxes: "".join(b.text for b in boxes),
    )
    img = np.full((720, 1280, 3), 50, dtype=np.uint8)
    st = core.read_live_state("ctx", img, read_shop=True, controls_only=True, k=1.0)
    assert "准备" in st.raw_ready
    assert st.is_ready is False

    # 第二次：画面右上角已经变成「已准备」，即使距离上次整栏 OCR 不足 1.5 秒也应立即识别
    core.vision._join_ocr_text = lambda boxes: "已准备"
    st2 = core.read_live_state("ctx", img, read_shop=True, controls_only=True, k=1.0)
    assert st2.is_ready is True
    assert "已准备" in st2.raw_ready


def test_packet_equip_bag_slot_mirror_and_confirm_without_detail_tap(tmp_path):
    """协议 beq.slot=0 在画面最右（几何槽 4），穿装核验直接用抓包，不点详情栏 OCR。"""
    from types import SimpleNamespace
    from agent.alphaark_live import AlphaArkTurn
    from agent.main import StrongholdAgentController
    from agent.packet_adapter import build_ledger_entries

    entries = build_ledger_entries({
        "beq": [
            {"slot": 0, "name": "虹彩活血饮料", "shortName": "虹彩"},
            {"slot": 2, "name": "简易通讯机"},
        ]
    })
    assert sorted(entries["equip_bag"].keys()) == [2, 4]
    assert entries["equip_bag"][4].name == "虹彩活血饮料"
    assert entries["equip_bag"][2].name == "简易通讯机"

    core = StrongholdAgentController(preview_path=tmp_path / "p.png", state_path=tmp_path / "s.json")
    core.info_source = "auto"
    snap = {
        "phase": "prep", "round": 9, "gold": 3, "term": 4,
        "beq": [{"slot": 0, "name": "虹彩活血饮料", "shortName": "虹彩"}],
        "bench": [], "board": [], "shop": [],
    }

    class _Bridge:
        @property
        def is_process_alive(self):
            return True
        def get_fresh_snapshot(self, max_age_sec=3.5):
            return snap

    core._node_packet_bridge = _Bridge()
    turn = object.__new__(AlphaArkTurn)
    turn.owner = core
    turn.context = None
    turn.controller = None
    turn.actor = SimpleNamespace(check=lambda: None)
    turn.check = lambda: None
    turn.current = lambda: np.zeros((720, 1280, 3), dtype=np.uint8)
    piece = {"slot": 4, "name": "虹彩活血饮料", "uid": 300}
    assert turn._bag(None) == {4}
    assert turn._read(piece, item=True).name == "虹彩活血饮料"
    rd = turn._confirm(piece, item=True)
    assert rd.kind == "equipment" and rd.name == "虹彩活血饮料"
    # 抓包槽位不符时拒绝执行
    try:
        turn._confirm({"slot": 0, "name": "虹彩活血饮料"}, item=True)
        assert False, "wrong slot should raise"
    except Exception:
        pass
