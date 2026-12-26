"""A packet and vision see a display name. The model sees the original chess slot."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.alphaark_policy import (
    AlphaArkBrain, AlphaArkPriceMismatch, AlphaArkUnsupportedEntryError, Choice, UNIFIED_METAV3_ID,
)
from agent.alphaark_runtime import UNIFIED_METAV3_ROOT
from agent.main import StrongholdAgentController
from agent.packet_capture import PacketEvent, PacketIngestStatus, StrongholdCatalogMapper
from agent.packet_fast import BackgroundPacketBridge, PacketFastController, PacketMatchState
from agent.packet_ocr_review import read_shop_observation
from agent.packet_receipts import PendingReceipt
from agent.stronghold_proto import ProtoFrame, StrongholdBinaryDecoder
from test_stronghold_proto import _build_300_payload, _build_302_payload, _build_306_payload


POOL = [
    ("chess_char_1_14_a", "char_602_cdfend", 1),  # 拜松
    ("chess_char_1_09_a", "char_604_ccast", 1),   # 卡达
    ("chess_char_2_20_a", "char_609_acguad", 1),  # 真理
    ("chess_char_5_diy1_a", "char_1050_chen3", 3),
]
NAMES = {"预备干员-重装": "拜松", "预备干员-术师": "卡达", "Sharp": "真理"}


def _frame(msg, payload):
    return ProtoFrame(ts_ms=1000 + msg, dir="s2c", msg=msg, data=payload, role="battle")


def _start(*pools, embedded=None):
    players = [dict(uid=str(12345678 + i), seat=i, nick="Tester", band="band_bonus", pool=pool)
               for i, pool in enumerate(pools, 1)]
    return _frame(300, _build_300_payload(
        mode_id="mode_multi_abyss" if len(pools) > 1 else "mode_single",
        map_id="act3autochess_m10", boss_id="boss_1", hidden_boss_id="boss_2",
        banned_map={"sargonShip": [30]}, diy_entries=[(5, 1, "char_1050_chen3")],
        players=players, embedded_302=embedded))


def _inventory(dec, seat=1, *, promo=False, elite=False):
    kinds = [220, 162, 248]
    return _frame(306, _build_306_payload(
        seat=seat, hp=30, round_num=3, level=3, gold=15, price=8,
        offers=[(i, 0 if promo else (1 if slot == 248 else 2), slot, 0) for i, slot in enumerate(kinds)],
        chars=[(101, 220 + int(elite), []), (102, 162, []), (103, 248, [])],
        items=[(201, 312)], units=[(101, 2, 5, 1, 0), (102, 0, -2, 0, 0), (201, 0, -1, 0, 1)],
        bond_ids=dec.catalog.bond_identifiers, bond_overrides={10: (True, 5, 2)}))


def _check(entries):
    for raw in entries:
        assert raw["is_stand_in"] is True
        assert raw["canonical_name"] == NAMES[raw["name"]]


def _apply(state, events):
    mapper = StrongholdCatalogMapper(alphaark_data_dir=UNIFIED_METAV3_ROOT / "data")
    for kind, payload, ts in events:
        normalized = mapper.normalize_payload(kind, payload)
        state.apply_event(PacketEvent(seq=state.last_seq + 1, ts=ts, kind=kind, payload=normalized))
    return state


def test_300_through_306_and_cached_reconnect_keep_both_names(tmp_path):
    cache = tmp_path / "session.json"
    dec = StrongholdBinaryDecoder(context_cache_path=cache)
    opening = dec.feed_frame(_start(POOL))
    assert opening[0][1]["stand_in_map"] == NAMES
    assert dec._resolve_char(dec.catalog.key_to_identifier["chess_char_5_diy1_a"])[0] == "赤刃明霄陈"
    events = dec.feed_frame(_inventory(dec, elite=True))
    raw = events[0][1]
    assert raw["stand_in_map"] == NAMES
    assert raw["units"][0]["elite"] and raw["units"][0]["canonical_name"] == "拜松"
    assert len(raw["bench"]) == 2  # One explicit slot and one unplaced reserve.
    assert len(raw["shop_cards"]) == 3
    for key in ("shop_cards", "units", "bench"):
        _check(raw[key])
    dec._save_context_cache("qa")
    restarted = StrongholdBinaryDecoder(context_cache_path=cache)
    restored = []
    assert restarted._try_hydrate_from_cache("qa", 100., restored)
    assert restarted.stand_in_map == NAMES
    assert restarted._export_flow_context()["stand_in_map"] == NAMES
    for batch in (restored, restarted.feed_frame(_inventory(restarted, elite=True))):
        state = _apply(PacketMatchState(), batch)
        assert state.stand_in_map == NAMES
        assert state.shop_cards and state.board_units and state.bench_units
        for rows in (state.shop_cards, state.board_units, state.bench_units):
            _check(rows.values())
        screen = state.to_live_screen_state()
        assert screen.stand_in_map == NAMES
        assert screen.shop_cards[5].name == "预备干员-重装"
        assert screen.shop_cards[5].is_stand_in is True
        assert screen.shop_cards[5].canonical_name == "拜松"
        screen.stand_in_map.clear()
        assert state.stand_in_map == NAMES


@pytest.mark.parametrize("embedded", [False, True])
def test_only_our_own_seat_can_register_aliases(embedded):
    dec = StrongholdBinaryDecoder()
    other = [("chess_char_1_14_a", "char_610_acfend", 1)]
    sync = _build_302_payload(receiver_seat=2, code=3, round_num=1,
                              team_segs=[dict(seat=2, hp=40, level=1, gold=6, price=5,
                                              offers=[(0, 2, 220, 0)], chars=[(101, 220, [])],
                                              items=[], units=[(101, 5, 3, 0, 0)])],
                              bond_ids=dec.catalog.bond_identifiers)
    start = dec.feed_frame(_start(other, POOL, embedded=sync if embedded else None))
    assert start[0][1]["stand_in_map"] == (NAMES if embedded else {})
    if not embedded:
        start += dec.feed_frame(_frame(302, sync))
    assert dec.my_seat == 2
    assert dec.stand_in_map == NAMES
    assert start[-1][1]["stand_in_map"] == NAMES
    state = _apply(PacketMatchState(), start)
    assert state.stand_in_map == NAMES
    state.apply_event(PacketEvent(seq=31, ts=4., kind="round_sync",
                                  payload=dict(seat=1, my_seat=2, stand_in_map={"Mechanist": "拜松"})))
    assert state.stand_in_map == NAMES
    ordinary = [(slot, char, 0) for slot, char, _ in POOL[:3]]
    new_game = dec.feed_frame(_start(ordinary))
    assert new_game[0][1]["stand_in_map"] == {}
    plain = dec.feed_frame(_inventory(dec))[0][1]
    assert plain["shop_cards"][-1]["name"] == "拜松"
    assert plain["shop_cards"][-1]["is_stand_in"] is False
    _apply(state, new_game)
    assert state.stand_in_map == {}


def test_same_display_for_different_slots_needs_slot_evidence():
    dec = StrongholdBinaryDecoder()
    dec.feed_frame(_start([POOL[0], (POOL[1][0], POOL[0][1], 1)]))
    assert "预备干员-重装" not in dec.stand_in_map
    data = dec.feed_frame(_inventory(dec))[0][1]
    assert [(c["name"], c["canonical_name"]) for c in data["shop_cards"][1:]] == [
        ("预备干员-重装", "卡达"), ("预备干员-重装", "拜松")]


@pytest.fixture
def session(tmp_path):
    if not (UNIFIED_METAV3_ROOT / "manifest.json").is_file():
        pytest.skip("optional UnifiedBrain-MetaV3 runtime missing")
    brain = AlphaArkBrain(variant=UNIFIED_METAV3_ID, difficulty_mode="mode_multi_abyss")
    brain.enable_battle_sim_rerank = False
    owner = StrongholdAgentController(preview_path=tmp_path / "frame.png")
    source = SimpleNamespace(status=lambda: PacketIngestStatus(state="active_plaintext", source_kind="live"))
    actor = Mock(w=1280, h=720, k=1., dry_run=False)
    pf = PacketFastController(source, brain=brain, owner=owner, actor=actor)
    dec = StrongholdBinaryDecoder()
    _apply(pf.state, dec.feed_frame(_start(POOL)) + dec.feed_frame(_inventory(dec)))
    pf.state.shop_expanded = True
    return pf, brain, owner, dec


def project(pf):
    return pf.project_to_controller(save_snapshot=False, refresh_advisor=False)


@pytest.mark.parametrize("promo", [False, True])
def test_only_backup_cards_can_be_ranked_and_ordered_on_their_physical_slot(session, promo):
    pf, brain, owner, dec = session
    if promo:
        _apply(pf.state, dec.feed_frame(_inventory(dec, promo=True)))
    st = project(pf)
    assert st.in_promo_pick is promo
    assert brain.stand_in_map == NAMES
    assert brain.env.shop[5].name == "拜松"
    seat = brain.observe(owner, st)
    assert len(seat.slots) == 3 and not seat.notes
    assert {row["name"] for row in seat.state["shop"]} == set(NAMES.values())
    response = brain.runner.request("rank", seat.state)
    assert response["phase"] == ("offer" if promo else "econ")
    rows = [r for r in response["ranked"] if r["kind"] == ("offer" if promo else "buy")]
    assert {r["idx"] for r in rows} == set(seat.slots)
    for row in rows:
        _check_order(pf, brain, owner, seat, st, row)


def _check_order(pf, brain, owner, seat, st, row):
    choice = brain._candidate(row, seat, st, set(), set(), True)
    assert isinstance(choice, Choice)
    assert choice.slot == seat.slots[row["idx"]]
    assert "补位→" in choice.label
    assert st.shop_cards[choice.slot].name in NAMES
    pf._buy_shop_card_safe = Mock()
    ok, receipt = pf._execute_alphaark_choice(choice, st, seat, dry_run=False)
    assert ok and receipt.slot == choice.slot
    pf._buy_shop_card_safe.assert_called_once_with(choice.slot, st, owner.geo)
    assert receipt.shop[choice.slot]["name"] == st.shop_cards[choice.slot].name
    assert receipt.shop[choice.slot]["canonical_name"] == brain.env.shop[choice.slot].name


def test_real_price_disagreement_still_blocks_the_purchase(session):
    pf, brain, owner, _ = session
    st = project(pf)
    seat = brain.observe(owner, st)
    idx = next(row["idx"] for row in seat.state["shop"] if row["name"] == "真理")
    pos = seat.slots[idx]
    st.shop_cards[pos] = replace(st.shop_cards[pos], price=2)
    with pytest.raises(AlphaArkPriceMismatch, match="Sharp"):
        brain._candidate(dict(kind="buy", idx=idx, price=1), seat, st, set(), set(), True)
    assert pf.actor.mock_calls == []


def test_roster_and_native_layout_use_canonical_names_but_touch_uses_display(session):
    pf, brain, owner, _ = session
    st = project(pf)
    seat = brain.observe(owner, st)
    board, bench = seat.state["board"], seat.state["bench"]
    assert not seat.unknown_board and not seat.state["unknown_bench"] and not seat.notes
    assert [p["name"] for p in board] == [u.spec.name for u in brain.env.board] == ["拜松"]
    assert [p["name"] for p in bench] == [u.spec.name for u in brain.env.bench] == ["卡达", "真理"]
    card_state = pf._build_alphaark_card_state_from_packet(brain)
    assert card_state["board"] == board and card_state["bench"] == bench
    assert owner.board_unit_records == {(2, 3): "预备干员-重装"}
    assert owner.live_bench_slots == [(7, "预备干员-术师"), (9, "Sharp")]
    assert seat.identity(107)["name"] == "预备干员-术师"
    assert seat.identity(107)["canonical_name"] == "卡达"
    ranked = brain.runner.request("rank", seat.state)["ranked"]

    def execute(kind, **fields):
        row = next(r for r in ranked if r["kind"] == kind and fields.items() <= r.items())
        choice = brain._candidate(row, seat, st, set(), set(), True)
        assert isinstance(choice, Choice), choice
        ok, receipt = pf._execute_alphaark_choice(choice, st, seat, dry_run=False)
        assert ok
        return receipt

    assert execute("equip", item=303, target=223).recipient == (2, 3)
    pf.actor.equip_to_board_cell.assert_called_once_with(3, 2, 3, shop_expanded=True)
    assert execute("equip", item=303, target=107).recipient == 7
    pt = owner.geo.recall_bench_drop_point(7, st.width, st.height)
    pf.actor.equip_to_pixel.assert_called_once_with(3, pt, shop_expanded=True)
    assert execute("sell", uid=109).slot == 9
    pf.actor.sell_bench_unit.assert_called_once_with(9, shop_expanded=True)
    receipt = execute("field", uid=107)
    assert receipt.slot == 7 and receipt.name == "预备干员-术师"
    pf.actor.deploy_from_bench.assert_called_once_with(
        7, *receipt.target, receipt.facing, shop_expanded=True, unit_name=receipt.name)
    event = PacketEvent(seq=55, ts=50., kind="board_sync", payload={"units": []})
    pf.state.board_units[receipt.target] = {"name": "卡达", "facing": receipt.facing}
    assert not receipt.matches(event, pf.state)
    pf.state.board_units[receipt.target]["name"] = "预备干员-术师"
    assert receipt.matches(event, pf.state)


def _ocr_screen(st):
    cards = {i: replace(card, is_stand_in=None, canonical_name="")
             for i, card in st.shop_cards.items() if not card.bought}
    return replace(st, stand_in_map=None, shop_cards=cards)


def test_ocr_fallback_recognizes_real_names_verifies_display_and_reuses_packet_map(session):
    pf, brain, owner, _ = session
    st = _ocr_screen(project(pf))
    matcher = owner.vision.matcher
    for name, canonical in NAMES.items():
        assert matcher.match(name, in_shop_only=True) == (name, "operator")
        assert matcher.match(name) == (name, "operator")
        tier = brain.env.catalog.operators[canonical].tier
        assert matcher.op_tiers[name] == owner.vision._op_tiers[name] == tier
    brain.activate_vision(owner.vision)
    assert owner.vision.matcher is matcher
    brain.sync_live_state(st)
    seat = brain.observe(owner, st)
    assert len(seat.slots) == 3 and not seat.notes
    assert brain.env.shop[5].name == "拜松" and st.shop_cards[5].name == "预备干员-重装"
    bridge = BackgroundPacketBridge(pf.source, owner=owner)
    bridge.pf = pf
    assert bridge._shop_matches_ocr(st)

    job = pf.actor.ctrl.post_screencap.return_value.wait.return_value
    job.succeeded = True
    job.get.return_value = np.ones((pf.actor.h, pf.actor.w, 3), np.uint8)
    screen = Mock()
    vis = screen.vision
    vis.has_detail_panel.return_value = False
    vis.is_rest_ui_ready_fast.return_value = (True, True)
    vis.same_frame_ocr.side_effect = lambda *_: nullcontext()
    vis.read_state.return_value = st
    vis.has_facing_prompt.return_value = False
    pending = PendingReceipt(pf.state, "buy", slot=5)

    def review():
        return read_shop_observation(pending, owner=screen, actor=pf.actor, context=None, trace=pf.trace)

    assert review().unchanged
    st.shop_cards[5] = replace(st.shop_cards[5], name="拜松")
    assert not bridge._shop_matches_ocr(st)
    assert review() is None
    brain.reset_for_new_match()
    brain.activate_vision(owner.vision)
    assert not brain.stand_in_map
    assert "预备干员-重装" not in owner.vision.matcher.shop_op_names


@pytest.mark.parametrize("promo", [False, True])
def test_non_replacement_unknown_operators_are_not_silently_translated(session, promo):
    pf, brain, owner, dec = session
    if promo:
        _apply(pf.state, dec.feed_frame(_inventory(dec, promo=True)))
    st = project(pf)
    for t in (0, 3, "1", True):
        assert brain.operator_name("Sharp", dict(char_type=t, canonical_name="真理")) == "Sharp"
    assert brain.operator_name("Sharp", dict(is_stand_in=True, canonical_name="卡达")) == "卡达"
    assert not brain.operator_name("Sharp", dict(is_stand_in=True, canonical_name="表外标准名"))
    assert brain.operator_name("陌生名字", dict(canonical_name="真理")) == "陌生名字"
    for pos, card in list(st.shop_cards.items()):
        if not card.bought:
            st.shop_cards[pos] = replace(card, name="Sharp", is_stand_in=False, canonical_name="真理")
    brain.sync_live_state(st)
    with pytest.raises(AlphaArkUnsupportedEntryError, match="Sharp"):
        brain.observe(owner, st)
    assert not pf.actor.mock_calls


def test_unknown_board_bench_and_mixed_sheet_keep_their_occupancy_guards(session):
    pf, brain, owner, _ = session
    st = project(pf)
    owner.board_unit_records[(2, 3)] = "#98765"
    owner.board_unit_meta[(2, 3)].update(name="#98765", canonical_name="拜松", is_stand_in=False)
    owner.live_bench_meta[9].update(is_stand_in=False)
    st.shop_cards[5] = replace(st.shop_cards[5], name="#98765", is_stand_in=False, canonical_name="拜松")
    brain.sync_live_state(st)
    seat = brain.observe(owner, st)
    assert seat.unknown_board == {(2, 3)} and not seat.state["board"]
    assert seat.state["unknown_bench"] == [9]
    assert set(seat.slots.values()) == {3, 4}
    assert not brain.env.board
    assert any("新版本" in note for note in seat.notes)


def test_two_real_sharp_slots_in_one_seat_keep_separate_rules_and_ocr(session, tmp_path):
    pf, brain, owner, _ = session
    cache = tmp_path / "multi.json"
    dec = StrongholdBinaryDecoder(context_cache_path=cache)
    pool = [("chess_char_4_23_a", "char_609_acguad", 1),
            ("chess_char_6_13_a", "char_609_acguad", 1)]
    events = dec.feed_frame(_start(pool))
    events += dec.feed_frame(_frame(306, _build_306_payload(
        seat=1, hp=30, round_num=11, level=6, gold=16, price=8,
        offers=[(0, 3, 228, 0), (1, 4, 178, 0)],
        chars=[(101, 228, []), (102, 178, [])], items=[],
        units=[(101, 2, 5, 1, 0), (102, 0, -2, 0, 0)],
        bond_ids=dec.catalog.bond_identifiers, bond_overrides={})))
    _apply(pf.state, events)
    pf.state.shop_expanded = True
    st = project(pf)
    assert "Sharp" not in st.stand_in_map
    assert set(st.stand_in_variants["Sharp"]) == {"仇白", "史尔特尔"}
    assert owner.vision.matcher.match("Sharp", in_shop_only=True) == ("Sharp", "operator")
    assert owner.vision.matcher.op_tiers["Sharp"] == 0  # mixed tier cannot prove a promotion
    assert brain.operator_name("Sharp") not in brain.ops
    assert {c.name for c in st.shop_cards.values()} == {"Sharp"}
    seat = brain.observe(owner, st)
    assert seat.state["board"][0]["name"] == "仇白"
    assert seat.state["bench"][0]["name"] == "史尔特尔"
    assert not seat.unknown_board and not seat.state["unknown_bench"]
    assert brain.env.shop[4].name == "史尔特尔" and brain.env.shop[5].name == "仇白"
    assert {(seat.slots[p["idx"]], p["name"]) for p in seat.state["shop"]} == {(4, "史尔特尔"), (5, "仇白")}
    assert owner._operator_merge_sources("Sharp")[1:] == ([], [])
    dest = (1, 2)
    pending = PendingReceipt(pf.state, "layout", slot=7, target=dest, name="Sharp")
    ack = PacketEvent(seq=100, ts=1., kind="board_sync", payload={"units": []})
    pf.state.board_units[dest] = dict(name="Sharp", canonical_name="仇白", is_stand_in=True)
    assert not pending.matches(ack, pf.state)
    pf.state.board_units[dest]["canonical_name"] = "史尔特尔"
    assert pending.matches(ack, pf.state)
    dec._save_context_cache("qa")
    restored = StrongholdBinaryDecoder(context_cache_path=cache)
    cached = []
    assert restored._try_hydrate_from_cache("qa", 21., cached)
    saved = _apply(PacketMatchState(), cached)
    assert saved.stand_in_variants == pf.state.stand_in_variants
    assert saved.shop_cards[4]["canonical_name"] == "史尔特尔"
    assert saved.shop_cards[5]["canonical_name"] == "仇白"


def test_ledger_and_snapshot_keep_visible_name_and_slot_tier(session):
    pf, brain, owner, _ = session
    st = project(pf)
    owner._active_brain = brain
    owner._set_board_unit_meta((2, 3), "预备干员-重装", source="detail_panel", elite=False)
    assert owner.board_unit_meta[(2, 3)]["canonical_name"] == "拜松"
    snap = owner.build_ai_memory_snapshot()
    assert snap["stand_in_map"] == NAMES
    assert snap["shop"][5]["name"] == "预备干员-重装"
    assert snap["shop"][5]["canonical_name"] == "拜松"
    assert snap["shop"][5]["is_stand_in"]
    assert snap["bench_slots"][9]["name"] == "Sharp"
    assert snap["bench_slots"][9]["canonical_name"] == "真理"
    assert snap["bench_slots"][9]["tier"] == 2
    board = next(p for p in snap["board"]["cells"] if p["name"] == "预备干员-重装")
    assert board["canonical_name"] == "拜松"
    assert board["live_tier"] == 1
    assert st.shop_cards[5].name == "预备干员-重装"
    owner._set_board_unit_meta((2, 3), "拜松", source="detail_panel", elite=False)
    assert "is_stand_in" not in owner.board_unit_meta[(2, 3)]


def test_self_heal_preserves_stand_in_dual_names_and_drops_stale_mapping_on_replace(session):
    from agent.vision import DetailPanelReading

    pf, brain, owner, _ = session
    st = project(pf)
    owner._save_ai_memory_snapshot = Mock()
    owner.match_map_id = "m10"
    st.is_rest_phase = True
    st.shop_expanded = True
    st.is_battle = False
    st.is_ready = False
    st.in_promo_pick = False
    st.remaining_deploy = brain.env.deploy_cap - 1

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    controller = Mock()
    controller.post_screencap.return_value.wait.return_value.get.return_value = img
    actor = Mock(w=1280, h=720, k=1.0, dry_run=False)
    owner.vision.read_equip_replace_cancel = Mock(return_value=None)
    owner.vision.has_detail_panel = Mock(return_value=False)
    owner.vision.is_sell_overlay_visible = Mock(return_value=False)
    owner.vision.read_state = Mock(return_value=st)
    owner.vision.scan_board = Mock(return_value=SimpleNamespace(scores={(2, 3): 1.0}, patches={(2, 3)}))
    owner.vision.rank_board_candidates = Mock(return_value=[(2, 3)])
    owner._scan_bench_slots_safe = Mock(return_value=[7, 9])
    owner._scan_equip_slots_safe = Mock(return_value=[])

    # 1) 场上「预备干员-重装 -> 拜松」+ 整备「预备干员-术师 -> 卡达」「Sharp -> 真理」全盘对账应成功并保留双名映射
    readings = {
        "自动对账场上(2, 3)": DetailPanelReading("预备干员-重装", "operator", 1.0, panel_opened=True, exact_title=True, elite=0),
        "自动对账整备#7": DetailPanelReading("预备干员-术师", "operator", 1.0, panel_opened=True, exact_title=True, elite=0),
        "自动对账整备#9": DetailPanelReading("Sharp", "operator", 1.0, panel_opened=True, exact_title=True, elite=0),
    }
    owner.inspect_point_via_detail = Mock(side_effect=lambda *a, **kw: readings[kw["label"]])
    assert owner._self_heal_alphaark_state(
        object(), controller, actor, brain, 1.0, set(), st.round_num, reason="stand_in_test", heal_idx=1,
    ) is True
    assert owner.board_unit_records == {(2, 3): "预备干员-重装"}
    assert owner.board_unit_meta[(2, 3)]["is_stand_in"] is True
    assert owner.board_unit_meta[(2, 3)]["canonical_name"] == "拜松"
    assert owner.live_bench_meta[7]["name"] == "预备干员-术师"
    assert owner.live_bench_meta[7]["canonical_name"] == "卡达"
    assert owner.live_bench_meta[9]["name"] == "Sharp"
    assert owner.live_bench_meta[9]["canonical_name"] == "真理"
    assert [u.spec.name for u in brain.env.board] == ["拜松"]
    assert [u.spec.name for u in brain.env.bench] == ["卡达", "真理"]

    # 2) 原替补格被替换为普通干员「慕斯」后，绝不沿用旧的 is_stand_in/canonical_name
    readings["自动对账场上(2, 3)"] = DetailPanelReading("慕斯", "operator", 1.0, panel_opened=True, exact_title=True, elite=0)
    assert owner._self_heal_alphaark_state(
        object(), controller, actor, brain, 1.0, set(), st.round_num, reason="replace_test", heal_idx=2,
    ) is True
    assert owner.board_unit_records == {(2, 3): "慕斯"}
    assert "is_stand_in" not in owner.board_unit_meta[(2, 3)]
    assert "canonical_name" not in owner.board_unit_meta[(2, 3)]
    assert [u.spec.name for u in brain.env.board] == ["慕斯"]


def test_recover_missing_roster_accepts_stand_in_display_name(session):
    from agent.vision import DetailPanelReading

    pf, brain, owner, _ = session
    st = project(pf)
    owner._save_ai_memory_snapshot = Mock()
    owner.match_map_id = "m10"
    owner.board_unit_records.clear()
    owner.board_unit_meta.clear()
    owner.occupied_board_cells.clear()
    st.round_num = 4
    st.is_rest_phase = True
    st.shop_expanded = True
    st.is_battle = False
    st.is_ready = False
    st.in_promo_pick = False
    st.remaining_deploy = brain.env.deploy_cap - 1

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    controller = Mock()
    controller.post_screencap.return_value.wait.return_value.get.return_value = img
    actor = Mock(w=1280, h=720, k=1.0, dry_run=False)
    owner.vision.read_state = Mock(return_value=st)
    owner.vision.is_shop_expanded = Mock(return_value=True)
    owner.vision.is_sell_overlay_visible = Mock(return_value=False)
    owner.vision.recognize_board_map = Mock(return_value=("m10", 0.99, 0.5))
    owner.vision.rank_board_candidates = Mock(return_value=[(2, 3)])
    owner._scan_bench_slots_safe = Mock(return_value=[])
    owner._scan_equip_slots_safe = Mock(return_value=[])
    owner.inspect_point_via_detail = Mock(
        return_value=DetailPanelReading("预备干员-重装", "operator", 1.0, panel_opened=True, exact_title=True, elite=0)
    )
    assert owner._recover_missing_roster(object(), controller, actor, brain, st, img, 1.0, set()) is True
    assert owner.board_unit_records == {(2, 3): "预备干员-重装"}
    assert owner.board_unit_meta[(2, 3)]["is_stand_in"] is True
    assert owner.board_unit_meta[(2, 3)]["canonical_name"] == "拜松"
    assert [u.spec.name for u in brain.env.board] == ["拜松"]
