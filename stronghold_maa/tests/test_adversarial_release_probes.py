"""
StrongholdMAA R1–R4 公开展示升级 · 边界对抗、并发与压力回归测试集（test_adversarial_release_probes.py）。
严格使用 tmp_path 隔离运行，绝不污染工作区 debug/；严禁出现半角波浪号。
"""

from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import urllib.error
import urllib.request

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_MAA_DIR = _TESTS_DIR.parent
_WS_DIR = _MAA_DIR.parent
_RL_DIR = _WS_DIR / "stronghold_rl_ai"
for _p in (str(_MAA_DIR), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.battle_advisor import BattleAdvisor  # noqa: E402
from agent.onnx_brain import OnnxStrongholdBrain  # noqa: E402
from agent.packet_capture import (  # noqa: E402
    JsonlReplaySource,
    PacketEvent,
    PacketIngestStatus,
    PacketSource,
    PcapReplaySource,
    TcpStreamReassembler,
    audit_passive_capture_safety,
    classify_wire_payload,
    create_packet_source,
    extract_plaintext_messages,
    iter_pcap_records,
)
from agent.packet_fast import PacketFastController, PacketMatchState  # noqa: E402
from overlay_window import (  # noqa: E402
    PYSIDE6_AVAILABLE,
    OverlayProjector,
    StrongholdOverlayWindow,
    physical_rect_to_logical,
)
from web_ui import StrongholdWebController, create_server  # noqa: E402

DATA_DIR = _RL_DIR / "data"


# ============================================================================
# R1: 协议与线缆畸形对抗探针
# ============================================================================


def test_r1_malformed_pcap_and_pcapng_headers_fail_safely() -> None:
    with pytest.raises(ValueError):
        iter_pcap_records(b"\xd4\xc3\xb2\xa1")
    with pytest.raises(ValueError):
        iter_pcap_records(b"\x00" * 32)
    with pytest.raises(ValueError):
        iter_pcap_records(struct.pack("<III", 0x0A0D0D0A, 16, 0x1A2B3C4D) + b"\x00" * 4)

    # 截断记录头 / 超大 incl_len 不应越界崩溃
    trunc = struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1) + b"\x01\x02\x03"
    assert iter_pcap_records(trunc) == []

    huge_len = (
        struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
        + struct.pack("<IIII", 1, 0, 0x7FFFFFFF, 10)
        + b"abcd"
    )
    assert iter_pcap_records(huge_len) == []

    bad_epb = (
        struct.pack("<IIIIII", 0x0A0D0D0A, 28, 0x1A2B3C4D, 0x00010000, 0xFFFFFFFF, 0xFFFFFFFF)
        + struct.pack("<I", 28)
        + struct.pack("<IIIIIII", 0x00000006, 32, 99, 0, 0, 9999, 9999)
        + struct.pack("<I", 32)
    )
    assert iter_pcap_records(bad_epb) == []


def test_r1_http_chunked_negative_size_must_not_infinite_loop() -> None:
    """回归探针：畸形 HTTP Transfer-Encoding: chunked 负十六进制块长度绝不能导致死循环挂起。"""
    result: dict[str, object] = {}

    def _run() -> None:
        buf = bytearray(b"POST /tap HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n-6\r\n123456")
        result["out"] = extract_plaintext_messages(buf)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=1.0)
    assert not th.is_alive(), "extract_plaintext_messages 在处理负 chunk 长度时发生死循环"


def test_r1_http_chunked_sticky_and_utf8_multibyte_split_and_tls_mix() -> None:
    # 1. HTTP 分块粘包：两条完整 chunked 请求粘在同一缓冲区
    def _chunked(obj: dict[str, object]) -> bytes:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        half = max(1, len(body) // 2)
        return (
            b"POST /tap HTTP/1.1\r\nHost: 127.0.0.1\r\nTransfer-Encoding: chunked\r\n\r\n"
            + f"{half:x}\r\n".encode("ascii")
            + body[:half]
            + b"\r\n"
            + f"{len(body) - half:x}\r\n".encode("ascii")
            + body[half:]
            + b"\r\n0\r\n\r\n"
        )

    sticky = bytearray(
        _chunked({"kind": "round_sync", "round": 5, "money": 11})
        + _chunked({"kind": "shop_sync", "shop_cards": [{"slot": 0, "name": "能天使", "price": 5}]})
    )
    msgs, err = extract_plaintext_messages(sticky)
    assert err is None
    assert len(msgs) == 2
    assert len(sticky) == 0

    # 2. UTF-8 多字节截断 JSON 等待后续分片后成功恢复
    full_bytes = '{"kind":"round_sync","round":1}\n{"kind":"shop_sync","name":"能天使"}'.encode("utf-8")
    split_at = full_bytes.index("能".encode("utf-8")) + 1
    buf_utf8 = bytearray(full_bytes[:split_at])
    out1, err1 = extract_plaintext_messages(buf_utf8)
    assert err1 is None
    assert out1 == []
    buf_utf8.extend(full_bytes[split_at:])
    out2, err2 = extract_plaintext_messages(buf_utf8)
    assert err2 is None
    assert len(out2) == 2
    assert out2[1]["name"] == "能天使"

    # 3. 明文 JSON 后混入 TLS 1.2/1.3 握手字节
    mixed = bytearray(b'{"kind":"round_sync","round":2}\n\x16\x03\x01\x00\x05hello')
    out_m, err_m = extract_plaintext_messages(mixed)
    assert out_m == [{"kind": "round_sync", "round": 2}]
    assert err_m == "tls_encrypted"
    assert classify_wire_payload(b"\x17\x03\x03\x00\x10encrypted") == "tls_encrypted"


def test_r1_websocket_fragmented_frames_reassembly() -> None:
    """回归探针：RFC 6455 分片 WebSocket 帧（FIN=0 opcode=0x01 + FIN=1 opcode=0x00）应重组为完整 JSON。"""
    p1 = b'{"kind":"round_sync",'
    p2 = b'"round":3}'
    f1 = bytes([0x01, len(p1)]) + p1
    f2 = bytes([0x80, len(p2)]) + p2
    buf = bytearray(f1 + f2)
    msgs, err = extract_plaintext_messages(buf)
    assert err is None
    assert len(msgs) == 1
    assert msgs[0]["kind"] == "round_sync"
    assert msgs[0]["round"] == 3


def test_r1_tcp_reassembler_flush_all_deduplicates_overlapping_ooo_segments() -> None:
    """回归探针：流起始缺包后收到乱序重叠分段时，flush_all 不得重复拼接重叠字节。"""
    reasm = TcpStreamReassembler()
    fk = ("tcp", "127.0.0.1", 1000, "127.0.0.1", 2000)
    reasm.seed_flow(fk, 100)
    assert reasm.feed_tcp(fk, 105, b"56789") == b""
    assert reasm.feed_tcp(fk, 103, b"3456789") == b""
    flushed = reasm.flush_all()
    assert flushed == [(fk, b"3456789")]


def test_r1_invalid_port_in_bridge_source_reports_error_instead_of_crashing() -> None:
    """回归探针：udp://host:99999 或非数字端口应温和进入 error 状态而非未捕获 ValueError 崩溃。"""
    for bad_uri in ("udp://127.0.0.1:99999", "udp://127.0.0.1:abc"):
        src = create_packet_source(bad_uri)
        src.open()
        assert src.status().state == "error"


def test_r1_packet_fast_unknown_ids_extreme_econ_short_ack_timeout_and_zero_invariants(
    tmp_path: Path,
) -> None:
    jsonl = tmp_path / "extreme.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "kind": "round_sync",
                "round_num": 15,
                "money": 0,
                "hp": -5,
                "map_id": "m_unknown_99",
                "strategy_id": "band_unknown_99",
                "is_rest_phase": True,
                "shop_cards": [{"slot": 0, "name": "芬", "kind": "operator", "price": 3}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    brain = OnnxStrongholdBrain(model_path=None, data_dir=DATA_DIR, brain_mode="rule")

    class _DummyOwner:
        def __init__(self) -> None:
            self.snapshots = 0

        def _save_ai_memory_snapshot(self, **_kw: object) -> None:
            self.snapshots += 1

        def read_manual_control(self) -> dict[str, object]:
            return {"paused": False, "pause_before_ready": False, "pending_commands": [], "auto_equip": True}

    owner = _DummyOwner()
    pf = PacketFastController(create_packet_source(f"replay://{jsonl}"), owner=owner, brain=brain)
    res_dry = pf.run_check_or_dry(dry_run=True)
    assert res_dry["ok"] is True
    assert res_dry["round"] == 15
    assert res_dry["money"] == 0
    assert res_dry["hp"] == 0
    assert res_dry["trace"]["confirm_view_clicks"] == 0
    assert res_dry["trace"]["post_action_verify_calls"] == 0
    assert res_dry["trace"]["ocr_calls"] == 0

    # 极短 ack_timeout_sec 下无回执立即停手且保持零点查/零复核/零 OCR 不变量
    class _NoAckSource(PacketSource):
        def __init__(self) -> None:
            self._sent = False

        def poll_events(self, timeout: float = 0.0) -> list[PacketEvent]:
            del timeout
            if not self._sent:
                self._sent = True
                return [
                    PacketEvent(
                        seq=1,
                        ts=1.0,
                        kind="round_sync",
                        payload={
                            "round_num": 3,
                            "money": 10,
                            "level": 2,
                            "hp": 25,
                            "is_rest_phase": True,
                            "shop_cards": [{"slot": 0, "name": "芬", "kind": "operator", "price": 3}],
                        },
                    )
                ]
            return []

        def status(self) -> PacketIngestStatus:
            return PacketIngestStatus(state="listening", source_kind="local_bridge")

    class _DummyActor:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def buy_shop_card(self, *_a: object, **_kw: object) -> None:
            self.calls.append("buy")

        def upgrade_shop(self, *_a: object, **_kw: object) -> None:
            self.calls.append("upgrade")

        def refresh_shop(self, *_a: object, **_kw: object) -> None:
            self.calls.append("refresh")

        def toggle_freeze(self, *_a: object, **_kw: object) -> None:
            self.calls.append("freeze")

        def sell_bench_unit(self, *_a: object, **_kw: object) -> None:
            self.calls.append("sell")

        def equip_to_board_cell(self, *_a: object, **_kw: object) -> None:
            self.calls.append("equip")

        def click_ready(self, *_a: object, **_kw: object) -> None:
            self.calls.append("ready")

    pf_to = PacketFastController(
        _NoAckSource(),
        owner=_DummyOwner(),
        brain=OnnxStrongholdBrain(model_path=None, data_dir=DATA_DIR, brain_mode="rule"),
        actor=_DummyActor(),
        ack_timeout_sec=0.05,
        poll_interval_sec=0.01,
    )
    res_to = pf_to.execute_rest_turn_packet_fast({"auto_ready": True})
    assert res_to["ok"] is False
    assert res_to["degraded_reason"] == "ack_timeout"
    assert res_to["trace"]["ack_timeouts"] >= 1
    assert res_to["trace"]["confirm_view_clicks"] == 0
    assert res_to["trace"]["post_action_verify_calls"] == 0
    assert res_to["trace"]["ocr_calls"] == 0
    assert audit_passive_capture_safety()["safe"] is True


def test_r1_packet_match_state_ignores_malformed_scalar_types() -> None:
    """回归探针：抓包 JSON 中出现非法标量类型（如 round_num='abc'）不应触发未捕获 ValueError 崩溃。"""
    st = PacketMatchState()
    for bad_payload in (
        {"round_num": "not_an_int"},
        {"covenant_layers": {"炎": "abc"}},
        {"units": [{"col": "x", "row": 0, "name": "能天使"}]},
        {"shop_cards": [{"slot": "x", "name": "能天使"}]},
    ):
        st.apply_event(PacketEvent(seq=1, ts=1.0, kind="round_sync", payload=bad_payload))


# ============================================================================
# R2: AI 引擎并发与边界探针
# ============================================================================


def test_r2_battle_advisor_boundaries_and_cache_max_waves_key() -> None:
    brain = OnnxStrongholdBrain(model_path=None, data_dir=DATA_DIR, brain_mode="rule")
    advisor = BattleAdvisor()

    p_empty = advisor.predict_battle(brain.env, [], round_num=1)
    assert p_empty.win_prob == 0.0
    assert p_empty.combat_power_score == 0.0

    ops_12 = [
        {"col": i % 7, "row": i // 7, "name": "能天使", "elite": True, "facing": "right"}
        for i in range(12)
    ]
    p_12 = advisor.predict_battle(brain.env, ops_12, round_num=15)
    assert 0.0 <= p_12.win_prob <= 1.0
    assert 0.0 <= p_12.projected_clear_prob <= 1.0

    p_bad_coords = advisor.predict_battle(
        brain.env,
        [{"col": -1, "row": -1, "name": "能天使"}, {"col": 99, "row": 99, "name": "芬"}],
        round_num=3,
    )
    assert p_bad_coords.combat_power_score == 0.0

    p_unk_wave = advisor.predict_battle(
        brain.env,
        [{"col": 2, "row": 1, "name": "芬"}],
        wave_enemy_key="nonexistent_enemy_999",
        round_num=5,
    )
    assert p_unk_wave.sim_basis == "round_forecast_ensemble"
    assert len(p_unk_wave.wave_outcomes) >= 1

    # 回归探针：不同 max_waves 不得命中同一条缓存键
    advisor.clear_cache()
    p_mw1 = advisor.predict_battle(brain.env, [{"col": 2, "row": 1, "name": "芬"}], round_num=5, max_waves=1)
    p_mw4 = advisor.predict_battle(brain.env, [{"col": 2, "row": 1, "name": "芬"}], round_num=5, max_waves=4)
    assert len(p_mw1.wave_outcomes) == 1
    assert len(p_mw4.wave_outcomes) > 1


def test_r2_battle_advisor_multithreaded_no_deadlock_no_pollution(tmp_path) -> None:
    from importlib.util import find_spec
    from policy_fixture import policy_bytes

    rule_brain = OnnxStrongholdBrain(model_path=None, data_dir=DATA_DIR, brain_mode="rule")
    onnx_brain = None
    if find_spec("onnxruntime") is not None:
        onnx_model = tmp_path / "policy.onnx"
        onnx_model.write_bytes(policy_bytes())
        onnx_brain = OnnxStrongholdBrain(model_path=onnx_model, data_dir=DATA_DIR, brain_mode="onnx")
        assert onnx_brain.session is not None

    class _MockRunner:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._inbox: queue.Queue[str] = queue.Queue()

        def request(self, op: str, state: dict[str, object] | None = None) -> dict[str, object]:
            with self._lock:
                self._inbox.put(op)
                _ = self._inbox.get_nowait()
                if op == "layout":
                    board = (state or {}).get("board") or []
                    return {"plan": [{"uid": u["uid"], "cell": [2, 1], "dir": "right"} for u in board]}  # type: ignore[index]
                if op == "rank":
                    return {"ranked": [{"kind": "end", "logit": 1.0}]}
                raise RuntimeError(f"forbidden op {op}")

    class _MockAlphaArkBrain:
        is_alphaark = True
        active_engine_name = "AlphaArkMock"

        def __init__(self, env: object) -> None:
            self.env = env
            self.runner = _MockRunner()
            self.ops = frozenset(env.catalog.operators.keys())  # type: ignore[attr-defined]
            self.gear = frozenset(env.catalog.equipments.keys())  # type: ignore[attr-defined]
            self.counts = {"steps": 1, "buys": 0, "sells": 0, "refreshes": 0}
            self.links: dict[int, int] = {}
            self.fielded: list[str] = []
            self.benched: list[str] = []
            self.froze = False
            self.avoid_covenants: set[str] = set()
            self.upgrade_blocked_round = None
            self._match_banned_core: set[str] = set()
            self._match_banned_add: set[str] = set()
            self._override_locked_fields: set[str] = set()

    aa_brain = _MockAlphaArkBrain(rule_brain.env)
    snap = {
        "match": {"map_id": "m01", "strategy_id": "band_bonus"},
        "ocr": {"round": 4, "money": 12, "level": 2},
        "board": {"cells": [{"col": 2, "row": 1, "name": "能天使", "facing": "right", "occupied": True}]},
        "bench_slots": [{"slot": 0, "occupied": True, "name": "芬"}],
        "equip_slots": [],
    }

    rule_before = (rule_brain.env.round_num, rule_brain.env.money, len(rule_brain.env.board))
    onnx_before = (
        (onnx_brain.env.round_num, onnx_brain.env.money, len(onnx_brain.env.board))
        if onnx_brain is not None
        else None
    )

    advisor = BattleAdvisor()

    def _task(idx: int) -> tuple[int, float]:
        mod = idx % 3
        if mod == 0:
            adv = advisor.advise_hand_play(aa_brain, snap, None)
        elif mod == 1 or onnx_brain is None:
            adv = advisor.advise_hand_play(rule_brain, snap, None)
        else:
            adv = advisor.advise_hand_play(onnx_brain, snap, None)
        pred = advisor.predict_battle(
            rule_brain.env,
            [{"col": 2, "row": 1, "name": "能天使" if idx % 2 == 0 else "芬"}],
            round_num=(idx % 5) + 1,
        )
        return len(adv.advices), pred.win_prob

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(_task, i) for i in range(48)]
        out = [f.result(timeout=15.0) for f in futs]

    assert len(out) == 48
    assert all(cnt >= 1 and 0.0 <= wp <= 1.0 for cnt, wp in out)
    assert (rule_brain.env.round_num, rule_brain.env.money, len(rule_brain.env.board)) == rule_before
    if onnx_brain is not None:
        assert (onnx_brain.env.round_num, onnx_brain.env.money, len(onnx_brain.env.board)) == onnx_before


# ============================================================================
# R3 & R4: 悬浮窗几何与 Web API 安全对抗探针
# ============================================================================


def test_r3_overlay_projector_extreme_aspects_zero_window_dpi_and_oob_routes() -> None:
    proj = OverlayProjector(DATA_DIR)
    for w, h in ((3440, 1440), (1280, 960), (0, 0), (1, 1)):
        vx, vy, vw, vh = proj.active_viewport(w, h)
        assert vw >= 1 and vh >= 1
        px, py = proj.project_board_point(3.5, 2.0, w, h, shop_expanded=True)
        assert px == px and py == py
        pts = proj.project_route_polyline([[-99, 999], [0, 0], ["bad", None], [6, 3]], w, h, shop_expanded=False)
        assert len(pts) == 3

    assert physical_rect_to_logical((100, 100, 1920, 1080), 192) == (50, 50, 960, 540)
    assert physical_rect_to_logical((100, 100, 1920, 1080), 0) == (100, 100, 1920, 1080)


@pytest.mark.skipif(not PYSIDE6_AVAILABLE, reason="PySide6 未安装")
def test_r3_overlay_render_tolerates_malformed_hand_advice() -> None:
    """回归探针：hand_advice 含非数字坐标或槽位字符串时，paintEvent 绘制不得抛异常崩溃。"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    win = StrongholdOverlayWindow(enable_timers=False)
    try:
        for ha in (
            {"recommended_placements": [{"col": "bad", "row": 1}], "advices": []},
            {"recommended_placements": [], "advices": [{"rank": 1, "kind": "deploy", "board_arrow": {"from_kind": "bench", "from_slot": 0, "to_cell": ["bad", 1]}}]},
            {"recommended_placements": [], "advices": [{"rank": 1, "kind": "buy", "board_arrow": {"from_kind": "shop", "from_slot": "bad"}}]},
        ):
            win.set_overlay_state({"hand_advice": ha, "routes": [{"cells": [[-99, 999], [0, 0]]}]})
            img = QImage(320, 180, QImage.Format.Format_ARGB32)
            painter = QPainter(img)
            try:
                win.render_overlay(painter, 320, 180)
            finally:
                painter.end()
    finally:
        win.close()


def test_r4_web_api_theme_asset_overlay_config_and_start_task_security(tmp_path: Path) -> None:
    (tmp_path / "debug").mkdir()
    ctrl = StrongholdWebController(root_dir=tmp_path, reset_memory_on_init=False)
    srv = create_server("127.0.0.1", 0, controller=ctrl)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = f"http://127.0.0.1:{port}"

    def _req(method: str, path: str, body: dict[str, object] | None = None) -> tuple[int, bytes]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(base + path, data=data, method=method)
        req.add_header("Origin", base)
        if data is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with opener.open(req, timeout=3.0) as resp:
                return int(resp.status), resp.read()
        except urllib.error.HTTPError as exc:
            return int(exc.code), exc.read()

    try:
        # 1. /api/theme-asset 白名单与编码绕过拦截
        code_ok, svg_bytes = _req("GET", "/api/theme-asset?name=exusiai_idle.svg")
        assert code_ok == 200 and b"<svg" in svg_bytes
        for evil_name in (
            "..%2fweb_ui.py",
            "../web_ui.py",
            "..\\web_ui.py",
            "exusiai_idle.svg%00.png",
            "test.png",
            "web_ui.py",
        ):
            code_bad, _ = _req("GET", f"/api/theme-asset?name={evil_name}")
            assert code_bad == 400

        # 2. /api/overlay/config 极端偏移与非法类型校验
        for bad_cfg in (
            {"offset_x": 99999},
            {"offset_x": True},
            {"offset_y": 1.5},
            {"click_through": "yes"},
            {"target_filter": "x" * 200},
            {"target_filter": "abc\ndef"},
        ):
            c_bad, _ = _req("POST", "/api/overlay/config", bad_cfg)
            assert c_bad == 400

        c_ok, _ = _req("POST", "/api/overlay/config", {"offset_x": -2000, "offset_y": 2000})
        assert c_ok == 200

        # 3. start_task 恶意 packet_source 拦截
        for evil_ps in (
            "replay://a;whoami",
            "replay://a|calc",
            "replay://$(whoami)",
            "replay://`id`",
            "replay://" + "a" * 600,
            "file:///etc/passwd",
            "http://127.0.0.1:8080",
        ):
            ok, _msg = ctrl.start_task(
                {"mode": "check", "perception_mode": "packet_fast", "packet_source": evil_ps}
            )
            assert ok is False
    finally:
        srv.shutdown()
        srv.server_close()
