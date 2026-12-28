"""Tier 2 E2E 边界、负例与异常兜底测试套件（F1–F10 每项 5 例，共 50 例）。"""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

from .conftest import assert_readonly_dirs_intact
from .frame_factory import (
    SceneSpec,
    build_scene_frame_and_boxes,
    make_multiframe_ocr_fn,
    make_roi_ocr_fn,
)
from .harness import (
    MAA_ROOT,
    RL_DATA_DIR,
    WORKSPACE_ROOT,
    FakeScreenDevice,
    HttpApiClient,
    diff_tree_snapshots,
    ensure_maa_import_paths,
    find_free_port,
    is_port_listening,
    run_cli_subprocess,
    run_concurrent_memory_rw,
    snapshot_tree_hashes,
    wait_port_closed,
    write_png_file,
)


def _require_desktop_app(root: Path) -> Path:
    path = root / "desktop_app.py"
    if not path.is_file():
        pytest.fail("契约缺失：stronghold_maa/desktop_app.py 尚未合入（M4）")
    return path


# ══════════════════════════════════════════════════════════════════════════════
# F1: 桌面套壳边界与异常兜底 (T2-F1-01 .. T2-F1-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f1_01_desktop_port_already_in_use_fails_cleanly(isolated_root: Path, tmp_path: Path) -> None:
    """T2-F1-01: --port 已被占用时 desktop_app.py 清晰报错非零退出且不挂死。"""
    app_py = _require_desktop_app(isolated_root)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen(1)
        busy_port = int(holder.getsockname()[1])
        res = run_cli_subprocess(
            app_py,
            ["--headless", "--port", str(busy_port)],
            cwd=isolated_root,
            tmp_blocker_dir=tmp_path / "no_torch",
            timeout=15.0,
        )
    assert res.returncode != 0, "端口被占用时应以非零退出码安全失败"
    combined = (res.stdout + "\n" + res.stderr).lower()
    assert ("端口" in combined) or ("address" in combined) or ("bind" in combined) or ("占用" in combined)


def test_t2_f1_02_desktop_rapid_consecutive_start_and_release(isolated_root: Path, tmp_path: Path) -> None:
    """T2-F1-02: 连续两次在同一端口快速启动与退出不发生 TIME_WAIT 死锁或端口残留。"""
    app_py = _require_desktop_app(isolated_root)
    port = find_free_port()
    for round_i in range(2):
        res = run_cli_subprocess(
            app_py,
            ["--headless", "--port", str(port)],
            cwd=isolated_root,
            tmp_blocker_dir=tmp_path / f"no_torch_{round_i}",
            timeout=20.0,
        )
        assert res.returncode == 0, f"第 {round_i + 1} 次启动退出失败: {res.stdout}\n{res.stderr}"
        assert wait_port_closed(port, timeout_sec=3.0), f"第 {round_i + 1} 次退出后端口 {port} 未释放"


def test_t2_f1_03_empty_models_dir_degrades_to_rule_fallback(
    make_isolated_root: Callable[..., Path],
    live_server_factory: Callable[..., dict[str, Any]],
) -> None:
    """T2-F1-03: models/ 目录为空时控制台与大脑接口正常启动并安全回退规则引擎。"""
    empty_root = make_isolated_root(models_mode="empty")
    srv = live_server_factory(empty_root)
    meta = srv["client"].get("/api/meta").json()
    assert meta["models"] == []
    assert meta["model"]["exists"] is False
    assert "规则" in meta["model"]["desc"] or "未加载" in meta["model"]["display_name"]


def test_t2_f1_04_desktop_invalid_port_rejected_cleanly(isolated_root: Path, tmp_path: Path) -> None:
    """T2-F1-04: 非法端口 --port -1 与 --port 70000 均参数校验拒绝而非未捕获崩溃。"""
    app_py = _require_desktop_app(isolated_root)
    for bad_port in ("-1", "70000"):
        res = run_cli_subprocess(
            app_py,
            ["--headless", "--port", bad_port],
            cwd=isolated_root,
            tmp_blocker_dir=tmp_path / f"no_torch_{bad_port}",
            timeout=15.0,
        )
        assert res.returncode != 0, f"非法端口 {bad_port} 应被拒绝"
        assert "Traceback" not in res.stderr, f"非法端口 {bad_port} 触发了未捕获异常:\n{res.stderr}"


def test_t2_f1_05_corrupt_zero_byte_onnx_safe_degradation(
    make_isolated_root: Callable[..., Path],
    live_server_factory: Callable[..., dict[str, Any]],
) -> None:
    """T2-F1-05: 存在 0 字节损坏白名单 .onnx 时不导致模型扫描或服务闪退，且默认启动自动跳过损坏模型选中另一健康通用模型。"""
    from .harness import register_test_policy
    corrupt_name = "local_corrupt.onnx"
    healthy_name = "local_healthy.onnx"

    corrupt_root = make_isolated_root(models_mode="empty")
    register_test_policy(corrupt_root, "corrupt").write_bytes(b"")
    srv = live_server_factory(corrupt_root)
    meta = srv["client"].get("/api/meta").json()
    broken = next((m for m in meta["models"] if m["name"] == corrupt_name), None)
    assert broken is not None
    assert broken["obs_dim"] == 0
    assert broken["num_actions"] == 0

    mixed_root = make_isolated_root(models_mode="empty")
    register_test_policy(mixed_root, "corrupt").write_bytes(b"")
    register_test_policy(mixed_root, "healthy")
    mixed_srv = live_server_factory(mixed_root)
    mixed_cli = mixed_srv["client"]
    mixed_meta = mixed_cli.get("/api/meta").json()
    corrupt_v8 = next((m for m in mixed_meta["models"] if m["name"] == corrupt_name), None)
    healthy_v8 = next((m for m in mixed_meta["models"] if m["name"] == healthy_name), None)
    assert corrupt_v8 is not None and corrupt_v8["obs_dim"] == 0 and corrupt_v8["num_actions"] == 0
    assert healthy_v8 is not None and (healthy_v8["obs_dim"], healthy_v8["num_actions"]) == (2119, 56)

    start_r = mixed_cli.post("/api/start", {"mode": "check", "brain": "onnx"})
    assert start_r.status_code == 200 and start_r.json().get("ok") is True
    try:
        cfg = mixed_cli.get("/api/status").json()["config"]
        assert cfg["model_path"] == f"models/{healthy_name}", (
            f"应跳过排序靠前的 0 字节损坏模型 {corrupt_name}，实际选中: {cfg['model_path']!r}"
        )
    finally:
        mixed_cli.post("/api/stop")


# ══════════════════════════════════════════════════════════════════════════════
# F2: 清理与控制兼容边界 (T2-F2-01 .. T2-F2-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f2_01_legacy_teacher_brain_compat_mapping(live_server: dict[str, Any]) -> None:
    """T2-F2-01: POST /api/start 传入历史 'brain': 'teacher' 时向后兼容映射为 'rule'。"""
    cli = live_server["client"]
    resp = cli.post("/api/start", {"mode": "dry", "brain": "teacher"})
    assert resp.status_code == 200 and resp.json()["ok"] is True
    cfg = cli.get("/api/status").json()["config"]
    assert cfg["brain"] == "rule", f"历史 teacher 应归一化映射至 rule，实际={cfg['brain']!r}"
    cli.post("/api/stop")


def test_t2_f2_02_invalid_mode_rejected_invalid_brain_safe_fallback(live_server: dict[str, Any]) -> None:
    """T2-F2-02: 非法 mode='hack' 返回 400/409；非法 brain='invalid' 安全回退默认 onnx 而不报 500。"""
    cli = live_server["client"]
    r_bad_mode = cli.post("/api/start", {"mode": "hack", "brain": "rule"})
    assert r_bad_mode.status_code in (400, 409)
    assert r_bad_mode.json()["ok"] is False

    r_bad_brain = cli.post("/api/start", {"mode": "check", "brain": "invalid"}, timeout=3.0)
    assert r_bad_brain.status_code == 200
    assert cli.get("/api/status").json()["config"]["brain"] == "onnx"
    cli.post("/api/stop")


def test_t2_f2_03_out_of_range_and_non_numeric_ui_scale_clamped(live_server: dict[str, Any]) -> None:
    """T2-F2-03: 越界 ui_scale=99.0 钳位到 [0.5, 2.0]，非数字 'abc' 回退 1.0。"""
    cli = live_server["client"]
    assert cli.post("/api/start", {"mode": "check", "brain": "rule", "ui_scale": 99.0}).status_code == 200
    assert cli.get("/api/status").json()["config"]["ui_scale"] == pytest.approx(2.0)
    cli.post("/api/stop")

    assert cli.post("/api/start", {"mode": "check", "brain": "rule", "ui_scale": "abc"}).status_code == 200
    assert cli.get("/api/status").json()["config"]["ui_scale"] == pytest.approx(1.0)
    cli.post("/api/stop")


def test_t2_f2_04_browser_button_clicks_zero_js_console_errors(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T2-F2-04: 真实浏览器反复点击核心开关、模式与按需预览，无任何 JS 控制台报错。"""
    assert qt_browser.open(live_server["base_url"] + "/")
    qt_browser.wait_for("document.querySelectorAll('#avoidChips .chip').length === 10")
    for sel in (
        "#btnViewShot",
        "#btnToggleOverlay",
        "#btnToggleOverlay",
        "#dtabShadow",
        "#utilityDock .icon-btn",
        ".mode-opt[data-mode='dry']",
        ".mode-opt[data-mode='check']",
        "#btnStop",
    ):
        assert qt_browser.click(sel), f"页面元素不可点击: {sel}"
    assert qt_browser.console_errors == [], f"前端产生 JS 运行报错: {qt_browser.console_errors}"


def test_t2_f2_05_repeated_stop_when_idle_is_idempotent(live_server: dict[str, Any]) -> None:
    """T2-F2-05: 空闲态连续多次调用 POST /api/stop 幂等返回 ok=True。"""
    cli = live_server["client"]
    for _ in range(3):
        r = cli.post("/api/stop")
        assert r.status_code == 200
        assert r.json()["ok"] is True


# ══════════════════════════════════════════════════════════════════════════════
# F3: 默认避开阵营边界 (T2-F3-01 .. T2-F3-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f3_01_start_omitting_avoid_covenants_defaults_empty(live_server: dict[str, Any]) -> None:
    """T2-F3-01: POST /api/start 省略 avoid_covenants 字段时，默认空列表 []。"""
    cli = live_server["client"]
    assert cli.post("/api/start", {"mode": "check", "brain": "rule"}).status_code == 200
    cfg = cli.get("/api/status").json()["config"]
    assert cfg["avoid_covenants"] == [], f"省略 avoid_covenants 时不应隐式填入阿戈尔: {cfg['avoid_covenants']}"
    cli.post("/api/stop")


def test_t2_f3_02_unknown_covenants_filtered_out_safely() -> None:
    """T2-F3-02: 传入 ['不存在阵营', '', '阿戈尔'] 时过滤无效名称仅保留 ['阿戈尔']。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain

    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    brain.set_avoid_covenants(["不存在阵营", "", "阿戈尔"])
    assert brain.avoid_covenants == {"阿戈尔"}


def test_t2_f3_03_avoiding_all_ten_covenants_does_not_deadlock() -> None:
    """T2-F3-03: 避开全部 10 个核心阵营时不死锁，仍能输出合法动作。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain
    from agent.vision import LiveScreenState, ShopSlotReading

    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    brain.set_avoid_covenants(list(brain.env.catalog.core_covenants))
    st = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=2,
        money=8,
        level=2,
        shop_cards={
            0: ShopSlotReading(slot=0, name="烈夏", kind="operator", price=2),
            1: ShopSlotReading(slot=1, name="精准狙击镜", kind="equipment", price=2),
        },
    )
    brain.sync_live_state(st)
    act, _ = brain.predict_action()
    assert isinstance(act, int) and act >= 0


def test_t2_f3_04_run_live_default_avoid_covenants_is_empty() -> None:
    """T2-F3-04: run_live.py CLI 默认 --avoid-covenants 与 run_task 默认值均不再包含 '阿戈尔'。"""
    txt = (MAA_ROOT / "run_live.py").read_text(encoding="utf-8")
    assert 'default="阿戈尔"' not in txt, "run_live.py CLI 默认值仍为 '阿戈尔'（M1 未清理）"
    assert '["阿戈尔"] if avoid_covenants is None' not in txt, "run_live.run_task 仍默认填入 ['阿戈尔']"


def test_t2_f3_05_ban_5_plus_avoid_5_still_allows_equipment_upgrade_or_ready() -> None:
    """T2-F3-05: Ban 5 核心阵营 + 避开另外 5 核心阵营，商店中装备/升本/结束回合仍可正常执行。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain
    from agent.vision import LiveScreenState, ShopSlotReading

    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    cores = sorted(brain.env.catalog.core_covenants)
    brain.set_avoid_covenants(cores[:5])
    brain.set_banned_covenants(set(cores[5:]))
    st = LiveScreenState(
        width=1280,
        height=720,
        is_rest_phase=True,
        shop_expanded=True,
        round_num=3,
        money=10,
        level=2,
        upgrade_cost=4,
        shop_cards={
            0: ShopSlotReading(slot=0, name="烈夏", kind="operator", price=2),
            1: ShopSlotReading(slot=1, name="精准狙击镜", kind="equipment", price=2),
        },
    )
    brain.sync_live_state(st)
    act, _ = brain.predict_action()
    # 不得购买被避开的核心干员(slot 0)，应允许买装备(slot 1)、升本或结束回合
    assert act != 0


# ══════════════════════════════════════════════════════════════════════════════
# F4: 策略与 V7 路由边界 (T2-F4-01 .. T2-F4-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f4_01_predict_opening_strategy_all_three_extra_strategies() -> None:
    """T2-F4-01: 3 个非 15 基础策略同时出现时，predict_opening_strategy 正常选出合法策略。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain

    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    cands = ["band_closeout", "band_kjerag2", "band_clementia"]
    picked, _ = brain.predict_opening_strategy(cands)
    assert picked in cands


def test_t2_f4_02_partial_v7_models_fallback_when_all_specialists_banned(
    make_isolated_root: Callable[..., Path],
) -> None:
    """T2-F4-02: 仅部分阵营存在 .onnx 时，全被 Ban 后安全回退到可用通用模型。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController

    sub_root = make_isolated_root(models_mode="subset", subset_models=("ursus_v7_grid.onnx", "best.onnx"))
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=sub_root / "debug" / "preview.png",
        control_path=sub_root / "debug" / "manual_control.json",
        state_path=sub_root / "debug" / "ai_memory_state.json",
    )
    ctrl.match_banned_core = set()
    path_ok, fac_ok = ctrl.resolve_specialist_model_path(
        "models/best.onnx",
        models_dir=sub_root / "models",
        avoid_covenants=[],
    )
    assert fac_ok == "乌萨斯" and path_ok.endswith("ursus_v7_grid.onnx")

    ctrl.match_banned_core = {"乌萨斯"}
    path_fb, fac_fb = ctrl.resolve_specialist_model_path(
        "models/best.onnx",
        models_dir=sub_root / "models",
        avoid_covenants=[],
    )
    assert fac_fb is None and path_fb.endswith("best.onnx")


def test_t2_f4_03_unknown_strategy_id_ignored_preserving_1227_obs() -> None:
    """T2-F4-03: set_strategy('unknown_band_xyz') 安全忽略且保持 1227 维观测不变。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain

    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    brain.env.enable_tile_placement = True
    brain.env.obs_dim = 1227
    brain.env.num_actions = 56
    prev = brain.env.strategy_id
    brain.set_strategy("unknown_band_xyz")
    assert brain.env.strategy_id == prev
    assert brain.env.get_obs().shape == (1227,)


def test_t2_f4_04_switching_kjerag_to_kjerag2_has_no_stale_state() -> None:
    """T2-F4-04: band_kjerag 切换至 band_kjerag2 后策略 ID 与观测正常切换无串台。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import EXTRA_ACTIVE_STRATEGIES, OnnxStrongholdBrain

    assert "band_kjerag2" in EXTRA_ACTIVE_STRATEGIES, "EXTRA_ACTIVE_STRATEGIES 缺少 band_kjerag2"
    brain = OnnxStrongholdBrain(brain_mode="rule", data_dir=RL_DATA_DIR)
    brain.set_strategy("band_kjerag")
    assert brain.env.strategy_id == "band_kjerag"
    brain.set_strategy("band_kjerag2")
    assert brain.env.strategy_id == "band_kjerag2"


def test_t2_f4_05_mixed_v6_and_v7_models_distinguished_by_dim(live_server: dict[str, Any]) -> None:
    """T2-F4-05: 默认列表仅暴露通用 V8 与支持的 AlphaArk，且真实 inspect_model 准确区分磁盘 V6 (879/28)、V7 (1227/56) 与 V8 (2119/56) 维度。"""
    ensure_maa_import_paths()
    from agent.coop_support import UNIVERSAL_ALPHAARK_IDS

    from policy_fixture import policy_bytes

    models_dir = live_server["root_dir"] / "models"
    (models_dir / "best.onnx").write_bytes(policy_bytes(879, 28))
    (models_dir / "ursus_v7_grid.onnx").write_bytes(policy_bytes(1227, 56))
    meta = live_server["client"].get("/api/meta").json()
    for m in meta["models"]:
        if m.get("virtual"):
            assert m["id"] in UNIVERSAL_ALPHAARK_IDS and (m["obs_dim"], m["num_actions"]) == (0, 0)
        else:
            assert m["name"] == "local_e2e.onnx" and (m["obs_dim"], m["num_actions"]) == (2119, 56)

    wctrl = live_server["controller"]
    inspected = [wctrl.inspect_model(fp) for fp in sorted(models_dir.glob("*.onnx"))]
    dims = {(m["obs_dim"], m["num_actions"]) for m in inspected if m.get("exists")}
    assert (879, 28) in dims
    assert (1227, 56) in dims
    assert (2119, 56) in dims
    assert all("V6" in m["arch_label"] for m in inspected if (m["obs_dim"], m["num_actions"]) == (879, 28))
    assert all("V7" in m["arch_label"] for m in inspected if (m["obs_dim"], m["num_actions"]) == (1227, 56))
    assert all("V8" in m["arch_label"] for m in inspected if (m["obs_dim"], m["num_actions"]) == (2119, 56))


# ══════════════════════════════════════════════════════════════════════════════
# F5: 2.8.01 过滤与 m12 无高台边界 (T2-F5-01 .. T2-F5-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f5_01_noisy_out_of_pool_shop_text_blocked() -> None:
    """T2-F5-01: 商店 OCR 带价格噪声 '乌有 3费' / '2费 矩' 在 in_shop_only=True 时必须拦截。"""
    ensure_maa_import_paths()
    from agent.vision import CardNameMatcher

    matcher = CardNameMatcher(RL_DATA_DIR)
    assert matcher.match_with_confidence("乌有 3费", in_shop_only=True) is None
    assert matcher.match_with_confidence("2费 矩", in_shop_only=True) is None


def test_t2_f5_02_gift_only_ops_filtered_in_shop_but_kept_elsewhere() -> None:
    """T2-F5-02: 赠送专属干员 '暴躁铁皮' / 'Pith（优等生）' 仅在 in_shop_only=True 被过滤。"""
    ensure_maa_import_paths()
    from agent.vision import CardNameMatcher

    matcher = CardNameMatcher(RL_DATA_DIR)
    for nm in ("暴躁铁皮", "Pith（优等生）"):
        assert matcher.match_with_confidence(nm, in_shop_only=True) is None
        res = matcher.match_with_confidence(nm, in_shop_only=False)
        assert res is not None and res[0] == nm and res[1] == "operator"


def test_t2_f5_03_m12_full_ground_board_converges_without_index_error() -> None:
    """T2-F5-03: m12 无高台地图所有地面格放满后再规划远程干员 截云，不越界访问 high_tiles。"""
    ensure_maa_import_paths()
    from agent.onnx_brain import OnnxStrongholdBrain
    from env import UnitInst

    brain = OnnxStrongholdBrain(brain_mode="onnx", model_path=MAA_ROOT / "models" / "kjerag_v7_grid.onnx", data_dir=RL_DATA_DIR)
    brain.set_map("m12")
    assert not brain.env.map_data.high_tiles
    locked = {coord: "角峰" for coord in brain.env.map_data.tiles.keys()}
    brain.env.board = [UnitInst(spec=brain.env.catalog.operators["截云"])]
    planned = brain.plan_board_deployment("blue_turtle", locked_board=locked)
    assert isinstance(planned, tuple)


def test_t2_f5_04_matcher_handles_empty_punct_and_long_garbage_fast() -> None:
    """T2-F5-04: 空串、纯标点与 500 字符乱码传入 CardNameMatcher 毫秒级返回 None 不抛异常。"""
    ensure_maa_import_paths()
    from agent.vision import CardNameMatcher

    matcher = CardNameMatcher(RL_DATA_DIR)
    t0 = time.perf_counter()
    for bad in ("", "   ", "---【】()（）", "乱" * 500):
        assert matcher.match_with_confidence(bad) is None
    assert (time.perf_counter() - t0) < 0.5


def test_t2_f5_05_ocr_corrections_and_substring_match_jieyun() -> None:
    """T2-F5-05: 易错字 '铜'->'锏'、'湖光星源'->'溯光星源' 及 '3费截云' 子串命中置信度 >=0.92。"""
    ensure_maa_import_paths()
    from agent.vision import CardNameMatcher

    matcher = CardNameMatcher(RL_DATA_DIR)
    assert matcher.match_with_confidence("铜") == ("锏", "operator", 1.0)
    assert matcher.match_with_confidence("湖光星源") == ("溯光星源", "operator", 1.0)
    res = matcher.match_with_confidence("3费截云", in_shop_only=True)
    assert res is not None and res[0] == "截云" and res[2] >= 0.92


# ══════════════════════════════════════════════════════════════════════════════
# F6: 视觉异常兜底边界 (T2-F6-01 .. T2-F6-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f6_01_black_and_empty_images_never_crash_vision() -> None:
    """T2-F6-01: 全黑 1280×720 与 0×0 空数组传入各视觉函数安全返回默认值。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR)
    assert hasattr(vision, "has_detail_panel"), "StrongholdVision 缺少 has_detail_panel（M2）"

    for arr in (np.zeros((720, 1280, 3), dtype=np.uint8), np.zeros((0, 0, 3), dtype=np.uint8)):
        assert vision.has_detail_panel(arr) is False
        assert vision.detect_occupied_bench_slots(arr) == []
        assert vision.detect_occupied_equip_slots(arr) == []
        mid, _, _ = vision.recognize_board_map(arr)
        assert mid is None
        if arr.size > 0:
            st = vision.read_state(None, arr, read_shop=True)
            assert st.is_rest_phase is False


def test_t2_f6_02_city_blue_floor_fragments_not_misread_as_detail_panel() -> None:
    """T2-F6-02: 城区地图零碎蓝色地板（非连续 >240px 蓝血条）不得误判为详情栏。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR)
    assert hasattr(vision, "has_detail_panel"), "StrongholdVision 缺少 has_detail_panel（M2）"
    img, _ = build_scene_frame_and_boxes(
        SceneSpec(detail_visible=True, detail_blue_bar=False, detail_city_noise_only=True)
    )
    assert vision.has_detail_panel(img) is False


def test_t2_f6_03_occluded_hp_returns_none_safely() -> None:
    """T2-F6-03: 顶部 HP 塔被遮挡暗化时，st.hp 返回 None 而不误读。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    img, boxes = build_scene_frame_and_boxes(SceneSpec(round_text="回合 9 休整期", hp_occluded=True))
    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    st = vision.read_state(None, img, read_shop=True)
    assert hasattr(st, "hp"), "LiveScreenState 缺少 hp 属性（M2）"
    assert st.hp is None


def test_t2_f6_04_coop_noise_text_skipped_in_covenant_bar() -> None:
    """T2-F6-04: 顶栏存在真实盟约蓝环且出现联防噪声文案（'叠加盟约禁用'）时真实穿透拦截并返回 {}。"""
    ensure_maa_import_paths()
    from agent.geometry import PixelRect, StrongholdGeometry
    from agent.vision import OcrBox, StrongholdVision

    geo = StrongholdGeometry(RL_DATA_DIR)

    # 正向对照：真实顶栏盟约蓝环 + 数字/名称 OCR 框，无联防噪声时可正常读出 {"炎": 3}
    img_ok, boxes_ok = build_scene_frame_and_boxes(
        SceneSpec(round_text="回合 5 休整期", covenant_layers={"炎": 3}, covenant_coop_noise=False)
    )
    vision_ok = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes_ok))
    st_ok = vision_ok.read_state(None, img_ok, read_shop=True)
    assert hasattr(st_ok, "covenant_layers"), "LiveScreenState 缺少 covenant_layers 属性（M2）"
    assert st_ok.covenant_layers == {"炎": 3}, f"正向对照未读出盟约层数: {st_ok.covenant_layers}"

    # 负向校验：保留同一真实蓝环与 OCR 框，叠加「叠加盟约禁用」中心文本，验证真实穿透至中心文本拦截并返回 {}
    img_noise, boxes_noise = build_scene_frame_and_boxes(
        SceneSpec(round_text="回合 5 休整期", covenant_layers={"炎": 3}, covenant_coop_noise=True)
    )
    base_ocr_noise = make_roi_ocr_fn(boxes_noise)
    coop_ocr_hits: list[tuple[str, tuple[int, int, int, int]]] = []

    def _tracking_ocr(sub_img: np.ndarray, rect: PixelRect) -> list[OcrBox]:
        hits = base_ocr_noise(sub_img, rect)
        for box in hits:
            if "叠加盟约禁用" in box.text:
                coop_ocr_hits.append((box.text, (rect.x, rect.y, rect.w, rect.h)))
        return hits

    vision_noise = StrongholdVision(geo, RL_DATA_DIR, ocr_fn=_tracking_ocr)
    st_noise = vision_noise.read_state(None, img_noise, read_shop=True)
    assert hasattr(st_noise, "covenant_layers"), "LiveScreenState 缺少 covenant_layers 属性（M2）"
    assert coop_ocr_hits, "测试未穿透顶栏蓝环检测并触发中央「叠加盟约禁用」OCR 拦截分支"
    assert st_noise.covenant_layers == {}


def test_t2_f6_05_hand_full_orange_banner_and_shop_change_guard() -> None:
    """T2-F6-05: 满手牌橙红警示条亮起时 is_hand_full 为 True 且结合刷新检测拦截假刷新。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import ShopChangeDetector, StrongholdVision

    img, boxes = build_scene_frame_and_boxes(SceneSpec(hand_full=True))
    vision = StrongholdVision(StrongholdGeometry(RL_DATA_DIR), RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    st = vision.read_state(None, img, read_shop=True)
    assert st.hand_full is True
    refreshed, _, _ = ShopChangeDetector.eval_shop_refresh(
        vision.crop_shop_display(img),
        vision.crop_shop_display(img),
    )
    assert refreshed is False


# ══════════════════════════════════════════════════════════════════════════════
# F7: 详情栏二次确认异常兜底 (T2-F7-01 .. T2-F7-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f7_01_no_detail_panel_after_click_fails_safely(isolated_root: Path) -> None:
    """T2-F7-01: 点击后未弹出详情栏（无蓝血条）时，不误把底层商店卡当详情结果。"""
    ensure_maa_import_paths()
    from agent.actions import NativeMaaActions
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    img, boxes = build_scene_frame_and_boxes(
        SceneSpec(round_text="回合 2 休整期", shop_items=[(0, "截云", 3, [])], detail_visible=False)
    )
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    assert hasattr(ctrl.vision, "has_detail_panel"), "StrongholdVision 缺少 has_detail_panel（M2）"

    dev = FakeScreenDevice(current_image=img)
    actor = NativeMaaActions(dev, ctrl.geo, 1280, 720, dry_run=False)
    rd = ctrl.inspect_point_via_detail(
        None, dev, actor, ctrl.geo.shop_card_tap(0, 1280, 720), expected_kind="operator", before_image=img
    )
    assert rd.name is None, f"无详情栏蓝血条时不应误读出名称: {rd}"


def test_t2_f7_02_fixed_left_roi_fallback_when_diff_is_tiny() -> None:
    """T2-F7-02: 差分区域极小时，固定左栏标题+LV ROI 兜底仍能解析名称与精锐状态。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(SceneSpec(round_text="回合 4 休整期"))
    after_img, after_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            round_text="回合 4 休整期",
            detail_visible=True,
            detail_blue_bar=False,
            detail_diff_mode=False,
            detail_title="截云",
            detail_lv_text="55",
        )
    )
    vision = StrongholdVision(
        StrongholdGeometry(RL_DATA_DIR),
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_img, after_boxes)]),
    )
    rd = vision.read_detail_panel(None, after_img, before_image=before_img, expected_kind="operator")
    assert rd.name == "截云"
    assert getattr(rd, "elite", None) == 1


def test_t2_f7_03_detail_panel_filters_covenant_badges_keeping_jieyun() -> None:
    """T2-F7-03: 详情栏同时含 '炎' / '精准' 盟约标签与 '截云' 时准确过滤盟约并返回 '截云'。"""
    ensure_maa_import_paths()
    from agent.geometry import StrongholdGeometry
    from agent.vision import StrongholdVision

    before_img, before_boxes = build_scene_frame_and_boxes(SceneSpec())
    after_img, after_boxes = build_scene_frame_and_boxes(
        SceneSpec(
            detail_visible=True,
            detail_blue_bar=True,
            detail_title="截云",
            detail_badges=["炎", "精准", "核心盟约"],
        )
    )
    vision = StrongholdVision(
        StrongholdGeometry(RL_DATA_DIR),
        RL_DATA_DIR,
        ocr_fn=make_multiframe_ocr_fn([(before_img, before_boxes), (after_img, after_boxes)]),
    )
    rd = vision.read_detail_panel(None, after_img, before_image=before_img, expected_kind="operator")
    assert rd.name == "截云"


def test_t2_f7_04_dismiss_detail_safe_falls_back_when_all_candidates_occupied() -> None:
    """T2-F7-04: 全部 7 个安全棋盘格都被占用时，dismiss_detail_safe 降级点击 blank_dismiss_point (827,160)。"""
    ensure_maa_import_paths()
    from agent.actions import NativeMaaActions
    from agent.geometry import StrongholdGeometry

    geo = StrongholdGeometry(RL_DATA_DIR)
    dev = FakeScreenDevice(current_image=np.zeros((720, 1280, 3), dtype=np.uint8))
    actor = NativeMaaActions(dev, geo, 1280, 720, dry_run=False)
    assert hasattr(actor, "dismiss_detail_safe"), "NativeMaaActions 缺少 dismiss_detail_safe（M2）"

    all_occupied = {(4, 0), (5, 0), (3, 0), (4, 1), (5, 1), (2, 0), (3, 1)}
    actor.dismiss_detail_safe(occupied_cells=all_occupied, geo=geo)
    fb = geo.blank_dismiss_point(1280, 720)
    assert (fb.x, fb.y) in dev.clicks


def test_t2_f7_05_click_inspect_disabled_keeps_uninspected_status(isolated_root: Path) -> None:
    """T2-F7-05: 关闭 click_inspect_uncertain=False 时跳过二次确认并保留 uninspected。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import StrongholdVision

    ctrl_path = isolated_root / "debug" / "manual_control.json"
    ctrl_path.parent.mkdir(parents=True, exist_ok=True)
    ctrl_path.write_text(
        json.dumps({**StrongholdAgentController.DEFAULT_MANUAL_CONTROL, "click_inspect_uncertain": False}, ensure_ascii=False),
        encoding="utf-8",
    )
    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=ctrl_path,
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    img, boxes = build_scene_frame_and_boxes(
        SceneSpec(round_text="回合 2 休整期", money_text="0", shop_items=[(0, "诗坏雅", 3, [])])
    )
    ctrl.vision = StrongholdVision(ctrl.geo, RL_DATA_DIR, ocr_fn=make_roi_ocr_fn(boxes))
    dev = FakeScreenDevice(current_image=img)
    ctrl.execute_rest_turn(
        None,
        dev,
        {"brain": "rule", "dry_run": False, "auto_ready": False, "max_actions_per_round": 1},
    )
    # 资金为 0 且不查详情时，不应点击商店卡槽 0 查详情
    tap0 = ctrl.geo.shop_card_tap(0, 1280, 720)
    assert (tap0.x, tap0.y) not in dev.clicks
    snap = json.loads((isolated_root / "debug" / "ai_memory_state.json").read_text(encoding="utf-8"))
    assert snap["shop"][0]["uncertain"] is True
    assert snap["shop"][0].get("inspect_status") == "uninspected"


# ══════════════════════════════════════════════════════════════════════════════
# F8: 可视化叠层边界 (T2-F8-01 .. T2-F8-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f8_01_ai_memory_empty_renders_gracefully(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T2-F8-01: 无快照文件时 GET /api/ai-memory 返回 {'empty': true}，前端优雅待命无报错。"""
    resp = live_server["client"].get("/api/ai-memory")
    assert resp.status_code == 200 and resp.json() == {"empty": True}
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.eval_js("document.getElementById('shotOverlay').innerHTML") == ""
    assert qt_browser.console_errors == []


def test_t2_f8_02_norm_rect_boundaries_bounded_no_nan(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T2-F8-02: norm_rect=[0,0,1,1] 与缺省坐标在前端绘制时不产生 NaNpx。"""
    dbg = live_server["root_dir"] / "debug"
    img, _ = build_scene_frame_and_boxes(SceneSpec())
    write_png_file(dbg / "last_self_check.png", img)
    snap = {
        "ts": 1700000200.1,
        "updated_at": "12:00:02",
        "ocr": {"has_frame": True, "shop_expanded": True},
        "board": {
            "cells": [
                {"col": 0, "row": 0, "live_occupied": True, "live_unit": "烈夏", "norm_x": 0.0, "norm_y": 0.0, "norm_rect": [0.0, 0.0, 1.0, 1.0], "confidence": 1.0, "uncertain": False, "inspect_status": "none"}
            ]
        },
        "shop": [{"slot": 0, "ocr_name": "截云", "bought": False, "norm_rect": [0.0, 0.0, 1.0, 1.0]}],
        "equip_slots": [],
        "bench_slots": [],
        "shadow": {},
    }
    (dbg / "ai_memory_state.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-tag').length >= 1")
    ov_html = qt_browser.eval_js("document.getElementById('shotOverlay').innerHTML")
    assert "NaN" not in ov_html
    assert qt_browser.console_errors == []


def test_t2_f8_03_29_simultaneous_items_render_cleanly(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T2-F8-03: 商店6 + 棋盘8 + 整备10 + 装备5 共 29 个条目同屏渲染数量精准无卡死。"""
    dbg = live_server["root_dir"] / "debug"
    img, _ = build_scene_frame_and_boxes(SceneSpec())
    write_png_file(dbg / "last_self_check.png", img)
    snap = {
        "ts": 1700000300.2,
        "updated_at": "12:00:03",
        "ocr": {"has_frame": True, "shop_expanded": True},
        "board": {
            "cells": [
                {"col": i % 7, "row": i // 7, "live_occupied": True, "live_unit": "烈夏", "norm_x": 0.4 + 0.04 * i, "norm_y": 0.3, "norm_rect": [0.4 + 0.04 * i, 0.3, 0.04, 0.06], "confidence": 0.9, "uncertain": False, "inspect_status": "confirmed"}
                for i in range(8)
            ]
        },
        "shop": [
            {"slot": i, "ocr_name": "截云", "bought": False, "norm_rect": [0.18 + 0.11 * i, 0.75, 0.10, 0.22], "confidence": 0.95, "uncertain": False, "inspect_status": "none"}
            for i in range(6)
        ],
        "bench_slots": [
            {"slot": i, "visual_occupied": True, "tracked_name": "角峰", "norm_x": 0.15 + 0.06 * i, "norm_y": 0.67, "norm_rect": [0.15 + 0.06 * i, 0.63, 0.05, 0.08], "confidence": 0.85, "uncertain": False, "inspect_status": "none"}
            for i in range(10)
        ],
        "equip_slots": [
            {"slot": i, "visual_occupied": True, "inspected_name": "坚守盾牌", "norm_x": 0.41 + 0.06 * i, "norm_y": 0.56, "norm_rect": [0.40 + 0.06 * i, 0.53, 0.05, 0.06], "confidence": 0.9, "uncertain": False, "inspect_status": "confirmed"}
            for i in range(5)
        ],
        "shadow": {},
    }
    (dbg / "ai_memory_state.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-tag').length === 29", timeout_sec=8.0)


def test_t2_f8_04_toggle_overlay_clears_and_restores(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T2-F8-04: 关闭识别叠层按钮后 #shotOverlay 立即清空，再次开启立刻恢复。"""
    dbg = live_server["root_dir"] / "debug"
    img, _ = build_scene_frame_and_boxes(SceneSpec())
    write_png_file(dbg / "last_self_check.png", img)
    snap = {
        "ts": 1700000400.1,
        "ocr": {"has_frame": True, "shop_expanded": True},
        "board": {"cells": [{"col": 0, "row": 0, "live_occupied": True, "live_unit": "镜匠", "norm_x": 0.45, "norm_y": 0.40}]},
        "shop": [],
        "equip_slots": [],
        "bench_slots": [],
        "shadow": {},
    }
    (dbg / "ai_memory_state.json").write_text(json.dumps(snap, ensure_ascii=False), encoding="utf-8")
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.click("#btnViewShot")
    qt_browser.wait_for("document.querySelectorAll('#shotOverlay .ar-tag').length >= 1")
    qt_browser.click("#btnToggleOverlay")
    assert qt_browser.eval_js("document.querySelectorAll('#shotOverlay .ar-tag').length") == 0
    qt_browser.click("#btnToggleOverlay")
    assert qt_browser.eval_js("document.querySelectorAll('#shotOverlay .ar-tag').length") >= 1


def test_t2_f8_05_missing_screenshot_returns_404_gracefully(live_server: dict[str, Any], qt_browser: Any) -> None:
    """T2-F8-05: last_self_check.png 不存在时 GET /api/screenshot 返回 404 且前端无报错。"""
    r = live_server["client"].get("/api/screenshot")
    assert r.status_code == 404
    assert qt_browser.open(live_server["base_url"] + "/")
    assert qt_browser.eval_js("document.getElementById('shotPlaceholder').style.display !== 'none'") is True
    assert qt_browser.console_errors == []


# ══════════════════════════════════════════════════════════════════════════════
# F9: 手动记忆覆盖边界与异常校验 (T2-F9-01 .. T2-F9-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f9_01_post_ai_memory_empty_or_malformed_json_returns_400(live_server: dict[str, Any]) -> None:
    """T2-F9-01: POST /api/ai-memory 传入 {} 或非 JSON 垃圾报文返回 HTTP 400 且不破坏已有记忆。"""
    cli = live_server["client"]
    r_empty = cli.post("/api/ai-memory", {})
    assert r_empty.status_code == 400 and r_empty.json().get("ok") is False

    r_bad = cli.post_raw("/api/ai-memory", b"{not valid json")
    assert r_bad.status_code == 400 and r_bad.json().get("ok") is False


def test_t2_f9_02_post_ai_memory_invalid_coords_or_negative_money_returns_400(live_server: dict[str, Any]) -> None:
    """T2-F9-02: 非法坐标、负数资金或非法 elite/布尔标记均返回 HTTP 400 且不写 memory_override.json。"""
    cli = live_server["client"]
    ovr_file = live_server["root_dir"] / "debug" / "memory_override.json"

    invalid_patches = [
        {"ocr": {"money": -5}},
        {"board": [{"col": 7, "row": 4, "name": "镜匠"}]},
        {"board": [{"col": 1, "row": 1, "name": "镜匠", "elite": 9}]},
        {"board": [{"col": 1, "row": 1, "name": "镜匠", "elite": "false"}]},
        {"board": [{"col": 1, "row": 1, "occupied": False, "equips": [{"name": "坚守盾牌", "elite": 9}]}]},
        {"bench": [{"slot": 0, "name": "镜匠", "elite": 9}]},
        {"bench": [{"slot": 0, "occupied": False, "equips": [{"name": "坚守盾牌", "elite": 9}]}]},
        {"bench_slots": [{"slot": 0, "name": "镜匠", "occupied": "false"}]},
        {"equip_bag": [{"slot": 0, "name": "坚守盾牌", "elite": 9}]},
        {"equip_slots": [{"slot": 0, "name": "坚守盾牌", "occupied": "false"}]},
        {"ocr": {"frozen": "false"}},
        {"shop": [{"slot": 0, "name": "截云", "bought": "false"}]},
    ]
    for patch in invalid_patches:
        resp = cli.post("/api/ai-memory", {"patch": patch})
        assert resp.status_code == 400, f"非法补丁 {patch!r} 应返回 400，实际={resp.status_code} {resp.text}"
        assert resp.json().get("ok") is False
    assert not ovr_file.is_file()


def test_t2_f9_03_post_ai_memory_unknown_operator_returns_400(live_server: dict[str, Any]) -> None:
    """T2-F9-03: 传入不存在的干员名称返回 HTTP 400 参数校验错误。"""
    r = live_server["client"].post(
        "/api/ai-memory",
        {"patch": {"board": [{"col": 1, "row": 1, "name": "不存在的测试干员"}]}},
    )
    assert r.status_code == 400


def test_t2_f9_04_idle_post_ai_memory_persists_for_subsequent_controller(live_server: dict[str, Any]) -> None:
    """T2-F9-04: 待机状态下提交 POST /api/ai-memory（含省略 cost 的商店卡）落盘 memory_override.json，后续控制器/大脑读取生效。"""
    cli = live_server["client"]
    resp = cli.post(
        "/api/ai-memory",
        {
            "patch": {
                "ocr": {"round": 6, "money": 18, "level": 5},
                "shop": [
                    {"slot": 0, "name": "截云", "bought": False},
                    {"slot": 1, "name": "精准狙击镜", "bought": False},
                ],
                "shop_replace": True,
            },
            "trigger_predict": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body.get("ok") is True
    shop_out = {int(it["slot"]): it for it in (body.get("ai_memory") or {}).get("shop", [])}
    assert shop_out[0]["name"] == "截云" and type(shop_out[0]["cost"]) is int and shop_out[0]["cost"] == 3
    assert shop_out[1]["name"] == "精准狙击镜" and type(shop_out[1]["cost"]) is int and shop_out[1]["cost"] == 2
    ovr_file = live_server["root_dir"] / "debug" / "memory_override.json"
    assert ovr_file.is_file()

    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=live_server["root_dir"] / "debug" / "last_self_check.png",
        control_path=live_server["root_dir"] / "debug" / "manual_control.json",
        state_path=live_server["root_dir"] / "debug" / "ai_memory_state.json",
    )
    assert hasattr(ctrl, "apply_memory_override")
    # 新控制器必须在初始化或 load_pending_memory_override() 中自动加载持久化覆盖，不允许测试自读兜底
    brain = ctrl._get_brain("rule", "rule:auto")
    if hasattr(ctrl, "load_pending_memory_override"):
        ctrl.load_pending_memory_override()
    assert brain.env.money == 18 and brain.env.level == 5
    assert brain.env.shop[0].name == "截云" and brain.env.shop[0].price == 3
    assert brain.env.shop[1].name == "精准狙击镜" and brain.env.shop[1].price == 2


def test_t2_f9_05_locked_fields_expire_when_advancing_to_next_round(isolated_root: Path) -> None:
    """T2-F9-05: 跨回合推进 R7 -> R8 时，R7 的锁定字段过期解锁并正常接收 R8 新 OCR 值。"""
    ensure_maa_import_paths()
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState

    ctrl = StrongholdAgentController(
        data_dir=RL_DATA_DIR,
        preview_path=isolated_root / "debug" / "preview.png",
        control_path=isolated_root / "debug" / "manual_control.json",
        state_path=isolated_root / "debug" / "ai_memory_state.json",
    )
    brain = ctrl._get_brain("rule", "rule:auto")
    assert hasattr(brain, "apply_memory_override"), "OnnxStrongholdBrain 缺少 apply_memory_override（M1）"

    brain.apply_memory_override({"round": 7, "money": 15})
    brain.sync_live_state(LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=7, money=3))
    assert brain.env.money == 15  # 同回合锁定生效

    brain.sync_live_state(LiveScreenState(width=1280, height=720, is_rest_phase=True, round_num=8, money=9))
    assert brain.env.round_num == 8
    assert brain.env.money == 9


# ══════════════════════════════════════════════════════════════════════════════
# F10: 隔离、并发与只读约束 (T2-F10-01 .. T2-F10-05)
# ══════════════════════════════════════════════════════════════════════════════


def test_t2_f10_01_headless_offline_environment_ready_without_torch_or_emulator() -> None:
    """T2-F10-01: 离线核心依赖（onnxruntime/cv2/PySide6/requests/maa）就绪且无显示器可运行。"""
    import cv2
    import maa
    import onnxruntime as ort
    import PySide6
    import requests

    assert ort.__version__
    assert cv2.__version__
    assert PySide6.__version__
    assert requests.__version__
    assert getattr(maa, "__file__", None)


def test_t2_f10_02_isolated_root_never_pollutes_workspace_debug(
    isolated_root: Path,
    stronghold_debug_baseline: dict[str, tuple[int, str]],
) -> None:
    """T2-F10-02: 向 isolated_root 写入 .tmp 与 override 后，仓库真实 stronghold_maa/debug/ 完全无改动。"""
    (isolated_root / "debug" / "memory_override.json").write_text('{"test":1}', encoding="utf-8")
    (isolated_root / "debug" / "orphan.tmp.json").write_text("{", encoding="utf-8")
    after_dbg = snapshot_tree_hashes(MAA_ROOT / "debug", ignore_names=("__pycache__", ".pytest_cache", "maafw.log"))
    assert diff_tree_snapshots(stronghold_debug_baseline, after_dbg) == {"added": [], "removed": [], "modified": []}


def test_t2_f10_03_parallel_dynamic_ports_zero_collision(
    make_isolated_root: Callable[..., Path],
    live_server_factory: Callable[..., dict[str, Any]],
) -> None:
    """T2-F10-03: 同时启动两个独立动态端口 HTTP 服务实例，端口互不冲突且均可正常访问。"""
    s1 = live_server_factory(make_isolated_root())
    s2 = live_server_factory(make_isolated_root())
    assert s1["port"] != s2["port"]
    assert s1["client"].get("/api/meta").status_code == 200
    assert s2["client"].get("/api/meta").status_code == 200
    assert is_port_listening(s1["port"]) and is_port_listening(s2["port"])


def test_t2_f10_04_concurrent_ai_memory_writes_and_status_reads_atomic(live_server: dict[str, Any]) -> None:
    """T2-F10-04: 并发多线程 POST /api/ai-memory 与 GET /api/status 无半截 JSON 损坏。"""
    # 先探测端点存在性
    probe = live_server["client"].post("/api/ai-memory", {"patch": {"ocr": {"round": 1, "money": 5}}})
    assert probe.status_code == 200, f"POST /api/ai-memory 不可用: {probe.status_code}"

    snapshots, errors = run_concurrent_memory_rw(lambda: HttpApiClient(live_server["base_url"]))
    assert not errors, f"并发读写发现异常: {errors[:5]}"
    assert len(snapshots) >= 20


def test_t2_f10_05_workspace_readonly_constraints_verified(
    readonly_baseline: dict[str, dict[str, tuple[int, str]]],
) -> None:
    """T2-F10-05: 校验全部第三方参考目录与 2.8.01 数据目录在 E2E 执行期间零篡改。"""
    assert_readonly_dirs_intact(readonly_baseline)
