"""Portable sample. Entirely synthetic, never opens a device, browser or server."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import traceback


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def main():
    root = Path(__file__).resolve().parent
    if root.name == "alphaark":
        root = root.parent
        sys.path.insert(0, str(root))
    print("[1/4] 检查运行文件、模型与版本…", flush=True)
    from agent.alphaark_runtime import alphaark_status, runtime, ROOT
    status = alphaark_status()
    require(status["available"], status["error"])
    print("      ", runtime.request("status"))
    from agent.alphaark_runtime import (
        bloodwolf_status, carry_v2_status, carry_v23_status, stable_status, unified_metav3_status,
    )
    from agent.alphaark_rain import rain_status
    for folder, check in (
        ("alphaark_stable", stable_status),
        ("alphaark_bloodwolf", bloodwolf_status),
        ("unified_metav3", unified_metav3_status),
        ("unified_metav3/carry_v61", lambda: unified_metav3_status(carry=True)),
        ("alphaark_carry_v2", carry_v2_status),
        ("alphaark_carry_v23", carry_v23_status),
        ("alphaark_rain_hs5", rain_status),
    ):
        if (root / "models" / folder).is_dir():
            result = check()
            require(result["available"], f"{folder} 组件异常 {result.get('error', '')}")
            print(f"       {folder} 组件校验通过")
    print("[2/4] 加载工作台与原版决策模块…", flush=True)
    from agent.main import StrongholdAgentController
    from agent.vision import LiveScreenState, ShopSlotReading
    from agent.alphaark_live import AlphaArkTurn
    import web_ui
    import run_live
    require(callable(AlphaArkTurn.step) and callable(run_live.main), "工作台模块不完整")
    if (ROOT / "portable.default").exists():
        require((root / "ui/index.html").is_file(), "前端文件缺失")
        require(callable(web_ui.StrongholdWebController.get_alphaark_status), "缺少工作台入口")
        for file in ("det.onnx", "rec.onnx", "keys.txt"):
            require((root / "resource/base/model/ocr" / file).is_file(), f"缺少 OCR 文件 {file}")
    with tempfile.TemporaryDirectory(prefix="aa-check-") as folder:
        o = StrongholdAgentController(preview_path=Path(folder) / "sample.png")
        b = o._get_brain("onnx", "alphaark")
        require(b.is_alphaark and b.session is None, "模型路由错误")
        print("[3/4] 比对单人地图与实际可部署区域…", flush=True)
        maps = b.env.catalog.maps
        require(len(maps) >= 10, "地图数据不完整")
        for key, mp in maps.items():
            mask = {(c, r, tile.is_high) for (c, r), tile in mp.tiles.items()}
            native = runtime.request("tiles", {"map": key})["tiles"]
            require(mask == {tuple(t) for t in native}, f"地图 {key} 的格子不匹配")
        print("[4/4] 使用合成画面数据测试采购、上场、普通与首领站位…", flush=True)
        o.match_map_id = "m10"
        o.board_unit_records = {(3, 3): "拜松", (4, 3): "霜叶"}
        o.live_bench_slots, o._last_detected_bench_occ = [(9, "慕斯")], [9]
        state = LiveScreenState(
            1280, 720, is_rest_phase=True, shop_expanded=True, level=1, round_num=2,
            money=5, hp=18, upgrade_cost=4, frozen=False, shop_cards={
                2: ShopSlotReading(2, "盟约之币", "equipment"),
                3: ShopSlotReading(3, "拜松", "operator"),
                4: ShopSlotReading(4, "深靛", "operator"),
            })
        b.sync_live_state(state, map_id="m10")
        seat = b.observe(o, state)
        choice = b.decide(seat, state)
        require(choice.kind == "buy" and choice.slot == 3, "商店决策或槽位映射与预期不符")
        deploy = b.layout(seat, 109)
        regular = b.layout(seat)
        boss = runtime.request("layout", {**seat.state, "round": 14})
        require(deploy["plan"][0]["uid"] == 109 and regular["scored"] > 0 and
                len(regular["plan"]) == len(boss["plan"]) == 2 and not boss["samples"], "摆位测试失败")
        print(f"      {choice.label}，上场 {deploy['plan'][0]['cell']}，普通回合评分 {regular['scored']} 组")
    print("自检通过。未连接游戏，未发送触控。请双击「启动实机控制台.bat」。")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        print("自检失败，请确认已完整解压。")
        sys.exit(1)
