"""
===============================================================================
动态转型接力（pivot_coop / pivot_solo）实机大脑与前后端集成单元测试
===============================================================================
覆盖验证：
  1. pivot_coop / pivot_solo 虚拟路径多形态初始化（含 Path、models/pivot_*、大小写与空白）；
  2. 转型前遇到「资金同时够升本 + 碰牌三合一」时严格优先升本（ACT_UPGRADE）；
  3. 放入核心锚点卡（塔露拉）后立刻锁定【乌萨斯】并热切真实 ONNX
     （models/coop/ursus_v7_sb.onnx 与 models/ursus_v7_grid.onnx），同时对齐伊桑焦点提示；
  4. 转型后 2 回合过渡期防误卖护栏拦截卖出核心锚点与唯一同阵营干员；
  5. 对应专精 .onnx 缺失时优雅降级为聚焦规则老师且不崩溃；
  6. reset_for_new_match() 与回合回退 R1 自动复位回等核状态，并保留 ONNX 会话缓存；
  7. web_ui._resolve_allowed_model_rel / _model_display_label / _resolve_predict_brain /
     start_task 透传，且 MODEL_DISPLAY_CATALOG / COOP_MODEL_DISPLAY_CATALOG 键集合完全不变；
  8. ui/index.html 集成契约（pivot_coop / pivot_solo、#selBrain 仅含 onnx/rule、零裸波浪号等）。
"""

from __future__ import annotations

import io
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
RL_DIR = WORKSPACE / "stronghold_rl_ai"
for _p in (str(ROOT), str(RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.onnx_brain import OnnxStrongholdBrain, parse_pivot_model_mode  # noqa: E402
from env import (  # noqa: E402
    ACT_BUY_START,
    ACT_END_BALANCED,
    ACT_SELL_START,
    ACT_UPGRADE,
    SHOP_SLOTS,
    TWO_MERGE_ELITE_OPS,
    V7_NUM_ACTIONS,
    V7_OBS_DIM,
    ShopCard,
    UnitInst,
)


def _clear_shop(env) -> None:
    """将影子环境商店 6 槽全部置为已购空槽。"""
    env.shop = [
        ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True)
        for s in range(SHOP_SLOTS)
    ]
    env._saved_shop_before_promo = None


def _pick_non_anchor_low_tier_op(env, pivot_core_cards: dict[str, dict[str, float]]):
    """挑选一名不属于任何阵营核心锚点、非伊桑、非两合精锐的 1–2 阶低费干员。"""
    anchors = {nm for mp in pivot_core_cards.values() for nm in mp.keys()}
    for tier in (1, 2):
        for spec in env.catalog.ops_by_tier[tier]:
            if spec.name in anchors or spec.name == "伊桑" or spec.name in TWO_MERGE_ELITE_OPS:
                continue
            return spec
    raise AssertionError("未找到可用的非锚点低费测试干员")


def _pick_non_anchor_faction_op(env, faction: str, pivot_core_cards: dict[str, dict[str, float]]):
    """挑选一名属于指定核心阵营、但不属于该阵营核心锚点的普通干员。"""
    anchors = set(pivot_core_cards.get(faction, {}).keys())
    for tier in (1, 2, 3):
        for spec in env.catalog.ops_by_tier[tier]:
            if faction in spec.core_covenants and spec.name not in anchors and spec.name != "伊桑":
                return spec
    raise AssertionError(f"未找到阵营【{faction}】的非锚点普通干员")


class _ForceActionSession:
    """轻量伪 ONNX 会话：强制给指定动作输出最高 logit，用于稳定触发防误卖护栏。"""

    def __init__(self, forced_action: int, fallback_action: int, num_actions: int = V7_NUM_ACTIONS) -> None:
        self.forced_action = int(forced_action)
        self.fallback_action = int(fallback_action)
        self.num_actions = int(num_actions)

    def run(self, _outputs, inputs):
        mask = np.asarray(inputs["action_mask"], dtype=np.bool_)
        n_act = mask.shape[1]
        logits = np.zeros((1, n_act), dtype=np.float32)
        if 0 <= self.fallback_action < n_act:
            logits[0, self.fallback_action] = 5.0
        if 0 <= self.forced_action < n_act:
            logits[0, self.forced_action] = 100.0
        value = np.array([0.85], dtype=np.float32)
        return logits, value


class TestPivotHandoffMaa(unittest.TestCase):
    """动态转型接力（pivot_coop / pivot_solo）实机集成测试。"""

    def test_parse_pivot_model_mode_variants(self) -> None:
        self.assertEqual(parse_pivot_model_mode("pivot_coop"), "coop")
        self.assertEqual(parse_pivot_model_mode("  PIVOT_COOP  "), "coop")
        self.assertEqual(parse_pivot_model_mode(Path("pivot_coop")), "coop")
        self.assertEqual(parse_pivot_model_mode("models/pivot_coop"), "coop")
        self.assertEqual(parse_pivot_model_mode(r"models\coop\pivot_coop"), "coop")
        self.assertEqual(parse_pivot_model_mode(str(ROOT / "models" / "pivot_coop")), "coop")

        self.assertEqual(parse_pivot_model_mode("pivot_solo"), "solo")
        self.assertEqual(parse_pivot_model_mode("  Pivot_Solo "), "solo")
        self.assertEqual(parse_pivot_model_mode(Path("models/pivot_solo")), "solo")
        self.assertEqual(parse_pivot_model_mode(str(ROOT / "models" / "pivot_solo")), "solo")

        for normal in (None, "", "auto", "models/best.onnx", "models/coop/ursus_v7_sb.onnx", "my_pivot_coop.onnx"):
            self.assertIsNone(parse_pivot_model_mode(normal), f"不应误识别为转型标识: {normal!r}")

    def test_init_pivot_coop_and_solo_without_error(self) -> None:
        from pivot_policy import PivotRuleTeacher

        for raw, expected_mode in (
            ("pivot_coop", "coop"),
            (Path("models/pivot_coop"), "coop"),
            ("  PIVOT_SOLO ", "solo"),
            ("models/pivot_solo", "solo"),
        ):
            br = OnnxStrongholdBrain(brain_mode="onnx", model_path=raw)
            self.assertEqual(br.brain_mode, "onnx")
            self.assertEqual(br.pivot_mode, expected_mode)
            self.assertIsInstance(br._pivot_teacher, PivotRuleTeacher)
            self.assertIsNone(br.session)
            self.assertIsNone(br.model_loaded_path)
            self.assertIsNone(br._pivot_locked_faction)
            self.assertIsNone(br._model_focus_hint)
            self.assertIn("PivotHandoff", br.active_engine_name)
            st = br.get_pivot_status()
            self.assertEqual(st["pivot_mode"], expected_mode)
            self.assertIsNone(st["locked_faction"])
            self.assertIsNone(st["active_model_rel"])

    def test_pre_pivot_strictly_upgrades_before_triple_merge(self) -> None:
        from pivot_policy import PIVOT_CORE_CARDS

        for key in ("pivot_coop", "pivot_solo"):
            br = OnnxStrongholdBrain(brain_mode="onnx", model_path=key)
            low_op = _pick_non_anchor_low_tier_op(br.env, PIVOT_CORE_CARDS)
            br.env.round_num = 3
            br.env.level = 2
            br.env.upgrade_cost = 4
            br.env.money = 10
            br.env.board = [UnitInst(spec=low_op, elite=False)]
            br.env.bench = [UnitInst(spec=low_op, elite=False)]
            _clear_shop(br.env)
            br.env.shop[0] = ShopCard(
                slot=0,
                kind="operator",
                name=low_op.name,
                tier=low_op.tier,
                price=2,
                bought=False,
                op_spec=low_op,
            )
            mask = br.env.action_mask()
            self.assertTrue(bool(mask[ACT_UPGRADE]), f"{key}: 测试前提要求升本合法")
            self.assertTrue(bool(mask[ACT_BUY_START + 0]), f"{key}: 测试前提要求碰牌买入合法")

            act, _val = br.predict_action()
            self.assertEqual(
                act,
                ACT_UPGRADE,
                f"{key}: 资金同时够升本(4)+碰牌(2)时必须严格先升本，实际返回 {br.action_name(act)}",
            )
            self.assertIsNone(br._pivot_locked_faction)
            self.assertIsNone(br.session)
            self.assertIn("转型接力·等核", br.last_pivot_action_note)

    def test_anchor_triggers_lock_and_real_onnx_hotswap(self) -> None:
        import pivot_policy  # noqa: F401

        cases = [
            ("pivot_coop", "ursus_v7_sb.onnx", "models/coop/ursus_v7_sb.onnx"),
            ("pivot_solo", "ursus_v7_grid.onnx", "models/ursus_v7_grid.onnx"),
        ]
        for key, expected_fname, expected_rel in cases:
            onnx_file = ROOT / expected_rel
            self.assertTrue(onnx_file.is_file(), f"缺少真实测试模型: {onnx_file}")

            br = OnnxStrongholdBrain(brain_mode="onnx", model_path=key)
            talulah = br.env.catalog.operators["塔露拉"]
            br.env.round_num = 5
            br.env.level = 4
            br.env.money = 8
            br.env.upgrade_cost = 6
            br.env.board = [UnitInst(spec=talulah, elite=False)]
            br.env.bench = []
            _clear_shop(br.env)

            act, _val = br.predict_action()
            self.assertIsInstance(act, int)
            self.assertEqual(br._pivot_locked_faction, "乌萨斯")
            self.assertEqual(br._model_focus_hint, "乌萨斯")
            self.assertEqual(br._pivot_round, 5)
            self.assertIsNotNone(br.session)
            self.assertTrue(br.is_v7_tile_model)
            self.assertIn(br.model_obs_dim, (V7_OBS_DIM, 2119))
            self.assertEqual(br.model_num_actions, V7_NUM_ACTIONS)
            self.assertIsNotNone(br.model_loaded_path)
            self.assertEqual(br.model_loaded_path.name, expected_fname)
            self.assertIn("乌萨斯", br._pivot_sess_cache)

            st = br.get_pivot_status()
            self.assertEqual(st["locked_faction"], "乌萨斯")
            self.assertEqual(st["pivot_round"], 5)
            self.assertEqual(st["pivot_trigger_card"], "塔露拉")
            self.assertEqual(st["active_model_rel"], expected_rel)
            self.assertTrue(bool(st["pivot_reason"]))
            self.assertIn("[转型接力]", br.last_pivot_action_note)
            self.assertIn("乌萨斯", br.last_pivot_action_note)
            self.assertIn(expected_fname, br.active_engine_name)

    def test_transition_sell_guard_blocks_anchor_and_unique_faction_unit(self) -> None:
        from pivot_policy import PIVOT_CORE_CARDS

        # 场景 1：拦截卖出整备区核心锚点「塔露拉」
        br = OnnxStrongholdBrain(brain_mode="onnx", model_path="pivot_coop")
        talulah = br.env.catalog.operators["塔露拉"]
        other_op = _pick_non_anchor_low_tier_op(br.env, PIVOT_CORE_CARDS)
        br.env.round_num = 5
        br.env.level = 4
        br.env.money = 2
        br.env.upgrade_cost = 8
        br.env.board = [UnitInst(spec=other_op, elite=False)]
        br.env.bench = [UnitInst(spec=talulah, elite=False)]
        _clear_shop(br.env)
        # 注入伪会话至缓存，强制模型输出卖出 bench#0（塔露拉）
        fake_sess = _ForceActionSession(forced_action=ACT_SELL_START + 0, fallback_action=ACT_END_BALANCED)
        br._pivot_sess_cache["乌萨斯"] = {
            "session": fake_sess,
            "obs_dim": V7_OBS_DIM,
            "num_actions": V7_NUM_ACTIONS,
            "path": ROOT / "models" / "coop" / "ursus_v7_sb.onnx",
            "rel_path": "models/coop/ursus_v7_sb.onnx",
            "short_rel": "coop/ursus_v7_sb.onnx",
        }

        act, _ = br.predict_action()
        self.assertEqual(br._pivot_locked_faction, "乌萨斯")
        self.assertNotEqual(act, ACT_SELL_START + 0, "过渡期护栏必须拦截卖出核心锚点「塔露拉」")
        self.assertIn("防误卖护栏", br.last_pivot_action_note)

        # 场景 2：锁定后第 2 回合（R6 <= 5 + 2），拦截卖出唯一普通同阵营【乌萨斯】干员
        unique_ursus = _pick_non_anchor_faction_op(br.env, "乌萨斯", PIVOT_CORE_CARDS)
        br.env.round_num = 6
        br.env.board = [UnitInst(spec=talulah, elite=False)]
        br.env.bench = [UnitInst(spec=unique_ursus, elite=False)]
        _clear_shop(br.env)
        act2, _ = br.predict_action()
        self.assertNotEqual(
            act2,
            ACT_SELL_START + 0,
            f"过渡期护栏必须拦截卖出唯一同阵营卡「{unique_ursus.name}」",
        )
        self.assertIn("防误卖护栏", br.last_pivot_action_note)

    def test_missing_onnx_degrades_gracefully_to_focused_rule_teacher(self) -> None:
        import pivot_policy  # noqa: F401

        with tempfile.TemporaryDirectory() as td:
            empty_models = Path(td) / "models"
            empty_models.mkdir(parents=True)
            br = OnnxStrongholdBrain(brain_mode="onnx", model_path=empty_models / "pivot_coop")
            talulah = br.env.catalog.operators["塔露拉"]
            br.env.round_num = 5
            br.env.level = 4
            br.env.money = 4
            br.env.upgrade_cost = 8
            br.env.board = [UnitInst(spec=talulah, elite=False)]
            br.env.bench = []
            _clear_shop(br.env)

            act, _ = br.predict_action()
            mask = br.env.action_mask()
            self.assertTrue(0 <= act < mask.shape[0] and bool(mask[act]))
            self.assertEqual(br._pivot_locked_faction, "乌萨斯")
            self.assertEqual(br._model_focus_hint, "乌萨斯")
            self.assertIsNone(br.session)
            self.assertIsNone(br._pivot_active_model_rel)
            self.assertIn("规则降级", br.active_engine_name)

    def test_reset_for_new_match_and_round_rollback_preserve_session_cache(self) -> None:
        import pivot_policy  # noqa: F401

        br = OnnxStrongholdBrain(brain_mode="onnx", model_path="pivot_coop")
        talulah = br.env.catalog.operators["塔露拉"]
        br.env.round_num = 5
        br.env.level = 4
        br.env.money = 6
        br.env.board = [UnitInst(spec=talulah, elite=False)]
        br.env.bench = []
        _clear_shop(br.env)
        br.predict_action()
        self.assertEqual(br._pivot_locked_faction, "乌萨斯")
        cached_sess = br.session
        self.assertIsNotNone(cached_sess)

        # 1) 显式调用 reset_for_new_match() 自动复位，并保留 session 缓存
        br.reset_for_new_match()
        self.assertIsNone(br._pivot_locked_faction)
        self.assertIsNone(br._pivot_round)
        self.assertIsNone(br._pivot_trigger_card)
        self.assertIsNone(br._pivot_active_model_rel)
        self.assertIsNone(br._model_focus_hint)
        self.assertIsNone(br.session)
        self.assertIsNone(br.model_loaded_path)
        self.assertFalse(br.is_v7_tile_model)
        self.assertIsNone(br._pivot_teacher.locked_faction)
        self.assertIn("乌萨斯", br._pivot_sess_cache)

        # 再次命中塔露拉时应秒级命中缓存，复用同一 InferenceSession 对象
        br.env.round_num = 5
        br.env.level = 4
        br.env.money = 6
        br.env.board = [UnitInst(spec=talulah, elite=False)]
        br.env.bench = []
        _clear_shop(br.env)
        br.predict_action()
        self.assertEqual(br._pivot_locked_faction, "乌萨斯")
        self.assertIs(br.session, cached_sess)

        # 2) 回合数直接回退至 R1（新局开始）自动复位回等核状态，且仍保留缓存
        br.env.round_num = 1
        br.env.level = 1
        br.env.money = 3
        br.env.board = []
        br.env.bench = []
        _clear_shop(br.env)
        br.predict_action()
        self.assertIsNone(br._pivot_locked_faction)
        self.assertIsNone(br._pivot_round)
        self.assertIsNone(br._model_focus_hint)
        self.assertIsNone(br.session)
        self.assertIsNone(br._pivot_teacher.locked_faction)
        self.assertIn("乌萨斯", br._pivot_sess_cache)
        self.assertIn("等核", br.last_pivot_action_note)

    def test_web_ui_whitelist_passthrough_and_catalog_keys_unchanged(self) -> None:
        from agent.main import StrongholdAgentController
        from web_ui import COOP_MODEL_DISPLAY_CATALOG, MODEL_DISPLAY_CATALOG, StrongholdWebController

        expected_solo_keys = {
            "generalist_v7_2801.onnx",
            "ursus_v7_2801.onnx",
            "sargon_v7_2801.onnx",
            "kazimierz_v7_2801.onnx",
            "kjerag_v7_2801.onnx",
            "leithanien_v7_2801.onnx",
            "yan_v7_2801.onnx",
            "iberia_v7_2801.onnx",
            "aegir_v7_2801.onnx",
            "victoria_v7_2801.onnx",
            "siracusa_v7_2801.onnx",
            "ursus_v7_grid.onnx",
            "sargon_v7_grid.onnx",
            "kazimierz_v7_grid.onnx",
            "kjerag_v7_grid.onnx",
            "leithanien_v7_grid.onnx",
            "yan_v7_grid.onnx",
            "iberia_v7_grid.onnx",
            "aegir_v7_grid.onnx",
            "victoria_v7_grid.onnx",
            "siracusa_v7_grid.onnx",
            "ursus_dream6.onnx",
            "best.onnx",
        }
        expected_coop_keys = {
            "yan_v7_sb.onnx",
            "siracusa_v7_sb.onnx",
            "kazimierz_v7_sb.onnx",
            "ursus_v7_sb.onnx",
            "sargon_v7_sb.onnx",
            "leithanien_v7_sb.onnx",
            "kjerag_v7_sb.onnx",
            "aegir_v7_sb.onnx",
            "victoria_v7_sb.onnx",
            "iberia_v7_sb.onnx",
        }
        self.assertEqual(set(MODEL_DISPLAY_CATALOG.keys()), expected_solo_keys)
        self.assertEqual(set(COOP_MODEL_DISPLAY_CATALOG.keys()), expected_coop_keys)

        with tempfile.TemporaryDirectory() as td:
            root_p = Path(td)
            (root_p / "models" / "coop").mkdir(parents=True)
            (root_p / "models" / "best.onnx").write_bytes(b"stub")
            wctrl = StrongholdWebController(root_dir=root_p)

            # 合法虚拟转型标识放行并规范化
            self.assertEqual(wctrl._resolve_allowed_model_rel("pivot_coop"), "pivot_coop")
            self.assertEqual(wctrl._resolve_allowed_model_rel("PIVOT_COOP"), "pivot_coop")
            self.assertEqual(wctrl._resolve_allowed_model_rel("models/pivot_coop"), "pivot_coop")
            self.assertEqual(wctrl._resolve_allowed_model_rel(r"models\pivot_coop"), "pivot_coop")
            self.assertEqual(wctrl._resolve_allowed_model_rel("models/coop/pivot_coop"), "pivot_coop")
            self.assertEqual(wctrl._resolve_allowed_model_rel("./pivot_coop"), "pivot_coop")
            self.assertEqual(wctrl._resolve_allowed_model_rel("pivot_solo"), "pivot_solo")
            self.assertEqual(wctrl._resolve_allowed_model_rel("models/pivot_solo"), "pivot_solo")
            self.assertEqual(wctrl._resolve_allowed_model_rel(r"models\pivot_solo"), "pivot_solo")

            # 非法穿越或越界路径必须拒绝
            for bad in (
                "../pivot_coop",
                "models/../pivot_coop",
                "/pivot_coop",
                "C:/pivot_coop",
                "models/sub/pivot_coop",
                "models/coop/pivot_solo",
                "pivot_coop\x00",
                "pivot_other",
            ):
                self.assertIsNone(wctrl._resolve_allowed_model_rel(bad), f"应拒绝非法路径: {bad!r}")

            self.assertIn("4人叠层", wctrl._model_display_label("pivot_coop"))
            self.assertIn("单人V7", wctrl._model_display_label("pivot_solo"))

            # get_meta 的 models / coop_models 列表仍保持纯磁盘 .onnx 扫描，不被虚拟键污染
            meta = wctrl.get_meta()
            self.assertEqual([m["id"] for m in meta["models"]], ["models/best.onnx"])
            self.assertEqual(meta["coop_models"], [])

            # start_task 透传 --model pivot_coop 与 --model pivot_solo
            captured_cmds: list[list[str]] = []

            class _DummyProc:
                def __init__(self) -> None:
                    self.stdout = io.StringIO("")
                    self._handle = 0

                def poll(self):
                    return 0

                def wait(self, timeout=None):
                    return 0

            def _fake_popen(cmd, **_kwargs):
                captured_cmds.append(list(cmd))
                return _DummyProc()

            with mock.patch("web_ui.subprocess.Popen", side_effect=_fake_popen):
                ok1, _msg1 = wctrl.start_task({"mode": "check", "brain": "onnx", "model_path": "models/pivot_coop"})
                self.assertTrue(ok1)
                self.assertEqual(wctrl._current_cfg["model_path"], "pivot_coop")
                idx1 = captured_cmds[-1].index("--model")
                self.assertEqual(captured_cmds[-1][idx1 + 1], "pivot_coop")

                ok2, _msg2 = wctrl.start_task({"mode": "check", "brain": "onnx", "model_path": "pivot_solo"})
                self.assertTrue(ok2)
                self.assertEqual(wctrl._current_cfg["model_path"], "pivot_solo")
                idx2 = captured_cmds[-1].index("--model")
                self.assertEqual(captured_cmds[-1][idx2 + 1], "pivot_solo")

            # _resolve_predict_brain 直接返回 pivot 大脑实例而非回退 rule:auto
            agent_ctrl = StrongholdAgentController()
            wctrl._current_cfg = {"brain": "onnx", "model_path": "pivot_coop"}
            p_brain = wctrl._resolve_predict_brain(agent_ctrl)
            self.assertEqual(p_brain.pivot_mode, "coop")

    def test_index_html_pivot_options_and_redlines(self) -> None:
        html = (ROOT / "ui" / "index.html").read_text(encoding="utf-8")
        self.assertIn("pivot_coop", html)
        self.assertIn("pivot_solo", html)
        self.assertIn("动态转型接力（先规则等核 → 4人叠层AI）", html)
        self.assertIn("动态转型接力（先规则等核 → 单人V7 AI）", html)
        self.assertIn("2 回合防误卖护栏", html)

        # #selBrain 必须严格保持 ["onnx", "rule"]
        m_sel = re.search(r'<select\s+id="selBrain"[^>]*>(.*?)</select>', html, flags=re.S)
        self.assertIsNotNone(m_sel, "未找到 #selBrain")
        opts = re.findall(r'<option\s+value="([^"]+)"', m_sel.group(1))
        self.assertEqual(opts, ["onnx", "rule"])

        # 红线：零裸半角波浪号、零 transition: all、零 aria-controls=
        for rel in ("agent/onnx_brain.py", "web_ui.py", "ui/index.html", "tests/test_pivot_handoff_maa.py"):
            txt = (ROOT / rel).read_text(encoding="utf-8")
            self.assertNotIn("\x7e", txt, f"{rel} 存在裸半角波浪号")
        self.assertNotIn("transition: all", html)
        self.assertNotIn("aria-controls=", html)

    def test_v8_specialist_aligns_shop_is_focus_new_without_mutating_focus(self) -> None:
        """校验 V8 单阵营专精构造观测时自动对齐 is_focus_new 且不污染 focus_faction，通才与被 Ban 阵营不受误设。"""
        from env import SHOP_SLOTS, ShopCard, V7_OBS_DIM, V8_CTX_DIM, V8_OBS_DIM, V8_SHOP_EXTRA_DIM

        vic_path = ROOT / "models" / "victoria_v7_grid.onnx"
        if not vic_path.is_file():
            self.skipTest("缺少本地 victoria_v7_grid.onnx")

        br = OnnxStrongholdBrain(brain_mode="onnx", model_path=vic_path, data_dir=RL_DIR / "data")
        if not br.is_v8_model:
            self.skipTest("本地 victoria_v7_grid.onnx 非 V8 模型")

        self.assertIsNone(br.focus_faction)
        self.assertEqual(br._model_focus_hint, "维多利亚")
        vic_op = next(op for op in br.env.catalog.operators.values() if "维多利亚" in op.core_covenants)
        br.env.board = []
        br.env.bench = []
        br.env.shop = [
            ShopCard(slot=0, kind="operator", name=vic_op.name, tier=vic_op.tier, price=3, op_spec=vic_op),
            *[ShopCard(slot=s, kind="operator", name="", tier=1, price=99, bought=True) for s in range(1, SHOP_SLOTS)],
        ]
        idx_focus_new = V7_OBS_DIM + V8_CTX_DIM + 1

        # 1) 正常单阵营 V8 推理：商店维多利亚新卡 is_focus_new 必须为 1.0，且结束后 env.focus_faction 保持 None
        obs_spec = br._build_model_obs()
        self.assertEqual(obs_spec.shape, (V8_OBS_DIM,))
        self.assertAlmostEqual(float(obs_spec[idx_focus_new]), 1.0, places=5)
        self.assertIsNone(br.env.focus_faction)

        # 2) 当维多利亚被 Ban 时，不强行标记 is_focus_new
        br.set_banned_covenants({"维多利亚"}, set())
        obs_banned = br._build_model_obs()
        self.assertAlmostEqual(float(obs_banned[idx_focus_new]), 0.0, places=5)
        br.set_banned_covenants(set(), set())

        # 3) 通才模型（_model_focus_hint=None）保持 is_focus_new == 0.0
        br._model_focus_hint = None
        obs_gen = br._build_model_obs()
        self.assertAlmostEqual(float(obs_gen[idx_focus_new]), 0.0, places=5)
        self.assertEqual(V8_SHOP_EXTRA_DIM, 12)


if __name__ == "__main__":
    unittest.main()
