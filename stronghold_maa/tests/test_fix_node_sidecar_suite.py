# -*- coding: utf-8 -*-
"""回归测试套件：Node.js 抓包侧车与 Python 适配层修复（PKT-11 / PKT-16 / CTRL-3）。

使用本机 Node.js v24 原生 TypeScript 类型擦除 + module.registerHooks 直接执行真实
`stronghold_maa/packet_sidecar/src/core.ts` 与 `src/index.ts`（无需 esbuild 或 npm install），
并结合 Python `packet_adapter.py` 与真实 `OnnxStrongholdBrain` 做端到端验证。
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

_MAA_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _MAA_ROOT.parent
if str(_MAA_ROOT) not in sys.path:
    sys.path.insert(0, str(_MAA_ROOT))
if str(_MAA_ROOT / "agent") not in sys.path:
    sys.path.insert(0, str(_MAA_ROOT / "agent"))
if str(_REPO_ROOT / "stronghold_rl_ai") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "stronghold_rl_ai"))

from agent.packet_adapter import (
    DEFAULT_DEPLOY_CAP,
    build_ledger_entries,
    compute_remaining_deploy,
    packet_bench_entries,
    snapshot_to_live_screen_state,
    sync_controller_ledger_from_packet,
)
from agent.packet_bridge import find_node_executable

_SIDECAR_DIR = _MAA_ROOT / "packet_sidecar"
_CORE_TS = _SIDECAR_DIR / "src" / "core.ts"
_INDEX_TS = _SIDECAR_DIR / "src" / "index.ts"
_NODE_EXE = find_node_executable(None) or shutil.which("node") or shutil.which("node.exe")


def _require_node24() -> str:
    if not _NODE_EXE:
        pytest.skip("本机未找到 Node.js 运行时")
    res = subprocess.run([_NODE_EXE, "-v"], capture_output=True, text=True, timeout=10)
    assert res.returncode == 0
    major = int(res.stdout.strip().lstrip("v").split(".")[0])
    if major < 22:
        pytest.skip(f"需要 Node.js 22+ 原生 TS 执行，当前为 {res.stdout.strip()}")
    return _NODE_EXE


def _dummy_geo() -> SimpleNamespace:
    return SimpleNamespace(
        shop_card_tap=lambda slot, w, h, k=1.0, theme="terminal": SimpleNamespace(x=100 + slot * 100, y=600),
        shop_card_norm_rect=lambda slot, w, h, k=1.0, theme="terminal": [0.1, 0.8, 0.2, 0.95],
        refresh_btn=lambda w, h, k=1.0: SimpleNamespace(x=50, y=650),
        freeze_btn=lambda w, h, k=1.0: SimpleNamespace(x=80, y=650),
    )


def _make_owner(
    *,
    locked: set[str] | None = None,
    summon_names: set[str] | None = None,
) -> SimpleNamespace:
    owner = SimpleNamespace(
        board_unit_records={},
        occupied_board_cells=set(),
        summon_board_cells={},
        board_unit_meta={},
        unit_equipped_items={},
        live_bench_slots=[],
        live_bench_meta={},
        _last_detected_bench_occ=[],
        _last_bench_readings=[],
        _inspected_equip_cache={},
        _equip_inspect_status={},
        _last_detected_equip_occ=[],
        _last_equip_readings=[],
        match_layers={},
        match_map_id=None,
        match_banned_core=set(),
        match_banned_add=set(),
        _override_locked_fields=set(locked or ()),
        _pending_board_merges={},
        vision=SimpleNamespace(matcher=SimpleNamespace(summon_names=set(summon_names or ()))),
    )

    def _set_meta(cell, name, **kw):
        owner.board_unit_meta[cell] = {"name": name, **kw}

    owner._set_board_unit_meta = _set_meta
    return owner


# =============================================================================
# PKT-16: packet_adapter.py 单元测试
# =============================================================================


class TestPKT16ComputeRemainingDeploy:
    def test_defaults_to_8_never_shop_term(self):
        # 1 级商店（term=1）上 1 人时，剩余可部署应为 8 - 1 = 7，而非 term - 1 = 0
        snap = {"term": 1, "board": [{"col": 2, "row": 1, "name": "史尔特尔"}]}
        assert compute_remaining_deploy(snap, deploy_cap=None) == 7
        assert compute_remaining_deploy({"term": 3, "board": []}, deploy_cap=None) == DEFAULT_DEPLOY_CAP == 8
        assert compute_remaining_deploy({"term": 2, "board": [{"col": i, "row": 0} for i in range(8)]}, deploy_cap=None) == 0

    def test_uses_snapshot_deploy_cap_when_present(self):
        snap = {"term": 1, "deployCap": 9, "board": [{"col": 1, "row": 1}, {"col": 2, "row": 1}]}
        assert compute_remaining_deploy(snap, deploy_cap=None) == 7
        snap_snake = {"term": 1, "deploy_cap": 9, "board": [{"col": 1, "row": 1}]}
        assert compute_remaining_deploy(snap_snake, deploy_cap=None) == 8

    def test_explicit_deploy_cap_overrides_snapshot_and_default(self):
        snap = {"term": 1, "deployCap": 9, "board": [{"col": 1, "row": 1}, {"col": 2, "row": 1}]}
        assert compute_remaining_deploy(snap, deploy_cap=10) == 8

    def test_board_summons_do_not_consume_operator_deploy_cap(self):
        snap = {
            "term": 1,
            "board": [
                {"col": 1, "row": 1, "name": "鸿雪"},
                {"col": 2, "row": 1, "name": "“打字机”", "isSummon": True},
                {"col": 3, "row": 1, "name": "召唤物#9", "is_summon": True},
            ],
        }
        assert compute_remaining_deploy(snap, deploy_cap=None) == 7

    def test_snapshot_to_live_screen_state_remaining_deploy(self):
        snap = {
            "phase": "prep",
            "round": 1,
            "gold": 4,
            "term": 1,
            "price": 4,
            "shopSlots": 4,
            "board": [{"col": 2, "row": 1, "name": "史尔特尔"}],
            "bench": [],
            "shop": [],
        }
        st = snapshot_to_live_screen_state(snap, _dummy_geo(), w=1280, h=720, k=1.0, deploy_cap=None)
        assert st.remaining_deploy == 7


class TestPKT16BeqEliteAndSummonParsing:
    def test_beq_elite_passthrough(self):
        entries = build_ledger_entries(
            {
                "beq": [
                    {"slot": 0, "name": "炎国短刀", "elite": True},
                    {"slot": 1, "name": "维式重锤", "elite": False},
                    {"slot": 2, "name": "坚守盾牌", "star": "b"},
                    {"slot": 3, "name": "奥术法阵", "star": "a"},
                    {"slot": 4, "name": "歌利亚头盔"},
                ]
            }
        )
        bag = entries["equip_bag"]
        assert bag[4].name == "炎国短刀" and bag[4].elite == 1
        assert bag[3].name == "维式重锤" and bag[3].elite == 0
        assert bag[2].name == "坚守盾牌" and bag[2].elite == 1
        assert bag[1].name == "奥术法阵" and bag[1].elite == 0
        assert bag[0].name == "歌利亚头盔" and bag[0].elite == 0

    def test_summons_extracted_from_summons_list_and_board_without_polluting_board(self):
        snap = {
            "summons": [{"col": 0, "row": 1, "name": "“打字机”"}],
            "board": [
                {"col": 2, "row": 1, "name": "史尔特尔", "elite": False, "facing": "right", "equips": []},
                {"col": 3, "row": 2, "name": "凯瑟琳·召唤物", "isSummon": True},
                {"col": 4, "row": 2, "name": "机动盾牌"},
                # 同格已有真干员，应以真干员为准并移除同格召唤物
                {"col": 0, "row": 1, "name": "银灰", "elite": True, "facing": "left", "equips": []},
            ],
            "bench": [
                {"slot": 0, "name": "水月", "elite": False, "equips": []},
                {"slot": 1, "name": "“打字机”", "isSummon": True},
            ],
        }
        entries = build_ledger_entries(
            snap,
            catalog_operators={"史尔特尔": object(), "银灰": object(), "水月": object()},
            known_summons={"机动盾牌", "“打字机”"},
        )
        assert {(r["col"], r["row"]): r["name"] for r in entries["board"]} == {
            (2, 1): "史尔特尔",
            (0, 1): "银灰",
        }
        assert entries["summons"] == {
            (3, 2): "凯瑟琳·召唤物",
            (4, 2): "机动盾牌",
        }
        assert packet_bench_entries(snap) == {
            9: {
                "name": "水月",
                "elite": False,
                "equips": [],
                "equip_items": [],
                "confidence": 1.0,
                "uncertain": False,
                "inspect_status": "confirmed",
                "source": "packet",
            }
        }


class TestPKT16LedgerSyncRealBrain:
    def test_full_sync_clears_stale_layers_and_syncs_equip_bag_and_summons(self):
        from agent.onnx_brain import OnnxStrongholdBrain

        brain = OnnxStrongholdBrain(model_path=None)
        brain.env.reset()
        # 模拟上一局遗留的脏盟约层数、装备袋和召唤物
        brain.env.layers["维多利亚"] = 120
        brain.env.layers["远见"] = 150
        brain.env.layers["炎"] = 30
        eq_names = list(brain.env.catalog.equipments.keys())
        op_names = list(brain.env.catalog.operators.keys())
        eq_a, eq_b = eq_names[0], eq_names[1]
        op_a = op_names[0]

        owner = _make_owner(summon_names={"“打字机”"})
        owner.match_layers = {"维多利亚": 120, "远见": 150, "炎": 30}
        owner.summon_board_cells = {(5, 3): "旧局召唤物"}

        # 场景 1：新局只有「炎」= 12、两件装备（1 精锐 + 1 普通）、1 个场上召唤物
        snap1 = {
            "phase": "prep",
            "round": 2,
            "gold": 8,
            "term": 1,
            "price": 4,
            "shopSlots": 4,
            "hp": 25,
            "board": [
                {"col": 2, "row": 1, "name": op_a, "elite": False, "facing": "right", "equips": []},
                {"col": 3, "row": 1, "name": "“打字机”", "isSummon": True},
            ],
            "bench": [],
            "beq": [
                {"slot": 0, "name": eq_a, "elite": True},
                {"slot": 1, "name": eq_b, "elite": False},
            ],
            "covenants": {"炎": 12},
            "shop": [],
        }
        st1 = snapshot_to_live_screen_state(snap1, _dummy_geo(), w=1280, h=720, k=1.0)
        sync_controller_ledger_from_packet(owner, snap1, st1, brain=brain)

        # 未出现的旧局盟约清零
        assert brain.env.layers["维多利亚"] == 0
        assert brain.env.layers["远见"] == 0
        assert brain.env.layers["炎"] == 12
        assert owner.match_layers == {"炎": 12}

        # brain.env.equip_bag 完整同步且保留 elite，不残留手动覆盖锁
        assert [(e.spec.name, e.elite) for e in brain.env.equip_bag] == [(eq_b, False), (eq_a, True)]
        assert "equip_bag" not in brain._override_locked_fields
        assert owner._inspected_equip_cache[4].name == eq_a and owner._inspected_equip_cache[4].elite == 1
        assert owner._inspected_equip_cache[3].name == eq_b and owner._inspected_equip_cache[3].elite == 0

        # owner.summon_board_cells 与 occupied_board_cells 同步且旧局召唤物被清除
        assert owner.board_unit_records == {(2, 1): op_a}
        assert owner.summon_board_cells == {(3, 1): "“打字机”"}
        assert owner.occupied_board_cells == {(2, 1), (3, 1)}

        # 场景 2：新一局开局 covenants={}、beq=[]、summons 清空
        snap2 = {
            "phase": "prep",
            "round": 1,
            "gold": 4,
            "term": 1,
            "price": 4,
            "shopSlots": 4,
            "hp": 30,
            "board": [],
            "bench": [],
            "beq": [],
            "covenants": {},
            "shop": [],
        }
        st2 = snapshot_to_live_screen_state(snap2, _dummy_geo(), w=1280, h=720, k=1.0)
        sync_controller_ledger_from_packet(owner, snap2, st2, brain=brain)

        assert brain.env.layers["炎"] == 0
        assert brain.env.layers["维多利亚"] == 0
        assert owner.match_layers == {}
        assert brain.env.equip_bag == []
        assert owner.summon_board_cells == {}
        assert owner.occupied_board_cells == set()

    def test_manual_locks_prevent_overwriting_layers_equip_bag_and_summons(self):
        from agent.onnx_brain import OnnxStrongholdBrain
        from env import EquipInst

        brain = OnnxStrongholdBrain(model_path=None)
        brain.env.reset()
        eq_name = next(iter(brain.env.catalog.equipments.keys()))
        kept_eq = EquipInst(spec=brain.env.catalog.equipments[eq_name], elite=True)
        brain.env.layers["维多利亚"] = 77
        brain.env.equip_bag = [kept_eq]
        brain._override_locked_fields.update({"layers", "equip_bag"})

        owner = _make_owner(locked={"board", "layers", "equip_bag"})
        owner.match_layers = {"维多利亚": 77}
        owner.summon_board_cells = {(1, 1): "锁定召唤物"}

        snap = {
            "phase": "prep",
            "round": 1,
            "gold": 4,
            "term": 1,
            "board": [],
            "bench": [],
            "beq": [],
            "covenants": {},
            "shop": [],
        }
        st = snapshot_to_live_screen_state(snap, _dummy_geo(), w=1280, h=720, k=1.0)
        sync_controller_ledger_from_packet(owner, snap, st, brain=brain)

        assert brain.env.layers["维多利亚"] == 77
        assert owner.match_layers == {"维多利亚": 77}
        assert len(brain.env.equip_bag) == 1 and brain.env.equip_bag[0].spec.name == eq_name
        assert owner.summon_board_cells == {(1, 1): "锁定召唤物"}

    def test_equip_bag_fallback_sync_for_brain_without_apply_memory_override(self):
        eq_spec = SimpleNamespace(name="炎国短刀", tier=3)
        brain = SimpleNamespace(
            env=SimpleNamespace(
                catalog=SimpleNamespace(
                    operators={},
                    equipments={"炎国短刀": eq_spec},
                    maps={},
                    cov_index={"炎": 0, "维多利亚": 1},
                ),
                equip_bag=[],
                layers={"炎": 0, "维多利亚": 88},
                hp=30,
                max_hp=30,
            ),
            _override_locked_fields=set(),
        )
        owner = _make_owner()
        owner.match_layers = {"维多利亚": 88}
        snap = {
            "phase": "prep",
            "round": 3,
            "gold": 6,
            "term": 2,
            "board": [],
            "bench": [],
            "beq": [{"slot": 0, "name": "炎国短刀", "elite": True}],
            "covenants": {"炎": 9},
            "shop": [],
        }
        st = snapshot_to_live_screen_state(snap, _dummy_geo(), w=1280, h=720, k=1.0)
        sync_controller_ledger_from_packet(owner, snap, st, brain=brain)
        assert len(brain.env.equip_bag) == 1
        assert brain.env.equip_bag[0].spec is eq_spec
        assert brain.env.equip_bag[0].elite is True
        assert brain.env.layers == {"炎": 9, "维多利亚": 0}
        assert owner.match_layers == {"炎": 9}


# =============================================================================
# PKT-11 & PKT-16 (TS): 真实 Node.js 执行 core.ts
# =============================================================================


_CORE_HARNESS_JS = r"""
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { stripTypeScriptTypes } = require('node:module');

const corePath = process.argv[2];
const mode = process.argv[3];

// 用 Node 24 原生 TS 擦除编译真实 core.ts，并把 ESM import/export 转为可执行 CJS（保留全部运行时逻辑）
let src = fs.readFileSync(corePath, 'utf8');
let js = stripTypeScriptTypes(src, { mode: 'transform' });
// 将静态 import 转为 require(...)，export const/class/function 挂到 exports
js = js.replace(/^import\s+\{([^}]+)\}\s+from\s+['"]([^'"]+)['"];?\s*$/gm, (_, names, spec) => {
  const mapped = names
    .split(',')
    .map(s => s.trim())
    .filter(s => s && !s.startsWith('type '))
    .map(s => s.replace(/^type\s+/, '').replace(/\s+as\s+/, ': '))
    .join(', ');
  return `const { ${mapped} } = require(${JSON.stringify(spec)});`;
});
js = js.replace(/^export\s+const\s+(\w+)/gm, 'const $1 = exports.$1');
js = js.replace(/^export\s+class\s+(\w+)/gm, 'class $1');
js += '\nexports.SessionTracker = SessionTracker;\n';

// 轻量可观测 mock 上游 @ref/* 模块
const state = {
  lifecycleResetCount: 0,
  lifecycleIngestCalls: [],
  engineResetCount: 0,
  lastEngine: null,
};

class MockLiveEngine {
  constructor(data, seat, verbose) {
    state.engineResetCount++;
    this.data = data;
    this.seatUsed = seat;
    this.pushed = [];
    this.current = { phase: '', round: 0 };
    this._snap = {
      phase: '',
      round: 0,
      mySeat: seat,
      mapId: null,
      modeId: null,
      gold: null,
      term: null,
      price: null,
      shopSlots: 4,
      hp: null,
      maxHp: null,
      board: [],
      bench: [],
      beq: [],
      shop: [],
      covenants: [],
      players: [],
      prepReady: false,
    };
    state.lastEngine = this;
  }
  push(f) {
    this.pushed.push({ dir: f.dir, msg: f.msg, tag: f.data ? f.data.toString('utf8') : '' });
    if (f.dir === 's2c' && f.msg === 802) {
      this._snap.banPool = f.data.toString('utf8');
    } else if (f.dir === 's2c' && f.msg === 300) {
      const tag = f.data.toString('utf8');
      this._snap.mapId = tag;
      this._snap.gold = tag.includes('m2') ? 4 : 18;
      this._snap.term = tag.includes('m2') ? 1 : 4;
      this._snap.shop = tag.includes('m2') ? [{ i: 0, n: '新局卡', p: 2, chess: true, kind: 'char', tier: 1 }] : [{ i: 0, n: '旧局卡', p: 5, chess: true, kind: 'char', tier: 5 }];
      this._snap.board = tag.includes('m2') ? [] : [{ id: 1, n: '旧干员', c: 10, av: '', star: 'a', lv: 3, x: 4, y: 5, dn: 1, eq: [] }];
      this._snap.beq = tag.includes('m2')
        ? [
            { id: 101, full: '炎国短刀', n: '短刀', c: 351, slot: 0 },
            { id: 102, full: '维式重锤', n: '重锤', c: 313, slot: 1 },
            { id: 103, full: '坚守盾牌', n: '盾牌', c: 319, star: 'b', slot: 2 },
            { id: 104, full: '奥术法阵', n: '法阵', c: 320, elite: true, slot: 3 },
            { id: 105, full: '歌利亚头盔', n: '头盔', c: 321, elite: false, slot: 4 },
          ]
        : [];
      this.current.phase = 'prep';
      this._snap.phase = 'prep';
      this.current.round = 1;
      this._snap.round = 1;
    } else if (f.dir === 's2c' && f.msg === 302) {
      const phase = f.data[0] === 2 ? 'battle' : (f.data[0] === 3 ? 'result' : 'prep');
      const round = f.data[1] || 1;
      this.current.phase = phase;
      this.current.round = round;
      this._snap.phase = phase;
      this._snap.round = round;
    }
  }
  getPlayerLoadouts() { return []; }
  snapshot() { return this._snap; }
}

class MockBattleLifecycleDetector {
  constructor(opts) {
    state.lifecycleResetCount++;
    this.opts = opts;
    this.phase = 'waiting';
  }
  ingest(arg) {
    state.lifecycleIngestCalls.push(arg);
    if (arg.frames.some(f => f.dir === 's2c' && f.msg === 300)) this.phase = 'playing';
    if (arg.flowEvents.some(e => e.type === 'close')) {
      this.phase = 'ended';
      return [{ type: 'end' }];
    }
    return [];
  }
  tick() { return []; }
}

class MockFlowTracker {
  constructor(portsSpec) {
    this.ports = new Set(portsSpec.includes('6100') ? [6100] : [6000]);
    this.activeFlowCount = 0;
    this.seenFlowKeys = new Set();
    this.gaps = 0;
    this.resets = 0;
  }
  push() { return false; }
}

class MockProxyFlowRouter {
  constructor() {
    this.activeBattleFlowCount = 0;
    this.gaps = 0;
    this.resets = 0;
  }
  push(pkt) {
    if (!pkt.payload.length && (pkt.flags & 0x01)) {
      return { battleFrames: [], battleEvents: [{ type: 'close', key: 'loop-fin', flags: pkt.flags }], roomFrames: [] };
    }
    if (!pkt.payload.length && (pkt.flags & 0x02)) {
      this.activeBattleFlowCount = 1;
      return { battleFrames: [], battleEvents: [{ type: 'open', key: 'loop-syn', flags: pkt.flags }], roomFrames: [] };
    }
    if (!pkt.payload.length && (pkt.flags & 0x04)) {
      this.activeBattleFlowCount = 0;
      return { battleFrames: [], battleEvents: [{ type: 'close', key: 'loop-rst', flags: pkt.flags }], roomFrames: [] };
    }
    return { battleFrames: [], battleEvents: [], roomFrames: [] };
  }
  reset() { this.activeBattleFlowCount = 0; }
}

const mockModules = {
  '@ref/engine/engine': { LiveEngine: MockLiveEngine },
  '@ref/engine/chess': {
    loadChessData: () => ({
      charIds: new Map(),
      itemIds: new Map([[351, 'chess_item_3_03_e_b'], [313, 'chess_item_1_01_e_a'], [319, 'chess_item_1_02_e_a'], [320, 'chess_item_3_07_e_a'], [321, 'chess_item_3_05_e_a']]),
      upgradeOf: new Map([['chess_item_3_03_e_b', 'chess_item_3_03_e_a']]),
      upgraded: new Set(['chess_item_3_03_e_b']),
      avatars: new Map(),
      charNames: new Map(),
    }),
  },
  '@ref/engine/parsers': {
    parseGamePhase: (buf) => ({
      phase: buf[0] === 2 ? 'battle' : (buf[0] === 3 ? 'result' : 'prep'),
      round: buf[1] || 1,
    }),
  },
  '@ref/engine/net': {
    l3Of: (_lt, buf) => JSON.parse(buf.toString('utf8')),
    tcpOf: (ip) => ({
      src: ip.src,
      sport: ip.sport,
      dst: ip.dst,
      dport: ip.dport,
      seq: ip.seq || 1,
      flags: ip.flags,
      payload: Buffer.from(ip.payload || '', 'utf8'),
    }),
  },
  '@ref/engine/proxy-flow': { ProxyFlowRouter: MockProxyFlowRouter },
  '@ref/live/flows': { FlowTracker: MockFlowTracker },
  '@ref/live/lifecycle': { BattleLifecycleDetector: MockBattleLifecycleDetector },
};

const exportsObj = {};
const fn = new Function('require', 'exports', 'module', 'Buffer', js);
fn((id) => {
  if (Object.hasOwn(mockModules, id)) return mockModules[id];
  return require(id);
}, exportsObj, { exports: exportsObj }, Buffer);

const { SessionTracker } = exportsObj;
const mk302 = (phaseCode, round) => {
  const b = Buffer.alloc(11);
  b[0] = phaseCode;
  b[1] = round;
  b.writeBigUInt64BE(BigInt(1700000000 + round), 3);
  return b;
};

if (mode === 'proxy_events') {
  const tracker = new SessionTracker({ dataRoot: '.' });
  // 先进入第 1 局第 3 回合
  tracker.pushBattleFrames([
    { t: 100, dir: 's2c', msg: 300, data: Buffer.from('m1_map') },
    { t: 110, dir: 's2c', msg: 302, data: mk302(1, 3) },
  ], [], 1000);
  const beforeSnap = tracker.snapshot();

  // 注入本地代理回环零载荷 SYN + FIN + RST 控制段（battleFrames 为空）
  const synPkt = { ts: 2000, linktype: 1, data: Buffer.from(JSON.stringify({ src: '127.0.0.1', sport: 51000, dst: '127.0.0.1', dport: 7890, flags: 0x02, payload: '' })) };
  const finPkt = { ts: 2100, linktype: 1, data: Buffer.from(JSON.stringify({ src: '127.0.0.1', sport: 51000, dst: '127.0.0.1', dport: 7890, flags: 0x01, payload: '' })) };
  const rstPkt = { ts: 2200, linktype: 1, data: Buffer.from(JSON.stringify({ src: '127.0.0.1', sport: 51001, dst: '127.0.0.1', dport: 7890, flags: 0x04, payload: '' })) };
  tracker.ingestPackets([synPkt], 2000);
  tracker.pump(2000);
  const afterSynEvents = state.lifecycleIngestCalls[state.lifecycleIngestCalls.length - 1].flowEvents;

  tracker.ingestPackets([finPkt], 2100);
  tracker.pump(2100);
  const afterFinSnap = tracker.snapshot();

  tracker.ingestPackets([rstPkt], 2200);
  tracker.pump(2200);
  const afterRstEvents = state.lifecycleIngestCalls[state.lifecycleIngestCalls.length - 1].flowEvents;

  console.log(JSON.stringify({
    beforeRound: beforeSnap.round,
    beforeGold: beforeSnap.gold,
    afterSynEvents,
    afterRstEvents,
    afterFinRound: afterFinSnap.round,
    afterFinGold: afterFinSnap.gold,
    afterFinFramesPushed: afterFinSnap.health.framesPushed,
    engineResetCount: state.engineResetCount,
  }));
} else if (mode === 'early_exit_300') {
  const tracker = new SessionTracker({ dataRoot: '.' });
  const initialResets = state.engineResetCount;
  // 第 1 局（含开局 802 + 300 + R3 prep，未进入 result）
  tracker.feedFrames([{ t: 10, dir: 's2c', msg: 802, data: Buffer.from('m1_ban') }]);
  tracker.pushBattleFrames([
    { t: 20, dir: 's2c', msg: 300, data: Buffer.from('m1_map') },
    { t: 30, dir: 's2c', msg: 302, data: mk302(1, 3) },
  ], [], 1000);
  const m1Snap = tracker.snapshot();
  const resetsAfterM1 = state.engineResetCount;

  // 早退/投降后直接开启第 2 局（lastPhase === 'prep'，非 'result'）：先 802 后 300
  tracker.pushBattleFrames([
    { t: 40, dir: 's2c', msg: 802, data: Buffer.from('m2_ban') },
    { t: 50, dir: 's2c', msg: 300, data: Buffer.from('m2_map') },
    { t: 60, dir: 's2c', msg: 302, data: mk302(1, 1) },
  ], [], 2000);
  const m2Snap = tracker.snapshot();
  const resetsAfterM2 = state.engineResetCount;
  const m2Pushed = [...state.lastEngine.pushed];

  // 战斗阶段（lastPhase === 'battle'）中途重开且不带 802：只发 300，不得回放旧 802
  tracker.pushBattleFrames([{ t: 70, dir: 's2c', msg: 302, data: mk302(2, 5) }], [], 3000);
  tracker.pushBattleFrames([{ t: 80, dir: 's2c', msg: 300, data: Buffer.from('m2_battle_restart') }], [], 4000);
  const m3Snap = tracker.snapshot();
  const m3Pushed = [...state.lastEngine.pushed];

  console.log(JSON.stringify({
    initialResets,
    resetsAfterM1,
    resetsAfterM2,
    m1: { round: m1Snap.round, gold: m1Snap.gold, phase: m1Snap.phase, mapId: m1Snap.mapId },
    m2: {
      round: m2Snap.round,
      gold: m2Snap.gold,
      phase: m2Snap.phase,
      mapId: m2Snap.mapId,
      banPool: m2Snap.banPool,
      board: m2Snap.board,
      shop: m2Snap.shop,
      beq: m2Snap.beq,
      deadlineRounds: m2Snap.timing.deadlineHistory.map(h => h.round),
    },
    m2Pushed,
    m3: {
      round: m3Snap.round,
      mapId: m3Snap.mapId,
      banPool: m3Snap.banPool ?? null,
    },
    m3Pushed,
  }));
}
"""


class TestCoreTSRuntime:
    def test_ts_syntax_strip_valid(self):
        node = _require_node24()
        for ts_file in (_CORE_TS, _INDEX_TS):
            proc = subprocess.run(
                [
                    node,
                    "-e",
                    (
                        "const fs=require('node:fs'); const {stripTypeScriptTypes}=require('node:module');"
                        "const out=stripTypeScriptTypes(fs.readFileSync(process.argv[1],'utf8'),{mode:'transform'});"
                        "if(!out.length) process.exit(2);"
                    ),
                    str(ts_file),
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert proc.returncode == 0, f"{ts_file.name}: {proc.stderr}"

    def test_pkt11_loopback_zero_payload_tcp_events_not_dropped(self, tmp_path):
        node = _require_node24()
        harness = tmp_path / "core_harness.cjs"
        harness.write_text(_CORE_HARNESS_JS, encoding="utf-8")
        proc = subprocess.run(
            [node, str(harness), str(_CORE_TS), "proxy_events"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        assert data["beforeRound"] == 3
        assert data["beforeGold"] == 18
        # 零载荷 SYN / RST 事件必须送达 lifecycle.ingest
        assert data["afterSynEvents"] == [{"type": "open", "key": "loop-syn", "flags": 2}]
        assert data["afterRstEvents"] == [{"type": "close", "key": "loop-rst", "flags": 4}]
        # 零载荷 FIN / RST 事件必须触发 handleLifecycleEnd -> resetEngine
        assert data["afterFinRound"] == 0
        assert data["afterFinGold"] is None
        assert data["afterFinFramesPushed"] == 0
        assert data["engineResetCount"] == 3

    def test_pkt11_early_exit_s2c_300_resets_engine_and_pkt16_beq_elite_e2e(self, tmp_path):
        node = _require_node24()
        harness = tmp_path / "core_harness.cjs"
        harness.write_text(_CORE_HARNESS_JS, encoding="utf-8")
        proc = subprocess.run(
            [node, str(harness), str(_CORE_TS), "early_exit_300"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout.strip().splitlines()[-1])

        # 首局冷启动不额外重置
        assert data["initialResets"] == 1
        assert data["resetsAfterM1"] == 1
        assert data["m1"]["round"] == 3 and data["m1"]["phase"] == "prep"

        # 早退（lastPhase='prep'）后遇 s2c:300 立即重置新局并回放新局 802，不残留旧局数据
        assert data["resetsAfterM2"] == 2
        m2 = data["m2"]
        assert m2["round"] == 1
        assert m2["gold"] == 4
        assert m2["mapId"] == "m2_map"
        assert m2["banPool"] == "m2_ban"
        assert m2["board"] == []
        assert m2["deadlineRounds"] == [1]
        assert [p["msg"] for p in data["m2Pushed"]] == [802, 300, 302]

        # battle 阶段早退且无新 802 时，不回放旧局 802
        assert data["m3"]["mapId"] == "m2_battle_restart"
        assert data["m3"]["banPool"] is None
        assert [p["msg"] for p in data["m3Pushed"]] == [300]

        # PKT-16: core.ts 序列化 beq 正确输出 elite，并端到端透传给 packet_adapter.py
        beq = m2["beq"]
        by_name = {item["name"]: item for item in beq}
        assert by_name["炎国短刀"]["elite"] is True   # 通过 data.itemIds + upgradeOf / _b 判定
        assert by_name["维式重锤"]["elite"] is False  # 普通 _a 装备
        assert by_name["坚守盾牌"]["elite"] is True   # 通过 star='b' 判定
        assert by_name["奥术法阵"]["elite"] is True   # 通过 elite=true 判定
        assert by_name["歌利亚头盔"]["elite"] is False

        # 端到端喂入 Python packet_adapter.build_ledger_entries
        entries = build_ledger_entries({"beq": beq})
        bag = entries["equip_bag"]
        assert bag[4].name == "炎国短刀" and bag[4].elite == 1
        assert bag[3].name == "维式重锤" and bag[3].elite == 0
        assert bag[2].name == "坚守盾牌" and bag[2].elite == 1
        assert bag[1].name == "奥术法阵" and bag[1].elite == 1
        assert bag[0].name == "歌利亚头盔" and bag[0].elite == 0


# =============================================================================
# CTRL-3: 真实 Node.js 子进程执行 index.ts，验证 stdout EPIPE 不炸死清理链
# =============================================================================


_INDEX_LAUNCHER_JS = r"""
const fs = require('node:fs');
const path = require('node:path');
const { stripTypeScriptTypes } = require('node:module');

const indexPath = process.argv[2];
let src = fs.readFileSync(indexPath, 'utf8');
let js = stripTypeScriptTypes(src, { mode: 'transform' });
js = js.replace(/^import\s+\*\s+as\s+(\w+)\s+from\s+['"]([^'"]+)['"];?\s*$/gm, (_, name, spec) => {
  return `const ${name} = require(${JSON.stringify(spec)});`;
});
js = js.replace(/^import\s+\{([^}]+)\}\s+from\s+['"]([^'"]+)['"];?\s*$/gm, (_, names, spec) => {
  const mapped = names
    .split(',')
    .map(s => s.trim())
    .filter(s => s && !s.startsWith('type '))
    .map(s => s.replace(/^type\s+/, '').replace(/\s+as\s+/, ': '))
    .join(', ');
  return `const { ${mapped} } = require(${JSON.stringify(spec)});`;
});

const mockModules = {
  './core': {
    CAPTURE_PORTS_SPEC: '6000-6009,6100-6109',
    SessionTracker: class {
      constructor() { this.ticks = 0; }
      ingestPackets() {}
      pump() { this.ticks++; }
      consumeDirty() { return true; } // 每 150ms 必然触发 send(snapshot) 写 stdout
      snapshot() { return { type: 'snapshot', seq: this.ticks, payload: 'x'.repeat(2048) }; }
    },
  },
  '@ref/live/pcapng-tail': {
    PcapngTail: class {
      readNew() { return []; }
    },
  },
  '@ref/live/capture': {
    LiveCapture: class {
      constructor(opts) {
        this.dir = opts.dir;
        this.pcapFile = path.join(this.dir, 'battle.pcapng');
      }
      start() {
        fs.writeFileSync(this.pcapFile, 'synthetic-pcapng');
        fs.writeFileSync(path.join(this.dir, 'started.txt'), '1');
      }
      async waitRunning() {}
      status() { return { status: 'running' }; }
      async stop(timeoutMs) {
        fs.appendFileSync(path.join(this.dir, 'calls.txt'), 's');
        await new Promise(r => setTimeout(r, 80));
        fs.writeFileSync(path.join(this.dir, 'stopped.txt'), String(timeoutMs));
        return { status: 'stopped' };
      }
    },
  },
};

const fn = new Function('require', 'exports', 'module', '__filename', '__dirname', js);
const modObj = { exports: {} };
fn(
  (id) => (Object.hasOwn(mockModules, id) ? mockModules[id] : require(id)),
  modObj.exports,
  modObj,
  indexPath,
  path.dirname(indexPath),
);
"""


class TestCTRL3IndexTSBrokenPipe:
    @pytest.mark.parametrize("close_mode", ["stdout_first_then_stdin", "simultaneous_pipes"])
    def test_broken_stdout_pipe_survives_epipe_and_runs_capture_stop(self, tmp_path, close_mode):
        node = _require_node24()
        launcher = tmp_path / "index_launcher.cjs"
        launcher.write_text(_INDEX_LAUNCHER_JS, encoding="utf-8")
        cap_dir = tmp_path / f"cap_{close_mode}"
        cap_dir.mkdir()

        proc = subprocess.Popen(
            [node, str(launcher), str(_INDEX_TS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        try:
            # 1) 读取 hello 并下发 start
            hello_line = proc.stdout.readline()
            assert hello_line and json.loads(hello_line)["type"] == "hello"

            proc.stdin.write(
                json.dumps({"cmd": "start", "options": {"dir": str(cap_dir), "capturerPath": str(launcher)}}) + "\n"
            )
            proc.stdin.flush()

            # 2) 等到 running 状态落盘
            session_dir: Path | None = None
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                assert line, "sidecar unexpectedly closed stdout before running"
                ev = json.loads(line)
                if ev.get("type") == "status" and ev.get("status") == "running":
                    session_dir = Path(ev["sessionDir"])
                    break
            assert session_dir is not None and (session_dir / "battle.pcapng").is_file()

            # 3) 模拟父进程硬杀/关闭 stdout+stderr 管道（触发 80ms/150ms send 写坏管道 EPIPE）
            proc.stdout.close()
            proc.stderr.close()

            if close_mode == "stdout_first_then_stdin":
                # 留足够时间让 timer(80ms) + lastEmit(150ms) 连续触发多次 send() 命中 EPIPE
                time.sleep(0.45)
                assert proc.poll() is None, "index.ts 因 stdout EPIPE 提前崩溃，未等到 stdin end 清理"
                proc.stdin.close()
            else:
                # 同时关闭 stdin 触发 stdin.on('end') -> capture.stop(10000)
                proc.stdin.close()

            rc = proc.wait(timeout=10.0)
            assert rc == 0, f"期望退出码 0，实际 {rc}"
            # 确认 capture.stop(10000) 完整执行（非半途崩死）且临时 pcapng 已删除
            assert (session_dir / "calls.txt").read_text(encoding="utf-8") == "s"
            assert (session_dir / "stopped.txt").read_text(encoding="utf-8") == "10000"
            assert not (session_dir / "battle.pcapng").exists()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)

    def test_stdout_err_stream_destroyed_skips_writes_cleanly(self, tmp_path):
        """主动触发 ERR_STREAM_DESTROYED 后，后续 ping 写 stdout 安全跳过且不崩，stdin 结束仍正常退出。"""
        node = _require_node24()
        launcher = tmp_path / "index_destroyed_launcher.cjs"
        # 在加载 index.ts 之前拦截并验证 ERR_STREAM_DESTROYED 路径
        extra_script = _INDEX_LAUNCHER_JS + r"""
process.nextTick(() => {
  const err = Object.assign(new Error('Cannot call write after a stream was destroyed'), { code: 'ERR_STREAM_DESTROYED' });
  process.stdout.emit('error', err);
});
"""
        launcher.write_text(extra_script, encoding="utf-8")
        proc = subprocess.Popen(
            [node, str(launcher), str(_INDEX_TS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        try:
            hello = proc.stdout.readline()
            assert hello and json.loads(hello)["type"] == "hello"
            time.sleep(0.1)
            # 此时 stdout 已经历 ERR_STREAM_DESTROYED -> stdoutClosed=true，ping 不会崩且不再写 stdout
            proc.stdin.write(json.dumps({"cmd": "ping", "id": 1}) + "\n")
            proc.stdin.flush()
            time.sleep(0.1)
            assert proc.poll() is None
            proc.stdin.close()
            rc = proc.wait(timeout=5.0)
            assert rc == 0
            assert proc.stdout.read() == ""
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5.0)
