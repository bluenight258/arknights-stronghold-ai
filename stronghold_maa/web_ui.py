"""
===============================================================================
StrongholdMAA V7 本地桌面与图形控制台后端服务（web_ui.py）
===============================================================================
零第三方 Web 框架依赖（纯 Python 标准库 ThreadingHTTPServer），提供：
  - 明日方舟 PRTS 暗黑战术风图形界面（ui/index.html）
  - 实时探测本机 MuMu/ADB 模拟器与《明日方舟》PC 窗口
  - 15 大官方被动策略 + 2.8.01 主动策略、10 张官方地图、10 核心阵营可选避开多选（默认全开放）
  - 实时子进程管理 run_live.py（启动、紧急停止、毫秒级彩色日志流、实时截屏预览）
  - 实时 AI 记忆透视与手动纠错热覆盖同步（POST /api/ai-memory）
  - 一键从 5090 拉取最新 Wave 16 (2.8.01) / V7 (1227 维 / 56 动作) 模型
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import datetime as dt
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from ctypes import wintypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


def _read_pb_varint_from_stream(stream: Any) -> int | None:
    """从二进制文件流读取一个 Protobuf base-128 varint（零拷贝、流式定位）。"""
    shift = 0
    val = 0
    while True:
        b = stream.read(1)
        if not b:
            return None
        byte = b[0]
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val
        shift += 7
        if shift > 70:
            raise ValueError("ONNX protobuf varint 溢出")


def _skip_pb_field_in_stream(stream: Any, wire_type: int, limit: int) -> None:
    """在文件流中直接 seek 跳过不需要的 Protobuf 字段（跳过几十 MB 权重张量不入内存）。"""
    if wire_type == 0:
        if _read_pb_varint_from_stream(stream) is None:
            raise ValueError("ONNX protobuf varint 意外结束")
    elif wire_type == 1:
        stream.seek(8, os.SEEK_CUR)
    elif wire_type == 2:
        ln = _read_pb_varint_from_stream(stream)
        if ln is None or ln < 0:
            raise ValueError("ONNX protobuf length 字段无效")
        stream.seek(ln, os.SEEK_CUR)
    elif wire_type == 5:
        stream.seek(4, os.SEEK_CUR)
    else:
        raise ValueError(f"不支持的 ONNX protobuf wire_type={wire_type}")
    if stream.tell() > limit:
        raise ValueError("ONNX protobuf 字段越界")


def _iter_pb_fields_bytes(data: bytes):
    """遍历小型内存 Protobuf 片段中的 (field_number, wire_type, value)。"""
    idx = 0
    n = len(data)
    while idx < n:
        shift = 0
        tag = 0
        while True:
            if idx >= n:
                return
            byte = data[idx]
            idx += 1
            tag |= (byte & 0x7F) << shift
            if not (byte & 0x80):
                break
            shift += 7
            if shift > 70:
                raise ValueError("ONNX protobuf tag 溢出")
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            shift = 0
            val = 0
            while True:
                if idx >= n:
                    raise ValueError("ONNX protobuf varint 截断")
                byte = data[idx]
                idx += 1
                val |= (byte & 0x7F) << shift
                if not (byte & 0x80):
                    break
                shift += 7
                if shift > 70:
                    raise ValueError("ONNX protobuf varint 溢出")
            yield fn, wt, val
        elif wt == 1:
            if idx + 8 > n:
                raise ValueError("ONNX protobuf fixed64 截断")
            yield fn, wt, data[idx : idx + 8]
            idx += 8
        elif wt == 2:
            shift = 0
            ln = 0
            while True:
                if idx >= n:
                    raise ValueError("ONNX protobuf len 截断")
                byte = data[idx]
                idx += 1
                ln |= (byte & 0x7F) << shift
                if not (byte & 0x80):
                    break
                shift += 7
                if shift > 70:
                    raise ValueError("ONNX protobuf len 溢出")
            if idx + ln > n:
                raise ValueError("ONNX protobuf bytes 截断")
            yield fn, wt, data[idx : idx + ln]
            idx += ln
        elif wt == 5:
            if idx + 4 > n:
                raise ValueError("ONNX protobuf fixed32 截断")
            yield fn, wt, data[idx : idx + 4]
            idx += 4
        else:
            raise ValueError(f"不支持的 ONNX protobuf wire_type={wt}")


def _parse_onnx_value_info_dims(data: bytes) -> tuple[str, list[int | None]]:
    """解析 ONNX ValueInfoProto，提取输入张量名与各维整数大小（动态维为 None）。"""
    name = ""
    dims: list[int | None] = []
    for fn, wt, val in _iter_pb_fields_bytes(data):
        if fn == 1 and wt == 2:
            name = val.decode("utf-8", errors="replace")
        elif fn == 2 and wt == 2:  # TypeProto
            for tfn, twt, tval in _iter_pb_fields_bytes(val):
                if tfn == 1 and twt == 2:  # TypeProto.Tensor
                    for sfn, swt, sval in _iter_pb_fields_bytes(tval):
                        if sfn == 2 and swt == 2:  # TensorShapeProto
                            for dfn, dwt, dval in _iter_pb_fields_bytes(sval):
                                if dfn == 1 and dwt == 2:  # Dimension
                                    dim_v: int | None = None
                                    for vfn, vwt, vval in _iter_pb_fields_bytes(dval):
                                        if vfn == 1 and vwt == 0:
                                            dim_v = int(vval)
                                    dims.append(dim_v)
    return name, dims


def _read_onnx_input_dims_fast(model_path: Path) -> tuple[int, int]:
    """
    流式读取 ONNX 文件头中的前 2 个真实输入张量第 2 维 (obs_dim, num_actions)。
    通过 seek 直接跳过所有 TensorProto 权重数据，避免启动时把 1 GB+ 模型权重读入内存。
    失败或解析为空时返回 (0, 0)，由调用方安全回退至 onnxruntime 探测。
    """
    sz = model_path.stat().st_size
    if sz <= 0:
        return 0, 0
    inputs: list[tuple[str, list[int | None]]] = []
    init_names: set[str] = set()
    with model_path.open("rb") as f:
        while f.tell() < sz:
            tag = _read_pb_varint_from_stream(f)
            if tag is None:
                break
            fn, wt = tag >> 3, tag & 7
            if fn == 7 and wt == 2:  # ModelProto.graph
                g_len = _read_pb_varint_from_stream(f)
                if g_len is None or g_len < 0:
                    return 0, 0
                g_end = f.tell() + g_len
                if g_end > sz:
                    return 0, 0
                while f.tell() < g_end:
                    gtag = _read_pb_varint_from_stream(f)
                    if gtag is None:
                        break
                    gfn, gwt = gtag >> 3, gtag & 7
                    if gfn == 11 and gwt == 2:  # GraphProto.input
                        ilen = _read_pb_varint_from_stream(f)
                        if ilen is None or ilen < 0 or ilen > 65536:
                            return 0, 0
                        inputs.append(_parse_onnx_value_info_dims(f.read(ilen)))
                    elif gfn == 5 and gwt == 2:  # GraphProto.initializer（仅取 name，seek 跳过权重）
                        tlen = _read_pb_varint_from_stream(f)
                        if tlen is None or tlen < 0:
                            return 0, 0
                        tend = f.tell() + tlen
                        if tend > g_end:
                            return 0, 0
                        while f.tell() < tend:
                            ttag = _read_pb_varint_from_stream(f)
                            if ttag is None:
                                break
                            tfn, twt = ttag >> 3, ttag & 7
                            if tfn == 8 and twt == 2:  # TensorProto.name
                                nlen = _read_pb_varint_from_stream(f)
                                if nlen is None or nlen < 0 or nlen > 4096:
                                    return 0, 0
                                init_names.add(f.read(nlen).decode("utf-8", errors="replace"))
                            else:
                                _skip_pb_field_in_stream(f, twt, tend)
                    else:
                        _skip_pb_field_in_stream(f, gwt, g_end)
                break
            else:
                _skip_pb_field_in_stream(f, wt, sz)
    real_inputs = [(nm, dm) for nm, dm in inputs if nm not in init_names]
    obs_dim = (
        int(real_inputs[0][1][1])
        if (len(real_inputs) >= 1 and len(real_inputs[0][1]) >= 2 and isinstance(real_inputs[0][1][1], int))
        else 0
    )
    num_actions = (
        int(real_inputs[1][1][1])
        if (len(real_inputs) >= 2 and len(real_inputs[1][1]) >= 2 and isinstance(real_inputs[1][1][1], int))
        else 0
    )
    return obs_dim, num_actions


class _WindowsJobGuard:
    """Windows 内核级 Job Object：只要 web_ui.py 退出或黑窗被叉掉，系统自动瞬间销毁所有关联子进程，彻底杜绝僵尸残留！"""

    def __init__(self) -> None:
        self._job: int | None = None
        self._k32: Any = None
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                ctypes.c_void_p,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            self._k32 = kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
            info.BasicLimitInformation.LimitFlags = 0x2000
            # JobObjectExtendedLimitInformation = 9
            ok = kernel32.SetInformationJobObject(
                job,
                9,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._job = int(job)
            else:
                kernel32.CloseHandle(job)
        except Exception:
            self._job = None

    def bind(self, proc: subprocess.Popen[Any]) -> None:
        if self._job is None or self._k32 is None or os.name != "nt":
            return
        try:
            handle = getattr(proc, "_handle", None)
            if handle:
                self._k32.AssignProcessToJobObject(wintypes.HANDLE(self._job), wintypes.HANDLE(int(handle)))
        except Exception:
            pass

_ROOT = Path(__file__).resolve().parent
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for _p in (str(_ROOT), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.runtime import control_lock, debug_dir as runtime_debug_dir, live_task_running, write_control
from agent.geometry import StrongholdGeometry  # noqa: E402
from agent.main import StrongholdAgentController, cleanup_debug_cache  # noqa: E402
from agent.onnx_brain import (  # noqa: E402
    DEFAULT_AVOID_COVENANTS,
    EXTRA_ACTIVE_STRATEGIES,
    resolve_data_dir,
)
from agent.strategy_preferences import FIRST_CHOICE, LABELS, RULE_PREFERENCES, model_labels
from agent.preset_store import (  # noqa: E402
    MAX_PRESETS,
    PresetStoreReader,
    build_preset_summary,
    check_preset_map_warnings,
    extract_active_preset,
    normalize_and_validate_preset,
)
from agent.roi_store import (  # noqa: E402
    ASPECT_PRESETS,
    ROI_NODE_DEFS,
    VALID_ASPECT_MODES,
    RoiConfigReader,
    detect_active_viewport,
)
from env import STRAT_META, V5_PASSIVE_STRATEGIES, GameCatalog  # noqa: E402


# 本地 models/ 目录下全能自主择阵 + 全十阵营 V7 (1227/56) 与兜底模型显示名、说明、排序及推荐开局策略
MODEL_DISPLAY_CATALOG: dict[str, tuple[str, str, int, tuple[str, ...]]] = {
    "generalist_v7_2801.onnx": (
        "全阵营自主择阵·V8(2.8.01)",
        "V8 96-Token 单人20难精调@0800（2119维/56动作 · 负血重罚+R14主通关 · 200局真单人20难R14通关35.0% · 样本外81%进R14/29%通关反超十专精接力 · R15隐秘11.5% · 废金0.47）",
        -1,
        model_labels("generalist_v7_2801.onnx"),
    ),
    "ursus_v7_2801.onnx": (
        "大乌萨斯·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 乌萨斯六核）",
        0,
        model_labels("ursus_v7_2801.onnx"),
    ),
    "sargon_v7_2801.onnx": (
        "大萨尔贡·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 萨尔贡六核）",
        1,
        model_labels("sargon_v7_2801.onnx"),
    ),
    "kazimierz_v7_2801.onnx": (
        "大卡西米尔·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 卡西米尔六核）",
        2,
        model_labels("kazimierz_v7_2801.onnx"),
    ),
    "kjerag_v7_2801.onnx": (
        "大谢拉格·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 不融信念谢拉格）",
        3,
        model_labels("kjerag_v7_2801.onnx"),
    ),
    "leithanien_v7_2801.onnx": (
        "大莱塔尼亚·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 莱塔尼亚六核）",
        4,
        model_labels("leithanien_v7_2801.onnx"),
    ),
    "yan_v7_2801.onnx": (
        "大炎·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 打包速递炎六核）",
        5,
        model_labels("yan_v7_2801.onnx"),
    ),
    "iberia_v7_2801.onnx": (
        "大伊比利亚·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 伊比利亚六核）",
        6,
        model_labels("iberia_v7_2801.onnx"),
    ),
    "aegir_v7_2801.onnx": (
        "大阿戈尔·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 崇高牺牲阿戈尔）",
        7,
        model_labels("aegir_v7_2801.onnx"),
    ),
    "victoria_v7_2801.onnx": (
        "大维多利亚·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 维多利亚六核）",
        8,
        model_labels("victoria_v7_2801.onnx"),
    ),
    "siracusa_v7_2801.onnx": (
        "大叙拉古·V7(2.8.01)",
        "V7 2.8.01 逐格精修（1227维/56动作 · 叙拉古六核）",
        9,
        model_labels("siracusa_v7_2801.onnx"),
    ),
    "victoria_v7_grid.onnx": (
        "大维多利亚·V8单人20难",
        "V8 96-Token 无锁血精修（单人20难200局 79.0% R14通关 · 盲测 78.0% · R15隐秘 58.0% · 92%六核）",
        10,
        model_labels("victoria_v7_grid.onnx"),
    ),
    "siracusa_v7_grid.onnx": (
        "大叙拉古·V8单人20难",
        "V8 96-Token 无锁血精修（单人20难200局 63.5% R14通关 · 盲测 61.0% · R15隐秘 28.0% · 98%六核）",
        11,
        model_labels("siracusa_v7_grid.onnx"),
    ),
    "yan_v7_grid.onnx": (
        "大炎·V8单人20难",
        "V8 96-Token 无锁血精修（单人20难200局 50.5% R14通关 · 盲测 52.0% · R15隐秘 17.0% · 97%六核）",
        12,
        model_labels("yan_v7_grid.onnx"),
    ),
    "sargon_v7_grid.onnx": (
        "大萨尔贡·V8单人20难",
        "V8 96-Token 2.8.01（单人20难200局 48.5% R14通关 · 盲测 55.0% · R15隐秘 14.5% · 97%六核）",
        13,
        model_labels("sargon_v7_grid.onnx"),
    ),
    "kjerag_v7_grid.onnx": (
        "大谢拉格·V8单人20难",
        "V8 96-Token 无锁血精修（单人20难200局 47.0% R14通关 · 盲测 53.0% · R15隐秘 16.5% · 97%六核）",
        14,
        model_labels("kjerag_v7_grid.onnx"),
    ),
    "ursus_v7_grid.onnx": (
        "大乌萨斯·V8单人20难",
        "V8 96-Token 无锁血精修（单人20难200局 42.5% R14通关 · 盲测 41.0% · 97%真六核 · 稳血高容错）",
        15,
        model_labels("ursus_v7_grid.onnx"),
    ),
    "iberia_v7_grid.onnx": (
        "大伊比利亚·V8单人20难",
        "V8 96-Token 2.8.01（单人20难200局 36.5% R14通关 · 盲测 37.0% · 92%六核）",
        16,
        model_labels("iberia_v7_grid.onnx"),
    ),
    "leithanien_v7_grid.onnx": (
        "大莱塔尼亚·V8单人20难",
        "V8 96-Token 2.8.01（单人20难200局 33.0% R14通关 · 盲测 35.0% · R15隐秘 10.0% · 95%六核）",
        17,
        model_labels("leithanien_v7_grid.onnx"),
    ),
    "aegir_v7_grid.onnx": (
        "大阿戈尔·V8单人20难",
        "V8 96-Token 2.8.01（单人20难200局 19.0% R14通关 · 盲测 22.0% · 92%六核）",
        18,
        model_labels("aegir_v7_grid.onnx"),
    ),
    "kazimierz_v7_grid.onnx": (
        "大卡西米尔·V7逐格",
        "Wave 16 2.8.01 精修（V7 1227维旧代保留 · 78%六核 · 147.2卡层）",
        19,
        model_labels("kazimierz_v7_grid.onnx"),
    ),
    "ursus_dream6.onnx": (
        "大乌萨斯·V6巅峰",
        "V6.5 历史峰值标杆（79%通关 · 95%六乌萨斯 · 5.69本 · 真115层）",
        30,
        model_labels("ursus_dream6.onnx"),
    ),
    "best.onnx": (
        "全阵营通用兜底",
        "V7/V6 全阵营稳态保底模型（十阵营专精全被 Ban 时自动接管）",
        40,
        model_labels("best.onnx"),
    ),
}

# 多人联机终极模拟 (+20) 专用目录（models/coop/*_v7_sb.onnx，全线升级 Wave 22 V8 96-Token 2119/56）
COOP_MODEL_DISPLAY_CATALOG: dict[str, dict[str, Any]] = {
    "victoria_v7_sb.onnx": {
        "display_name": "大维多利亚·联机叠层Boss",
        "faction": "维多利亚",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · 同规则通关 24.0%（旧V7 2.0%），R14 44.0%，R15削血 58.3%，均装 10.43，均漏 27.7",
        "order": 1,
        "tier_rank": 1,
        "tier_label": "优先推荐",
        "badge": "W22 V8 · 2.8.01主力",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "24.0%",
            "r15_replay": "24.0%",
            "old_init": "2.0%",
            "vs_old": "+22.0pp",
            "vs_teacher": "-",
            "r14_clear": "44.0%",
            "r15_dmg": "58.3%",
            "six_core": "-",
            "focus_layers": "229.8",
            "total_core_layers": "229.8",
            "leaks": "27.7",
            "would_die": "-",
            "elites": "4.75",
            "equips": "10.43",
            "waste": "-",
            "ethan": "-",
            "sha8": "b3b8080c",
        },
        "preferred_strategies": model_labels("victoria_v7_sb.onnx"),
    },
    "kazimierz_v7_sb.onnx": {
        "display_name": "大卡西米尔·联机叠层Boss",
        "faction": "卡西米尔",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · 同规则通关 4.0%（旧V7 0.0%），R14 21.0%，R15削血 41.4%，均层 286.5，漏怪降 62%",
        "order": 2,
        "tier_rank": 1,
        "tier_label": "优先推荐",
        "badge": "W22 V8 · 爆发主力",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "4.0%",
            "r15_replay": "4.0%",
            "old_init": "0.0%",
            "vs_old": "+4.0pp",
            "vs_teacher": "-",
            "r14_clear": "21.0%",
            "r15_dmg": "41.4%",
            "six_core": "-",
            "focus_layers": "286.5",
            "total_core_layers": "286.5",
            "leaks": "40.8",
            "would_die": "-",
            "elites": "4.06",
            "equips": "1.50",
            "waste": "-",
            "ethan": "-",
            "sha8": "aec1df47",
        },
        "preferred_strategies": model_labels("kazimierz_v7_sb.onnx"),
    },
    "siracusa_v7_sb.onnx": {
        "display_name": "大叙拉古·联机叠层Boss",
        "faction": "叙拉古",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · 全阵营最低漏怪 (20.4) 与最高精锐 (5.27)，R14 23.0%，R15削血 42.5%",
        "order": 3,
        "tier_rank": 1,
        "tier_label": "优先推荐",
        "badge": "W22 V8 · 最低漏怪",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "2.0%",
            "r15_replay": "2.0%",
            "old_init": "0.0%",
            "vs_old": "+2.0pp",
            "vs_teacher": "-",
            "r14_clear": "23.0%",
            "r15_dmg": "42.5%",
            "six_core": "-",
            "focus_layers": "238.2",
            "total_core_layers": "238.2",
            "leaks": "20.4",
            "would_die": "-",
            "elites": "5.27",
            "equips": "3.09",
            "waste": "-",
            "ethan": "-",
            "sha8": "4b66e802",
        },
        "preferred_strategies": model_labels("siracusa_v7_sb.onnx"),
    },
    "leithanien_v7_sb.onnx": {
        "display_name": "大莱塔尼亚·联机叠层Boss",
        "faction": "莱塔尼亚",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · 全场最高均层 (291.3) 与 4.43 均装，R14 17.0%（旧V7 1.0%），均漏暴降至 28.1",
        "order": 4,
        "tier_rank": 1,
        "tier_label": "优先推荐",
        "badge": "W22 V8 · 厚层强装",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "2.0%",
            "r15_replay": "2.0%",
            "old_init": "0.0%",
            "vs_old": "+2.0pp",
            "vs_teacher": "-",
            "r14_clear": "17.0%",
            "r15_dmg": "30.8%",
            "six_core": "-",
            "focus_layers": "291.3",
            "total_core_layers": "291.3",
            "leaks": "28.1",
            "would_die": "-",
            "elites": "4.17",
            "equips": "4.43",
            "waste": "-",
            "ethan": "-",
            "sha8": "71f0e2ab",
        },
        "preferred_strategies": model_labels("leithanien_v7_sb.onnx"),
    },
    "kjerag_v7_sb.onnx": {
        "display_name": "大谢拉格·联机叠层Boss",
        "faction": "谢拉格",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · R14 19.0%（旧V7 4.0%），R15削血 40.3%，均装 3.42，均漏暴降至 27.3",
        "order": 5,
        "tier_rank": 1,
        "tier_label": "优先推荐",
        "badge": "W22 V8 · 高伤稳健",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "1.0%",
            "r15_replay": "1.0%",
            "old_init": "1.0%",
            "vs_old": "+0.0pp",
            "vs_teacher": "-",
            "r14_clear": "19.0%",
            "r15_dmg": "40.3%",
            "six_core": "-",
            "focus_layers": "215.4",
            "total_core_layers": "215.4",
            "leaks": "27.3",
            "would_die": "-",
            "elites": "4.24",
            "equips": "3.42",
            "waste": "-",
            "ethan": "-",
            "sha8": "029082c8",
        },
        "preferred_strategies": model_labels("kjerag_v7_sb.onnx"),
    },
    "iberia_v7_sb.onnx": {
        "display_name": "大伊比利亚·联机叠层Boss",
        "faction": "伊比利亚",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · R14 12.0%（旧V7 2.0%），R15削血 31.1%，均漏从 103.3 压至 25.9",
        "order": 6,
        "tier_rank": 2,
        "tier_label": "车队强推",
        "badge": "W22 V8 · 低漏稳态",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "1.0%",
            "r15_replay": "1.0%",
            "old_init": "0.0%",
            "vs_old": "+1.0pp",
            "vs_teacher": "-",
            "r14_clear": "12.0%",
            "r15_dmg": "31.1%",
            "six_core": "-",
            "focus_layers": "214.9",
            "total_core_layers": "214.9",
            "leaks": "25.9",
            "would_die": "-",
            "elites": "4.54",
            "equips": "1.72",
            "waste": "-",
            "ethan": "-",
            "sha8": "f271b9bf",
        },
        "preferred_strategies": model_labels("iberia_v7_sb.onnx"),
    },
    "yan_v7_sb.onnx": {
        "display_name": "大炎·联机叠层Boss",
        "faction": "炎",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · R14 17.0%（旧V7 5.0%），R15削血 37.5%，均精锐 5.17，均层 211.4",
        "order": 7,
        "tier_rank": 2,
        "tier_label": "车队强推",
        "badge": "W22 V8 · 高精锐输出",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "0.0%",
            "r15_replay": "0.0%",
            "old_init": "0.0%",
            "vs_old": "+0.0pp",
            "vs_teacher": "-",
            "r14_clear": "17.0%",
            "r15_dmg": "37.5%",
            "six_core": "-",
            "focus_layers": "211.4",
            "total_core_layers": "211.4",
            "leaks": "32.8",
            "would_die": "-",
            "elites": "5.17",
            "equips": "0.52",
            "waste": "-",
            "ethan": "-",
            "sha8": "2cc0bcdb",
        },
        "preferred_strategies": model_labels("yan_v7_sb.onnx"),
    },
    "ursus_v7_sb.onnx": {
        "display_name": "大乌萨斯·联机叠层Boss",
        "faction": "乌萨斯",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · R14 11.0%（旧V7 3.0%），R15削血 33.2%，均装 3.66，均漏降至 27.2",
        "order": 8,
        "tier_rank": 2,
        "tier_label": "车队强推",
        "badge": "W22 V8 · 强装低漏",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "0.0%",
            "r15_replay": "0.0%",
            "old_init": "0.0%",
            "vs_old": "+0.0pp",
            "vs_teacher": "-",
            "r14_clear": "11.0%",
            "r15_dmg": "33.2%",
            "six_core": "-",
            "focus_layers": "248.8",
            "total_core_layers": "248.8",
            "leaks": "27.2",
            "would_die": "-",
            "elites": "4.72",
            "equips": "3.66",
            "waste": "-",
            "ethan": "-",
            "sha8": "4f62e3da",
        },
        "preferred_strategies": model_labels("ursus_v7_sb.onnx"),
    },
    "sargon_v7_sb.onnx": {
        "display_name": "大萨尔贡·联机叠层Boss",
        "faction": "萨尔贡",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · R14 8.0%（旧V7 3.0%），R15削血 28.2%，均装 3.64，均精锐 4.89，均漏 26.4",
        "order": 9,
        "tier_rank": 2,
        "tier_label": "车队强推",
        "badge": "W22 V8 · 高精锐低漏",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "0.0%",
            "r15_replay": "0.0%",
            "old_init": "0.0%",
            "vs_old": "+0.0pp",
            "vs_teacher": "-",
            "r14_clear": "8.0%",
            "r15_dmg": "28.2%",
            "six_core": "-",
            "focus_layers": "250.1",
            "total_core_layers": "250.1",
            "leaks": "26.4",
            "would_die": "-",
            "elites": "4.89",
            "equips": "3.64",
            "waste": "-",
            "ethan": "-",
            "sha8": "da52bb73",
        },
        "preferred_strategies": model_labels("sargon_v7_sb.onnx"),
    },
    "aegir_v7_sb.onnx": {
        "display_name": "大阿戈尔·联机叠层Boss",
        "faction": "阿戈尔",
        "desc": "Wave 22 V8 96-Token 2.8.01 实测版 · 均层 276.8 与 4.89 精锐，R14 7.0%（旧V7 1.0%），均漏从 91.7 压至 30.6",
        "order": 10,
        "tier_rank": 3,
        "tier_label": "备选",
        "badge": "W22 V8 · 厚层精锐",
        "metrics": {
            "best_upd": "w22-u300",
            "r15_eval": "0.0%",
            "r15_replay": "0.0%",
            "old_init": "0.0%",
            "vs_old": "+0.0pp",
            "vs_teacher": "-",
            "r14_clear": "7.0%",
            "r15_dmg": "19.7%",
            "six_core": "-",
            "focus_layers": "276.8",
            "total_core_layers": "276.8",
            "leaks": "30.6",
            "would_die": "-",
            "elites": "4.89",
            "equips": "0.87",
            "waste": "-",
            "ethan": "-",
            "sha8": "ec1ce964",
        },
        "preferred_strategies": model_labels("aegir_v7_sb.onnx"),
    },
}


class StrongholdWebController:
    """前端共享状态管理器：管设备探测、子进程启停、模型检测、同步与实时日志流。"""

    def __init__(self, root_dir: Path | None = None, *, reset_memory_on_init: bool = False):
        self.root_dir = root_dir or _ROOT
        self.data_dir = resolve_data_dir()
        self.ui_dir = self.root_dir / "ui"
        self.debug_dir = runtime_debug_dir(self.root_dir)
        self.debug_img = self.debug_dir / "last_self_check.png"
        self.ai_state_file = self.debug_dir / "ai_memory_state.json"
        self.override_file = self.debug_dir / "memory_override.json"
        self.control_file = self.debug_dir / "manual_control.json"
        self.presets_file = self.root_dir / "presets" / "custom_presets.json"
        self.roi_file = self.root_dir / "presets" / "roi_overrides.json"
        self.model_path = self.root_dir / "models" / "best.onnx"

        self._lock = threading.RLock()
        self._catalog = GameCatalog.load(self.data_dir)
        self._preset_store = PresetStoreReader(self.presets_file)
        self._roi_store = RoiConfigReader(self.roi_file)
        self._roi_geo: StrongholdGeometry | None = None
        self._jpeg_cache: tuple[int, int, int, bytes] | None = None
        avatar_cands: list[Path] = [
            self.root_dir / "data" / "operator_avatars",
            self.data_dir / "operator_avatars",
        ]
        env_avatar_dir = os.environ.get("STRONGHOLD_AVATAR_DIR", "").strip()
        if env_avatar_dir:
            avatar_cands.insert(0, Path(env_avatar_dir))
        self._avatar_dirs: tuple[Path, ...] = tuple(avatar_cands)
        self._attached_controller: StrongholdAgentController | None = None
        self._shadow_controller: StrongholdAgentController | None = None
        self._shadow_last_written_mtime_ns: int = 0
        self._shadow_last_written_size: int = -1
        self._ai_state_mtime_ns: int = 0
        self._ai_state_cache: dict[str, Any] | None = None
        self._cache_mb: float = 0.0
        self._cache_scan_ts: float = 0.0
        self._job_guard = _WindowsJobGuard()
        self._proc: subprocess.Popen[str] | None = None
        self._log_reader: threading.Thread | None = None
        self._sync_proc: subprocess.Popen[str] | None = None
        self._syncing: bool = False
        self._model_inspect_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._status: str = "idle"  # idle | running | stopping
        self._current_cfg: dict[str, Any] = {}
        self._logs: list[dict[str, Any]] = []
        self._log_seq: int = 0
        self._log_session = f"{os.getpid()}-{time.time_ns()}"
        self._live_metrics: dict[str, Any] = {
            "round": "-",
            "money": "-",
            "level": "-",
            "steps": 0,
            "last_action": "等待启动",
            "self_check": None,
        }
        self._meta_cache = self._load_static_meta()
        self._ensure_manual_control_file()
        init_clean = cleanup_debug_cache(self.debug_dir)
        if init_clean["freed_mb"] >= 0.5:
            self.append_log(
                "system",
                f"🧹 启动自动清理过期缓存：已释放 {init_clean['freed_mb']} MB（移除 {init_clean['removed_files']} 个旧日志/截图）",
            )
        if reset_memory_on_init and not live_task_running(self.debug_dir):
            self.reset_session_memory(reason="程序启动自动重置", log_if_empty=False)
        self._get_debug_cache_mb(force=True)
        self.append_log("system", "🐱 PRTS 卫戍协议 V7 控制台已就绪！默认全十阵营开放，支持启动自动重置旧记忆与可视化 AI 记忆纠错。")

    def _default_manual_control(self) -> dict[str, Any]:
        return {
            "paused": False,
            "pause_before_ready": False,
            "auto_equip": True,
            "auto_pick_reward": True,
            "auto_pick_strategy": True,
            "click_inspect_uncertain": True,
            "equip_priority_ops": [],
            "pending_commands": [],
        }

    def _ensure_manual_control_file(self) -> None:
        with control_lock(self.control_file):
            if not self.control_file.is_file():
                self._write_manual_control(self._default_manual_control())

    def get_manual_control(self) -> dict[str, Any]:
        state = self._default_manual_control()
        try:
            if self.control_file.is_file():
                raw = json.loads(self.control_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    state["paused"] = bool(raw.get("paused", False))
                    state["pause_before_ready"] = bool(raw.get("pause_before_ready", False))
                    state["auto_equip"] = bool(raw.get("auto_equip", True))
                    state["auto_pick_reward"] = bool(raw.get("auto_pick_reward", True))
                    state["auto_pick_strategy"] = bool(raw.get("auto_pick_strategy", True))
                    state["click_inspect_uncertain"] = bool(raw.get("click_inspect_uncertain", True))
                    pri = raw.get("equip_priority_ops")
                    if isinstance(pri, list):
                        state["equip_priority_ops"] = [str(x).strip() for x in pri if str(x).strip()]
                    cmds = raw.get("pending_commands")
                    if isinstance(cmds, list):
                        state["pending_commands"] = [c for c in cmds if isinstance(c, dict)]
                else:
                    state["paused"] = True
        except (OSError, ValueError):
            state["paused"] = True
        return state

    def _write_manual_control(self, state: dict[str, Any]) -> None:
        write_control(self.control_file, state)

    def update_manual_control(self, patch: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        with self._lock, control_lock(self.control_file):
            st = self.get_manual_control()
            for key in (
                "paused",
                "pause_before_ready",
                "auto_equip",
                "auto_pick_reward",
                "auto_pick_strategy",
                "click_inspect_uncertain",
            ):
                if key in patch:
                    st[key] = bool(patch[key])
            if patch.get("paused"):
                # 新的暂停优先于队列里更早的确认开打，保留其他人工纠正指令。
                st["pending_commands"] = [
                    item for item in st["pending_commands"] if item.get("cmd") != "click_ready"
                ]
            if "equip_priority_ops" in patch:
                raw_pri = patch["equip_priority_ops"]
                if isinstance(raw_pri, str):
                    st["equip_priority_ops"] = [
                        s.strip() for s in re.split(r"[,，、/\s]+", raw_pri) if s.strip()
                    ]
                elif isinstance(raw_pri, list):
                    st["equip_priority_ops"] = [str(s).strip() for s in raw_pri if str(s).strip()]
            self._write_manual_control(st)

        if "paused" in patch:
            self.append_log("warn" if st["paused"] else "ok", "⏸️ 已切换为人工接管暂停态（AI 立刻让出触控）" if st["paused"] else "▶️ 已交还 AI 自动托管！")
        elif "pause_before_ready" in patch:
            self.append_log("info", f"🛡️ 每回合摆完暂停等我纠正：{'已开启' if st['pause_before_ready'] else '已关闭'}")
        elif "auto_equip" in patch:
            self.append_log("info", f"🎒 自动穿戴第 4 行装备：{'已开启' if st['auto_equip'] else '已关闭（改为手穿）'}")
        elif "auto_pick_reward" in patch:
            self.append_log("info", f"🎁 自动选择奖励道具与悬赏：{'已开启' if st['auto_pick_reward'] else '已关闭（改为手选）'}")
        elif "auto_pick_strategy" in patch:
            self.append_log("info", f"🃏 2/3 开局自动识图选策略：{'已开启' if st['auto_pick_strategy'] else '已关闭（改为手选）'}")
        elif "click_inspect_uncertain" in patch:
            self.append_log("info", f"🔍 识别不清时点击详情栏查名：{'已开启' if st['click_inspect_uncertain'] else '已关闭'}")
        elif "equip_priority_ops" in patch:
            self.append_log("info", f"🎯 已更新装备优先干员：{st['equip_priority_ops'] or '自动按战力排序'}")
        return True, "手动纠正配置已实时生效", st

    def enqueue_manual_command(self, payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        cmd_name = str(payload.get("cmd") or "").strip()
        allowed = {"manual_equip", "equip_now", "inspect_equips", "sync_board", "skip_shop_round", "click_ready"}
        if cmd_name not in allowed:
            return False, f"不支持的手动纠正指令：{cmd_name}", self.get_manual_control()

        entry: dict[str, Any] = {"cmd": cmd_name, "ts": round(time.time(), 3)}
        if cmd_name == "manual_equip":
            raw_slot_in = payload.get("eq_slot", 4)
            raw_nx_in = payload.get("norm_x", 0.5)
            raw_ny_in = payload.get("norm_y", 0.45)
            raw_slot = self._strict_int(raw_slot_in)
            if raw_slot is None:
                return False, "点图穿装参数非法（eq_slot 必须为整数）", self.get_manual_control()
            if isinstance(raw_nx_in, bool) or isinstance(raw_ny_in, bool):
                return False, "点图穿装坐标参数非法（不能为布尔值）", self.get_manual_control()
            try:
                raw_nx = float(raw_nx_in)
                raw_ny = float(raw_ny_in)
            except (TypeError, ValueError, OverflowError):
                return False, "点图穿装参数非法（eq_slot/norm_x/norm_y 必须为数字）", self.get_manual_control()
            if not (math.isfinite(raw_nx) and math.isfinite(raw_ny)):
                return False, "点图穿装坐标不能为 NaN 或 Infinity", self.get_manual_control()
            entry["eq_slot"] = max(0, min(4, raw_slot))
            entry["norm_x"] = max(0.02, min(0.98, raw_nx))
            entry["norm_y"] = max(0.05, min(0.95, raw_ny))
        elif cmd_name == "sync_board":
            entry["clear_board"] = bool(payload.get("clear_board", True))

        with self._lock, control_lock(self.control_file):
            st = self.get_manual_control()
            cmds = list(st.get("pending_commands") or [])
            cmds.append(entry)
            if len(cmds) > 12:
                return False, "手动指令队列已满，请稍后重试", st
            st["pending_commands"] = cmds
            self._write_manual_control(st)

        labels = {
            "manual_equip": f"👆 已下发点图穿装：装备格#{entry.get('eq_slot')} -> ({int(entry.get('norm_x', 0.5) * 100)}%, {int(entry.get('norm_y', 0.45) * 100)}%)",
            "equip_now": "🔧 已下发指令：立刻穿戴第 4 行剩余装备",
            "inspect_equips": "🔍 已下发指令：逐格点击详情栏盘点第 4 行装备名称与职能",
            "sync_board": "🔄 已下发指令：重置棋盘与整备区记忆并重新同步",
            "skip_shop_round": "✋ 已下发指令：本回合停止买牌，保留剩余资金",
            "click_ready": "✅ 已下发指令：纠正完毕，立即准备就绪开打！",
        }
        msg = labels[cmd_name]
        self.append_log("ok", msg)
        return True, msg, st

    def _load_static_meta(self) -> dict[str, Any]:
        # 1. 15 大官方被动策略 + 2.8.01 专属主动策略（拜松/耶拉/克莱门莎）
        strategies = [
            {
                "id": sid,
                "name": cn,
                "hp": hp,
                "linked_cov": cov or "",
                "is_eco": is_eco,
                "is_cbt": is_cbt,
            }
            for sid, cn, hp, cov, is_eco, is_cbt in V5_PASSIVE_STRATEGIES
        ]
        existing_ids = {s["id"] for s in strategies}
        for sid, (cn, hp, cov, is_eco, is_cbt) in EXTRA_ACTIVE_STRATEGIES.items():
            if sid not in existing_ids:
                strategies.append(
                    {
                        "id": sid,
                        "name": cn,
                        "hp": hp,
                        "linked_cov": cov or "",
                        "is_eco": is_eco,
                        "is_cbt": is_cbt,
                    }
                )
                existing_ids.add(sid)
        # 2. 10 张官方地图（附带 5x12 网格、敌军路径、特殊地形与视角四角用于纯网页代码实时沙盘与预设摆阵）
        gm_doc = json.loads((self.data_dir / "garrison_maps.json").read_text(encoding="utf-8"))
        maps_raw = gm_doc.get("maps") or []
        map_cameras = gm_doc.get("cameras") or {}
        maps = [
            {
                "id": str(m["id"]),
                "name": str(m.get("name") or m["id"]),
                "specials": sorted((m.get("terrain") or {}).keys()),
                "cells": list(m.get("cells") or ()),
                "terrain": dict(m.get("terrain") or {}),
                "routes": [
                    {
                        "spawn": list(rt.get("spawn") or ()),
                        "cells": [list(pt) for pt in (rt.get("cells") or ())],
                    }
                    for rt in (m.get("routes") or ())
                    if isinstance(rt, dict)
                ],
            }
            for m in maps_raw
        ]
        # 3. 10 大核心阵营与官方激活阈值（含一档/二档）
        covs_raw = json.loads((self.data_dir / "covenants.json").read_text(encoding="utf-8")).get("covenants") or []
        core_covenants = [str(c["name"]) for c in covs_raw if c.get("bondType") == "SEASON"]
        if not core_covenants:
            core_covenants = ["炎", "维多利亚", "莱塔尼亚", "卡西米尔", "乌萨斯", "萨尔贡", "谢拉格", "阿戈尔", "叙拉古", "伊比利亚"]
        all_covenants = [str(c["name"]) for c in covs_raw if c.get("name")]
        if not all_covenants:
            all_covenants = list(core_covenants)
        cov_thresholds: dict[str, list[int]] = {}
        stage2_overrides = {
            "炎": 6, "维多利亚": 6, "莱塔尼亚": 6, "卡西米尔": 6, "乌萨斯": 6,
            "萨尔贡": 6, "谢拉格": 6, "阿戈尔": 6, "叙拉古": 6, "伊比利亚": 6,
            "精准": 4, "奥术": 4, "坚守": 4, "突袭": 4, "灵巧": 4, "迅捷": 4,
            "助力": 4, "奇迹": 4, "聚合": 4, "不屈": 4,
        }
        for c in covs_raw:
            cname = str(c.get("name") or "").strip()
            if not cname:
                continue
            th1 = int(c.get("activateCount") or self._catalog.cov_threshold.get(cname, 3) or 3)
            th2 = stage2_overrides.get(cname)
            cov_thresholds[cname] = [th1, th2] if (th2 and th2 > th1) else [th1]

        # 4. 商店池干员完整分类目录（供预设阵容页按阵营/职业/阶数/次要盟约分组浏览与攻击范围预览）
        trait_by_name: dict[str, str] = {}
        try:
            ops_doc = json.loads((self.data_dir / "operators.json").read_text(encoding="utf-8"))
            raw_list = ops_doc.get("operators", ops_doc) if isinstance(ops_doc, dict) else ops_doc
            if isinstance(raw_list, dict):
                raw_list = list(raw_list.values())
            for ro in raw_list:
                if not isinstance(ro, dict) or not ro.get("name"):
                    continue
                traits = ((ro.get("normal") or {}).get("traits") or [])
                if traits and isinstance(traits[0], dict):
                    td = str(traits[0].get("traitDescription") or "").strip().replace("\x7e", "–")
                    trait_by_name[str(ro["name"])] = td[:64] + ("…" if len(td) > 64 else "")
        except Exception:
            pass

        available_avatars: set[str] = set()
        for av_dir in self._avatar_dirs:
            if av_dir.is_dir():
                try:
                    for fp in av_dir.glob("*.png"):
                        available_avatars.add(fp.stem)
                except OSError:
                    pass

        seen_ops: set[str] = set()
        operators: list[dict[str, Any]] = []
        for tier_k in sorted(self._catalog.ops_by_tier.keys()):
            for sp in self._catalog.ops_by_tier.get(tier_k, ()):
                if sp.name in seen_ops:
                    continue
                seen_ops.add(sp.name)
                offs = [[int(dx), int(dy)] for dx, dy in (getattr(sp, "n_range_offsets", ()) or ())]
                operators.append(
                    {
                        "name": sp.name,
                        "tier": int(sp.tier),
                        "profession": str(sp.profession or "未知"),
                        "sub_profession": str(getattr(sp, "sub_profession", "") or ""),
                        "core_covenants": list(sp.core_covenants or ()),
                        "additional_covenants": list(sp.additional_covenants or ()),
                        "is_melee": bool(sp.is_melee),
                        "is_healer": bool(sp.is_healer),
                        "is_arts": bool(sp.is_arts),
                        "anti_air": bool(sp.anti_air),
                        "is_diy": bool(sp.is_diy),
                        "block": int(getattr(sp, "n_block", 1) or 0),
                        "power": round(float(getattr(sp, "normal_power", 0.0) or 0.0), 1),
                        "range_offsets": offs,
                        "has_avatar": sp.name in available_avatars,
                        "trait": trait_by_name.get(sp.name, ""),
                    }
                )
        operators.sort(key=lambda o: (o["tier"], 1 if o["is_diy"] else 0, o["name"]))

        # 5. 官方装备目录（供记忆纠错可视化选装，免手打装备名）
        equipments: list[dict[str, Any]] = []
        role_cn_map = {"dps": "输出装", "tank": "坦装", "special": "功能/神器"}
        for eq_name, eq_sp in sorted(
            (getattr(self._catalog, "equipments", {}) or {}).items(),
            key=lambda kv: (int(getattr(kv[1], "tier", 1) or 1), str(kv[0])),
        ):
            eq_tier = int(getattr(eq_sp, "tier", 1) or 1)
            is_coin = bool(getattr(eq_sp, "is_coin", False))
            is_id_card = bool(getattr(eq_sp, "is_id_card", False))
            n_atk = float(getattr(eq_sp, "n_atk", 0.0) or 0.0)
            n_aspd = float(getattr(eq_sp, "n_aspd", 0.0) or 0.0)
            n_def = float(getattr(eq_sp, "n_def", 0.0) or 0.0)
            n_hp = float(getattr(eq_sp, "n_hp", 0.0) or 0.0)
            n_res = float(getattr(eq_sp, "n_res", 0.0) or 0.0)
            n_block = int(getattr(eq_sp, "n_block", 0) or 0)
            n_regen = float(getattr(eq_sp, "n_regen_flat", 0.0) or 0.0)
            n_sp = float(getattr(eq_sp, "n_sp_rate", 0.0) or 0.0)
            n_init_sp = float(getattr(eq_sp, "n_shared_init_sp", 0.0) or 0.0)
            dps_s = n_atk + (n_aspd / 100.0 if n_aspd > 2.0 else n_aspd)
            tank_s = n_def + n_hp + (n_res / 100.0) + n_block * 0.25 + (0.15 if n_regen > 0 else 0.0)
            if is_coin or is_id_card:
                eq_role = "special"
            elif dps_s > 0 and dps_s >= tank_s:
                eq_role = "dps"
            elif tank_s > 0:
                eq_role = "tank"
            else:
                eq_role = "special"
            tags: list[str] = []
            if is_coin:
                tags.append("经济币")
            if is_id_card:
                tags.append("身份牌")
            if n_atk > 0:
                tags.append(f"+{int(round(n_atk * 100))}%攻")
            if n_aspd > 0:
                tags.append(f"+{int(round(n_aspd if n_aspd > 2.0 else n_aspd * 100))}攻速")
            if n_hp > 0:
                tags.append(f"+{int(round(n_hp * 100))}%血")
            if n_def > 0:
                tags.append(f"+{int(round(n_def * 100))}%防")
            if n_res > 0:
                tags.append(f"+{int(round(n_res))}法抗")
            if n_block > 0:
                tags.append(f"+{n_block}阻挡")
            if n_sp > 0:
                tags.append(f"+{int(round(n_sp * 100))}%技力")
            if n_init_sp > 0:
                tags.append(f"+{int(round(n_init_sp))}初技")
            if n_regen > 0:
                tags.append(f"+{int(round(n_regen))}回血")
            stat_tag = " · ".join(tags[:2]) if tags else "特殊效果"
            equipments.append(
                {
                    "name": str(eq_name).replace("\x7e", "–"),
                    "tier": eq_tier,
                    "role": eq_role,
                    "role_cn": role_cn_map.get(eq_role, "功能/神器"),
                    "stat_tag": stat_tag,
                    "is_coin": is_coin,
                    "is_id_card": is_id_card,
                }
            )

        return {
            "strategies": strategies,
            "rule_preferences": {
                fac: [LABELS[sid] for sid in ids] for fac, ids in RULE_PREFERENCES.items()
            },
            "maps": maps,
            "map_cameras": map_cameras,
            "core_covenants": core_covenants,
            "all_covenants": all_covenants,
            "cov_thresholds": cov_thresholds,
            "operators": operators,
            "equipments": equipments,
            "default_avoid": sorted(DEFAULT_AVOID_COVENANTS),
            "brain_modes": [
                {"id": "onnx", "label": "ONNX 强化学习大模型"},
                {"id": "rule", "label": "纯规则专家引擎（全十阵营 · 免模型）"},
            ],
        }

    def inspect_model(self, target_path: Path | None = None) -> dict[str, Any]:
        mp = target_path or self.model_path
        if not mp.is_file():
            return {
                "exists": False,
                "id": f"models/{mp.name}",
                "display_name": "未加载模型",
                "desc": "将自动使用规则老师兜底",
                "name": f"未找到 {mp.name}（将自动使用规则老师兜底）",
                "size_mb": 0.0,
                "obs_dim": 0,
                "num_actions": 0,
                "arch_label": "未加载",
                "updated_at": "-",
            }
        st = mp.stat()
        cache_key = (str(mp.resolve()), int(st.st_mtime_ns), int(st.st_size))
        with self._lock:
            cached = self._model_inspect_cache.get(cache_key)
        if cached is not None:
            return dict(cached)
        size_mb = round(st.st_size / (1024 * 1024), 2)
        updated = dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        obs_dim = 0
        num_actions = 0
        try:
            obs_dim, num_actions = _read_onnx_input_dims_fast(mp)
        except Exception:
            obs_dim = 0
            num_actions = 0
        if obs_dim <= 0:
            sess = None
            raw_bytes = None
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                sess_opts.intra_op_num_threads = 1
                sess_opts.inter_op_num_threads = 1
                sess_opts.enable_mem_pattern = False
                sess_opts.enable_cpu_mem_arena = False
                try:
                    sess = ort.InferenceSession(str(mp), sess_options=sess_opts, providers=["CPUExecutionProvider"])
                except Exception:
                    raw_bytes = mp.read_bytes()
                    sess = ort.InferenceSession(raw_bytes, sess_options=sess_opts, providers=["CPUExecutionProvider"])
                ish = sess.get_inputs()[0].shape
                if len(ish) >= 2 and isinstance(ish[1], int):
                    obs_dim = int(ish[1])
                if len(sess.get_inputs()) > 1:
                    msh = sess.get_inputs()[1].shape
                    if len(msh) >= 2 and isinstance(msh[1], int):
                        num_actions = int(msh[1])
            except Exception:
                pass
            finally:
                sess = None
                raw_bytes = None
        if obs_dim == 2119:
            arch = "V8 逐格选位 96-Token (2119维/56动作)"
        elif obs_dim == 1227:
            arch = "V7 逐格选位 77-Token (1227维/56动作)"
        elif obs_dim == 879:
            arch = "V6 完整实体语义 48-Token (879维)"
        elif obs_dim == 335:
            arch = "V5 兼容模式 (335维·结构化防错位适配)"
        elif obs_dim > 0:
            arch = f"ONNX ({obs_dim}维)"
        else:
            arch = "ONNX 模型"
        disp, desc, _order, pref_strats = MODEL_DISPLAY_CATALOG.get(
            mp.name, (mp.stem, f"本地模型 ({mp.name})", 50, ())
        )
        res_info = {
            "exists": True,
            "id": f"models/{mp.name}",
            "display_name": disp,
            "desc": desc,
            "preferred_strategies": list(pref_strats),
            "first_choice": LABELS.get(FIRST_CHOICE.get(StrongholdAgentController._infer_model_focus_faction(mp.name))),
            "name": mp.name,
            "size_mb": size_mb,
            "obs_dim": obs_dim,
            "num_actions": num_actions,
            "arch_label": arch,
            "updated_at": updated,
        }
        with self._lock:
            self._model_inspect_cache[cache_key] = dict(res_info)
        return res_info

    _VIRTUAL_PIVOT_LABELS: dict[str, str] = {
        "pivot_coop": "动态转型接力（先规则等核 → 4人叠层AI）",
        "pivot_solo": "动态转型接力（先规则等核 → 单人V7 AI）",
    }

    def _resolve_allowed_model_rel(self, raw: str) -> str | None:
        """
        严格白名单校验模型相对路径，仅允许：
          - 虚拟动态转型接力标识：pivot_coop / pivot_solo（兼容 models/pivot_* 与 models/coop/pivot_coop）
          - models/<name>.onnx（或单段文件名 <name>.onnx 映射至 models/<name>.onnx）
          - models/coop/<name>.onnx
        拒绝任何绝对路径、盘符、空字节与 '..' 目录穿越。
        """
        txt = str(raw or "").strip().replace("\\", "/")
        if not txt or "\x00" in txt or ":" in txt or txt.startswith("/"):
            return None
        while txt.startswith("./"):
            txt = txt[2:]
        parts = [p for p in txt.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            return None
        if len(parts) == 1 and parts[0].lower() in self._VIRTUAL_PIVOT_LABELS:
            return parts[0].lower()
        if len(parts) == 2 and parts[0].lower() == "models" and parts[1].lower() in self._VIRTUAL_PIVOT_LABELS:
            return parts[1].lower()
        if (
            len(parts) == 3
            and parts[0].lower() == "models"
            and parts[1].lower() == "coop"
            and parts[2].lower() == "pivot_coop"
        ):
            return "pivot_coop"
        if len(parts) == 1:
            sub_dir = "models"
            fname = parts[0]
        elif len(parts) == 2 and parts[0] == "models":
            sub_dir = "models"
            fname = parts[1]
        elif len(parts) == 3 and parts[0] == "models" and parts[1] == "coop":
            sub_dir = "models/coop"
            fname = parts[2]
        else:
            return None
        if not fname.endswith(".onnx") or fname.startswith("."):
            return None
        base_dir = (self.root_dir / sub_dir).resolve()
        cand = (base_dir / fname).resolve()
        if cand.parent != base_dir or not cand.is_file():
            return None
        return f"{sub_dir}/{fname}"

    def _model_display_label(self, model_rel: str) -> str:
        if model_rel == "auto":
            return "自动按Ban选绝活"
        low_key = str(model_rel or "").strip().lower()
        if low_key in self._VIRTUAL_PIVOT_LABELS:
            return self._VIRTUAL_PIVOT_LABELS[low_key]
        fname = Path(model_rel).name
        if model_rel.startswith("models/coop/") and fname in COOP_MODEL_DISPLAY_CATALOG:
            return str(COOP_MODEL_DISPLAY_CATALOG[fname]["display_name"])
        if fname in MODEL_DISPLAY_CATALOG:
            return str(MODEL_DISPLAY_CATALOG[fname][0])
        if fname in COOP_MODEL_DISPLAY_CATALOG:
            return str(COOP_MODEL_DISPLAY_CATALOG[fname]["display_name"])
        return Path(model_rel).stem

    def list_available_models(self) -> list[dict[str, Any]]:
        """扫描 models/ 目录全部 ONNX 模型（保留旧版 best.onnx 并展示「小乌萨斯」等新专精模型）。"""
        models_dir = self.root_dir / "models"
        items: list[tuple[int, dict[str, Any]]] = []
        if models_dir.is_dir():
            for fp in sorted(models_dir.glob("*.onnx")):
                info = self.inspect_model(fp)
                order = MODEL_DISPLAY_CATALOG.get(fp.name, (fp.stem, "", 50, ()))[2]
                items.append((order, info))
        items.sort(key=lambda pair: (pair[0], pair[1]["name"]))
        return [info for _, info in items]

    def list_coop_models(self) -> list[dict[str, Any]]:
        """扫描 models/coop/ 目录的多人联机叠层 Boss 专精 ONNX 模型（不影响单人 models 列表）。"""
        coop_dir = self.root_dir / "models" / "coop"
        items: list[tuple[int, dict[str, Any]]] = []
        if coop_dir.is_dir():
            for fp in sorted(coop_dir.glob("*.onnx")):
                if fp.name.startswith("."):
                    continue
                info = self.inspect_model(fp)
                cat = COOP_MODEL_DISPLAY_CATALOG.get(fp.name)
                info["id"] = f"models/coop/{fp.name}"
                info["category"] = "coop"
                if cat is not None:
                    info["display_name"] = str(cat["display_name"])
                    info["faction"] = str(cat["faction"])
                    info["desc"] = str(cat["desc"])
                    info["tier_rank"] = int(cat["tier_rank"])
                    info["tier_label"] = str(cat["tier_label"])
                    info["badge"] = str(cat["badge"])
                    info["metrics"] = dict(cat["metrics"])
                    info["preferred_strategies"] = list(cat["preferred_strategies"])
                    order = int(cat["order"])
                else:
                    info["faction"] = ""
                    info["tier_rank"] = 3
                    info["tier_label"] = "备选"
                    info["badge"] = "自定义联机模型"
                    info["metrics"] = {}
                    order = 50
                items.append((order, info))
        items.sort(key=lambda pair: (pair[0], pair[1]["name"]))
        return [info for _, info in items]

    def discover_devices(self) -> dict[str, Any]:
        try:
            from run_live import _discover_targets

            # 控制台仅扫描设备，绝不调用 Toolkit.init_option 避免在桌面端进程内长期占用 debug/maafw.log 句柄
            wins, adbs = _discover_targets(init_toolkit=False)
            win_list = [
                {
                    "kind": "win32",
                    "name": getattr(w, "window_name", "") or "明日方舟 PC 窗口",
                    "detail": getattr(w, "class_name", "") or "Win32",
                }
                for w in wins
            ]
            adb_list = [
                {
                    "kind": "adb",
                    "name": getattr(d, "name", "") or "安卓模拟器",
                    "detail": getattr(d, "address", "") or "ADB",
                }
                for d in adbs
            ]
            return {"ok": True, "win32": win_list, "adb": adb_list}
        except Exception as exc:
            return {"ok": False, "win32": [], "adb": [], "error": str(exc)}

    def append_log(self, level: str, text: str) -> None:
        now_dt = dt.datetime.now()
        now = now_dt.strftime("%H:%M:%S")
        with self._lock:
            self._log_seq += 1
            self._logs.append({"seq": self._log_seq, "time": now, "level": level, "text": text})
            if len(self._logs) > 800:
                self._logs = self._logs[-600:]
            self._parse_metrics_from_line(text)
            try:
                log_path = self.debug_dir / "agent_live.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                stamp = now_dt.strftime("%Y-%m-%d %H:%M:%S")
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(f"[{stamp}][{level}] {text}\n")
                # 滚动截断：超过 3 MB 时自动保留最新 1.5 MB，避免长期挂机占满硬盘
                if log_path.stat().st_size > 3 * 1024 * 1024:
                    tail_bytes = log_path.read_bytes()[-(1536 * 1024) :]
                    nl = tail_bytes.find(b"\n")
                    if nl >= 0:
                        tail_bytes = tail_bytes[nl + 1 :]
                    log_path.write_bytes(tail_bytes)
            except Exception:
                pass

    def _parse_metrics_from_line(self, line: str) -> None:
        m_step = re.search(r"\[Step\s+(\d+)\]\s+R(\S+)\s+钱=(\S+)\s+本=([^\s(]+).*?->\s+(.+)", line)
        if m_step:
            self._live_metrics["steps"] = int(m_step.group(1))
            self._live_metrics["round"] = m_step.group(2)
            self._live_metrics["money"] = m_step.group(3)
            self._live_metrics["level"] = m_step.group(4)
            self._live_metrics["last_action"] = "拟执行 " + m_step.group(5).strip()
        if "[已发送]" in line or "[已中断]" in line or "[跳过" in line or "未生效]" in line:
            self._live_metrics["last_action"] = line.strip()
        if "[StrongholdMAA 自检报告]" in line:
            try:
                raw_json = line.split("[StrongholdMAA 自检报告]", 1)[1].strip()
                rep = json.loads(raw_json)
                self._live_metrics["self_check"] = rep
                if rep.get("round") is not None:
                    self._live_metrics["round"] = str(rep["round"])
                if rep.get("money") is not None:
                    self._live_metrics["money"] = str(rep["money"])
                if rep.get("level") is not None:
                    self._live_metrics["level"] = str(rep["level"])
                self._live_metrics["last_action"] = f"自检完成 ({rep.get('resolution', '?')})"
            except Exception:
                pass

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def get_meta(self) -> dict[str, Any]:
        models = self.list_available_models()
        coop_models = self.list_coop_models()
        default_model = models[0] if models else self.inspect_model()
        presets_state = self._ensure_preset_store().load_state()
        return {
            **self._meta_cache,
            "model": default_model,
            "models": models,
            "coop_models": coop_models,
            "presets_state": presets_state,
        }

    def _ensure_preset_store(self) -> PresetStoreReader:
        if self._preset_store.path != self.presets_file:
            self._preset_store = PresetStoreReader(self.presets_file)
        return self._preset_store

    def _preset_warnings(self, preset: dict[str, Any] | None, map_id: str | None = None) -> list[str]:
        if not preset:
            return []
        mid = str(map_id or preset.get("map_id") or "").strip()
        if not mid:
            return []
        mdata = self._catalog.maps.get(mid)
        return check_preset_map_warnings(preset, mdata, self._catalog.operators)

    def get_presets_payload(self, map_id: str | None = None) -> dict[str, Any]:
        state = self._ensure_preset_store().load_state()
        active = extract_active_preset(state)
        return {
            "ok": True,
            "state": state,
            "summary": build_preset_summary(state),
            "warnings": self._preset_warnings(active, map_id=map_id),
        }

    def save_preset(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        if not isinstance(raw_payload, dict):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "请求体必须为 JSON 对象"}
        preset_in = raw_payload.get("preset") if isinstance(raw_payload.get("preset"), dict) else raw_payload
        valid_maps = set(self._catalog.maps.keys())
        clean, err = normalize_and_validate_preset(preset_in, self._catalog.operators, valid_maps)
        if err is not None or clean is None:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": err or "预设校验失败"}
        activate = bool(raw_payload.get("activate", True))
        enable_opt = raw_payload.get("enable")

        with self._lock:
            store = self._ensure_preset_store()
            state = store.load_state()
            presets = list(state.get("presets") or [])
            idx = next((i for i, p in enumerate(presets) if str(p.get("id")) == clean["id"]), None)
            if idx is not None:
                presets[idx] = clean
            else:
                if len(presets) >= MAX_PRESETS:
                    return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": f"预设数量已达上限（最多 {MAX_PRESETS} 套）"}
                presets.insert(0, clean)
            state["presets"] = presets
            if activate or not state.get("active_id"):
                state["active_id"] = clean["id"]
            if enable_opt is not None:
                state["enabled"] = bool(enable_opt) and bool(state.get("active_id"))
            saved_state = store.save_state(state)

        warnings = self._preset_warnings(clean)
        status_txt = "已启用" if (saved_state.get("enabled") and saved_state.get("active_id") == clean["id"]) else "已保存"
        self.append_log(
            "ok",
            f"📋 预设阵容「{clean['name']}」{status_txt}（{len(clean['units'])} 名落位 + {len(clean['reserve_ops'])} 名候补 · 模式={clean['mode']}）",
        )
        return True, int(HTTPStatus.OK), {
            "ok": True,
            "message": f"预设「{clean['name']}」{status_txt}",
            "preset": clean,
            "warnings": warnings,
            "state": saved_state,
            "summary": build_preset_summary(saved_state),
        }

    def activate_preset(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        if not isinstance(raw_payload, dict):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "请求体必须为 JSON 对象"}
        with self._lock:
            store = self._ensure_preset_store()
            state = store.load_state()
            presets = list(state.get("presets") or [])
            req_id = raw_payload.get("active_id")
            if req_id is not None:
                req_id_s = str(req_id).strip()
                if req_id_s and not any(str(p.get("id")) == req_id_s for p in presets):
                    return False, int(HTTPStatus.NOT_FOUND), {"ok": False, "error": f"未找到预设 ID：{req_id_s}"}
                state["active_id"] = req_id_s
            if "enabled" in raw_payload:
                state["enabled"] = bool(raw_payload["enabled"]) and bool(state.get("active_id"))
            saved_state = store.save_state(state)

        summ = build_preset_summary(saved_state)
        if summ["enabled"]:
            msg = f"已启用预设阵容「{summ['name']}」（热生效，AI 将优先买牌并按网格摆阵）"
            self.append_log("ok", f"🎯 {msg}")
        else:
            msg = "已关闭预设阵容指导（恢复纯 AI/规则自主择阵）"
            self.append_log("info", f"⚪ {msg}")
        return True, int(HTTPStatus.OK), {
            "ok": True,
            "message": msg,
            "state": saved_state,
            "summary": summ,
            "warnings": self._preset_warnings(extract_active_preset(saved_state)),
        }

    def delete_preset(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        if not isinstance(raw_payload, dict):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "请求体必须为 JSON 对象"}
        target_id = str(raw_payload.get("id") or "").strip()
        if not target_id:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "缺少待删除的预设 id"}
        with self._lock:
            store = self._ensure_preset_store()
            state = store.load_state()
            presets = list(state.get("presets") or [])
            removed = next((p for p in presets if str(p.get("id")) == target_id), None)
            if removed is None:
                return False, int(HTTPStatus.NOT_FOUND), {"ok": False, "error": "预设不存在或已删除"}
            presets = [p for p in presets if str(p.get("id")) != target_id]
            state["presets"] = presets
            if state.get("active_id") == target_id:
                state["active_id"] = str(presets[0]["id"]) if presets else ""
                state["enabled"] = False
            saved_state = store.save_state(state)
        r_name = str(removed.get("name") or target_id)
        self.append_log("info", f"🗑️ 已删除预设阵容「{r_name}」")
        return True, int(HTTPStatus.OK), {
            "ok": True,
            "message": f"已删除预设「{r_name}」",
            "state": saved_state,
            "summary": build_preset_summary(saved_state),
        }

    def read_operator_avatar(self, raw_name: str) -> bytes | None:
        """按白名单只读返回干员头像 PNG（绝不越界读盘、绝不修改第三方目录）。"""
        nm = str(raw_name or "").strip()
        if not nm or any(ch in nm for ch in ("/", "\\", ":", "\x00")) or ".." in nm:
            return None
        if nm not in self._catalog.operators:
            return None
        fname = f"{nm}.png"
        for av_dir in self._avatar_dirs:
            if not av_dir.is_dir():
                continue
            try:
                base = av_dir.resolve()
                cand = (base / fname).resolve()
                if cand.parent == base and cand.is_file():
                    return cand.read_bytes()
            except OSError:
                continue
        return None

    def read_screenshot_bytes(self, fmt: str = "png", quality: int = 78) -> tuple[bytes | None, str]:
        """读取最新实机预览图；默认 PNG 兼容既有测试，传入 fmt=jpeg 时返回带缓存的轻量 JPEG 降低传输卡顿。"""
        if not self.debug_img.is_file():
            return None, "image/png"
        try:
            st = self.debug_img.stat()
            m_ns, sz = int(st.st_mtime_ns), int(st.st_size)
            if fmt.lower() in ("jpg", "jpeg"):
                q = max(45, min(92, int(quality)))
                with self._lock:
                    if self._jpeg_cache is not None and self._jpeg_cache[:3] == (m_ns, sz, q):
                        return self._jpeg_cache[3], "image/jpeg"
                raw_png = self.debug_img.read_bytes()
                try:
                    import cv2
                    import numpy as np

                    arr = np.frombuffer(raw_png, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is not None and img.size > 0:
                        ok_enc, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                        if ok_enc:
                            jpg_bytes = buf.tobytes()
                            with self._lock:
                                self._jpeg_cache = (m_ns, sz, q, jpg_bytes)
                            return jpg_bytes, "image/jpeg"
                except Exception:
                    pass
                return raw_png, "image/png"
            return self.debug_img.read_bytes(), "image/png"
        except Exception:
            return None, "image/png"

    def get_ai_memory_state(self) -> dict[str, Any] | None:
        """基于 mtime_ns 缓存读取实机子进程写入的 AI 识别与内部记忆快照（原子替换瞬间保留旧缓存防闪烁）。"""
        try:
            if not self.ai_state_file.is_file():
                with self._lock:
                    self._ai_state_mtime_ns = 0
                    self._ai_state_cache = None
                return None
            st_ns = int(self.ai_state_file.stat().st_mtime_ns)
            with self._lock:
                if self._ai_state_cache is not None and st_ns == self._ai_state_mtime_ns:
                    return self._ai_state_cache
            raw = self.ai_state_file.read_text(encoding="utf-8")
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                with self._lock:
                    self._ai_state_mtime_ns = st_ns
                    self._ai_state_cache = parsed
                return parsed
        except Exception:
            with self._lock:
                if self._ai_state_cache is not None:
                    return self._ai_state_cache
        return None

    def _get_debug_cache_mb(self, *, force: bool = False) -> float:
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._cache_scan_ts) < 5.0:
                return self._cache_mb
        dbg = self.debug_dir
        total = 0
        if dbg.is_dir():
            for p in dbg.rglob("*"):
                try:
                    if p.is_file():
                        total += int(p.stat().st_size)
                except OSError:
                    pass
        mb = round(total / (1024 * 1024), 2)
        with self._lock:
            self._cache_mb = mb
            self._cache_scan_ts = now
            return self._cache_mb

    def clean_cache(self, *, clear_all: bool = True) -> tuple[bool, str, dict[str, Any]]:
        """清理调试日志、诊断截图与编译缓存（保留 manual_control.json），并刷新体积统计。"""
        with self._lock:
            stats = cleanup_debug_cache(
                self.debug_dir,
                clear_all=clear_all,
                remove_pycache=clear_all,
                workspace_dir=self.root_dir.parent,
            )
            rem_mb = self._get_debug_cache_mb(force=True)
            stats["remaining_mb"] = rem_mb
        msg = (
            f"🧹 缓存清理完成：释放 {stats['freed_mb']:.2f} MB（移除 {stats['removed_files']} 个文件），"
            f"当前调试目录仅剩 {rem_mb:.2f} MB"
        )
        self.append_log("ok", msg)
        return True, msg, stats

    def get_status(self, since_seq: int = 0) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            if not alive and self._status != "idle":
                if self._log_reader is not None and self._log_reader.is_alive():
                    self._status = "stopping"
                else:
                    self._status = "idle"
                    self._proc = None
            syncing = self._syncing or (self._sync_proc is not None and self._sync_proc.poll() is None)
            if since_seq > self._log_seq:
                since_seq = 0
            logs = [x for x in self._logs if x["seq"] > since_seq]
            metrics = dict(self._live_metrics)
            cfg = dict(self._current_cfg)
            status = self._status
            last_seq = self._log_seq
        shot_ts = 0
        shot_time = ""
        try:
            if self.debug_img.is_file():
                st_img = self.debug_img.stat()
                shot_ts = int(st_img.st_mtime_ns // 1_000_000)
                shot_time = dt.datetime.fromtimestamp(st_img.st_mtime).strftime("%H:%M:%S")
        except OSError:
            shot_ts = 0
            shot_time = ""
        preset_state = self._ensure_preset_store().load_state()
        return {
            "status": status,
            "syncing": syncing,
            "config": cfg,
            "metrics": metrics,
            "manual": self.get_manual_control(),
            "preset_summary": build_preset_summary(preset_state),
            "active_preset": extract_active_preset(preset_state),
            "ai_memory": self.get_ai_memory_state(),
            "cache_mb": self._get_debug_cache_mb(),
            "screenshot_ts": shot_ts,
            "screenshot_time": shot_time,
            "last_seq": last_seq,
            "log_session": self._log_session,
            "logs": logs,
        }

    def reset_session_memory(self, *, reason: str = "手动重置", log_if_empty: bool = False) -> dict[str, Any]:
        """清空上次残留的 AI 记忆快照与手动覆盖文件（保留预设阵容与用户偏好开关）。"""
        removed: list[str] = []
        failed: list[str] = []
        with self._lock:
            for label, fpath in (("ai_memory_state.json", self.ai_state_file), ("memory_override.json", self.override_file)):
                if fpath.is_file():
                    try:
                        fpath.unlink()
                        removed.append(label)
                    except OSError:
                        # Windows 文件占用兜底：尽力清空内容避免下次读入旧快照
                        try:
                            fpath.write_text("", encoding="utf-8")
                            removed.append(label)
                        except OSError as exc:
                            failed.append(f"{label}: {exc}")
            self._ai_state_cache = None
            self._ai_state_mtime_ns = 0
            self._shadow_controller = None
            self._shadow_last_written_mtime_ns = 0
            self._shadow_last_written_size = -1
            if self._attached_controller is not None:
                try:
                    self._attached_controller.clear_memory_override()
                except Exception:
                    pass
            self._live_metrics = {
                "round": "-",
                "money": "-",
                "level": "-",
                "steps": 0,
                "last_action": "等待启动",
                "self_check": None,
            }
            is_running = self._proc is not None and self._proc.poll() is None
            try:
                with control_lock(self.control_file):
                    mc = self.get_manual_control()
                    if is_running:
                        cmds = list(mc.get("pending_commands") or [])
                        cmds.append({"cmd": "sync_board", "ts": time.time()})
                        mc["pending_commands"] = cmds[-20:]
                    else:
                        mc["pending_commands"] = []
                    self._write_manual_control(mc)
            except OSError as exc:
                failed.append(f"同步控制队列失败：{exc}")
            self._get_debug_cache_mb(force=True)

        if removed:
            msg = f"🧹 [{reason}] 已重置上次 AI 记忆（移除 {', '.join(removed)}；预设阵容保留不变）"
            self.append_log("system", msg)
        elif log_if_empty:
            msg = f"🧹 [{reason}] 当前已无残留 AI 记忆，已刷新仪表盘状态（预设阵容保留不变）"
            self.append_log("system", msg)
        else:
            msg = f"[{reason}] 无残留记忆文件"
        return {
            "ok": not failed,
            "message": msg,
            "removed": removed,
            "failed": failed,
            "cleared_running_sync": bool(is_running),
        }

    def capture_frame(self, device: str = "auto") -> tuple[bool, str]:
        """快速抓取一帧当前游戏实机画面（运行中则直接提示已开启实时画面流；保留当前记忆不重置）。"""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True, "任务运行中已开启实时截屏流（约每 1.2 秒自动刷新）！"
        return self.start_task({"mode": "check", "device": device, "reset_memory": False})

    def start_task(self, payload: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return False, "已有实机任务正在运行，请先点击「紧急停止」再启动新任务。"

            if self._log_reader is not None and self._log_reader.is_alive():
                return False, "上一任务正在收尾，请稍后再试。"
            if live_task_running(self.debug_dir):
                return False, "另一个实机任务正在运行，已保留其对局和暂停状态。"

            mode = str(payload.get("mode") or "check")
            if mode not in ("check", "dry", "single", "auto"):
                return False, f"非法运行模式：{mode}"
            device = str(payload.get("device") or "auto")
            if device not in ("auto", "adb", "win32"):
                device = "auto"
            raw_brain = str(payload.get("brain") or "onnx").strip()
            if raw_brain == "teacher":
                brain = "rule"
            elif raw_brain in ("onnx", "rule"):
                brain = raw_brain
            else:
                brain = "onnx"
            raw_focus = str(payload.get("focus_faction") or "").strip()
            valid_cores = set(self._meta_cache.get("core_covenants") or ())
            focus_faction = raw_focus if raw_focus in valid_cores else ""
            model_sel = str(payload.get("model_path") or "").strip()
            if brain == "onnx":
                if not model_sel:
                    avail = [
                        m
                        for m in self.list_available_models()
                        if m.get("exists") and int(m.get("obs_dim") or 0) > 0
                    ]
                    v7_avail = [m for m in avail if int(m.get("obs_dim") or 0) in (2119, 1227)]
                    if v7_avail:
                        model_sel = str(v7_avail[0]["id"])
                    elif avail:
                        model_sel = str(avail[0]["id"])
                    else:
                        model_sel = "models/best.onnx"
                # 安全校验：仅允许 auto、pivot_coop、pivot_solo、models/<name>.onnx 或 models/coop/<name>.onnx
                if model_sel != "auto":
                    resolved_rel = self._resolve_allowed_model_rel(model_sel)
                    model_sel = resolved_rel or "models/best.onnx"
            else:
                model_sel = f"rule:{focus_faction or 'auto'}"
            prefer_hotkeys = bool(payload.get("prefer_hotkeys", True))
            auto_next = bool(payload.get("auto_next", True))
            reset_memory = bool(payload.get("reset_memory", True))
            raw_scale = payload.get("ui_scale", 1.0)
            if isinstance(raw_scale, bool):
                ui_scale = 1.0
            else:
                try:
                    ui_scale = float(raw_scale)
                except (TypeError, ValueError, OverflowError):
                    ui_scale = 1.0
            if not math.isfinite(ui_scale):
                ui_scale = 1.0
            ui_scale = max(0.5, min(2.0, ui_scale))
            strategy_id = str(payload.get("strategy_id") or "").strip()
            map_id = str(payload.get("map_id") or "").strip()
            avoid = payload.get("avoid_covenants")
            if isinstance(avoid, list):
                avoid_list = [str(x).strip() for x in avoid if str(x).strip()]
            else:
                avoid_list = sorted(DEFAULT_AVOID_COVENANTS)

            cmd = [
                sys.executable,
                "-X",
                "utf8",
                "-u",
                str(self.root_dir / "run_live.py"),
                "--mode",
                mode,
                "--device",
                device,
                "--brain",
                brain,
                "--model",
                model_sel,
                "--ui-scale",
                f"{ui_scale:.2f}",
                "--avoid-covenants",
                (",".join(avoid_list) if avoid_list else "none"),
            ]
            if focus_faction:
                cmd.extend(["--focus-faction", focus_faction])
            if not prefer_hotkeys:
                cmd.append("--no-hotkeys")
            if not auto_next:
                cmd.append("--no-auto-next")
            if strategy_id:
                cmd.extend(["--strategy", strategy_id])
            if map_id:
                cmd.extend(["--map", map_id])

            if reset_memory:
                self.reset_session_memory(reason="启动任务自动重置", log_if_empty=False)
            cleanup_debug_cache(self.debug_dir)
            self._get_debug_cache_mb(force=True)
            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            # 子进程开始读指令前完成初始化，避免覆盖启动后立刻送达的暂停。
            try:
                with control_lock(self.control_file):
                    mc_reset = self.get_manual_control()
                    mc_reset.update(paused=False, pending_commands=[])
                    self._write_manual_control(mc_reset)
            except OSError as exc:
                return False, f"初始化手动控制失败：{exc}"
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.root_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
            self._job_guard.bind(self._proc)
            self._status = "running"
            self._current_cfg = {
                "mode": mode,
                "device": device,
                "brain": brain,
                "model_path": model_sel,
                "focus_faction": focus_faction,
                "prefer_hotkeys": prefer_hotkeys,
                "auto_next": auto_next,
                "reset_memory": reset_memory,
                "ui_scale": ui_scale,
                "strategy_id": strategy_id,
                "map_id": map_id,
                "avoid_covenants": avoid_list,
            }
            self._live_metrics["steps"] = 0
            self._live_metrics["last_action"] = f"已启动 ({mode})"
            proc = self._proc

            if brain == "rule":
                model_label = f"纯规则专家引擎({'专精·' + focus_faction if focus_faction else '通才自动选阵'})"
            else:
                model_label = self._model_display_label(model_sel)
            self.append_log(
                "info",
                f"🚀 启动实机任务：mode={mode} | device={device} | AI={model_label}({model_sel}) | 避开阵营={avoid_list or '无'}",
            )
            if proc.poll() is not None:
                # 已退出的短任务同步排空日志，避免后台线程晚于下一次启动/目录回收。
                self._pump_process_output(proc)
            else:
                self._log_reader = threading.Thread(target=self._pump_process_output, args=(proc,), daemon=True)
                self._log_reader.start()
        return True, "任务已启动"

    @staticmethod
    def _is_noisy_mumu_ipc_line(line: str) -> bool:
        """过滤 MuMu external_renderer_ipc.dll 自动打印的坐标转换刷屏噪声，防止撑爆前端日志与浏览器渲染。"""
        s = line.strip()
        return (
            s.startswith("x: ")
            and "rotation:" in s
            and "width:" in s
        ) or s.startswith("after convert, x_point:") or s.startswith("nemu_connect ") or s == "connect not same day"

    @staticmethod
    def _process_log_level(line: str) -> str:
        if any(k in line for k in ("❌", "失败", "Traceback", "异常")) or re.search(
            r"\[(?:ERR|ERROR|FTL|FATAL)\]|\berror\b|\w+Error:", line, re.I
        ):
            return "error"
        if any(k in line for k in ("⚠️", "[WRN]", "防呆", "熔断", "🛑", "跳过", "未生效", "待复核", "已中断")):
            return "warn"
        if any(k in line for k in ("✅", "自检报告", "[升本已确认]", "[对局结算]")):
            return "ok"
        return "info"

    def _pump_process_output(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                if not line or self._is_noisy_mumu_ipc_line(line):
                    continue
                self.append_log(self._process_log_level(line), line)
        finally:
            code = proc.wait()
            with self._lock:
                cleanup_debug_cache(self.debug_dir)
                self._get_debug_cache_mb(force=True)
                self.append_log("system", f"⏹️ 实机任务已退出（退出码={code}）。")
                if self._proc is proc:
                    self._proc = None
                    self._log_reader = None
                    self._status = "idle"

    def stop_task(self) -> tuple[bool, str]:
        with self._lock:
            proc = self._proc
            if proc is None:
                self._status = "idle"
                return True, "当前没有运行中的任务。"
            reader = self._log_reader
            self._status = "stopping"
        self.append_log("warn", "🛑 正在紧急停止实机任务...")
        try:
            # Popen 持有原进程句柄，避免根据可复用的 PID 终止无关进程。
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        except Exception as exc:
            if proc.poll() is None:
                with self._lock:
                    if self._proc is proc:
                        self._status = "running"
                msg = f"停止进程失败，任务仍在运行，请重试：{exc}"
                self.append_log("error", msg)
                return False, msg
        # 读线程在写退出日志时也需要 _lock，必须在锁外等待。
        if reader is not None and reader is not threading.current_thread():
            reader.join(timeout=3.0)
            if reader.is_alive():
                return True, "实机进程已停止，正在收尾日志。"
        with self._lock:
            if self._proc is proc:
                self._status = "idle"
                self._proc = None
                self._log_reader = None
        return True, "实机任务已停止"

    def sync_model_from_5090(self) -> tuple[bool, str]:
        with self._lock:
            if self._syncing or (self._sync_proc is not None and self._sync_proc.poll() is None):
                return False, "正在从 5090 同步模型，请稍候..."
            self._syncing = True

        def _worker() -> None:
            models_dir = self.model_path.parent
            tmp_dst = models_dir / f".sync_{os.getpid()}.tmp"
            try:
                models_dir.mkdir(parents=True, exist_ok=True)
                # Wave 17 全能自主择阵 + Wave 16 (2.8.01 精修) 优先，回退 Wave 14/15 V7 与 V6 通用兜底
                sync_plan: list[tuple[str, str, tuple[str, ...]]] = [
                    (
                        "全阵营自主择阵(2.8.01)",
                        "generalist_v7_2801.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v8_v311_solo20_free_gen_u1000/checkpoints/upd_0800.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v8_v311_pivot_generalist_w22/ppo_stage2/checkpoints/best.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v7_2801_generalist/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "全阵营通用兜底",
                        "best.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v6_4_stable_ppo/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "卡西米尔(2.8.01)",
                        "kazimierz_v7_grid.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v7_2801_kazimierz/checkpoints/best.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v7_big_kazimierz_nowaste/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "谢拉格(2.8.01)",
                        "kjerag_v7_grid.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v7_2801_kjerag/checkpoints/best.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v7_big_kjerag_nowaste/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "炎(2.8.01)",
                        "yan_v7_grid.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v7_2801_yan/checkpoints/best.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v7_big_yan_grid/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "伊比利亚(2.8.01)",
                        "iberia_v7_grid.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v7_2801_iberia/checkpoints/best.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v7_big_iberia_grid/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "阿戈尔(2.8.01)",
                        "aegir_v7_grid.onnx",
                        (
                            "5090:D:/stronghold_rl_ai/runs/v7_2801_aegir/checkpoints/best.onnx",
                            "5090:D:/stronghold_rl_ai/runs/v7_big_aegir_grid/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "乌萨斯(V7无废金)",
                        "ursus_v7_grid.onnx",
                        ("5090:D:/stronghold_rl_ai/runs/v7_big_ursus_nowaste/checkpoints/best.onnx",),
                    ),
                    (
                        "萨尔贡(V7无废金)",
                        "sargon_v7_grid.onnx",
                        ("5090:D:/stronghold_rl_ai/runs/v7_big_sargon_nowaste/checkpoints/best.onnx",),
                    ),
                    (
                        "莱塔尼亚(V7无废金)",
                        "leithanien_v7_grid.onnx",
                        ("5090:D:/stronghold_rl_ai/runs/v7_big_leithanien_nowaste/checkpoints/best.onnx",),
                    ),
                    (
                        "维多利亚(V7)",
                        "victoria_v7_grid.onnx",
                        ("5090:D:/stronghold_rl_ai/runs/v7_big_victoria_grid/checkpoints/best.onnx",),
                    ),
                    (
                        "叙拉古(V7)",
                        "siracusa_v7_grid.onnx",
                        ("5090:D:/stronghold_rl_ai/runs/v7_big_siracusa_grid/checkpoints/best.onnx",),
                    ),
                ]
                synced_count = 0
                for label, local_name, remotes in sync_plan:
                    dst_file = self.model_path if local_name == "best.onnx" else (models_dir / local_name)
                    for remote in remotes:
                        self.append_log("info", f"📡 正在尝试从 5090 拉取 [{label}]：{remote} ...")
                        p = subprocess.Popen(
                            ["scp", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", remote, str(tmp_dst)],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        self._job_guard.bind(p)
                        with self._lock:
                            self._sync_proc = p
                        try:
                            out = (p.communicate(timeout=90.0)[0] or "").strip()
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                            out = "scp 传输超时（90s）"
                        if p.returncode == 0 and tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
                            os.replace(str(tmp_dst), str(dst_file))
                            with self._lock:
                                self._model_inspect_cache.clear()
                            info = self.inspect_model(dst_file)
                            self.append_log(
                                "ok",
                                f"✅ 成功同步 [{label}] -> {dst_file.name}：{info['arch_label']} | {info['size_mb']} MB",
                            )
                            synced_count += 1
                            break
                        if tmp_dst.is_file():
                            tmp_dst.unlink(missing_ok=True)
                        if out:
                            self.append_log("warn", f"未拉取到 {label}：{out.splitlines()[-1]}")
                if synced_count == 0:
                    self.append_log("error", "❌ 未能从 5090 拉取到任何 V7/2.8.01 模型，请检查 SSH 连接或等待训练首次刷新纪录。")
            except Exception as exc:
                self.append_log("error", f"❌ 同步模型过程发生异常：{exc}")
            finally:
                if tmp_dst.is_file():
                    try:
                        tmp_dst.unlink(missing_ok=True)
                    except Exception:
                        pass
                with self._lock:
                    self._sync_proc = None
                    self._syncing = False

        threading.Thread(target=_worker, daemon=True).start()
        return True, "已开始从 5090 同步最新 V7 ONNX 模型"

    _ALLOWED_OVERRIDE_KEYS: frozenset[str] = frozenset({
        "ocr", "match", "shadow", "board", "bench", "bench_slots", "equip_bag", "equip_slots", "shop",
        "round", "round_num", "money", "level", "hp", "upgrade_cost", "upgrade_cost_synced", "upgrade_cost_raw",
        "refresh_cost", "free_refreshes", "frozen", "deploy_cap", "remaining_deploy", "remaining_deploy_eff",
        "remaining_deploy_raw", "strategy_id", "map_id", "avoid_covenants",
        "banned_core", "banned_add", "layers", "covenant_layers", "clear_override", "unlock",
        "layers_replace", "shop_replace",
    })
    _VALID_FACINGS: frozenset[str] = frozenset({
        "right", "r", "右", "left", "l", "左", "down", "d", "下", "up", "u", "上",
    })

    @staticmethod
    def _strict_int(val: Any) -> int | None:
        if val is None or isinstance(val, bool):
            return None
        if isinstance(val, int):
            return int(val)
        if isinstance(val, float):
            if math.isfinite(val) and val.is_integer():
                return int(val)
            return None
        if isinstance(val, str):
            s = val.strip()
            if re.fullmatch(r"[+-]?\d+", s):
                return int(s)
        return None

    @staticmethod
    def _strict_bool(val: Any) -> bool | None:
        if isinstance(val, bool):
            return val
        if isinstance(val, int) and val in (0, 1):
            return bool(val)
        return None

    def _validate_unit_equips(self, entry: dict[str, Any], prefix: str) -> str | None:
        if "equips" not in entry or entry["equips"] is None:
            return None
        eqs = entry["equips"]
        if not isinstance(eqs, (list, tuple)):
            return f"{prefix}.equips 必须为数组"
        if len(eqs) > 2:
            return f"{prefix}.equips 最多只能携带 2 件装备"
        for eq_it in eqs:
            if isinstance(eq_it, str):
                eq_nm = eq_it.strip()
            elif isinstance(eq_it, dict):
                if "elite" in eq_it and eq_it["elite"] is not None:
                    if self._strict_bool(eq_it["elite"]) is None:
                        return f"{prefix}.equips[].elite 必须为布尔值或 0/1"
                eq_nm = str(eq_it.get("name") or "").strip()
            else:
                return f"{prefix}.equips 元素类型非法"
            if eq_nm.endswith("★"):
                eq_nm = eq_nm[:-1].strip()
            if not eq_nm or eq_nm not in self._catalog.equipments:
                return f"{prefix}.equips 包含未知装备：{eq_nm or '空'}"
        return None

    def _validate_ai_memory_payload(self, raw_payload: Any) -> tuple[dict[str, Any] | None, bool, str | None]:
        if not isinstance(raw_payload, dict) or not raw_payload:
            return None, False, "请求体不能为空且必须为 JSON 对象"

        raw_tp = raw_payload.get("trigger_predict")
        if "trigger_predict" in raw_payload and raw_tp is not None:
            tp_b = self._strict_bool(raw_tp)
            if tp_b is None:
                return None, False, "trigger_predict 必须为布尔值或 0/1"
            trigger_predict = tp_b
        else:
            trigger_predict = False
        payload: dict[str, Any]
        if "patch" in raw_payload:
            patch_obj = raw_payload.get("patch")
            if not isinstance(patch_obj, dict):
                return None, False, "patch 字段必须为 JSON 对象"
            merged = {k: v for k, v in raw_payload.items() if k not in ("patch", "trigger_predict")}
            merged.update(patch_obj)
            payload = merged
        else:
            payload = {k: v for k, v in raw_payload.items() if k != "trigger_predict"}

        if not payload or not any(k in self._ALLOWED_OVERRIDE_KEYS for k in payload.keys()):
            return None, False, "未提供任何有效的 AI 记忆覆盖或解锁字段"

        for sec_k in ("ocr", "match", "shadow"):
            if sec_k in payload and payload[sec_k] is not None and not isinstance(payload[sec_k], dict):
                return None, False, f"{sec_k} 字段必须为对象"

        for clr_key in ("clear_override", "unlock"):
            if clr_key in payload and payload[clr_key] is not None:
                cv = payload[clr_key]
                if isinstance(cv, bool):
                    pass
                elif isinstance(cv, str):
                    if not cv.strip():
                        return None, False, f"{clr_key} 字符串不能为空"
                elif isinstance(cv, (list, tuple)):
                    if not cv:
                        return None, False, f"{clr_key} 列表不能为空"
                    for idx_u, it_u in enumerate(cv):
                        if not isinstance(it_u, str) or not it_u.strip():
                            return None, False, f"{clr_key}[{idx_u}] 必须为非空字符串"
                else:
                    return None, False, f"{clr_key} 必须为布尔值、字符串或字符串数组"

        def _has_effective_value(obj: dict[str, Any]) -> bool:
            for k, v in obj.items():
                if k not in self._ALLOWED_OVERRIDE_KEYS:
                    continue
                if k in ("ocr", "match", "shadow"):
                    if isinstance(v, dict):
                        for sk, sv in v.items():
                            if sk in self._ALLOWED_OVERRIDE_KEYS and (
                                sv is not None or (sk == "avoid_covenants" and k == "match")
                            ):
                                return True
                elif v is not None or k == "avoid_covenants":
                    return True
            return False

        if not _has_effective_value(payload):
            return None, False, "未提供任何有效的非空 AI 记忆覆盖或解锁字段"

        ocr_sec = payload.get("ocr") if isinstance(payload.get("ocr"), dict) else {}
        match_sec = payload.get("match") if isinstance(payload.get("match"), dict) else {}
        shadow_sec = payload.get("shadow") if isinstance(payload.get("shadow"), dict) else {}

        # 标量字段类型与范围校验
        for src_name, src_map in (("payload", payload), ("ocr", ocr_sec), ("shadow", shadow_sec), ("match", match_sec)):
            for rk in ("round", "round_num"):
                if rk in src_map and src_map[rk] is not None:
                    rv = self._strict_int(src_map[rk])
                    if rv is None or not (1 <= rv <= 15):
                        return None, False, f"{src_name}.{rk} 必须为 1 到 15 的整数"
            if "level" in src_map and src_map["level"] is not None:
                lv = self._strict_int(src_map["level"])
                if lv is None or not (1 <= lv <= 6):
                    return None, False, f"{src_name}.level 必须为 1 到 6 的整数"
            if "deploy_cap" in src_map and src_map["deploy_cap"] is not None:
                dv = self._strict_int(src_map["deploy_cap"])
                if dv is None or not (1 <= dv <= 12):
                    return None, False, f"{src_name}.deploy_cap 必须为 1 到 12 的整数"
            for nk in (
                "money", "hp", "upgrade_cost", "upgrade_cost_synced", "upgrade_cost_raw",
                "refresh_cost", "free_refreshes", "remaining_deploy", "remaining_deploy_eff", "remaining_deploy_raw",
            ):
                if nk in src_map and src_map[nk] is not None:
                    nv = self._strict_int(src_map[nk])
                    if nv is None or nv < 0:
                        return None, False, f"{src_name}.{nk} 必须为非负整数"
            for bk in ("frozen", "layers_replace", "shop_replace"):
                if bk in src_map and src_map[bk] is not None:
                    if self._strict_bool(src_map[bk]) is None:
                        return None, False, f"{src_name}.{bk} 必须为布尔值或 0/1"
            if "strategy_id" in src_map and src_map["strategy_id"] is not None:
                if not isinstance(src_map["strategy_id"], str):
                    return None, False, f"{src_name}.strategy_id 必须为字符串"
                sid = src_map["strategy_id"].strip()
                if sid and sid not in STRAT_META and sid not in EXTRA_ACTIVE_STRATEGIES:
                    return None, False, f"未知策略 ID：{sid}"
            if "map_id" in src_map and src_map["map_id"] is not None:
                if not isinstance(src_map["map_id"], str):
                    return None, False, f"{src_name}.map_id 必须为字符串"
                mid = src_map["map_id"].strip()
                if mid and mid not in self._catalog.maps:
                    return None, False, f"未知地图 ID：{mid}"
            for ck_field, valid_set in (
                ("avoid_covenants", set(self._catalog.core_covenants)),
                ("banned_core", set(self._catalog.core_covenants)),
                ("banned_add", set(self._catalog.additional_covenants)),
            ):
                if ck_field in src_map and src_map[ck_field] is not None:
                    raw_c = src_map[ck_field]
                    if isinstance(raw_c, str):
                        items = [x.strip() for x in re.split(r"[,，、\s]+", raw_c) if x.strip()]
                    elif isinstance(raw_c, (list, tuple, set, frozenset)):
                        items = [str(x).strip() for x in raw_c if str(x).strip()]
                    else:
                        return None, False, f"{ck_field} 必须为列表或逗号分隔字符串"
                    for it in items:
                        if it not in valid_set:
                            return None, False, f"{ck_field} 包含无效盟约：{it}"
            for lk in ("layers", "covenant_layers"):
                if lk in src_map and src_map[lk] is not None:
                    lmap = src_map[lk]
                    if not isinstance(lmap, dict):
                        return None, False, f"{lk} 必须为对象"
                    for cov_k, cov_v in lmap.items():
                        cks = str(cov_k).strip()
                        if cks not in self._catalog.cov_index:
                            return None, False, f"{lk} 包含未知盟约：{cks}"
                        cvi = self._strict_int(cov_v)
                        if cvi is None or cvi < 0:
                            return None, False, f"{lk}[{cks}] 必须为非负整数"

        # 棋盘校验
        if "board" in payload and payload["board"] is not None:
            raw_b = payload["board"]
            if isinstance(raw_b, dict):
                if not isinstance(raw_b.get("cells"), (list, tuple)):
                    return None, False, "board.cells 必须为数组"
                b_items = list(raw_b["cells"])
            elif isinstance(raw_b, (list, tuple)):
                b_items = list(raw_b)
            else:
                return None, False, "board 必须为数组或含 cells 的对象"

            for idx, entry in enumerate(b_items):
                if not isinstance(entry, dict):
                    return None, False, f"board[{idx}] 必须为对象"
                col_i = self._strict_int(entry.get("col"))
                row_i = self._strict_int(entry.get("row"))
                if "col" in entry and (col_i is None or not (0 <= col_i < 7)):
                    return None, False, f"board[{idx}].col 必须为 0 到 6 的整数"
                if "row" in entry and (row_i is None or not (0 <= row_i < 4)):
                    return None, False, f"board[{idx}].row 必须为 0 到 3 的整数"
                for bfield in ("occupied", "live_occupied", "elite", "live_elite"):
                    if bfield in entry and entry[bfield] is not None:
                        if self._strict_bool(entry[bfield]) is None:
                            return None, False, f"board[{idx}].{bfield} 必须为布尔值或 0/1"
                eq_err = self._validate_unit_equips(entry, f"board[{idx}]")
                if eq_err:
                    return None, False, eq_err
                occ_val = self._strict_bool(entry.get("occupied")) if entry.get("occupied") is not None else None
                live_occ_val = (
                    self._strict_bool(entry.get("live_occupied")) if entry.get("live_occupied") is not None else None
                )
                occ_false = (occ_val is False) or (
                    "live_occupied" in entry and not live_occ_val and not (entry.get("name") or entry.get("live_unit"))
                )
                if occ_false:
                    continue
                if col_i is None or row_i is None:
                    return None, False, f"board[{idx}] 缺少有效 col/row 坐标"
                nm = str(entry.get("name") if entry.get("name") is not None else (entry.get("live_unit") or "")).strip()
                if not nm or nm not in self._catalog.operators:
                    return None, False, f"board[{idx}] 包含未知干员：{nm or '空'}"
                raw_f = entry.get("facing") if entry.get("facing") is not None else entry.get("live_facing")
                if raw_f is not None and str(raw_f).strip():
                    if str(raw_f).strip().lower() not in self._VALID_FACINGS:
                        return None, False, f"board[{idx}] 朝向非法：{raw_f}"

        # 整备区校验
        for bk in ("bench", "bench_slots"):
            if bk in payload and payload[bk] is not None:
                raw_bn = payload[bk]
                if not isinstance(raw_bn, (list, tuple)):
                    return None, False, f"{bk} 必须为数组"
                for idx, entry in enumerate(raw_bn):
                    if not isinstance(entry, dict):
                        return None, False, f"{bk}[{idx}] 必须为对象"
                    if "slot" in entry and entry["slot"] is not None:
                        sl = self._strict_int(entry["slot"])
                        if sl is None or not (0 <= sl < 10):
                            return None, False, f"{bk}[{idx}].slot 必须为 0 到 9 的整数"
                    for bfield in ("occupied", "visual_occupied", "elite"):
                        if bfield in entry and entry[bfield] is not None:
                            if self._strict_bool(entry[bfield]) is None:
                                return None, False, f"{bk}[{idx}].{bfield} 必须为布尔值或 0/1"
                    eq_err = self._validate_unit_equips(entry, f"{bk}[{idx}]")
                    if eq_err:
                        return None, False, eq_err
                    occ_raw = entry.get("occupied") if "occupied" in entry and entry["occupied"] is not None else entry.get("visual_occupied")
                    occ_flag = self._strict_bool(occ_raw) if occ_raw is not None else None
                    nm = str(entry.get("name") if entry.get("name") is not None else (entry.get("tracked_name") or "")).strip()
                    if occ_flag is False or not nm:
                        continue
                    if nm not in self._catalog.operators:
                        return None, False, f"{bk}[{idx}] 包含未知干员：{nm}"

        # 装备区校验
        for ek in ("equip_bag", "equip_slots"):
            if ek in payload and payload[ek] is not None:
                raw_eq = payload[ek]
                if not isinstance(raw_eq, (list, tuple)):
                    return None, False, f"{ek} 必须为数组"
                for idx, entry in enumerate(raw_eq):
                    if isinstance(entry, str):
                        nm = entry.strip()
                        if nm.endswith("★"):
                            nm = nm[:-1].strip()
                        if nm and nm not in self._catalog.equipments:
                            return None, False, f"{ek}[{idx}] 包含未知装备：{nm}"
                    elif isinstance(entry, dict):
                        if "slot" in entry and entry["slot"] is not None:
                            sl = self._strict_int(entry["slot"])
                            if sl is None or not (0 <= sl < 5):
                                return None, False, f"{ek}[{idx}].slot 必须为 0 到 4 的整数"
                        for bfield in ("occupied", "visual_occupied", "elite"):
                            if bfield in entry and entry[bfield] is not None:
                                if self._strict_bool(entry[bfield]) is None:
                                    return None, False, f"{ek}[{idx}].{bfield} 必须为布尔值或 0/1"
                        occ_raw = entry.get("occupied") if "occupied" in entry and entry["occupied"] is not None else entry.get("visual_occupied")
                        occ_flag = self._strict_bool(occ_raw) if occ_raw is not None else None
                        nm = str(entry.get("name") if entry.get("name") is not None else (entry.get("inspected_name") or "")).strip()
                        if nm.endswith("★"):
                            nm = nm[:-1].strip()
                        if occ_flag is False or not nm:
                            continue
                        if nm not in self._catalog.equipments:
                            return None, False, f"{ek}[{idx}] 包含未知装备：{nm}"
                    else:
                        return None, False, f"{ek}[{idx}] 元素类型非法"

        # 商店 6 卡校验
        if "shop" in payload and payload["shop"] is not None:
            raw_sh = payload["shop"]
            if not isinstance(raw_sh, (list, tuple)):
                return None, False, "shop 必须为数组"
            for idx, entry in enumerate(raw_sh):
                if not isinstance(entry, dict):
                    return None, False, f"shop[{idx}] 必须为对象"
                sl = self._strict_int(entry.get("slot"))
                if sl is None or not (0 <= sl < 6):
                    return None, False, f"shop[{idx}].slot 必须为 0 到 5 的整数"
                for ck in ("cost", "price", "synced_price", "ocr_price"):
                    if ck in entry and entry[ck] is not None:
                        cv = self._strict_int(entry[ck])
                        if cv is None or cv < 0:
                            return None, False, f"shop[{idx}].{ck} 必须为非负整数"
                if "bought" in entry and entry["bought"] is not None:
                    bought_v = self._strict_bool(entry["bought"])
                    if bought_v is None:
                        return None, False, f"shop[{idx}].bought 必须为布尔值或 0/1"
                    bought_b = bought_v
                else:
                    bought_b = False
                nm = str(entry.get("name") or entry.get("synced_name") or entry.get("ocr_name") or "").strip()
                kd = str(entry.get("kind") or entry.get("synced_kind") or entry.get("ocr_kind") or "auto").strip().lower()
                if not bought_b and nm:
                    if kd == "operator":
                        if nm not in self._catalog.operators:
                            return None, False, f"shop[{idx}] 包含未知干员：{nm}"
                    elif kd == "equipment":
                        if nm not in self._catalog.equipments:
                            return None, False, f"shop[{idx}] 包含未知装备：{nm}"
                    else:
                        if nm not in self._catalog.operators and nm not in self._catalog.equipments:
                            return None, False, f"shop[{idx}] 包含未知卡牌：{nm}"

        return payload, trigger_predict, None

    def _get_or_create_shadow_controller(self) -> StrongholdAgentController:
        if self._attached_controller is not None:
            return self._attached_controller
        if self._shadow_controller is None:
            self._shadow_controller = StrongholdAgentController(
                data_dir=self.data_dir,
                preview_path=self.debug_img,
                control_path=self.control_file,
                state_path=self.ai_state_file,
                override_path=self.override_file,
            )
        return self._shadow_controller

    _UNLOCK_FIELD_ALIASES: dict[str, str] = {
        "round_num": "round",
        "bench_slots": "bench",
        "equip_slots": "equip_bag",
        "covenant_layers": "layers",
        "upgrade_cost_synced": "upgrade_cost",
        "upgrade_cost_raw": "upgrade_cost",
        "remaining_deploy_eff": "remaining_deploy",
        "remaining_deploy_raw": "remaining_deploy",
    }

    @classmethod
    def _normalize_unlock_items(cls, raw_unlock: Any) -> list[str]:
        if isinstance(raw_unlock, str):
            raw_iter: list[Any] = [raw_unlock]
        elif isinstance(raw_unlock, (list, tuple, set, frozenset)):
            raw_iter = list(raw_unlock)
        else:
            return []
        out: list[str] = []
        seen: set[str] = set()
        for item_u in raw_iter:
            su = str(item_u).strip()
            if not su:
                continue
            canon_u = cls._UNLOCK_FIELD_ALIASES.get(su, su)
            if canon_u not in seen:
                seen.add(canon_u)
                out.append(canon_u)
        return out

    @classmethod
    def _canonicalize_unlock_patch(cls, patch: dict[str, Any]) -> None:
        raw_unlock = patch.get("unlock")
        if isinstance(raw_unlock, str):
            su = raw_unlock.strip()
            if su in cls._UNLOCK_FIELD_ALIASES:
                patch["unlock"] = cls._UNLOCK_FIELD_ALIASES[su]
        elif isinstance(raw_unlock, list):
            patch["unlock"] = [
                cls._UNLOCK_FIELD_ALIASES.get(str(x).strip(), str(x).strip())
                for x in raw_unlock
                if str(x).strip()
            ]

    @classmethod
    def _compute_effective_locked(cls, ctrl: StrongholdAgentController, patch: dict[str, Any]) -> set[str]:
        locked = set(getattr(ctrl, "_override_locked_fields", ()) or ())
        ref_brain = ctrl._active_brain or (next(iter(ctrl._brains.values())) if ctrl._brains else None)
        if ref_brain is not None:
            locked |= set(getattr(ref_brain, "_override_locked_fields", ()) or ())

        unlock_all = False
        unlock_items: set[str] = set()
        for clr_key in ("clear_override", "unlock"):
            clr_val = patch.get(clr_key)
            if isinstance(clr_val, bool):
                if clr_val:
                    unlock_all = True
            elif isinstance(clr_val, str) and clr_val.strip():
                su = clr_val.strip()
                unlock_items.add(su)
                unlock_items.add(cls._UNLOCK_FIELD_ALIASES.get(su, su))
            elif isinstance(clr_val, (list, tuple, set, frozenset)):
                for item_u in clr_val:
                    su = str(item_u).strip()
                    if su:
                        unlock_items.add(su)
                        unlock_items.add(cls._UNLOCK_FIELD_ALIASES.get(su, su))
        if unlock_all:
            locked.clear()
        elif unlock_items:
            locked.difference_update(unlock_items)
        return locked

    def _sync_brain_from_ctrl_state(
        self,
        ctrl: StrongholdAgentController,
        brain: Any,
        *,
        locked_fields: set[str] | frozenset[str],
        disk_deploy_cap: int | None = None,
        include_board: bool = True,
        include_bench: bool = True,
        include_equip: bool = True,
        include_shop: bool = True,
        include_layers: bool = True,
    ) -> None:
        """将控制器当前基线状态同步进指定 brain.env，且不额外加锁未锁定字段。"""
        sync_payload: dict[str, Any] = {}
        if "map_id" not in locked_fields and ctrl.match_map_id and ctrl.match_map_id in self._catalog.maps:
            sync_payload["map_id"] = str(ctrl.match_map_id)
        if "strategy_id" not in locked_fields and ctrl.match_strategy_id is not None:
            sync_payload["strategy_id"] = str(ctrl.match_strategy_id)
        if "avoid_covenants" not in locked_fields:
            sync_payload["avoid_covenants"] = sorted(ctrl.avoid_covenants)
        if "banned_core" not in locked_fields:
            sync_payload["banned_core"] = sorted(ctrl.match_banned_core)
        if "banned_add" not in locked_fields:
            sync_payload["banned_add"] = sorted(ctrl.match_banned_add)
        if include_layers and "layers" not in locked_fields:
            sync_payload["layers"] = dict(ctrl.match_layers)
            sync_payload["layers_replace"] = True

        st = ctrl._last_live_state
        if st is not None:
            if "round" not in locked_fields and st.round_num is not None:
                sync_payload["round"] = int(st.round_num)
            if "money" not in locked_fields and st.money is not None:
                sync_payload["money"] = int(st.money)
            if "level" not in locked_fields and st.level is not None:
                sync_payload["level"] = int(st.level)
            if "hp" not in locked_fields and getattr(st, "hp", None) is not None:
                sync_payload["hp"] = int(st.hp)
            if "upgrade_cost" not in locked_fields and getattr(st, "upgrade_cost", None) is not None:
                sync_payload["upgrade_cost"] = int(st.upgrade_cost)
            if "refresh_cost" not in locked_fields and getattr(st, "refresh_cost", None) is not None:
                sync_payload["refresh_cost"] = int(st.refresh_cost)
            if "free_refreshes" not in locked_fields and getattr(st, "free_refreshes", None) is not None:
                sync_payload["free_refreshes"] = int(st.free_refreshes)
            if "frozen" not in locked_fields and getattr(st, "frozen", None) is not None:
                sync_payload["frozen"] = bool(st.frozen)
            if include_shop and "shop" not in locked_fields:
                shop_cards = getattr(st, "shop_cards", None) or {}
                sync_payload["shop"] = [
                    {
                        "slot": int(s),
                        "name": str(rd.name),
                        "kind": str(rd.kind or "operator"),
                        "cost": rd.price,
                        "bought": bool(rd.bought),
                    }
                    for s, rd in sorted(shop_cards.items())
                    if rd is not None and not rd.bought and rd.name
                ]
                sync_payload["shop_replace"] = True

        if "deploy_cap" not in locked_fields and disk_deploy_cap is not None:
            sync_payload["deploy_cap"] = int(disk_deploy_cap)

        if include_board and "board" not in locked_fields:
            board_list: list[dict[str, Any]] = []
            for (col_i, row_i), nm in sorted(ctrl.board_unit_records.items()):
                if not nm:
                    continue
                meta = ctrl.board_unit_meta.get((col_i, row_i)) or {}
                eq_src = meta.get("equip_items") or meta.get("equips") or []
                board_list.append(
                    {
                        "col": int(col_i),
                        "row": int(row_i),
                        "name": str(nm),
                        "elite": bool(meta.get("elite", False)),
                        "facing": str(meta.get("facing") or "right"),
                        "equips": list(eq_src),
                    }
                )
            sync_payload["board"] = board_list

        if include_bench and "bench" not in locked_fields:
            bench_list: list[dict[str, Any]] = []
            for bs, bn in ctrl.live_bench_slots:
                if not bn:
                    continue
                bmeta = ctrl.live_bench_meta.get(int(bs)) or {}
                beq_src = bmeta.get("equip_items") or bmeta.get("equips") or []
                bench_list.append(
                    {
                        "slot": int(bs),
                        "name": str(bn),
                        "elite": bool(bmeta.get("elite", False)),
                        "equips": list(beq_src),
                    }
                )
            sync_payload["bench"] = bench_list

        if include_equip and "equip_bag" not in locked_fields:
            sync_payload["equip_bag"] = [
                {
                    "slot": int(eq_s),
                    "name": str(rd.name),
                    "elite": bool(rd.elite == 1),
                    "role": str(rd.equip_role or "any"),
                }
                for eq_s, rd in sorted(ctrl._inspected_equip_cache.items())
                if rd is not None and rd.name and rd.kind != "operator"
            ]

        if not sync_payload:
            return

        prev_locks = set(getattr(brain, "_override_locked_fields", ()) or ())
        prev_ovr_rnd = getattr(brain, "_override_round", None)
        prev_ocr_rnd = getattr(brain, "_override_ocr_round", None)
        if "round" in sync_payload and "round" not in locked_fields and (
            prev_ocr_rnd is not None or "round" in prev_locks or getattr(ctrl, "_override_ocr_round", None) is not None
        ):
            prev_ocr_rnd = int(sync_payload["round"])
        brain.apply_memory_override(sync_payload)
        brain._override_locked_fields = prev_locks
        brain._override_round = prev_ovr_rnd
        brain._override_ocr_round = prev_ocr_rnd

    def _hydrate_shadow_from_disk_if_newer(
        self,
        ctrl: StrongholdAgentController,
        *,
        effective_locked: set[str] | frozenset[str] | None = None,
    ) -> None:
        """若磁盘 ai_memory_state.json 由外部更新过，先同步基线未锁定记忆再叠加本次局部 patch。"""
        if not self.ai_state_file.is_file():
            return
        try:
            st_stat = self.ai_state_file.stat()
            st_ns = int(st_stat.st_mtime_ns)
            st_sz = int(st_stat.st_size)
        except OSError:
            return
        if st_ns == self._shadow_last_written_mtime_ns and st_sz == self._shadow_last_written_size:
            return
        try:
            disk = json.loads(self.ai_state_file.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(disk, dict):
            return

        locked = set(ctrl._override_locked_fields) if effective_locked is None else set(effective_locked)
        match_d = disk.get("match") if isinstance(disk.get("match"), dict) else {}
        ocr_d = disk.get("ocr") if isinstance(disk.get("ocr"), dict) else {}
        shadow_d = disk.get("shadow") if isinstance(disk.get("shadow"), dict) else {}
        core_set = set(self._catalog.core_covenants)
        add_set = set(self._catalog.additional_covenants)

        if "map_id" not in locked and match_d.get("map_id") in self._catalog.maps:
            ctrl.match_map_id = str(match_d["map_id"])
        if "strategy_id" not in locked and "strategy_id" in match_d:
            sid = str(match_d.get("strategy_id") or "").strip()
            if sid == "":
                ctrl.match_strategy_id = None
            elif sid in STRAT_META or sid in EXTRA_ACTIVE_STRATEGIES:
                ctrl.match_strategy_id = sid
        if "avoid_covenants" not in locked and isinstance(match_d.get("avoid_covenants"), (list, tuple, set)):
            ctrl.avoid_covenants = {str(c).strip() for c in match_d["avoid_covenants"] if str(c).strip() in core_set}
        if "banned_core" not in locked and isinstance(match_d.get("banned_core"), (list, tuple, set)):
            ctrl.match_banned_core = {str(c).strip() for c in match_d["banned_core"] if str(c).strip() in core_set}
        if "banned_add" not in locked and isinstance(match_d.get("banned_add"), (list, tuple, set)):
            ctrl.match_banned_add = {str(c).strip() for c in match_d["banned_add"] if str(c).strip() in add_set}

        layers_raw = match_d.get("layers") if isinstance(match_d.get("layers"), dict) else (
            ocr_d.get("covenant_layers") if isinstance(ocr_d.get("covenant_layers"), dict) else None
        )
        has_disk_layers = isinstance(layers_raw, dict)
        if "layers" not in locked and isinstance(layers_raw, dict):
            new_layers: dict[str, int] = {}
            for k, v in layers_raw.items():
                cks = str(k).strip()
                cvi = self._strict_int(v)
                if cks in self._catalog.cov_index and cvi is not None and cvi > 0:
                    new_layers[cks] = int(cvi)
            ctrl.match_layers = new_layers

        raw_board = disk.get("board")
        board_cells = (
            raw_board.get("cells")
            if isinstance(raw_board, dict)
            else (raw_board if isinstance(raw_board, list) else None)
        )
        has_disk_board = isinstance(board_cells, list)
        if "board" not in locked and isinstance(board_cells, list):
            ctrl.occupied_board_cells.clear()
            ctrl.board_unit_records.clear()
            ctrl.board_unit_meta.clear()
            ctrl._inspected_board_sig.clear()
            for c in board_cells:
                if not isinstance(c, dict):
                    continue
                nm = str(c.get("name") if c.get("name") is not None else (c.get("live_unit") or "")).strip()
                if not (c.get("live_occupied") or c.get("occupied") or nm):
                    continue
                col_i = self._strict_int(c.get("col"))
                row_i = self._strict_int(c.get("row"))
                if col_i is not None and row_i is not None and 0 <= col_i < 7 and 0 <= row_i < 4:
                    ctrl.occupied_board_cells.add((col_i, row_i))
                    if nm:
                        ctrl.board_unit_records[(col_i, row_i)] = nm
                        ctrl._set_board_unit_meta(
                            (col_i, row_i),
                            nm,
                            elite=c.get("elite"),
                            facing=str(c.get("facing") or "right"),
                            equips=[str(x).strip() for x in (c.get("equips") or []) if str(x).strip()][:2],
                            source=str(c.get("source") or "disk"),
                            confidence=float(c["confidence"]) if c.get("confidence") is not None else None,
                            uncertain=bool(c["uncertain"]) if "uncertain" in c else None,
                            inspect_status=str(c["inspect_status"]) if c.get("inspect_status") else None,
                        )
                    elif c.get("inspect_status") or "uncertain" in c:
                        ctrl._set_board_unit_meta(
                            (col_i, row_i),
                            "",
                            source=str(c.get("source") or "occupied"),
                            confidence=float(c["confidence"]) if c.get("confidence") is not None else 0.0,
                            uncertain=bool(c.get("uncertain", True)),
                            inspect_status=str(c.get("inspect_status") or "uninspected"),
                        )
            ctrl._rebuild_unit_equipped_items()

        raw_bench = disk.get("bench_slots") if "bench_slots" in disk else disk.get("bench")
        has_disk_bench = isinstance(raw_bench, list)
        if "bench" not in locked and isinstance(raw_bench, list):
            from agent.vision import BenchSlotReading

            ctrl.live_bench_slots.clear()
            ctrl.live_bench_meta.clear()
            ctrl._last_detected_bench_occ.clear()
            ctrl._last_bench_readings.clear()
            seen_bench: set[int] = set()
            for idx_b, entry in enumerate(raw_bench):
                if not isinstance(entry, dict):
                    continue
                slot_i = self._strict_int(entry.get("slot"))
                if slot_i is None:
                    slot_i = idx_b
                if not (0 <= slot_i < 10) or slot_i in seen_bench:
                    continue
                seen_bench.add(slot_i)
                nm = str(entry.get("name") if entry.get("name") is not None else (entry.get("tracked_name") or "")).strip()
                vis_occ = bool(entry.get("visual_occupied", entry.get("occupied", bool(nm))))
                occ = bool(nm or vis_occ)
                el_raw = entry.get("elite")
                el_b = bool(el_raw) if el_raw is not None else False
                conf_f = float(entry["confidence"]) if entry.get("confidence") is not None else (1.0 if nm else 0.0)
                st_s = str(entry.get("inspect_status") or ("uninspected" if (vis_occ and not nm) else "none"))
                unc_b = bool(entry.get("uncertain", st_s in ("uninspected", "failed") or (vis_occ and not nm)))
                norm_r = list(entry.get("norm_rect") or []) or None
                if vis_occ:
                    ctrl._last_detected_bench_occ.append(slot_i)
                if nm:
                    ctrl.live_bench_slots.append((slot_i, nm))
                    ctrl.live_bench_meta[slot_i] = {
                        "name": nm,
                        "elite": el_b,
                        "equips": [str(x).strip() for x in (entry.get("equips") or []) if str(x).strip()][:2],
                        "confidence": conf_f,
                        "uncertain": unc_b,
                        "inspect_status": st_s,
                        "source": "disk",
                    }
                elif st_s in ("uninspected", "failed") or "uncertain" in entry:
                    ctrl.live_bench_meta[slot_i] = {
                        "name": "",
                        "elite": el_b,
                        "confidence": conf_f,
                        "uncertain": unc_b,
                        "inspect_status": st_s,
                        "source": "disk",
                    }
                ctrl._last_bench_readings.append(
                    BenchSlotReading(
                        slot=slot_i,
                        occupied=occ,
                        name=nm,
                        elite=(1 if el_b else 0) if occ else None,
                        confidence=conf_f,
                        uncertain=unc_b,
                        inspect_status=st_s,
                        norm_rect=norm_r,
                    )
                )

        raw_equip = disk.get("equip_slots") if "equip_slots" in disk else disk.get("equip_bag")
        has_disk_equip = isinstance(raw_equip, list)
        if "equip_bag" not in locked and isinstance(raw_equip, list):
            from agent.vision import DetailPanelReading, EquipSlotReading

            ctrl._inspected_equip_cache.clear()
            ctrl._last_detected_equip_occ.clear()
            ctrl._equip_inspect_status.clear()
            ctrl._last_equip_readings.clear()
            shadow_eq_elites: dict[str, list[bool]] = {}
            if isinstance(shadow_d.get("equip_bag"), list):
                for se in shadow_d["equip_bag"]:
                    if isinstance(se, dict) and se.get("name"):
                        shadow_eq_elites.setdefault(str(se["name"]).strip(), []).append(bool(se.get("elite", False)))

            seen_equip: set[int] = set()
            for idx_e, entry in enumerate(raw_equip):
                if isinstance(entry, str):
                    slot_i = idx_e
                    nm = entry.strip()
                    eq_elite = nm.endswith("★")
                    if eq_elite:
                        nm = nm[:-1].strip()
                    if not (0 <= slot_i < 5) or slot_i in seen_equip or not nm:
                        continue
                    seen_equip.add(slot_i)
                    ctrl._last_detected_equip_occ.append(slot_i)
                    ctrl._inspected_equip_cache[slot_i] = DetailPanelReading(
                        name=nm,
                        kind="equipment",
                        confidence=1.0,
                        equip_role="any",
                        elite=(1 if eq_elite else 0),
                    )
                    ctrl._equip_inspect_status[slot_i] = "confirmed"
                    ctrl._last_equip_readings.append(
                        EquipSlotReading(
                            slot=slot_i,
                            occupied=True,
                            occluded=False,
                            name=nm,
                            kind="equipment",
                            equip_role="any",
                            confidence=1.0,
                            uncertain=False,
                            inspect_status="confirmed",
                        )
                    )
                    continue
                if not isinstance(entry, dict):
                    continue
                slot_i = self._strict_int(entry.get("slot"))
                if slot_i is None:
                    slot_i = idx_e
                if not (0 <= slot_i < 5) or slot_i in seen_equip:
                    continue
                seen_equip.add(slot_i)
                nm = str(entry.get("name") if entry.get("name") is not None else (entry.get("inspected_name") or "")).strip()
                eq_elite = bool(entry["elite"]) if "elite" in entry else False
                if nm.endswith("★"):
                    nm = nm[:-1].strip()
                    eq_elite = True
                elif "elite" not in entry and nm in shadow_eq_elites and shadow_eq_elites[nm]:
                    eq_elite = shadow_eq_elites[nm].pop(0)
                vis_occ = bool(entry.get("visual_occupied", entry.get("occupied", bool(nm))))
                occluded = bool(entry.get("occluded", False))
                occ = bool(vis_occ or nm)
                role_s = str(entry.get("equip_role") or entry.get("role") or "any")
                conf_f = float(entry["confidence"]) if entry.get("confidence") is not None else (1.0 if nm else 0.0)
                st_s = str(
                    entry.get("inspect_status")
                    or ("confirmed" if nm else ("uninspected" if (vis_occ or occluded) else "none"))
                )
                unc_b = bool(
                    entry.get("uncertain", st_s in ("uninspected", "failed") or (vis_occ and not nm) or occluded)
                )
                norm_r = list(entry.get("norm_rect") or []) or None
                if vis_occ:
                    ctrl._last_detected_equip_occ.append(slot_i)
                if nm:
                    ctrl._inspected_equip_cache[slot_i] = DetailPanelReading(
                        name=nm,
                        kind="equipment",
                        confidence=conf_f,
                        equip_role=role_s,
                        elite=(1 if eq_elite else 0),
                    )
                if st_s in ("confirmed", "failed", "uninspected"):
                    ctrl._equip_inspect_status[slot_i] = st_s
                ctrl._last_equip_readings.append(
                    EquipSlotReading(
                        slot=slot_i,
                        occupied=occ,
                        occluded=occluded,
                        name=nm,
                        kind="equipment",
                        equip_role=role_s,
                        confidence=conf_f,
                        uncertain=unc_b,
                        inspect_status=st_s,
                        norm_rect=norm_r,
                    )
                )

        raw_shop = disk.get("shop") if isinstance(disk.get("shop"), list) else None
        has_disk_shop = raw_shop is not None
        if ocr_d or (has_disk_shop and "shop" not in locked):
            from agent.vision import LiveScreenState, ShopSlotReading

            if ctrl._last_live_state is None:
                ctrl._last_live_state = LiveScreenState(
                    width=int(ocr_d.get("width") or 1280),
                    height=int(ocr_d.get("height") or 720),
                    is_rest_phase=bool(ocr_d.get("is_rest_phase", True)),
                    shop_expanded=bool(ocr_d.get("shop_expanded", True)),
                )
            st = ctrl._last_live_state
            if ocr_d:
                if ocr_d.get("width"):
                    st.width = int(ocr_d["width"])
                if ocr_d.get("height"):
                    st.height = int(ocr_d["height"])
                if "is_rest_phase" in ocr_d:
                    st.is_rest_phase = bool(ocr_d["is_rest_phase"])
                if "ready" in ocr_d or "is_ready" in ocr_d:
                    st.is_ready = bool(ocr_d.get("ready", ocr_d.get("is_ready", False)))
                if "shop_expanded" in ocr_d:
                    st.shop_expanded = bool(ocr_d["shop_expanded"])
                if "in_promo_pick" in ocr_d:
                    st.in_promo_pick = bool(ocr_d["in_promo_pick"])
                if "is_question_round" in ocr_d:
                    st.is_question_round = bool(ocr_d["is_question_round"])
                if "hand_full" in ocr_d:
                    st.hand_full = bool(ocr_d["hand_full"])
                if "upgrade_pending" in ocr_d:
                    st.upgrade_pending = bool(ocr_d["upgrade_pending"])
                if "raw_banner" in ocr_d:
                    st.raw_banner = str(ocr_d.get("raw_banner") or "")
                if "raw_ready" in ocr_d:
                    st.raw_ready = str(ocr_d.get("raw_ready") or "")
                if disk.get("phase"):
                    ctrl._last_phase_tag = str(disk["phase"])
                elif ocr_d.get("phase"):
                    ctrl._last_phase_tag = str(ocr_d["phase"])
                if "layers" not in locked:
                    st.covenant_layers = dict(ctrl.match_layers)

                if "round" not in locked and ("round" in ocr_d or "round_num" in ocr_d):
                    raw_r = ocr_d.get("round") if "round" in ocr_d else ocr_d.get("round_num")
                    rv = self._strict_int(raw_r)
                    if rv is not None:
                        rv = max(1, min(15, rv))
                        st.round_num = rv
                        ctrl._last_turn_round = rv
                        ctrl._last_observed_ocr_round = rv
                        ctrl._last_posture = ctrl._posture_for_round(rv)
                        if ctrl._override_ocr_round is not None:
                            ctrl._override_ocr_round = rv
                    else:
                        st.round_num = None
                if "money" not in locked and "money" in ocr_d:
                    mv = self._strict_int(ocr_d.get("money"))
                    st.money = max(0, mv) if mv is not None else None
                if "level" not in locked and "level" in ocr_d:
                    lv = self._strict_int(ocr_d.get("level"))
                    st.level = max(1, min(6, lv)) if lv is not None else None
                if "hp" not in locked and "hp" in ocr_d:
                    hv = self._strict_int(ocr_d.get("hp"))
                    st.hp = max(0, hv) if hv is not None else None
                if "upgrade_cost" not in locked and any(
                    k in ocr_d for k in ("upgrade_cost", "upgrade_cost_raw", "upgrade_cost_synced")
                ):
                    raw_u = ocr_d.get("upgrade_cost")
                    if raw_u is None:
                        raw_u = ocr_d.get("upgrade_cost_raw")
                    if raw_u is None:
                        raw_u = ocr_d.get("upgrade_cost_synced")
                    uv = self._strict_int(raw_u)
                    st.upgrade_cost = max(0, uv) if uv is not None else None
                if "refresh_cost" not in locked and "refresh_cost" in ocr_d:
                    rcv = self._strict_int(ocr_d.get("refresh_cost"))
                    st.refresh_cost = max(0, rcv) if rcv is not None else None
                if "free_refreshes" not in locked and "free_refreshes" in ocr_d:
                    frv = self._strict_int(ocr_d.get("free_refreshes"))
                    st.free_refreshes = max(0, frv) if frv is not None else 0
                if "frozen" not in locked and "frozen" in ocr_d:
                    st.frozen = bool(ocr_d["frozen"]) if ocr_d["frozen"] is not None else None
                if "deploy_cap" not in locked:
                    ctrl._last_rem_deploy_corrected = None
                    if "remaining_deploy" in ocr_d:
                        rdv = self._strict_int(ocr_d.get("remaining_deploy"))
                        st.remaining_deploy = max(0, rdv) if rdv is not None else None

            if "shop" not in locked and raw_shop is not None:
                new_cards: dict[int, ShopSlotReading] = {}
                new_vis: dict[int, dict[str, Any]] = {}
                new_unc: list[int] = []
                ctrl._shop_inspect_cache.clear()
                ctrl._shop_inspect_status.clear()
                ctrl._inspected_shop_sig = None
                for entry in raw_shop:
                    if not isinstance(entry, dict):
                        continue
                    s_i = self._strict_int(entry.get("slot"))
                    if s_i is None or not (0 <= s_i < 6):
                        continue
                    nm = str(entry.get("name") or entry.get("ocr_name") or entry.get("synced_name") or "").strip()
                    kd = str(entry.get("kind") or entry.get("ocr_kind") or entry.get("synced_kind") or "operator").strip().lower()
                    unc_b = bool(entry.get("uncertain", False))
                    bought_b = bool(entry.get("bought", False)) or (not nm and not unc_b)
                    raw_p = (
                        entry.get("cost")
                        if entry.get("cost") is not None
                        else (entry.get("ocr_price") if entry.get("ocr_price") is not None else entry.get("synced_price"))
                    )
                    p_i = self._strict_int(raw_p)
                    conf_f = float(entry["confidence"]) if entry.get("confidence") is not None else (0.0 if bought_b else 1.0)
                    st_s = str(entry.get("inspect_status") or ("uninspected" if unc_b else "none"))
                    norm_r = list(entry.get("norm_rect") or []) or None
                    if unc_b and not bought_b:
                        new_unc.append(s_i)
                    if st_s in ("confirmed", "failed", "uninspected"):
                        ctrl._shop_inspect_status[s_i] = st_s
                    if not bought_b and nm:
                        new_cards[s_i] = ShopSlotReading(
                            slot=s_i,
                            name=nm,
                            kind=kd or "operator",
                            bought=False,
                            price=p_i,
                            confidence=conf_f,
                            norm_rect=norm_r,
                            uncertain=unc_b,
                            inspect_status=st_s,
                        )
                    if unc_b or st_s in ("uninspected", "failed"):
                        new_vis[s_i] = {
                            "slot": s_i,
                            "name": nm,
                            "kind": kd,
                            "confidence": conf_f,
                            "uncertain": unc_b,
                            "inspect_status": st_s,
                            "norm_rect": norm_r or [],
                        }
                st.shop_cards = new_cards
                st.shop_slot_visuals = new_vis
                st.uncertain_shop_slots = sorted(new_unc)

        disk_deploy_cap = self._strict_int(shadow_d.get("deploy_cap")) if "deploy_cap" not in locked else None
        brains_to_sync: list[Any] = []
        if ctrl._active_brain is not None:
            brains_to_sync.append(ctrl._active_brain)
        for br in ctrl._brains.values():
            if br not in brains_to_sync:
                brains_to_sync.append(br)
        for br in brains_to_sync:
            self._sync_brain_from_ctrl_state(
                ctrl,
                br,
                locked_fields=locked,
                disk_deploy_cap=disk_deploy_cap,
                include_board=has_disk_board,
                include_bench=has_disk_bench,
                include_equip=has_disk_equip,
                include_shop=has_disk_shop,
                include_layers=has_disk_layers,
            )

    _OVERRIDE_GROUP_LOCATIONS: dict[str, tuple[tuple[str, str], ...]] = {
        "map_id": (("top", "map_id"), ("match", "map_id")),
        "strategy_id": (("top", "strategy_id"), ("match", "strategy_id"), ("shadow", "strategy_id")),
        "avoid_covenants": (("top", "avoid_covenants"), ("match", "avoid_covenants")),
        "banned_core": (("top", "banned_core"), ("match", "banned_core")),
        "banned_add": (("top", "banned_add"), ("match", "banned_add")),
        "layers": (
            ("top", "layers"),
            ("top", "covenant_layers"),
            ("match", "layers"),
            ("match", "covenant_layers"),
            ("ocr", "covenant_layers"),
            ("ocr", "layers"),
            ("shadow", "layers"),
            ("shadow", "covenant_layers"),
        ),
        "round": (
            ("top", "round"),
            ("top", "round_num"),
            ("ocr", "round"),
            ("ocr", "round_num"),
            ("shadow", "round"),
            ("shadow", "round_num"),
        ),
        "money": (("top", "money"), ("ocr", "money"), ("shadow", "money")),
        "level": (("top", "level"), ("ocr", "level"), ("shadow", "level")),
        "hp": (("top", "hp"), ("ocr", "hp"), ("shadow", "hp")),
        "upgrade_cost": (
            ("top", "upgrade_cost"),
            ("top", "upgrade_cost_synced"),
            ("top", "upgrade_cost_raw"),
            ("ocr", "upgrade_cost"),
            ("ocr", "upgrade_cost_synced"),
            ("ocr", "upgrade_cost_raw"),
            ("shadow", "upgrade_cost"),
            ("shadow", "upgrade_cost_synced"),
            ("shadow", "upgrade_cost_raw"),
        ),
        "refresh_cost": (("top", "refresh_cost"), ("ocr", "refresh_cost"), ("shadow", "refresh_cost")),
        "free_refreshes": (("top", "free_refreshes"), ("ocr", "free_refreshes"), ("shadow", "free_refreshes")),
        "frozen": (("top", "frozen"), ("ocr", "frozen"), ("shadow", "frozen")),
        "deploy_cap": (("top", "deploy_cap"), ("ocr", "deploy_cap"), ("shadow", "deploy_cap")),
        "remaining_deploy": (
            ("top", "remaining_deploy"),
            ("top", "remaining_deploy_eff"),
            ("top", "remaining_deploy_raw"),
            ("ocr", "remaining_deploy"),
            ("ocr", "remaining_deploy_eff"),
            ("ocr", "remaining_deploy_raw"),
        ),
        "board": (("top", "board"),),
        "bench": (("top", "bench"), ("top", "bench_slots")),
        "equip_bag": (("top", "equip_bag"), ("top", "equip_slots")),
        "shop": (("top", "shop"),),
    }

    @classmethod
    def _collect_patch_semantic_groups(cls, patch: dict[str, Any]) -> set[str]:
        touched: set[str] = set()
        for grp, locs in cls._OVERRIDE_GROUP_LOCATIONS.items():
            for sec, key in locs:
                if sec == "top":
                    if key in patch and (patch[key] is not None or grp == "avoid_covenants"):
                        touched.add(grp)
                        break
                else:
                    sub = patch.get(sec)
                    if isinstance(sub, dict) and key in sub and (sub[key] is not None or grp == "avoid_covenants"):
                        touched.add(grp)
                        break
        return touched

    def _write_memory_override_atomic(self, patch: dict[str, Any]) -> None:
        self.override_file.parent.mkdir(parents=True, exist_ok=True)
        to_write: dict[str, Any] = {}
        raw_unlock = patch.get("unlock")
        unlock_all = isinstance(raw_unlock, bool) and raw_unlock
        if not patch.get("clear_override") and not unlock_all and self.override_file.is_file():
            try:
                existing = json.loads(self.override_file.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    to_write.update(existing)
            except Exception:
                pass

        touched_groups = self._collect_patch_semantic_groups(patch)
        clear_groups = set(touched_groups)
        for u_item in self._normalize_unlock_items(raw_unlock):
            clear_groups.add(u_item)

        for grp in clear_groups:
            for sec, key in self._OVERRIDE_GROUP_LOCATIONS.get(grp, ()):
                if sec == "top":
                    to_write.pop(key, None)
                else:
                    sub = to_write.get(sec)
                    if isinstance(sub, dict):
                        sub.pop(key, None)

        if "layers" in clear_groups:
            new_lr_top = patch.get("layers_replace")
            new_lr_match = patch["match"].get("layers_replace") if isinstance(patch.get("match"), dict) else None
            top_enable = new_lr_top is True or (isinstance(new_lr_top, int) and not isinstance(new_lr_top, bool) and new_lr_top == 1)
            match_enable = new_lr_match is True or (isinstance(new_lr_match, int) and not isinstance(new_lr_match, bool) and new_lr_match == 1)
            if not top_enable:
                to_write.pop("layers_replace", None)
            if not match_enable and isinstance(to_write.get("match"), dict):
                to_write["match"].pop("layers_replace", None)
            if new_lr_top is False or new_lr_match is False:
                to_write.pop("layers_replace", None)
                if isinstance(to_write.get("match"), dict):
                    to_write["match"].pop("layers_replace", None)
        if "shop" in clear_groups:
            new_sr = patch.get("shop_replace")
            sr_enable = new_sr is True or (isinstance(new_sr, int) and not isinstance(new_sr, bool) and new_sr == 1)
            if not sr_enable:
                to_write.pop("shop_replace", None)

        prev_unlock = to_write.get("unlock")
        prev_unlock_all = isinstance(prev_unlock, bool) and prev_unlock

        # 若新补丁重新写入了此前被 unlock 标记过的字段，同步从残留 unlock 中剔除
        if touched_groups and "unlock" in to_write and "unlock" not in patch:
            if not prev_unlock_all:
                rem_u = [
                    u for u in self._normalize_unlock_items(prev_unlock)
                    if u not in touched_groups
                ]
                if rem_u:
                    to_write["unlock"] = rem_u
                else:
                    to_write.pop("unlock", None)

        for k, v in patch.items():
            if k == "unlock":
                if v is None:
                    continue
                if unlock_all or prev_unlock_all:
                    to_write["unlock"] = True
                    continue
                if isinstance(v, bool):
                    continue
                merged_u: list[str] = []
                seen_u: set[str] = set()
                for item_u in self._normalize_unlock_items(prev_unlock) + self._normalize_unlock_items(v):
                    if item_u in touched_groups or item_u in seen_u:
                        continue
                    seen_u.add(item_u)
                    merged_u.append(item_u)
                if merged_u:
                    to_write["unlock"] = merged_u
                else:
                    to_write.pop("unlock", None)
                continue

            if k in ("ocr", "match", "shadow"):
                if not isinstance(v, dict):
                    continue
                base_sub = dict(to_write[k]) if isinstance(to_write.get(k), dict) else {}
                for sub_k, sub_v in v.items():
                    if sub_v is None and sub_k != "avoid_covenants":
                        continue
                    base_sub[sub_k] = sub_v
                if base_sub:
                    to_write[k] = base_sub
                else:
                    to_write.pop(k, None)
                continue

            if v is None and k != "avoid_covenants":
                continue
            to_write[k] = v

        for sec in ("ocr", "match", "shadow"):
            if sec in to_write and isinstance(to_write[sec], dict) and not to_write[sec]:
                to_write.pop(sec, None)

        tmp = self.override_file.with_name(
            f"{self.override_file.stem}.tmp.{os.getpid()}.{threading.get_ident()}.json"
        )
        try:
            tmp.write_text(json.dumps(to_write, ensure_ascii=False, indent=2), encoding="utf-8")
            for attempt in range(3):
                try:
                    os.replace(str(tmp), str(self.override_file))
                    break
                except PermissionError:
                    if attempt < 2:
                        time.sleep(0.02)
                    else:
                        raise
        finally:
            if tmp.is_file():
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass

    def _resolve_predict_brain(self, ctrl: StrongholdAgentController) -> Any:
        ctrl._preset_path = self.presets_file
        cfg_brain = str(self._current_cfg.get("brain") or "onnx").strip()
        if cfg_brain == "teacher":
            cfg_brain = "rule"
        if cfg_brain == "rule":
            focus = str(self._current_cfg.get("focus_faction") or "").strip() or None
            return ctrl._get_brain("rule", f"rule:{focus or 'auto'}", focus_faction=focus)

        selected: Path | None = None
        cfg_mp = str(self._current_cfg.get("model_path") or "").strip()
        if cfg_mp and cfg_mp != "auto":
            resolved_rel = self._resolve_allowed_model_rel(cfg_mp)
            if resolved_rel in self._VIRTUAL_PIVOT_LABELS:
                return ctrl._get_brain("onnx", resolved_rel)
            if resolved_rel:
                selected = self.root_dir / resolved_rel
        if selected is None and self.model_path.is_file() and self.model_path.name != "best.onnx":
            selected = self.model_path
        if selected is None:
            avail = [m for m in self.list_available_models() if m.get("exists") and int(m.get("obs_dim") or 0) > 0]
            v7_avail = [m for m in avail if int(m.get("obs_dim") or 0) in (2119, 1227)]
            if v7_avail:
                selected = self.root_dir / str(v7_avail[0]["id"])
            elif avail:
                selected = self.root_dir / str(avail[0]["id"])
            elif self.model_path.is_file():
                selected = self.model_path

        if selected is not None and selected.is_file():
            brain = ctrl._get_brain("onnx", str(selected))
            if getattr(brain, "session", None) is not None:
                return brain
        return ctrl._get_brain("rule", "rule:auto")

    def apply_ai_memory_patch(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        patch, trigger_predict, err = self._validate_ai_memory_payload(raw_payload)
        if err is not None or patch is None:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": err or "参数校验失败"}

        with self._lock:
            self._canonicalize_unlock_patch(patch)
            ctrl = self._get_or_create_shadow_controller()
            effective_locked = self._compute_effective_locked(ctrl, patch)
            if self._attached_controller is None:
                self._hydrate_shadow_from_disk_if_newer(ctrl, effective_locked=effective_locked)
            self._write_memory_override_atomic(patch)

            brain = None
            if trigger_predict:
                prev_brain = getattr(ctrl, "_active_brain", None) or (
                    next(iter(ctrl._brains.values()), None) if getattr(ctrl, "_brains", None) else None
                )
                before_brain_ids = {id(b) for b in ctrl._brains.values()}
                if ctrl._active_brain is not None:
                    before_brain_ids.add(id(ctrl._active_brain))
                prev_pending = (
                    dict(ctrl._pending_brain_override)
                    if isinstance(getattr(ctrl, "_pending_brain_override", None), dict)
                    else {}
                )
                brain = self._resolve_predict_brain(ctrl)
                ctrl._active_brain = brain
                if id(brain) not in before_brain_ids:
                    disk_deploy_cap = None
                    disk_has_board = False
                    disk_has_bench = False
                    disk_has_equip = False
                    disk_has_shop = False
                    disk_has_layers = False
                    if self.ai_state_file.is_file():
                        try:
                            d_obj = json.loads(self.ai_state_file.read_text(encoding="utf-8"))
                            if isinstance(d_obj, dict):
                                if "deploy_cap" not in effective_locked and isinstance(d_obj.get("shadow"), dict):
                                    disk_deploy_cap = self._strict_int(d_obj["shadow"].get("deploy_cap"))
                                disk_has_board = isinstance(d_obj.get("board"), (dict, list))
                                disk_has_bench = isinstance(d_obj.get("bench_slots", d_obj.get("bench")), list)
                                disk_has_equip = isinstance(d_obj.get("equip_slots", d_obj.get("equip_bag")), list)
                                disk_has_shop = isinstance(d_obj.get("shop"), list)
                                disk_has_layers = isinstance((d_obj.get("match") or {}).get("layers"), dict) if isinstance(d_obj.get("match"), dict) else False
                        except Exception:
                            pass
                    if "deploy_cap" in effective_locked:
                        pending_cap = self._strict_int(prev_pending.get("deploy_cap"))
                        if pending_cap is None and isinstance(ctrl._pending_brain_override, dict):
                            pending_cap = self._strict_int(ctrl._pending_brain_override.get("deploy_cap"))
                        if pending_cap is not None:
                            disk_deploy_cap = pending_cap
                        elif prev_brain is not None:
                            disk_deploy_cap = int(prev_brain.env.deploy_cap)
                    self._sync_brain_from_ctrl_state(
                        ctrl,
                        brain,
                        locked_fields=set(),
                        disk_deploy_cap=disk_deploy_cap,
                        include_board=disk_has_board or bool(ctrl.board_unit_records) or ("board" in prev_pending and "board" not in effective_locked),
                        include_bench=disk_has_bench or bool(ctrl.live_bench_slots) or ("bench" in prev_pending and "bench" not in effective_locked),
                        include_equip=disk_has_equip or bool(ctrl._inspected_equip_cache) or ("equip_bag" in prev_pending and "equip_bag" not in effective_locked),
                        include_shop=disk_has_shop or bool(ctrl._last_live_state is not None and ctrl._last_live_state.shop_cards) or ("shop" in prev_pending and "shop" not in effective_locked),
                        include_layers=disk_has_layers or bool(ctrl.match_layers) or ("layers" in prev_pending and "layers" not in effective_locked),
                    )
                    pending_keep = {
                        k: v
                        for k, v in prev_pending.items()
                        if k in effective_locked
                        or (k == "round_num" and "round" in effective_locked)
                        or (k == "layers_replace" and "layers" in effective_locked)
                        or (k == "shop_replace" and "shop" in effective_locked)
                    }
                    if pending_keep:
                        brain.apply_memory_override(pending_keep)
                    brain._override_locked_fields = set(effective_locked)
                    if not effective_locked:
                        brain._override_round = None
                        brain._override_ocr_round = None
                    elif "round" in effective_locked:
                        if (
                            "round" not in pending_keep
                            and "round_num" not in pending_keep
                            and ctrl._override_round is not None
                        ):
                            brain._override_round = int(ctrl._override_round)
                        brain._override_ocr_round = ctrl._override_ocr_round
                    else:
                        cur_env_rnd = int(getattr(brain.env, "round_num", 0) or 0)
                        brain._override_round = cur_env_rnd if cur_env_rnd > 0 else ctrl._override_round
                        brain._override_ocr_round = None

            res = ctrl.apply_memory_override(patch)
            snap = res.get("ai_memory") or ctrl.build_ai_memory_snapshot(phase="手动记忆覆盖")

            predicted_action: dict[str, Any] | None = None
            if trigger_predict and brain is not None:
                act, conf = brain.predict_action()
                act_i = int(act)
                predicted_action = {
                    "action": act_i,
                    "confidence": round(float(conf), 4),
                    "desc": brain.action_name(act_i),
                    "engine": getattr(brain, "active_engine_name", "rule"),
                    "is_v7": bool(getattr(brain, "is_v7_tile_model", False)),
                }
                self._live_metrics["last_action"] = f"手动纠偏重算: {predicted_action['desc']}"

            ocr_s = snap.get("ocr") or {}
            if ocr_s.get("round") is not None:
                self._live_metrics["round"] = "?" if ocr_s.get("is_question_round") else str(ocr_s["round"])
            if ocr_s.get("money") is not None:
                self._live_metrics["money"] = str(ocr_s["money"])
            if ocr_s.get("level") is not None:
                self._live_metrics["level"] = str(ocr_s["level"])

            if self.ai_state_file.is_file():
                try:
                    st_stat = self.ai_state_file.stat()
                    st_ns = int(st_stat.st_mtime_ns)
                    self._ai_state_mtime_ns = st_ns
                    self._shadow_last_written_mtime_ns = st_ns
                    self._shadow_last_written_size = int(st_stat.st_size)
                except OSError:
                    pass
            self._ai_state_cache = snap
            if isinstance(self._current_cfg, dict):
                if "map_id" in (patch.get("match") or {}) or "map_id" in patch:
                    new_mid = str((patch.get("match") or {}).get("map_id") or patch.get("map_id") or "").strip()
                    if new_mid:
                        self._current_cfg["map_id"] = new_mid
                elif "map_id" not in (res.get("locked_fields") or []) and (patch.get("unlock") or patch.get("clear_override")):
                    self._current_cfg["map_id"] = ""

        self.append_log(
            "ok",
            f"🧠 已应用 AI 记忆覆盖（锁定={res.get('locked_fields', [])}）"
            + (f" -> 重算决策：{predicted_action['desc']}" if predicted_action else ""),
        )
        out: dict[str, Any] = {"ok": True, "ai_memory": snap, "locked_fields": res.get("locked_fields", [])}
        if predicted_action is not None:
            out["predicted_action"] = predicted_action
        return True, int(HTTPStatus.OK), out

    def _get_roi_geo(self) -> StrongholdGeometry:
        with self._lock:
            if self._roi_geo is None:
                self._roi_geo = StrongholdGeometry(self.data_dir, roi_config_path=self.roi_file)
            return self._roi_geo

    def _probe_preview_frame_for_roi(self) -> tuple[int, int, tuple[int, int, int, int] | None, bool]:
        """读取最新预览截图的尺寸与自动黑边视口（支持中文路径，缺图时安全回退 1280×720）。"""
        if not self.debug_img.is_file():
            return 1280, 720, None, False
        try:
            import cv2
            import numpy as np

            raw = np.fromfile(str(self.debug_img), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None or img.ndim < 2:
                return 1280, 720, None, False
            fh, fw = int(img.shape[0]), int(img.shape[1])
            if fw < 16 or fh < 16:
                return 1280, 720, None, False
            det = detect_active_viewport(img)
            return fw, fh, det, True
        except Exception:
            return 1280, 720, None, False

    def get_roi_config_payload(
        self,
        *,
        aspect_mode_preview: str | None = None,
        shop_expanded: bool = True,
        ui_scale: float = 1.0,
    ) -> dict[str, Any]:
        """返回已保存的 ROI 配置、当前预览帧尺寸、默认/生效归一化框、比例预设与节点定义。"""
        cfg = self._roi_store.load()
        fw, fh, det_vp, has_shot = self._probe_preview_frame_for_roi()
        k_val = max(0.5, min(2.0, float(ui_scale or 1.0)))
        geo = self._get_roi_geo()
        with self._lock:
            if det_vp is not None:
                geo.set_active_viewport(fw, fh, *det_vp)
            else:
                geo.clear_active_viewport()
            preview_mode = str(aspect_mode_preview or "").strip().lower()
            if preview_mode and preview_mode in VALID_ASPECT_MODES:
                geo.set_roi_config({"aspect_mode": preview_mode, "viewport": None, "rois": {}})
                defaults = geo.compute_roi_nodes_norm(fw, fh, k=k_val, shop_expanded=shop_expanded, ignore_overrides=True)
                geo.set_roi_config(None)
            else:
                defaults = geo.compute_roi_nodes_norm(fw, fh, k=k_val, shop_expanded=shop_expanded, ignore_overrides=True)
            effective = geo.compute_roi_nodes_norm(fw, fh, k=k_val, shop_expanded=shop_expanded, ignore_overrides=False)

        auto_vp_norm: list[float] | None = None
        if det_vp is not None and fw > 0 and fh > 0:
            vx, vy, vw, vh = det_vp
            auto_vp_norm = [round(vx / fw, 6), round(vy / fh, 6), round(vw / fw, 6), round(vh / fh, 6)]
        return {
            "ok": True,
            "config": cfg,
            "frame": {
                "width": fw,
                "height": fh,
                "has_screenshot": has_shot,
                "auto_viewport": auto_vp_norm,
            },
            "defaults": defaults,
            "effective": effective,
            "aspect_presets": list(ASPECT_PRESETS),
            "nodes": list(ROI_NODE_DEFS),
        }

    def save_roi_config(self, raw_obj: Any) -> tuple[bool, int, dict[str, Any]]:
        """校验并原子保存 ROI 与长宽比预设（实机托管按 mtime_ns 热重载，无需重启）。"""
        saved, err = self._roi_store.save(raw_obj)
        if err is not None or saved is None:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": err or "ROI 配置校验失败"}
        roi_cnt = len(saved.get("rois") or {})
        has_vp = "自定义视口" if saved.get("viewport") else "默认视口"
        self.append_log("ok", f"📐 已保存识别区校准配置（比例={saved['aspect_mode']} · {has_vp} · 自定义框 {roi_cnt} 个）")
        return True, int(HTTPStatus.OK), self.get_roi_config_payload()

    def reset_roi_config(self, raw_obj: Any = None) -> tuple[bool, int, dict[str, Any]]:
        """重置自定义视口与所有识别框，仅保留指定长宽比预设（默认 auto）。"""
        if raw_obj is not None and not isinstance(raw_obj, dict):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "请求体必须为 JSON 对象"}
        mode = str((raw_obj or {}).get("aspect_mode") or "auto").strip().lower()
        if mode not in VALID_ASPECT_MODES:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": f"不支持的长宽比模式：{mode}"}
        self._roi_store.reset(aspect_mode=mode)
        self.append_log("ok", f"📐 已重置全部识别区为默认配置（比例={mode}）")
        return True, int(HTTPStatus.OK), self.get_roi_config_payload()


class _StrongholdHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            try:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            except OSError:
                pass
        super().server_bind()


def create_server(host: str = "127.0.0.1", port: int = 8765, controller: StrongholdWebController | None = None) -> ThreadingHTTPServer:
    ctrl = controller or StrongholdWebController()
    _MAX_BODY_BYTES = 16 * 1024 * 1024

    class _BadHttpRequest(ValueError):
        pass

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(
            self,
            data: bytes,
            ctype: str,
            status: int = HTTPStatus.OK,
            cache_control: str = "no-store",
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache_control)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _parse_content_length(self) -> int:
            raw_cl = self.headers.get("Content-Length")
            if raw_cl is None or not str(raw_cl).strip():
                return 0
            try:
                length = int(str(raw_cl).strip())
            except (TypeError, ValueError) as exc:
                raise _BadHttpRequest("请求头 Content-Length 非法") from exc
            if length < 0:
                raise _BadHttpRequest("请求头 Content-Length 不能为负数")
            if length > _MAX_BODY_BYTES:
                raise _BadHttpRequest("请求体超过允许上限")
            return length

        def _read_json(self) -> dict[str, Any]:
            length = self._parse_content_length()
            if length == 0:
                return {}
            body = self.rfile.read(length)
            try:
                parsed = json.loads(body.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}

        def _read_json_strict(self) -> tuple[dict[str, Any] | None, str | None]:
            try:
                length = self._parse_content_length()
            except _BadHttpRequest as exc:
                return None, str(exc)
            if length <= 0:
                return None, "请求体不能为空"
            body = self.rfile.read(length)
            try:
                parsed = json.loads(body.decode("utf-8"))
            except Exception:
                return None, "请求体不是合法的 UTF-8 JSON"
            if not isinstance(parsed, dict):
                return None, "请求体顶层必须为 JSON 对象"
            return parsed, None

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                html_path = ctrl.ui_dir / "index.html"
                if not html_path.is_file():
                    self._send_bytes(b"UI file missing", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(html_path.read_bytes(), "text/html; charset=utf-8")
                return
            if path == "/api/meta":
                self._send_json(ctrl.get_meta())
                return
            if path == "/api/devices":
                self._send_json(ctrl.discover_devices())
                return
            if path == "/api/status":
                qs = parse_qs(parsed.query)
                try:
                    since = max(0, int((qs.get("since") or ["0"])[0] or 0))
                except (TypeError, ValueError):
                    since = 0
                self._send_json(ctrl.get_status(since_seq=since))
                return
            if path == "/api/ai-memory":
                self._send_json(ctrl.get_ai_memory_state() or {"empty": True})
                return
            if path == "/api/presets":
                qs = parse_qs(parsed.query)
                mid = (qs.get("map_id") or [""])[0]
                self._send_json(ctrl.get_presets_payload(map_id=mid or None))
                return
            if path == "/api/roi-config":
                qs = parse_qs(parsed.query)
                mode_p = (qs.get("aspect_mode") or [""])[0].strip().lower() or None
                exp_raw = (qs.get("shop_expanded") or ["1"])[0].strip().lower()
                shop_exp = exp_raw not in ("0", "false", "no")
                try:
                    k_val = float((qs.get("k") or ["1.0"])[0] or 1.0)
                except (TypeError, ValueError):
                    k_val = 1.0
                self._send_json(
                    ctrl.get_roi_config_payload(
                        aspect_mode_preview=mode_p,
                        shop_expanded=shop_exp,
                        ui_scale=k_val,
                    )
                )
                return
            if path == "/api/op-avatar":
                qs = parse_qs(parsed.query)
                op_name = (qs.get("name") or [""])[0]
                av_data = ctrl.read_operator_avatar(op_name)
                if av_data is None:
                    self._send_bytes(b"", "image/png", HTTPStatus.NOT_FOUND)
                    return
                self._send_bytes(av_data, "image/png", HTTPStatus.OK, cache_control="public, max-age=86400")
                return
            if path == "/api/screenshot":
                if not ctrl.debug_img.is_file():
                    self._send_bytes(b"", "image/png", HTTPStatus.NOT_FOUND)
                    return
                qs = parse_qs(parsed.query)
                fmt = (qs.get("fmt") or ["png"])[0]
                try:
                    q_val = int((qs.get("q") or ["78"])[0] or 78)
                except (TypeError, ValueError):
                    q_val = 78
                data, ctype = ctrl.read_screenshot_bytes(fmt=fmt, quality=q_val)
                if data is None:
                    self._send_bytes(b"", "image/png", HTTPStatus.SERVICE_UNAVAILABLE)
                    return
                self._send_bytes(data, ctype)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                if path == "/api/start":
                    ok, msg = ctrl.start_task(self._read_json())
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/capture-frame":
                    body = self._read_json()
                    ok, msg = ctrl.capture_frame(str(body.get("device") or "auto"))
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/stop":
                    ok, msg = ctrl.stop_task()
                    self._send_json({"ok": ok, "message": msg})
                    return
                if path == "/api/sync-model":
                    ok, msg = ctrl.sync_model_from_5090()
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/clear-logs":
                    ctrl.clear_logs()
                    self._send_json({"ok": True})
                    return
                if path == "/api/clean-cache":
                    ok, msg, stats = ctrl.clean_cache(clear_all=True)
                    self._send_json({"ok": ok, "message": msg, **stats})
                    return
                if path == "/api/reset-memory":
                    info = ctrl.reset_session_memory(reason="手动重置", log_if_empty=True)
                    self._send_json(info, HTTPStatus.OK if info.get("ok") else HTTPStatus.INTERNAL_SERVER_ERROR)
                    return
                if path == "/api/manual/settings":
                    ok, msg, st = ctrl.update_manual_control(self._read_json())
                    self._send_json({"ok": ok, "message": msg, "manual": st})
                    return
                if path == "/api/manual/command":
                    ok, msg, st = ctrl.enqueue_manual_command(self._read_json())
                    self._send_json({"ok": ok, "message": msg, "manual": st}, HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST)
                    return
                if path == "/api/ai-memory":
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.apply_ai_memory_patch(raw_obj)
                    self._send_json(resp_obj, status_code)
                    return
                if path == "/api/presets/save":
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.save_preset(raw_obj)
                    self._send_json(resp_obj, status_code)
                    return
                if path == "/api/presets/activate":
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.activate_preset(raw_obj)
                    self._send_json(resp_obj, status_code)
                    return
                if path == "/api/presets/delete":
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.delete_preset(raw_obj)
                    self._send_json(resp_obj, status_code)
                    return
                if path == "/api/roi-config":
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.save_roi_config(raw_obj)
                    self._send_json(resp_obj, status_code)
                    return
                if path == "/api/roi-config/reset":
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.reset_roi_config(raw_obj)
                    self._send_json(resp_obj, status_code)
                    return
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            except _BadHttpRequest as exc:
                self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except OSError as exc:
                if path not in ("/api/manual/settings", "/api/manual/command"):
                    raise
                msg = f"手动控制未保存，请重试：{exc}"
                ctrl.append_log("error", msg)
                self._send_json({"ok": False, "message": msg, "manual": ctrl.get_manual_control()},
                                HTTPStatus.SERVICE_UNAVAILABLE)

    server = _StrongholdHTTPServer((host, port), Handler)
    server.controller = ctrl  # type: ignore[attr-defined]
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="StrongholdMAA V7 图形前端控制台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="监听端口")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    ctrl = StrongholdWebController()  # 只在启动任务时按前端选项清空记忆
    server = create_server(args.host, args.port, controller=ctrl)
    atexit.register(lambda: server.controller.stop_task())  # type: ignore[attr-defined]
    url = f"http://{args.host}:{args.port}/"
    print("=" * 68, flush=True)
    print(f"🐱 StrongholdMAA V7 图形控制台已启动：{url}", flush=True)
    print("   默认全十阵营开放（不避开任何阵营）；关闭本窗口即可安全退出。", flush=True)
    print("=" * 68, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 正在关闭控制台并安全停止后台任务...", flush=True)
        server.controller.stop_task()  # type: ignore[attr-defined]
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
