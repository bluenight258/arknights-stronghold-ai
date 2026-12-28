"""
===============================================================================
StrongholdMAA 本地桌面与图形控制台后端服务（web_ui.py）
===============================================================================
零第三方 Web 框架依赖（纯 Python 标准库 ThreadingHTTPServer），提供：
  - 明日方舟 PRTS 暗黑战术风图形界面（ui/index.html）
  - 实时探测本机 MuMu/ADB 模拟器与《明日方舟》PC 窗口
  - 全量 61 个官方策略（被动/主动/混合）、10 张官方地图、10 核心阵营可选避开多选（默认全开放）
  - 实时子进程管理 run_live.py（启动、紧急停止、毫秒级彩色日志流、实时截屏预览）
  - 实时 AI 记忆透视与手动纠错热覆盖同步（POST /api/ai-memory）
  - 一键从本机配置的训练机同步 ONNX 模型
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
import datetime as dt
import io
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
import zipfile
from collections.abc import Iterator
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
    return ordered_dims(obs_dim, num_actions)


def _live_output_lines(proc: subprocess.Popen[bytes]) -> Iterator[str]:
    """只等待任务进程，退出后排空管道，不等待继承了写句柄的辅助进程。"""
    stream = proc.stdout
    if stream is None:
        return
    if not isinstance(stream, io.FileIO):
        # 内存流没有可轮询的系统管道。
        for line in stream:
            yield line.decode("utf-8", "replace") if isinstance(line, bytes) else line
        return

    fd = stream.fileno()
    if os.name == "nt":
        import _winapi
        import msvcrt
        handle = msvcrt.get_osfhandle(fd)
    else:
        os.set_blocking(fd, False)

    pending = bytearray()
    drain_until = None
    while True:
        # 先查询退出状态再读，避免在最后一次写入和进程结束之间漏掉尾行。
        if drain_until is None and proc.poll() is not None:
            drain_until = time.monotonic() + 0.5
        try:
            size = 65536
            if os.name == "nt":
                # Windows 的匿名管道在旧版 Python 中不能设置成非阻塞。
                available, _ = _winapi.PeekNamedPipe(handle, 0)
                size = min(size, available)
            chunk = stream.read(size) if size else None
        except BrokenPipeError:
            break
        if chunk == b"":
            break
        if chunk is None:
            if drain_until is not None:
                break
            time.sleep(0.03)
            continue
        pending.extend(chunk)
        parts = pending.split(b"\n")
        pending = parts.pop()
        for line in parts:
            yield line.decode("utf-8", "replace")
        # 即使辅助进程持续输出，也要为本次任务的收尾设置上限。
        if drain_until is not None and time.monotonic() >= drain_until:
            break
    if pending:
        yield pending.decode("utf-8", "replace")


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
_RELEASE_HINT = "项目发布页 https://github.com/bluenight258/arknights-stronghold-ai/releases"
_WORKSPACE = _ROOT.parent
_RL_DIR = _WORKSPACE / "stronghold_rl_ai"
for _p in (str(_ROOT), str(_RL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent import generic_adb
from agent.launch_preferences import load_launch_choices, save_launch_choices
from agent import ldplayer9 as ld
from agent.runtime import (
    DEFAULT_FORCE_CONTINUE, control_lock, control_preferences, debug_dir as runtime_debug_dir,
    live_task_running, write_control,
)
from agent.roi_preview import RoiPreview  # noqa: E402
from agent.main import StrongholdAgentController, cleanup_debug_cache  # noqa: E402
from agent.decision import DECISION_LABELS, MODEL, DecisionUnavailable  # noqa: E402
from agent.model_catalog import ModelError  # noqa: E402
from agent.onnx_adapter import ordered_dims  # noqa: E402
from agent.model_library import ModelLibrary  # noqa: E402
from agent.model_feeds import ModelFeeds  # noqa: E402
from agent.program_updates import ProgramUpdates  # noqa: E402
from agent import model_upload  # noqa: E402
from agent.model_registry import (  # noqa: E402
    ALPHAARK_MODEL_ID, ALPHAARK_STABLE_ID, ALPHAARK_BLOODWOLF_ID, ALPHAARK_DAMAZTIC_ID,
    ALPHAARK_CARRY_V2_ID, ALPHAARK_CARRY_V23_ID, RAIN_ID, UNIFIED_METAV3_ID, UNIFIED_CARRY_ID,
    ALPHAARK_COND_V031_ID, SIRACUSA_V23_ID, VICTORIA_V1_ID,
    COMMUNITY_NATIVE_IDS, COMMUNITY_SOLO_NATIVE_IDS, COMMUNITY_NATIVE_PREFERRED,
    SELECTABLE_SOLO_NATIVE_IDS, UNIVERSAL_ALPHAARK_IDS, NATIVE_IDS, NATIVE_PROFILES, native_intent,
    ALPHAARK_CARRY_V4_AMIYA_ID, CARRY_V4_PREFERRED, NATIVE_CARRY_IDS,
)
from agent.onnx_brain import (  # noqa: E402
    route_decision_mode,
    ASTRA_LABEL,
    NANA_LABEL,
    RULE_BRAIN_MODES,
    DEFAULT_AVOID_COVENANTS,
    EXTRA_ACTIVE_STRATEGIES,
    resolve_data_dir,
)
from agent.alphaark_ready import DEFAULT_READY_REVIEW_PCT, normalize_ready_review_pct
from agent.alphaark_sim_rerank import LEVEL_LABELS, normalize_battle_sim_level
from agent.coop_support import (
    BLOODWOLF_SUPPORTED_SET,
    COOP_ALPHAARK_DEFAULT_FALLBACKS,
    CARRY_V23_PREFERRED,
    COOP_BLOODWOLF_DEFAULT_FALLBACKS,
    COOP_ONNX_DEFAULT_FALLBACKS,
    PLAY_MODE_COOP,
    default_coop_fallbacks_for_model,
    normalize_play_mode,
    parse_strategy_fallbacks,
)
from agent.strategy_catalog import (  # noqa: E402
    ALL_STRATEGY_IDS,
    load_strategy_catalog,
)
from agent.strategy_preferences import (
    FIRST_CHOICE,
    LABELS,
    RULE_PREFERENCES,
    model_labels,
    strategy_labels,
)


# Preserve the display constants imported by existing desktop clients.
ALPHAARK_DISPLAY_NAME = NATIVE_PROFILES[ALPHAARK_MODEL_ID].display_name
ALPHAARK_STABLE_DISPLAY_NAME = NATIVE_PROFILES[ALPHAARK_STABLE_ID].display_name
ALPHAARK_BLOODWOLF_DISPLAY_NAME = NATIVE_PROFILES[ALPHAARK_BLOODWOLF_ID].display_name
ALPHAARK_DAMAZTIC_DISPLAY_NAME = NATIVE_PROFILES[ALPHAARK_DAMAZTIC_ID].display_name
UNIFIED_METAV3_DISPLAY_NAME = NATIVE_PROFILES[UNIFIED_METAV3_ID].display_name
UNIFIED_CARRY_DISPLAY_NAME = NATIVE_PROFILES[UNIFIED_CARRY_ID].display_name
ALPHAARK_CARRY_V2_DISPLAY_NAME = NATIVE_PROFILES[ALPHAARK_CARRY_V2_ID].display_name
ALPHAARK_CARRY_V23_DISPLAY_NAME = NATIVE_PROFILES[ALPHAARK_CARRY_V23_ID].display_name
RAIN_DISPLAY_NAME = NATIVE_PROFILES[RAIN_ID].display_name
ALPHAARK_ARCH_LABEL = "AlphaArk 原版引擎 · 经济 {econ} / 摆位 {placement} / 评分 v0.1.0"
ALPHAARK_STABLE_ARCH_LABEL = "AlphaArk 原版低换位 · 原版经济 {econ} / 极小换位惩罚 + 防互换摆位 {placement}"
ALPHAARK_BLOODWOLF_ARCH_LABEL = "AlphaArk 血狼电表倒转版 · P2 速杀超叠 (net_007) / 原版摆位 + 评分 v0.1.0"
ALPHAARK_DAMAZTIC_ARCH_LABEL = "AlphaArk 血狼变形者集群专精版 · 同构体广度 PPO 微调 / 原版摆位 + 评分 v0.1.0"
UNIFIED_METAV3_ARCH_LABEL = "UnifiedBrain-MetaV3 · 3.19M 单骨干全合一（经济+逐格摆位共享编码器）+ 双层自进化"
ALPHAARK_CARRY_V2_ARCH_LABEL = "AlphaArk 原版分离双网 · 原生 GELU 经济 v0.3.2 / 摆位 v0.2.0 + 999 层引擎"
ALPHAARK_DESC = (
    "原版 AlphaArk 经济决策（{econ}）与站位生成（{placement}）+ 评分（v0.1.0），支持单人 20 难与联机通用。"
    "已解除复奏锁定，默认优先「二重奏(复奏)」(band_bonus)，也可自由指定或锁定任意策略，"
    "未出现或被抢时由原版权重直接按顺位顺延运行。"
)
ALPHAARK_STABLE_DESC = (
    "沿用原版经济网络（{econ}）和摆位生成器（{placement}），支持单人 20 难与联机。"
    "每轮把当前棋盘纳入候选，优先保留同名同装备干员的位置，减少互换与来回转向。"
    "此版本不进行额外的战斗推演。"
)
ALPHAARK_BLOODWOLF_DESC = (
    "已升级为 P2 速杀超叠电表倒转版（p2_speedstack net_007，配套 P2 引擎 SH_LAYERS_CAP999=1 + ECON_NO_LINK=1）："
    "512 局配对盲测双表均层 209.7L（远见 87.1L / 奇迹 122.6L / 单局峰值 525L），"
    "R14 92.2% / R15 85.4% / 升 6 本率 92.8% / 死亡率 5.3%；"
    "已放开复奏并支持全策略直跑（单人/联机通用），与原版完全隔离并存。"
)
ALPHAARK_DAMAZTIC_DESC = (
    "专为「变形者集群」(band_damaztic) 打造的血狼远见奇迹双电表 + 同构体广度专精版：七阶段累计 140,480 局专精迭代，"
    "512 局桌面端配对盲测 R14 86.52% / 隐藏解锁 84.38% / R15 75.39%，升 6 本率 76.0%，双电表+ 高达 77.9%，"
    "远见激活 81.2%（场均 60.6 层 / 最高 297 层 / 百层率 22.7%，较原版均层翻 3.2 倍），"
    "奇迹激活 95.5%（场均 82.5 层 / 最高 223 层 / 百层率 43.8%），双电表同步破 60 层率达 26.8%（原版 3.3%）；"
    "同时保持场均 3.04 件生效跨盟约变形同构体、5/6 阶核心载体占比 55.3%（6 阶 23.6%）、Top 4 干员集中度 37.8% 与场均 7.13 激活盟约，与原版及多策略血狼版完全隔离并存。"
)
UNIFIED_METAV3_DESC = (
    "使用原 MetaV3 上限权重。复奏、阿米娅及其他策略均保持血狼版。单人和联机通用，盟约计入 999 层。"
)
UNIFIED_CARRY_DESC = (
    "固定使用 V6.1 IT24 兜底权重，推荐搭配复奏或阿米娅。单人和联机通用，盟约计入 999 层。"
)
ALPHAARK_CARRY_V23_DESC = (
    "V2.3 IT64 经济与摆位双网，盟约计入 999 层。针对终极模拟的 3 倍波训练。"
    "推荐复奏、阿米娅、私募基金或重点监护。单人和联机均可选择，换策略时保留当前权重。"
)
ALPHAARK_CARRY_V2_DESC = (
    "基于原版 AlphaArk 分离双网架构（原生 GELU 经济 v0.3.2 + 逐格摆位 v0.2.0 + 999 层引擎），"
    "经终极模拟敌人数值（12/23 版）与 3 倍无漏兜底追加波后训练（V1 IT72 接力 V2 IT20），"
    "全程冻结原版摆位器守护 R14/R15 首领前压。"
    "真实 4 人终极模拟 +20 同种 64 席盲测（对比原版 v0.3.2）：总零漏波次率 80.6%（原版 73.5%，+7.1%），"
    "整局全无漏率 16.0%（原版 7.0%，翻 2.3 倍），3 倍追加波兜底击杀率 54.4%（原版 43.8%，+10.6%），"
    "同时稳守 R14 98.4%（40.5s）与隐藏 95.3%（61.4s）；单人/联机通用，默认优先复奏并支持全策略直跑。"
)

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
)
from env import STRAT_META, V5_PASSIVE_STRATEGIES, GameCatalog  # noqa: E402

# 血狼多策略权重额外支持的 4 个官方策略（与 strategy_catalog / alphaark_policy.BLOODWOLF_BANDS 对齐）
BLOODWOLF_EXTRA_STRATEGIES: dict[str, tuple[str, int, str, bool, bool]] = {
    "band_harold": (LABELS.get("band_harold", "人才盲盒(哈洛德)"), 23, "维多利亚", True, False),
    "band_damaztic": (LABELS.get("band_damaztic", "变形同构(变形者集群)"), 22, "", True, True),
    "band_bond": (LABELS.get("band_bond", "团伙行动(贾维)"), 24, "叙拉古", True, False),
    "band_pepe": (LABELS.get("band_pepe", "博学多通(佩佩)"), 23, "萨尔贡", True, False),
}
VALID_STRATEGY_IDS: frozenset[str] = frozenset(
    set(ALL_STRATEGY_IDS)
    | set(STRAT_META)
    | set(EXTRA_ACTIVE_STRATEGIES)
    | set(BLOODWOLF_SUPPORTED_SET)
    | set(BLOODWOLF_EXTRA_STRATEGIES)
)


# Historical names are still useful in saved logs and file inspection. Only
# registered, available ONNX models can enter either workbench selector.
MODEL_DISPLAY_CATALOG: dict[str, tuple[str, str, int, tuple[str, ...]]] = {
    "solo20_junge_tiny3.onnx": (
        "通用 3M · 血狼军哥特化版（自主朝向）",
        "单人/联机通用 V8 3M 血狼破军高贪欲风格强化微调，配套自主朝向头，支持自由选策与逐格摆位。",
        10,
        (),
    ),
    "solo20_tiny3_recruit.onnx": (
        "通用 3M · 自主朝向＋检索采购",
        "单人/联机通用 V8 3M 模型，保留自由选策与自主朝向，并在刷新或结束前评估简易通讯机、寻呼模块收益。",
        11,
        (),
    ),
    "solo20_tiny3_facing.onnx": (
        "通用 3M · 自主朝向",
        "单人/联机通用 V8 3M 模型，自由选策、逐格摆位；配套朝向模型在落格后比较上下左右并保留已锁定朝向。",
        12,
        (),
    ),
}

# 旧联机十阵营叠层模型展示表已清空（磁盘 models/coop/ 权重保留，联机改用最新通用 AI 模型池）
COOP_MODEL_DISPLAY_CATALOG: dict[str, dict[str, Any]] = {
}


VALID_PERCEPTION_MODES: tuple[str, ...] = ("ocr", "packet_fast")
ALLOWED_PACKET_SOURCE_PREFIXES: tuple[str, ...] = (
    "live://",
    "replay://",
    "pcap://",
    "ws://",
    "udp://",
    "http_tap://",
    "passive://",
)
MAX_PACKET_SOURCE_LEN = 512
ALLOWED_THEME_ASSETS: tuple[str, ...] = (
    "exusiai_idle.svg",
    "exusiai_battle.svg",
    "exusiai_alert.svg",
    "exusiai_victory.svg",
    "pl_halo_emblem.svg",
    "exusiai_idle.png",
    "exusiai_battle.png",
    "exusiai_alert.png",
    "exusiai_victory.png",
    "pl_halo_emblem.png",
    "exusiai_chibi_full.png",
)


def _missing_capture_channel(source: str, probe: dict[str, Any]) -> str:
    """Only a successful native probe can rule out an explicitly selected driver."""
    if probe.get("ok") is not True or probe.get("capturer_ready") is not True:
        return ""
    if source == "live://npcap" and probe.get("npcap_ready") is False:
        choice = "选择「自动」使用 ETW（需管理员授权），或切换 OCR" if probe.get("etw_ready") else "切换 OCR 识图"
        return f"未启动任务。未检测到 Npcap 驱动，请{choice}。安装驱动后可点「重检」。"
    if source == "live://etw" and probe.get("etw_ready") is False:
        choice = "改选 Npcap 或 OCR 识图" if probe.get("npcap_ready") else "切换 OCR 识图"
        return f"未启动任务。ETW 不可用，请{choice}。"
    return ""


# MaaUtils skips this adapter and continues its search. Keep the diagnostic visible.
_ANSI_COLOUR = re.compile(r"(?:\x1b\[|\x9b)[\d;:]*m")
_SKIPPED_GPU = re.compile(
    r"(?:\[[\d. :/-]+\])?\[ERR\](?:\[Px[\da-fA-F]+\]\[Tx[\da-fA-F]+\])?"
    r"\[GpuOptionWin32\.cpp\]\[L\d+\]\[MaaNS::perfer_gpu\]\s+adapter_instance_path failed"
)


def _validate_packet_source(raw: Any) -> tuple[str | None, str | None]:
    if raw is None:
        return "", None
    if not isinstance(raw, str):
        return None, "packet_source 必须为字符串"
    src = raw.strip()
    if len(src) > MAX_PACKET_SOURCE_LEN:
        return None, f"packet_source 长度不能超过 {MAX_PACKET_SOURCE_LEN} 字符"
    if any(ch in src for ch in ("\x00", "\r", "\n", ";", "|", "&", "`", "$")):
        return None, "packet_source 包含非法控制或注入字符"
    if src in ("", "auto"):
        return src, None
    low = src.lower()
    if not any(low.startswith(pfx) for pfx in ALLOWED_PACKET_SOURCE_PREFIXES):
        return None, "不支持的 packet_source 协议前缀"
    body = src.split("://", 1)[1].strip()
    if not body:
        return None, "packet_source 协议地址不能为空"
    return src, None


def _check_overlay_available(root_dir: Path) -> bool:
    script = root_dir / "overlay_window.py"
    if not script.is_file():
        script = _ROOT / "overlay_window.py"
    if not script.is_file():
        return False
    try:
        import overlay_window

        return bool(overlay_window.overlay_available())
    except Exception:
        return False


class StrongholdWebController:
    """前端共享状态管理器：管设备探测、子进程启停、模型检测、同步与实时日志流。"""

    def __init__(self, root_dir: Path | None = None, *, reset_memory_on_init: bool = False):
        self.root_dir = root_dir or _ROOT
        self.library = ModelLibrary(self.root_dir)
        self.model_feeds = ModelFeeds(self.library)
        self.program_updates = ProgramUpdates(self.root_dir)
        self._model_job = {"busy": False, "message": "", "failed": False}
        self.data_dir = resolve_data_dir()
        self.ui_dir = self.root_dir / "ui"
        self.debug_dir = runtime_debug_dir(self.root_dir)
        self.debug_img = self.debug_dir / "last_self_check.png"
        self.ai_state_file = self.debug_dir / "ai_memory_state.json"
        self.override_file = self.debug_dir / "memory_override.json"
        self._last_control_preferences: dict[str, Any] = {}
        self.control_file = self.debug_dir / "manual_control.json"
        self.launch_file = self.debug_dir.parent / "presets" / "workbench_preferences.json"
        self.overlay_config_file = self.debug_dir / "overlay_config.json"
        self.presets_file = self.root_dir / "presets" / "custom_presets.json"
        self.roi_file = self.root_dir / "presets" / "roi_overrides.json"
        self.model_path = self.root_dir / "models" / "best.onnx"

        self._lock = threading.RLock()
        self._tap_lock = threading.Lock()
        self._tap_controller: Any = None
        self._tap_controller_sig: tuple[str, str, str] | None = None
        self._catalog = GameCatalog.load(self.data_dir)
        self._preset_store = PresetStoreReader(self.presets_file)
        self._roi_store = RoiConfigReader(self.roi_file)
        self._roi_preview = RoiPreview(self.data_dir)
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
        self._proc: subprocess.Popen[bytes] | None = None
        self._log_reader: threading.Thread | None = None
        self._overlay_proc: subprocess.Popen[bytes] | None = None
        self._overlay_config: dict[str, Any] = self._default_overlay_config()
        self._overlay_error: str = ""
        self._sync_proc: subprocess.Popen[bytes] | None = None
        self._syncing: bool = False
        self._model_inspect_cache: dict[tuple[str, int, int, int, int, int, int], dict[str, Any]] = {}
        self._status: str = "idle"  # idle | running | stopping
        self._current_cfg: dict[str, Any] = {}
        self._task_started_at: float | None = None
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
        self.append_log(
            "system",
            f"作战台已就绪。本工具免费，无需付费激活。许可与源码见设置。{_RELEASE_HINT}",
        )

    def _default_manual_control(self) -> dict[str, Any]:
        return {
            "paused": False,
            "pause_before_ready": False,
            "force_continue": DEFAULT_FORCE_CONTINUE,
            "auto_equip": True,
            "auto_pick_reward": True,
            "auto_pick_strategy": True,
            "click_inspect_uncertain": True,
            "battle_sim_rerank": True,
            "battle_sim_level": "auto",
            "ready_review_pct": DEFAULT_READY_REVIEW_PCT,
            "board_verify_mode": "full",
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
                    state["force_continue"] = bool(raw.get("force_continue", DEFAULT_FORCE_CONTINUE))
                    state["auto_equip"] = bool(raw.get("auto_equip", True))
                    state["auto_pick_reward"] = bool(raw.get("auto_pick_reward", True))
                    state["auto_pick_strategy"] = bool(raw.get("auto_pick_strategy", True))
                    state["click_inspect_uncertain"] = bool(raw.get("click_inspect_uncertain", True))
                    state["battle_sim_rerank"] = raw.get("battle_sim_rerank", True) is True
                    state["battle_sim_level"] = normalize_battle_sim_level(raw.get("battle_sim_level"))
                    state["ready_review_pct"] = normalize_ready_review_pct(raw.get("ready_review_pct"))
                    bv_mode = str(raw.get("board_verify_mode") or "").strip().lower()
                    state["board_verify_mode"] = "high_risk" if bv_mode == "high_risk" else "full"
                    pri = raw.get("equip_priority_ops")
                    if isinstance(pri, list):
                        state["equip_priority_ops"] = [str(x).strip() for x in pri if str(x).strip()]
                    cmds = raw.get("pending_commands")
                    if isinstance(cmds, list):
                        state["pending_commands"] = [c for c in cmds if isinstance(c, dict)]
                else:
                    raise ValueError("控制设置必须是对象")
        except (OSError, ValueError):
            # A broken read is not a request for takeover. Never replay a queued
            # command or send input before the next successful control read.
            return {**state, **self._last_control_preferences, "pending_commands": [], "control_unavailable": True}
        self._last_control_preferences = control_preferences(state)
        return state

    def _write_manual_control(self, state: dict[str, Any]) -> None:
        write_control(self.control_file, state)
        self._last_control_preferences = control_preferences(state)

    def update_manual_control(self, patch: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        with self._lock, control_lock(self.control_file):
            st = self.get_manual_control()
            for key in (
                "paused",
                "pause_before_ready",
                "force_continue",
                "auto_equip",
                "auto_pick_reward",
                "auto_pick_strategy",
                "click_inspect_uncertain",
                "battle_sim_rerank",
            ):
                if key in patch:
                    st[key] = bool(patch[key])
            if "battle_sim_level" in patch:
                st["battle_sim_level"] = normalize_battle_sim_level(patch["battle_sim_level"])
            if "ready_review_pct" in patch:
                st["ready_review_pct"] = normalize_ready_review_pct(patch["ready_review_pct"])
            if "board_verify_mode" in patch:
                bv_raw = str(patch.get("board_verify_mode") or "").strip().lower()
                st["board_verify_mode"] = "high_risk" if bv_raw == "high_risk" else "full"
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
        elif "force_continue" in patch:
            self.append_log("warn" if st["force_continue"] else "info", f"⚡ 关闭安全遮罩 · 遇障强制继续：{'已开启（跳过安全暂停并自动恢复）' if st['force_continue'] else '已关闭（恢复安全暂停护栏）'}")
        elif "auto_equip" in patch:
            self.append_log("info", f"🎒 自动穿戴第 4 行装备：{'已开启' if st['auto_equip'] else '已关闭（改为手穿）'}")
        elif "auto_pick_reward" in patch:
            self.append_log("info", f"🎁 自动选择奖励道具与悬赏：{'已开启' if st['auto_pick_reward'] else '已关闭（改为手选）'}")
        elif "auto_pick_strategy" in patch:
            self.append_log("info", f"🃏 2/3 开局自动识图选策略：{'已开启' if st['auto_pick_strategy'] else '已关闭（改为手选）'}")
        elif "click_inspect_uncertain" in patch:
            self.append_log("info", f"🔍 识别不清时点击详情栏查名：{'已开启' if st['click_inspect_uncertain'] else '已关闭'}")
        elif "battle_sim_rerank" in patch or "battle_sim_level" in patch:
            level = LEVEL_LABELS[st["battle_sim_level"]]
            status = f"已开启（{level}档）" if st["battle_sim_rerank"] else "已关闭"
            self.append_log("info", "摆位深度思考" + status)
        elif "ready_review_pct" in patch:
            pct = st["ready_review_pct"]
            self.append_log("info", f"准备前复核门槛已设为 {pct}%" if pct else "准备前复核已关闭，沿用模型排序")
        elif "board_verify_mode" in patch:
            self.append_log(
                "info",
                "⚡ 摆阵回核模式：仅高危格回核（提速 · 跳过干净确认格，人口异常仍升级全量）"
                if st["board_verify_mode"] == "high_risk"
                else "🛡️ 摆阵回核模式：保守全量回核（逐格点击确认）",
            )
        elif "equip_priority_ops" in patch:
            self.append_log("info", f"🎯 已更新装备优先干员：{st['equip_priority_ops'] or '自动按战力排序'}")
        return True, "手动纠正配置已实时生效", st

    def enqueue_manual_command(self, payload: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
        cmd_name = str(payload.get("cmd") or "").strip()
        allowed = {
            "manual_equip", "equip_now", "inspect_equips", "sync_board",
            "skip_shop_round", "click_ready", "dismiss_detail", "force_continue_now",
        }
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
        elif cmd_name == "force_continue_now":
            entry["skip_to_ready"] = bool(payload.get("skip_to_ready", False))

        with self._lock, control_lock(self.control_file):
            st = self.get_manual_control()
            cmds = list(st.get("pending_commands") or [])
            if cmd_name == "force_continue_now":
                st["paused"] = False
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
            "dismiss_detail": "❎ 已下发指令：安全关闭当前详情栏遮罩",
            "force_continue_now": "⚡ 已下发指令：解除暂停并强制清理遮罩继续执行！",
        }
        msg = labels[cmd_name]
        self.append_log("ok", msg)
        return True, msg, st

    @staticmethod
    def _parse_unit_coord(val: Any) -> float | None:
        """严格校验归一化坐标：仅接受 [0.0, 1.0] 范围内的有限数值（拒绝 bool/NaN/Inf）。"""
        if val is None or isinstance(val, bool):
            return None
        try:
            fv = float(val)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
            return None
        return fv

    def _connect_tap_controller(
        self,
        device: str,
        adb_address: str,
        ld_touch: str,
    ) -> tuple[str, Any, str]:
        """复用 run_live 的 MaaFramework 控制器探测与连接（绝不直接调用外部 adb.exe，也不调用 Toolkit.init_option）。"""
        try:
            from run_live import _connect_target, _discover_targets

            wins, adbs = _discover_targets(init_toolkit=False)
            target_kind, maa_ctrl, err_code = _connect_target(
                device, wins, adbs, adb_address, ld_touch,
            )
        except Exception as exc:
            return "", None, f"连接设备控制器失败：{exc}"
        if err_code or maa_ctrl is None:
            return "", None, "未检测到可用游戏设备或模拟器未连接"
        return str(target_kind or device), maa_ctrl, ""

    @staticmethod
    def _grab_tap_frame_dims(maa_ctrl: Any) -> tuple[int, int] | None:
        """通过 MaaFramework 控制器抓取当前帧并读取实际分辨率 (width, height)。"""
        try:
            job = maa_ctrl.post_screencap().wait()
            if not getattr(job, "succeeded", False):
                return None
            img = job.get()
            if img is None:
                return None
            shape = getattr(img, "shape", None)
            if shape is not None and len(shape) >= 2 and getattr(img, "size", 0) > 0:
                h, w = int(shape[0]), int(shape[1])
                if w > 0 and h > 0:
                    return w, h
        except Exception:
            return None
        return None

    def manual_tap(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        """
        本机安全坐标点击（POST /api/manual/tap）：
          - 支持像素坐标 {"x": int, "y": int} 或归一化坐标 {"nx": float, "ny": float}（0.0 到 1.0）；
          - 可选 "reason": str 写入运行日志留痕；
          - 在 idle / running / paused 状态下均独立复用 MaaFramework 控制器，不抢占 self._lock 或 run_live.lock；
          - 非法参数返回 400，设备未连接或点击失败返回 503，成功返回 200。
        """
        if not isinstance(raw_payload, dict):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "请求体必须为 JSON 对象"}

        raw_reason = raw_payload.get("reason", "")
        if raw_reason is None:
            reason = ""
        elif isinstance(raw_reason, str):
            reason = raw_reason.strip()[:160]
        else:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "reason 必须为字符串"}

        has_px = ("x" in raw_payload and raw_payload["x"] is not None) or (
            "y" in raw_payload and raw_payload["y"] is not None
        )
        has_norm = ("nx" in raw_payload and raw_payload["nx"] is not None) or (
            "ny" in raw_payload and raw_payload["ny"] is not None
        )
        if not has_px and not has_norm:
            return False, int(HTTPStatus.BAD_REQUEST), {
                "ok": False,
                "error": "缺少点击坐标，请提供像素坐标 x/y 或归一化坐标 nx/ny",
            }
        if has_px and has_norm:
            return False, int(HTTPStatus.BAD_REQUEST), {
                "ok": False,
                "error": "不能同时提供像素坐标 x/y 与归一化坐标 nx/ny",
            }

        px_in: int | None = None
        py_in: int | None = None
        nx_in: float | None = None
        ny_in: float | None = None
        if has_px:
            px_in = self._strict_int(raw_payload.get("x"))
            py_in = self._strict_int(raw_payload.get("y"))
            if px_in is None or py_in is None:
                return False, int(HTTPStatus.BAD_REQUEST), {
                    "ok": False,
                    "error": "像素坐标 x、y 必须同时提供且为整数",
                }
            if px_in < 0 or py_in < 0:
                return False, int(HTTPStatus.BAD_REQUEST), {
                    "ok": False,
                    "error": f"像素坐标越界（不能为负数）：({px_in}, {py_in})",
                }
        else:
            nx_in = self._parse_unit_coord(raw_payload.get("nx"))
            ny_in = self._parse_unit_coord(raw_payload.get("ny"))
            if nx_in is None or ny_in is None:
                return False, int(HTTPStatus.BAD_REQUEST), {
                    "ok": False,
                    "error": "归一化坐标 nx、ny 必须同时提供且在 0.0 到 1.0 范围内",
                }

        with self._lock:
            cur_cfg = dict(self._current_cfg)
        device = str(raw_payload.get("device") or cur_cfg.get("device") or "auto").strip()
        if device not in ("auto", "adb", "win32", "adb-generic", "adb-native", "ldplayer9"):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": f"未知设备通道：{device}"}
        raw_adb = str(raw_payload.get("adb_address") if "adb_address" in raw_payload else (cur_cfg.get("adb_address") or ""))
        try:
            adb_address = generic_adb.local_address(raw_adb)
        except ValueError as exc:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": str(exc)}
        ld_touch = str(raw_payload.get("ld_touch") if "ld_touch" in raw_payload else (cur_cfg.get("ld_touch") or "auto")).strip()
        if ld_touch not in ld.TOUCH_MODES:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": f"无效的雷电触控方式：{ld_touch}"}
        if device == "ldplayer9" and adb_address and not adb_address.startswith("emulator-"):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "雷电 9 实例地址必须以 emulator- 开头"}

        sig = (device, adb_address, ld_touch)
        with self._tap_lock:
            maa_ctrl = self._tap_controller if self._tap_controller_sig == sig else None
            if maa_ctrl is not None and getattr(maa_ctrl, "connected", True) is False:
                maa_ctrl = None
                self._tap_controller = None
                self._tap_controller_sig = None

            dims: tuple[int, int] | None = None
            if maa_ctrl is not None:
                dims = self._grab_tap_frame_dims(maa_ctrl)
                if dims is None:
                    maa_ctrl = None
                    self._tap_controller = None
                    self._tap_controller_sig = None

            if maa_ctrl is None:
                _kind, maa_ctrl, conn_err = self._connect_tap_controller(device, adb_address, ld_touch)
                if maa_ctrl is None:
                    return False, int(HTTPStatus.SERVICE_UNAVAILABLE), {
                        "ok": False,
                        "error": conn_err or "设备未连接，无法执行坐标点击",
                    }
                dims = self._grab_tap_frame_dims(maa_ctrl)
                if dims is None:
                    return False, int(HTTPStatus.SERVICE_UNAVAILABLE), {
                        "ok": False,
                        "error": "设备已连接但无法获取当前画面尺寸，未执行点击",
                    }
                self._tap_controller = maa_ctrl
                self._tap_controller_sig = sig

            w, h = dims
            if px_in is not None and py_in is not None:
                if px_in >= w or py_in >= h:
                    return False, int(HTTPStatus.BAD_REQUEST), {
                        "ok": False,
                        "error": f"像素坐标 ({px_in}, {py_in}) 超出当前画面范围 ({w}x{h})",
                    }
                px, py = px_in, py_in
            else:
                assert nx_in is not None and ny_in is not None
                px = max(0, min(w - 1, int(round(nx_in * w))))
                py = max(0, min(h - 1, int(round(ny_in * h))))

            try:
                click_job = maa_ctrl.post_click(px, py).wait()
                ok_click = bool(getattr(click_job, "succeeded", False))
            except Exception as exc:
                self._tap_controller = None
                self._tap_controller_sig = None
                self.append_log("error", f"❌ [本机安全点击失败] ({px}, {py}) / {w}x{h}：{exc}")
                return False, int(HTTPStatus.SERVICE_UNAVAILABLE), {
                    "ok": False,
                    "error": f"设备点击执行异常：{exc}",
                }
            if not ok_click:
                self._tap_controller = None
                self._tap_controller_sig = None
                self.append_log("error", f"❌ [本机安全点击失败] ({px}, {py}) / {w}x{h}：控制器返回失败")
                return False, int(HTTPStatus.SERVICE_UNAVAILABLE), {
                    "ok": False,
                    "error": "设备点击执行失败，请检查设备连接状态",
                }

        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            cur_status = self._status if alive else "idle"
        is_paused = False
        try:
            is_paused = bool(self.get_manual_control().get("paused", False))
        except Exception:
            is_paused = False
        state_tag = "paused" if is_paused else cur_status
        reason_txt = f" · {reason}" if reason else ""
        self.append_log("ok", f"👆 [本机安全点击] ({px}, {py}) / {w}x{h} [{state_tag}]{reason_txt}")
        return True, int(HTTPStatus.OK), {
            "ok": True,
            "x": px,
            "y": py,
            "width": w,
            "height": h,
            "reason": reason,
        }

    def _load_static_meta(self) -> dict[str, Any]:
        # 1. 全量 61 个官方策略（基于单一策略权威目录 strategy_catalog 按官方 sortId 排序）
        strategies = [
            {
                "id": entry.id,
                "name": entry.label,
                "strategy_name": entry.name,
                "initiator": entry.initiator,
                "hp": int(entry.hp),
                "type": entry.strategy_type,
                "linked_cov": entry.linked_cov or "",
                "inactive_modes": list(entry.inactive_modes),
                "coop_only": bool(entry.coop_only),
                "modeled_in_onnx": bool(entry.modeled_in_onnx),
                "sort_id": int(entry.sort_id),
                "is_eco": bool(entry.is_eco),
                "is_cbt": bool(entry.is_cbt),
            }
            for entry in load_strategy_catalog(self.data_dir)
        ]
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
            "decision_modes": [{"id": k, "label": v} for k, v in DECISION_LABELS.items()],
            "brain_modes": [
                {"id": "onnx", "label": "ONNX 强化学习大模型"},
                {"id": "astra", "label": ASTRA_LABEL},
                {"id": "nana", "label": NANA_LABEL},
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
        sidecar = mp.with_suffix(".facing.npz")
        try:
            head = sidecar.stat()
        except OSError:
            head = None
        item_path = mp.with_suffix(".item.npz")
        try:
            item = item_path.stat()
        except OSError:
            item = None
        cache_key = (str(mp.resolve()), int(st.st_mtime_ns), int(st.st_size),
                     head.st_mtime_ns if head else 0, head.st_size if head else 0,
                     item.st_mtime_ns if item else 0, item.st_size if item else 0)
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
                obs_dim, num_actions = ordered_dims(obs_dim, num_actions)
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
        model_facing = False
        model_items = False
        needs_items = mp.name == "solo20_tiny3_recruit.onnx"
        needs_facing = needs_items or mp.name == "solo20_tiny3_facing.onnx"
        if head is not None or needs_facing:
            try:
                from facing_policy import FacingPolicy

                if obs_dim not in (1227, 2119) or num_actions != 56:
                    raise ValueError("需要 V7 或 V8 逐格模型")
                FacingPolicy.load(sidecar, base_path=mp)
                model_facing = True
                arch += " · 模型自主朝向"
            except (OSError, ValueError, ImportError, KeyError, EOFError, TypeError, zipfile.BadZipFile):
                if needs_facing:
                    disp = "单人 20 · 3M（规则朝向）"
                desc = "配套朝向权重缺失或不匹配，将由规则选择方向。"
        if item is not None or needs_items:
            try:
                from item_head import ItemHead

                if not model_facing or obs_dim != 2119:
                    raise ValueError("检索采购需要匹配的 V8 模型和朝向网络")
                ItemHead.load(item_path, base_path=mp, facing_path=sidecar)
                model_items = True
                arch += " · 检索采购"
            except (OSError, ValueError, ImportError, KeyError, EOFError, TypeError, zipfile.BadZipFile):
                if needs_items and model_facing:
                    disp = "单人 20 · 3M 自主朝向（原采购）"
                desc = ("保留自主朝向。" if model_facing else desc) + "检索采购权重缺失或不匹配，保留原采购动作。"
        res_info = {
            "exists": True,
            "model_facing": model_facing,
            "model_items": model_items,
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

    _is_alphaark_model_intent = staticmethod(native_intent)

    def _native_status(self, key: str) -> dict[str, Any]:
        if key in COMMUNITY_NATIVE_IDS:
            return self._community_native_status(key)
        if key in CARRY_V4_PREFERRED:
            return self._native_carry_status(key)
        return {
            ALPHAARK_MODEL_ID: self.get_alphaark_status,
            ALPHAARK_STABLE_ID: self.get_alphaark_stable_status,
            ALPHAARK_BLOODWOLF_ID: self.get_alphaark_bloodwolf_status,
            ALPHAARK_DAMAZTIC_ID: self.get_alphaark_damaztic_status,
            ALPHAARK_CARRY_V2_ID: self.get_alphaark_carry_v2_status,
            ALPHAARK_CARRY_V23_ID: self.get_alphaark_carry_v23_status,
            UNIFIED_METAV3_ID: self.get_unified_metav3_status,
            UNIFIED_CARRY_ID: lambda: self.get_unified_metav3_status(carry=True),
            RAIN_ID: self._rain_status,
        }[key]()

    def _native_entry(self, key: str, status: dict[str, Any]) -> dict[str, Any]:
        if key in COMMUNITY_NATIVE_IDS:
            return self._build_community_native_entry(key, status)
        if key in NATIVE_CARRY_IDS:
            return self._build_native_carry_model_entry(key)
        return {
            ALPHAARK_MODEL_ID: lambda: self._build_alphaark_model_entry(status),
            ALPHAARK_STABLE_ID: lambda: self._build_alphaark_stable_model_entry(status),
            ALPHAARK_BLOODWOLF_ID: self._build_alphaark_bloodwolf_model_entry,
            ALPHAARK_DAMAZTIC_ID: self._build_alphaark_damaztic_model_entry,
            UNIFIED_METAV3_ID: self._build_unified_metav3_model_entry,
            UNIFIED_CARRY_ID: lambda: self._build_unified_metav3_model_entry(carry=True),
            RAIN_ID: lambda: self._build_rain_entry(status),
        }[key]()

    def _is_alphaark_portable_default(self) -> bool:
        """仅当分发包内置标记文件 models/alphaark/portable.default 存在时返回 True。"""
        return (self.root_dir / "models" / ALPHAARK_MODEL_ID / "portable.default").is_file()

    def get_alphaark_status(self) -> dict[str, Any]:
        """懒加载查询 agent.alphaark_runtime.alphaark_status()；缺失或异常时不影响其他模式。"""
        try:
            import importlib

            mod = importlib.import_module("agent.alphaark_runtime")
            engine_dir = getattr(mod, "ROOT", None)
            if engine_dir is not None and engine_dir.resolve() != (self.root_dir / "models" / ALPHAARK_MODEL_ID).resolve():
                return {"available": False, "error": "当前工作台与 AlphaArk 安装目录不同"}
            status_fn = getattr(mod, "alphaark_status", None)
            if not callable(status_fn):
                return {"available": False, "error": "agent.alphaark_runtime 缺少 alphaark_status()"}
            raw = status_fn()
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "") or str(exc)
            if missing in ("agent.alphaark_runtime", "alphaark_runtime"):
                return {"available": False, "error": "未安装 AlphaArk 运行时模块"}
            return {"available": False, "error": f"AlphaArk 运行时缺少依赖：{missing}"}
        except Exception as exc:
            return {"available": False, "error": f"AlphaArk 状态检查异常：{exc}"}
        if not isinstance(raw, dict):
            return {"available": False, "error": "AlphaArk 状态返回值无效"}
        available = bool(raw.get("available", False))
        error = str(raw.get("error") or "").strip()
        if not available and not error:
            error = "AlphaArk 模型或运行环境未就绪"
        result = {"available": available, "error": "" if available else error}
        if available:
            result.update({key: raw[key] for key in ("econ", "placement", "scorer") if raw.get(key)})
        return result

    def get_alphaark_stable_status(self) -> dict[str, Any]:
        """懒加载查询独立并存的 AlphaArk 原版低换位衍生版状态；未安装时静默返回不可用，不影响原版。"""
        st_dir = self.root_dir / "models" / ALPHAARK_STABLE_ID
        if not (st_dir / "manifest.json").is_file():
            return {"available": False, "error": "未安装 models/alphaark_stable"}
        try:
            import importlib

            mod = importlib.import_module("agent.alphaark_runtime")
            engine_dir = getattr(mod, "STABLE_ROOT", None)
            if engine_dir is not None and engine_dir.resolve() != st_dir.resolve():
                return {"available": False, "error": "当前工作台与 AlphaArk 低换位版目录不同"}
            status_fn = getattr(mod, "stable_status", None)
            if not callable(status_fn):
                return {"available": False, "error": "agent.alphaark_runtime 缺少 stable_status()"}
            raw = status_fn()
        except Exception as exc:
            return {"available": False, "error": f"AlphaArk 低换位版状态检查异常：{exc}"}
        if not isinstance(raw, dict):
            return {"available": False, "error": "AlphaArk 低换位版状态返回值无效"}
        available = bool(raw.get("available", False))
        error = str(raw.get("error") or "").strip()
        result = {"available": available, "error": "" if available else (error or "AlphaArk 低换位版未就绪")}
        if available:
            result.update({key: raw[key] for key in ("econ", "placement", "scorer") if raw.get(key)})
        return result

    def _build_alphaark_stable_model_entry(self, status: dict[str, Any]) -> dict[str, Any]:
        econ = "v" + str(status.get("econ") or "0.3.0")
        placement = "v" + str(status.get("placement") or "0.1.0")
        bonus_label = LABELS.get("band_bonus", "二重奏(复奏)")
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "category": "universal",
            "supports_solo": True,
            "supports_coop": True,
            "model_facing": False,
            "model_items": False,
            "id": ALPHAARK_STABLE_ID,
            "display_name": ALPHAARK_STABLE_DISPLAY_NAME,
            "desc": ALPHAARK_STABLE_DESC.format(econ=econ, placement=placement),
            "preferred_strategies": [bonus_label],
            "coop_fallback_ids": list(COOP_ALPHAARK_DEFAULT_FALLBACKS),
            "first_choice": bonus_label,
            "name": ALPHAARK_STABLE_ID,
            "size_mb": 0.0,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": ALPHAARK_STABLE_ARCH_LABEL.format(econ=econ, placement=placement),
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "variant": "stable",
                "economy_version": econ,
                "placement_version": placement + "-stable",
                "preferred_strategy_id": "band_bonus",
                "preferred_strategy_label": bonus_label,
                "portable_default": False,
            },
        }

    def get_alphaark_bloodwolf_status(self) -> dict[str, Any]:
        """懒加载查询独立并存的 AlphaArk 血狼破军版状态；未安装时静默返回不可用，不影响原版。"""
        bw_dir = self.root_dir / "models" / ALPHAARK_BLOODWOLF_ID
        if not (bw_dir / "manifest.json").is_file():
            return {"available": False, "error": "未安装 models/alphaark_bloodwolf"}
        try:
            import importlib

            mod = importlib.import_module("agent.alphaark_runtime")
            engine_dir = getattr(mod, "BLOODWOLF_ROOT", None)
            if engine_dir is not None and engine_dir.resolve() != bw_dir.resolve():
                return {"available": False, "error": "当前工作台与 AlphaArk 血狼版目录不同"}
            status_fn = getattr(mod, "bloodwolf_status", None)
            if not callable(status_fn):
                return {"available": False, "error": "agent.alphaark_runtime 缺少 bloodwolf_status()"}
            raw = status_fn()
        except Exception as exc:
            return {"available": False, "error": f"AlphaArk 血狼版状态检查异常：{exc}"}
        if not isinstance(raw, dict):
            return {"available": False, "error": "AlphaArk 血狼版状态返回值无效"}
        available = bool(raw.get("available", False))
        error = str(raw.get("error") or "").strip()
        return {"available": available, "error": "" if available else (error or "AlphaArk 血狼版未就绪")}

    def get_alphaark_damaztic_status(self) -> dict[str, Any]:
        """懒加载查询独立并存的 AlphaArk 血狼变形者集群专精版状态；未安装时静默返回不可用。"""
        dm_dir = self.root_dir / "models" / ALPHAARK_DAMAZTIC_ID
        if not (dm_dir / "manifest.json").is_file():
            return {"available": False, "error": "未安装 models/alphaark_damaztic"}
        try:
            import importlib

            mod = importlib.import_module("agent.alphaark_runtime")
            engine_dir = getattr(mod, "DAMAZTIC_ROOT", None)
            if engine_dir is not None and engine_dir.resolve() != dm_dir.resolve():
                return {"available": False, "error": "当前工作台与 AlphaArk 变形者集群专精版目录不同"}
            status_fn = getattr(mod, "damaztic_status", None)
            if not callable(status_fn):
                return {"available": False, "error": "agent.alphaark_runtime 缺少 damaztic_status()"}
            raw = status_fn()
        except Exception as exc:
            return {"available": False, "error": f"AlphaArk 变形者集群专精版状态检查异常：{exc}"}
        if not isinstance(raw, dict):
            return {"available": False, "error": "AlphaArk 变形者集群专精版状态返回值无效"}
        available = bool(raw.get("available", False))
        error = str(raw.get("error") or "").strip()
        return {"available": available, "error": "" if available else (error or "AlphaArk 变形者集群专精版未就绪")}

    def _rain_status(self):
        try:
            from agent.alphaark_rain import RAIN_ROOT, rain_status
            if RAIN_ROOT.resolve() != (self.root_dir / "models" / RAIN_ID).resolve():
                return {"available": False, "error": "幻雨之秋与工作台目录不同"}
            return rain_status()
        except Exception as exc:
            return {"available": False, "error": f"幻雨之秋模型检查失败 {exc}"}

    def _community_native_status(self, key: str) -> dict[str, Any]:
        """按工作台 root_dir 查询社区原生模型状态，支持临时测试目录隔离。"""
        target_dir = self.root_dir / "models" / key
        if not (target_dir / "manifest.json").is_file():
            return {"available": False, "error": f"未安装 models/{key}"}
        try:
            from agent.alphaark_community import community_native_status
            return community_native_status(key, root=target_dir)
        except Exception as exc:
            return {"available": False, "error": f"{key} 状态检查异常：{exc}"}

    def _build_community_native_entry(self, key: str, status: dict[str, Any]) -> dict[str, Any]:
        """构建社区原生模型的前端展示条目，严格标注单人/通用边界与模拟器评测提示。"""
        is_solo_only = key in COMMUNITY_SOLO_NATIVE_IDS
        preferred = COMMUNITY_NATIVE_PREFERRED.get(key, ("band_bonus",))
        labels = [LABELS.get(b, b) for b in preferred]
        if key == ALPHAARK_COND_V031_ID:
            desc = "社区通用条件经济模型（3000 条件单网络，econ-v0.3.1-cond）+ 原版摆位 v0.2.0 与评分 v0.1.0，支持单人与联机。"
            econ, placement, size_mb = "0.3.1-cond", "0.2.0", 16.0
        elif key == SIRACUSA_V23_ID:
            desc = "社区叙拉古 V23 双网（ops15_env，含铃兰主动技头），仅支持单人规程 20。"
            econ, placement, size_mb = "siracusa-v23", "gen3", 13.5
        else:
            desc = "社区维多利亚 V1 双网（变形者集群 + 单自选莫菲丝），仅支持单人规程 20。原作者仅完成模拟器评测，实机运行请留意观察。"
            econ, placement, size_mb = "victoria-v1", "vic1", 13.5
        econ = str(status.get("econ") or econ)
        placement = str(status.get("placement") or placement)
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "category": "solo" if is_solo_only else "universal",
            "supports_solo": True,
            "supports_coop": not is_solo_only,
            "model_facing": False,
            "model_items": False,
            "id": key,
            "display_name": NATIVE_PROFILES[key].display_name,
            "desc": desc,
            "preferred_strategies": labels,
            "coop_fallback_ids": [] if is_solo_only else list(default_coop_fallbacks_for_model(key)),
            "first_choice": labels[0],
            "name": key,
            "size_mb": size_mb,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": f"社区原生 CPU · 经济 {econ} / 摆位 {placement} / 评分 v0.1.0",
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "variant": key,
                "economy_version": econ,
                "placement_version": placement,
                "preferred_strategy_id": preferred[0],
                "preferred_strategy_label": labels[0],
                "portable_default": False,
            },
        }

    def _build_rain_entry(self, status):
        entry = self._build_alphaark_model_entry(status)
        entry.update(
            id=RAIN_ID, name=RAIN_ID, display_name=RAIN_DISPLAY_NAME,
            arch_label="AlphaArk · hs-iter5 · 999 层观测",
            desc="幻雨之秋微调经济权重，侧重前期减漏怪。沿用原版摆位和评分，支持单人和联机。",
            size_mb=4.15,
        )
        entry["alphaark"].update(variant=RAIN_ID, economy_version="hs-iter5 · 999 层", portable_default=False)
        return entry

    def get_unified_metav3_status(self, *, carry: bool = False) -> dict[str, Any]:
        """懒加载查询独立并存的 UnifiedBrain-MetaV3 全合一自进化版状态；未安装时静默返回不可用。"""
        uni_dir = self.root_dir / "models" / UNIFIED_METAV3_ID
        if not (uni_dir / "manifest.json").is_file():
            return {"available": False, "error": "未安装 models/unified_metav3"}
        try:
            import importlib

            mod = importlib.import_module("agent.alphaark_runtime")
            engine_dir = getattr(mod, "UNIFIED_METAV3_ROOT", None)
            if engine_dir is not None and engine_dir.resolve() != uni_dir.resolve():
                return {"available": False, "error": "当前工作台与 UnifiedBrain-MetaV3 目录不同"}
            status_fn = getattr(mod, "unified_metav3_status", None)
            if not callable(status_fn):
                return {"available": False, "error": "agent.alphaark_runtime 缺少 unified_metav3_status()"}
            raw = status_fn(carry=True) if carry else status_fn()
        except Exception as exc:
            return {"available": False, "error": f"UnifiedBrain-MetaV3 状态检查异常：{exc}"}
        if not isinstance(raw, dict):
            return {"available": False, "error": "UnifiedBrain-MetaV3 状态返回值无效"}
        available = bool(raw.get("available", False))
        error = str(raw.get("error") or "").strip()
        return {"available": available, "error": "" if available else (error or "UnifiedBrain-MetaV3 未就绪")}

    def _build_unified_metav3_model_entry(self, *, carry: bool = False) -> dict[str, Any]:
        model_id = UNIFIED_CARRY_ID if carry else UNIFIED_METAV3_ID
        bonus_label = LABELS.get("band_bonus", "二重奏(复奏)")
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "category": "universal",
            "supports_solo": True,
            "supports_coop": True,
            "model_facing": False,
            "model_items": False,
            "id": model_id,
            "display_name": UNIFIED_CARRY_DISPLAY_NAME if carry else UNIFIED_METAV3_DISPLAY_NAME,
            "desc": UNIFIED_CARRY_DESC if carry else UNIFIED_METAV3_DESC,
            "preferred_strategies": [bonus_label, LABELS.get("band_amiya", "阿米娅")] if carry else [bonus_label],
            "coop_fallback_ids": list(COOP_ALPHAARK_DEFAULT_FALLBACKS),
            "first_choice": bonus_label,
            "name": model_id,
            "size_mb": 22.7,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": UNIFIED_METAV3_ARCH_LABEL,
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "variant": model_id,
                "economy_version": "V6.1 IT24" if carry else "Unified-3.19M-MetaV3",
                "placement_version": "V6.1 IT24" if carry else "Unified-SHGENRS4-MetaV3",
                "preferred_strategy_id": "band_bonus",
                "preferred_strategy_label": bonus_label,
                "portable_default": False,
            },
        }

    def get_alphaark_carry_v2_status(self) -> dict[str, Any]:
        return self._native_carry_status(ALPHAARK_CARRY_V2_ID)

    def get_alphaark_carry_v23_status(self) -> dict[str, Any]:
        return self._native_carry_status(ALPHAARK_CARRY_V23_ID)

    def _native_carry_status(self, variant: str) -> dict[str, Any]:
        directory = self.root_dir / "models" / variant
        if not (directory / "manifest.json").is_file():
            return {"available": False, "error": f"未安装 models/{variant}"}
        try:
            from agent import alphaark_runtime as engine

            if variant in CARRY_V4_PREFERRED:
                root, check = engine.CARRY_V4_ROOTS[variant], lambda: engine.carry_v4_status(variant)
            elif variant == ALPHAARK_CARRY_V23_ID:
                root, check = engine.CARRY_V23_ROOT, engine.carry_v23_status
            else:
                root, check = engine.CARRY_V2_ROOT, engine.carry_v2_status
            if root.resolve() != directory.resolve():
                return {"available": False, "error": f"当前工作台与 {variant} 目录不同"}
            raw = check()
        except Exception as exc:
            return {"available": False, "error": f"{variant} 状态检查异常：{exc}"}
        if not isinstance(raw, dict):
            return {"available": False, "error": f"{variant} 状态返回值无效"}
        available = bool(raw.get("available", False))
        error = str(raw.get("error") or "").strip()
        return {"available": available, "error": "" if available else (error or f"{variant} 未就绪")}

    def _build_native_carry_model_entry(self, variant: str) -> dict[str, Any]:
        if variant in CARRY_V4_PREFERRED:
            preferred = CARRY_V4_PREFERRED[variant]
            version = "v4-S62-IT64" if variant == ALPHAARK_CARRY_V4_AMIYA_ID else "v4-S54-IT24"
            desc = "独立经济与摆位权重。推荐" + "、".join(LABELS.get(b, b) for b in preferred) + "。切换策略时保留已选模型。"
            econ, placement = "v0.3.2-carry-" + version, "v0.2.0-carry-" + version
        elif variant == ALPHAARK_CARRY_V23_ID:
            preferred, desc = CARRY_V23_PREFERRED, ALPHAARK_CARRY_V23_DESC
            econ, placement = "v0.3.2-carry-v2.3-IT64", "v0.2.0-carry-v2.3-IT64"
        else:
            preferred, desc = ("band_bonus", "band_amiya"), ALPHAARK_CARRY_V2_DESC
            econ, placement = "v0.3.2-carry-v2-999L", "v0.2.0-carry-v2-stable"
        labels = [LABELS.get(band, band) for band in preferred]
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "category": "universal",
            "supports_solo": True,
            "supports_coop": True,
            "model_facing": False,
            "model_items": False,
            "id": variant,
            "display_name": NATIVE_PROFILES[variant].display_name,
            "desc": desc,
            "preferred_strategies": labels,
            "coop_fallback_ids": list(default_coop_fallbacks_for_model(variant)),
            "first_choice": labels[0],
            "name": variant,
            "size_mb": 13.3,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": ALPHAARK_CARRY_V2_ARCH_LABEL,
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "variant": variant,
                "economy_version": econ,
                "placement_version": placement,
                "preferred_strategy_id": preferred[0],
                "preferred_strategy_label": labels[0],
                "portable_default": False,
            },
        }

    def _build_alphaark_damaztic_model_entry(self) -> dict[str, Any]:
        dm_label = LABELS.get("band_damaztic", "变形同构(变形者集群)")
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "model_facing": False,
            "model_items": False,
            "id": ALPHAARK_DAMAZTIC_ID,
            "display_name": ALPHAARK_DAMAZTIC_DISPLAY_NAME,
            "desc": ALPHAARK_DAMAZTIC_DESC,
            "preferred_strategies": [dm_label],
            "first_choice": dm_label,
            "name": ALPHAARK_DAMAZTIC_ID,
            "size_mb": 4.37,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": ALPHAARK_DAMAZTIC_ARCH_LABEL,
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "variant": "damaztic",
                "economy_version": "v0.3.0-bloodwolf-damaztic",
                "placement_version": "v0.1.0",
                "preferred_strategy_id": "band_damaztic",
                "preferred_strategy_label": dm_label,
                "portable_default": False,
            },
        }

    def _build_alphaark_bloodwolf_model_entry(self) -> dict[str, Any]:
        top_labels = list(strategy_labels(COOP_BLOODWOLF_DEFAULT_FALLBACKS[:6]))
        first_label = top_labels[0]
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "category": "universal",
            "supports_solo": True,
            "supports_coop": True,
            "model_facing": False,
            "model_items": False,
            "id": ALPHAARK_BLOODWOLF_ID,
            "display_name": ALPHAARK_BLOODWOLF_DISPLAY_NAME,
            "desc": ALPHAARK_BLOODWOLF_DESC,
            "preferred_strategies": top_labels,
            "coop_fallback_ids": list(COOP_BLOODWOLF_DEFAULT_FALLBACKS),
            "first_choice": first_label,
            "name": ALPHAARK_BLOODWOLF_ID,
            "size_mb": 4.37,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": ALPHAARK_BLOODWOLF_ARCH_LABEL,
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "variant": "bloodwolf",
                "economy_version": "v0.3.0-bloodwolf-p2-speedstack",
                "placement_version": "v0.1.0",
                "preferred_strategy_id": COOP_BLOODWOLF_DEFAULT_FALLBACKS[0],
                "preferred_strategy_label": first_label,
                "portable_default": False,
            },
        }

    def _build_alphaark_model_entry(self, aa_st: dict[str, Any] | None = None) -> dict[str, Any]:
        aa_st = aa_st if aa_st is not None else self.get_alphaark_status()
        econ = "v" + str(aa_st.get("econ") or "0.3.2")
        placement = "v" + str(aa_st.get("placement") or "0.2.0")
        bonus_label = LABELS.get("band_bonus", "二重奏(复奏)")
        return {
            "exists": True,
            "virtual": True,
            "kind": ALPHAARK_MODEL_ID,
            "category": "universal",
            "supports_solo": True,
            "supports_coop": True,
            "model_facing": False,
            "model_items": False,
            "id": ALPHAARK_MODEL_ID,
            "display_name": ALPHAARK_DISPLAY_NAME,
            "desc": ALPHAARK_DESC.format(econ=econ, placement=placement),
            "preferred_strategies": [bonus_label],
            "coop_fallback_ids": list(COOP_ALPHAARK_DEFAULT_FALLBACKS),
            "first_choice": bonus_label,
            "name": ALPHAARK_MODEL_ID,
            "size_mb": 0.0,
            "obs_dim": 0,
            "num_actions": 0,
            "arch_label": ALPHAARK_ARCH_LABEL.format(econ=econ, placement=placement),
            "updated_at": "-",
            "alphaark": {
                "available": True,
                "error": "",
                "economy_version": econ,
                "placement_version": placement,
                "preferred_strategy_id": "band_bonus",
                "preferred_strategy_label": bonus_label,
                "portable_default": self._is_alphaark_portable_default(),
            },
        }

    def _validate_alphaark_request(
        self,
        *,
        raw_brain: str,
        raw_model: str,
        raw_focus: str,
        zone: str = "",
        game_mode: str = "",
        coop_flag: bool = False,
        play_mode: str = "",
    ) -> str | None:
        """严格校验 AlphaArk 路由与冲突约束（支持原版与血狼多策略的单人/联机通用路由，绝不静默回退）。"""
        if raw_brain.lower() == ALPHAARK_MODEL_ID:
            return "AlphaArk 须复用 onnx 路由（--brain onnx --model alphaark），不支持独立 brain 路由。"
        if raw_brain and raw_brain.lower() != "onnx":
            return f"AlphaArk 仅支持 onnx 路由，禁止与阵营或规则脚本（{raw_brain}）混用。"
        norm_parts = [p.lower() for p in raw_model.replace("\\", "/").split("/") if p]
        if "coop" in norm_parts or len(norm_parts) > 1 or raw_model not in NATIVE_IDS:
            if "coop" in norm_parts:
                return "AlphaArk 禁止拼接 models/coop/ 前缀，联机请使用 --play-mode coop --model alphaark、alphaark_stable、alphaark_bloodwolf、unified_metav3、unified_metav3_carry、alphaark_carry_v2、alphaark_carry_v23、alphaark_carry_v4_amiya、alphaark_carry_v4_bonus 或 alphaark_rain_hs5。"
            return "AlphaArk 模型标识必须为精确小写 alphaark、alphaark_stable、alphaark_bloodwolf、unified_metav3、unified_metav3_carry、alphaark_carry_v2、alphaark_carry_v23、alphaark_carry_v4_amiya、alphaark_carry_v4_bonus 或 alphaark_rain_hs5，禁止拼接 models/ 前缀、.onnx 后缀或修改大小写。"
        eff_play_mode = normalize_play_mode(play_mode, zone=zone, coop_flag=coop_flag, game_mode=game_mode)
        if raw_model == ALPHAARK_DAMAZTIC_ID and eff_play_mode == PLAY_MODE_COOP:
            return "变形者集群专精版仅支持单人专精，联机请选用原版 AlphaArk 或血狼多策略版。"
        if raw_model in COMMUNITY_SOLO_NATIVE_IDS and eff_play_mode == PLAY_MODE_COOP:
            label = NATIVE_PROFILES[raw_model].display_name
            return f"{label} 仅支持单人模式，联机请选用原版 AlphaArk 或 alphaark_cond_v031。"
        valid_game_modes = {
            "",
            "mode_single_20",
            "mode_multi_abyss",
            "mode_multi_hard",
            "mode_multi_normal",
            "mode_multi_funny",
        }
        if game_mode and game_mode not in valid_game_modes:
            return f"AlphaArk 不支持未知对局模式：{game_mode}。"
        if raw_focus:
            return "AlphaArk 不支持指定目标阵营脚本参数（focus_faction），请清空后再启动。"
        preset_state = self._ensure_preset_store().load_state()
        active_preset = extract_active_preset(preset_state)
        if preset_state.get("enabled") and active_preset:
            pname = str(active_preset.get("name") or "当前预设").strip()
            return f"AlphaArk 不支持与自定义预设阵容混用，请先关闭预设「{pname}」后再启动。"
        aa_st = self._native_status(raw_model)
        if not aa_st.get("available"):
            err = str(aa_st.get("error") or "模型或运行时未就绪").strip()
            return f"AlphaArk 引擎不可用，已拒绝启动：{err}"
        return None

    def _resolve_allowed_model_rel(self, raw: str) -> str | None:
        """
        严格白名单校验模型相对路径，仅允许：
          - 虚拟单人 AlphaArk 标识：精确小写 alphaark（仅在引擎可用时放行，绝不拼接 models/ 或 .onnx）
          - 虚拟动态转型接力标识：pivot_coop / pivot_solo（兼容 models/pivot_* 与 models/coop/pivot_coop）
          - models/<name>.onnx（或单段文件名 <name>.onnx 映射至 models/<name>.onnx）
          - models/coop/<name>.onnx
        拒绝任何绝对路径、盘符、空字节与 '..' 目录穿越。
        """
        txt = str(raw or "").strip().replace("\\", "/")
        if not txt or "\x00" in txt or ":" in txt or txt.startswith("/"):
            return None
        if txt in NATIVE_IDS:
            return txt if self._native_status(txt).get("available") else None
        if self._is_alphaark_model_intent(txt):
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
        profile = NATIVE_PROFILES.get(str(model_rel or "").strip())
        if profile is not None:
            return profile.display_name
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

    def request_program_update(self, payload: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            if payload.get("action") == "install" and (
                self._model_job["busy"] or self._attached_controller is not None
                or self._proc is not None and self._proc.poll() is None
                or live_task_running(self.debug_dir)
            ):
                return False, "请先停止实机任务并等待模型库操作完成"
            return self.program_updates.submit(payload)

    def model_library_state(self) -> dict[str, Any]:
        with self._lock:
            job = self._model_job.copy()
        if job["busy"]:
            return job
        # Snapshot first. A check finishing during list() will still trigger another poll.
        try:
            feeds = self.model_feeds.snapshot()
        except Exception:
            feeds = {"errors": {"community": "缓存读取失败，请重新检查更新"}}
        try:
            return {**job, **self.library.list(), "feeds": feeds,
                    "allow_import": not self.library.protected("local_")}
        except Exception:
            return {"busy": False, "message": "无法读取模型库，请检查目录权限或数据库。", "failed": True}

    def start_model_job(self, payload: dict[str, Any], *, upload=None) -> tuple[bool, str]:
        action = payload.get("action")
        key, version = payload.get("id", ""), payload.get("version", "")
        if upload is None and action == "check":
            if set(payload) != {"action", "automatic"} or type(payload["automatic"]) is not bool:
                return False, "模型库请求无效"
            started = self.model_feeds.request(automatic=payload["automatic"])
            return True, "正在检查模型目录" if started else "沿用现有检查结果"
        if upload is None and action == "seen":
            if (set(payload) != {"action", "source", "token"}
                    or not isinstance(payload["source"], str) or not isinstance(payload["token"], str)):
                return False, "模型库请求无效"
            if self.model_feeds.acknowledge(payload["source"], payload["token"]):
                return True, "已标记为已读"
            return False, "目录已有新变化，请刷新后重试"
        if upload is not None:
            # Only the bounded file endpoint supplies this server-owned snapshot.
            action = "import"
        elif action in ("community_install", "community_verify"):
            if (set(payload) - {"action", "id", "version"}
                    or not isinstance(key, str) or not (0 < len(key) <= 120)
                    or not isinstance(version, str) or len(version) > 64):
                return False, "模型库请求无效"
        elif (action not in ("sync", "install", "use", "verify")
                or set(payload) - {"action", "id", "version"}
                or not all(isinstance(v, str) and len(v) <= 64 for v in (key, version))
                or (action != "sync" and not key) or (action == "use" and not version)):
            return False, "模型库请求无效"
        with self._lock:
            if self._model_job["busy"]:
                return False, "上一个模型库任务还在进行中"
            if action != "sync" and (self._attached_controller is not None
                                     or (self._proc is not None and self._proc.poll() is None)
                                     or live_task_running(self.debug_dir)):
                return False, "请先停止实机任务"
            if action in ("install", "use", "import", "community_install") and self._shadow_controller is not None:
                # Manual recalculation caches sessions by path, not weight version.
                # Release idle native executables before renaming their directories.
                for brain in self._shadow_controller._brains.values():
                    if getattr(brain, "is_alphaark", False):
                        brain.runner.close()
                self._shadow_controller._brains.clear()
                self._shadow_controller._active_brain = None
            self._model_job = {"busy": True, "message": "正在处理模型库请求…", "failed": False}

        def progress(message):
            with self._lock:
                self._model_job["message"] = message

        def worker():
            failed = False
            try:
                if upload is not None:
                    path, meta = upload
                    if meta["kind"] == "package":
                        message = self.library.import_package(path, meta["sha256"])
                    else:
                        message = self.library.import_onnx(
                            path, meta["id"], meta["version"], meta["name"], meta.get("play_mode", "both"))
                elif action == "sync":
                    message = self.library.sync()
                elif action == "install":
                    message = self.library.install(key, report=progress, expected_version=version)
                elif action == "use":
                    message = self.library.use(key, version)
                elif action == "community_install":
                    message = self.library.community_install(key, report=progress)
                elif action == "community_verify":
                    message = self.library.community_verify(key)
                else:
                    message = self.library.verify(key)
            except ModelError as exc:
                failed, message = True, str(exc)
            except Exception as exc:
                failed, message = True, f"模型库操作失败（{type(exc).__name__}），请检查文件和磁盘空间"
            with self._lock:
                self._model_inspect_cache.clear()
                self._model_job = {"busy": False, "message": message, "failed": failed}
            return not failed, message

        if upload is not None:
            # Stay on this HTTP worker until the temporary snapshot can be removed.
            return worker()
        threading.Thread(target=worker, name="model-library", daemon=True).start()
        return True, "已开始模型库任务"

    def list_available_models(self) -> list[dict[str, Any]]:
        return self._models_for_mode("solo")

    def _models_for_mode(self, mode: str) -> list[dict[str, Any]]:
        """Offer installed native profiles and registered ONNX policies for this mode."""
        only_aa = (self.root_dir / "alphaark.only").is_file()
        models_dir = self.root_dir / "models"
        items: list[tuple[int, dict[str, Any]]] = []
        if only_aa:
            native_keys = (ALPHAARK_MODEL_ID,)
        elif mode == PLAY_MODE_COOP:
            native_keys = UNIVERSAL_ALPHAARK_IDS
        else:
            native_keys = SELECTABLE_SOLO_NATIVE_IDS
        for key in native_keys:
            status = self._native_status(key)
            if status.get("available"):
                items.append((NATIVE_PROFILES[key].order, self._native_entry(key, status)))
        if (not only_aa) and models_dir.is_dir():
            try:
                registered = self.library.onnx_entries()
            except Exception:
                # Keep the bundled list available even on a damaged library database.
                registered = {}
            for fname, entry in registered.items():
                scope = entry.get("play_mode", "both")
                if scope not in (mode, "both"):
                    continue
                fp = models_dir / fname
                if not fp.is_file():
                    continue
                info = self.inspect_model(fp)
                info.update(display_name=entry["name"], desc=entry["description"])
                info["category"] = "universal" if scope == "both" else scope
                info["supports_solo"] = scope != "coop"
                info["supports_coop"] = scope != "solo"
                info["coop_fallback_ids"] = list(COOP_ONNX_DEFAULT_FALLBACKS)
                order = MODEL_DISPLAY_CATALOG.get(fname, (fp.stem, "", 50, ()))[2]
                items.append((order, info))
        items.sort(key=lambda pair: (pair[0], pair[1]["name"]))
        return [info for _, info in items]

    def list_coop_models(self) -> list[dict[str, Any]]:
        return self._models_for_mode("coop")

    def discover_devices(self, *, generic: bool = False, ldplayer9: bool = False) -> dict[str, Any]:
        try:
            from run_live import _discover_targets

            # 控制台仅扫描设备，绝不调用 Toolkit.init_option 避免在桌面端进程内长期占用 debug/maafw.log 句柄
            wins, adbs = _discover_targets(init_toolkit=False)
            message = ""
            if ldplayer9 or generic:
                adbs, message = ld.scan(adbs) if ldplayer9 else generic_adb.scan(adbs)
                wins = []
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
            return {"ok": True, "win32": win_list, "adb": adb_list, "message": message}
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
        # The AlphaArk runner writes one structured line per proposed action.
        # Keep the roll-up useful between memory snapshots and after rejoining.
        action = re.match(r"^\s*\[AlphaArk\]\s+R(\d+|\?)\s+([^|\r\n]+)", line)
        state = re.match(r"^\s*\[抓包读取\]\s+生效中[：:]\s*R(\d+)\s+钱=(\d+)\s+本=(\d+)", line)
        if action or state:
            rd = (action or state).group(1)
            if str(self._live_metrics.get("round")) != rd:
                self._live_metrics.update(round=rd, steps=0, money="-", level="-", last_action="等待决策")
            if state:
                self._live_metrics.update(money=state.group(2), level=state.group(3))
            if action:
                self._live_metrics["steps"] += 1
                self._live_metrics["last_action"] = "拟执行 " + action.group(2).strip()
        if "[已发送]" in line or "[已中断]" in line or "[跳过" in line or "未生效]" in line:
            self._live_metrics["last_action"] = line.strip()
        if "[StrongholdMAA 自检报告]" in line:
            try:
                raw_json = line.split("[StrongholdMAA 自检报告]", 1)[1].strip()
                rep = json.loads(raw_json)
                if isinstance(rep, dict):
                    rep.setdefault("play_mode", str(self._current_cfg.get("play_mode") or "solo"))
                self._live_metrics["self_check"] = rep
                for key in ("round", "money", "level"):
                    self._live_metrics[key] = str(rep[key]) if rep.get(key) is not None else "-"
                summary = rep.get("resolution", "?")
                if rep.get("play_mode") == PLAY_MODE_COOP:
                    summary += " · 联机"
                if rep.get("shop_theme") == "terminal" and rep.get("shop_capacity") in (4, 5, 6):
                    summary += f" · 经典主题 · 商店 {rep['shop_capacity']} 格"
                self._live_metrics["last_action"] = f"自检完成 ({summary})"
            except Exception:
                pass

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def get_meta(self) -> dict[str, Any]:
        aa_st = self.get_alphaark_status()
        st_st = self.get_alphaark_stable_status()
        bw_st = self.get_alphaark_bloodwolf_status()
        uni_st = self.get_unified_metav3_status()
        rain_st = self._rain_status()
        carry_st = self.get_unified_metav3_status(carry=True)
        carry_v2_st = self.get_alphaark_carry_v2_status()
        carry_v23_st = self.get_alphaark_carry_v23_status()
        carry_v4 = {key: self._native_carry_status(key) for key in CARRY_V4_PREFERRED}
        community_st = {key: self._community_native_status(key) for key in COMMUNITY_NATIVE_IDS}
        portable_default = bool(aa_st.get("available") and self._is_alphaark_portable_default())
        models = self.list_available_models()
        coop_models = self.list_coop_models()
        default_model = models[0] if models else self.inspect_model()
        presets_state = self._ensure_preset_store().load_state()
        return {
            **self._meta_cache,
            "launch_preferences": load_launch_choices(self.launch_file),
            "model": default_model,
            "models": models,
            "coop_models": coop_models,
            "universal_models": [m["id"] for m in models] == [m["id"] for m in coop_models],
            "models_on_demand": (self.root_dir / "models.on-demand").is_file(),
            "default_coop_fallbacks": {
                **{key: list(default_coop_fallbacks_for_model(key)) for key in UNIVERSAL_ALPHAARK_IDS},
                "onnx": list(COOP_ONNX_DEFAULT_FALLBACKS),
            },
            "presets_state": presets_state,
            "alphaark": {
                "id": ALPHAARK_MODEL_ID,
                "exclusive": (self.root_dir / "alphaark.only").is_file(),
                "display_name": ALPHAARK_DISPLAY_NAME,
                "available": bool(aa_st.get("available")),
                "error": str(aa_st.get("error") or ""),
                "stable_available": bool(st_st.get("available")),
                "stable_error": str(st_st.get("error") or ""),
                "stable_economy_version": "v" + str(st_st.get("econ") or "0.3.0"),
                "stable_placement_version": "v" + str(st_st.get("placement") or "0.1.0") + "-stable",
                "bloodwolf_available": bool(bw_st.get("available")),
                "bloodwolf_error": str(bw_st.get("error") or ""),
                "unified_metav3_available": bool(uni_st.get("available")),
                "unified_metav3_error": str(uni_st.get("error") or ""),
                RAIN_ID + "_available": bool(rain_st.get("available")),
                RAIN_ID + "_error": str(rain_st.get("error") or ""),
                "unified_metav3_carry_available": bool(carry_st.get("available")),
                "unified_metav3_carry_error": str(carry_st.get("error") or ""),
                "alphaark_carry_v2_available": bool(carry_v2_st.get("available")),
                "alphaark_carry_v2_error": str(carry_v2_st.get("error") or ""),
                "alphaark_carry_v23_available": bool(carry_v23_st.get("available")),
                "alphaark_carry_v23_error": str(carry_v23_st.get("error") or ""),
                **{key + "_available": bool(info.get("available")) for key, info in carry_v4.items()},
                **{key + "_error": str(info.get("error") or "") for key, info in carry_v4.items()},
                **{key + "_available": bool(info.get("available")) for key, info in community_st.items()},
                **{key + "_error": str(info.get("error") or "") for key, info in community_st.items()},
                "portable_default": portable_default,
                "economy_version": "v" + str(aa_st.get("econ") or "0.3.2"),
                "placement_version": "v" + str(aa_st.get("placement") or "0.2.0"),
                "preferred_strategy_id": "band_bonus",
                "preferred_strategy_label": LABELS.get("band_bonus", "二重奏(复奏)"),
            },
            "default_model_id": ALPHAARK_MODEL_ID if portable_default else "",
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

    def _live_packet_status(self, snap: dict[str, Any] | None) -> dict[str, Any] | None:
        """上局快照用于连打和复盘，只有本次进程写出的通道读数可用于实时告警。"""
        if not snap or snap.get("empty") or snap.get("perception_mode") != "packet_fast":
            return None
        packet = snap.get("packet_status")
        if not isinstance(packet, dict) or not packet:
            return None
        with self._lock:
            if (
                self._status != "running"
                or self._current_cfg.get("perception_mode") != "packet_fast"
                or self._proc is None
                or self._proc.poll() is not None
                or self._task_started_at is None
            ):
                return None
            started = self._task_started_at
        try:
            ts = float(snap.get("ts"))
        except (TypeError, ValueError, OverflowError):
            return None
        return packet if math.isfinite(ts) and ts >= started else None

    def get_status(self, since_seq: int = 0) -> dict[str, Any]:
        snap = self.get_ai_memory_state()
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
            task_started_at = self._task_started_at if alive else None
            live_packet_status = self._live_packet_status(snap)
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
            "task_started_at": task_started_at,
            "syncing": syncing,
            "config": cfg,
            "metrics": metrics,
            "manual": self.get_manual_control(),
            "preset_summary": build_preset_summary(preset_state),
            "active_preset": extract_active_preset(preset_state),
            "ai_memory": snap,
            "live_packet_status": live_packet_status,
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

    def capture_frame(
        self,
        device: str = "auto",
        adb_address: str = "",
        ld_touch: str = "auto",
        *,
        play_mode: str = "",
    ) -> tuple[bool, str]:
        """快速抓取一帧当前游戏实机画面（运行中则直接提示已开启实时画面流；保留当前记忆不重置）。"""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True, "任务运行中已开启实时截屏流（约每 1.2 秒自动刷新）！"
        payload: dict[str, Any] = {
            "mode": "check",
            "device": device,
            "adb_address": adb_address,
            "reset_memory": False,
        }
        if play_mode:
            payload["play_mode"] = play_mode
        if device == "ldplayer9":
            payload["ld_touch"] = ld_touch
        return self.start_task(payload)

    def start_task(self, payload: dict[str, Any]) -> tuple[bool, str]:
        with self._lock:
            if self._model_job["busy"]:
                return False, "请等待模型库任务完成后再启动"
            if self.program_updates.snapshot()["action"] in ("install", "unpack"):
                return False, "请等待程序更新操作完成后再启动"
            if self._proc is not None and self._proc.poll() is None:
                return False, "已有实机任务正在运行，请先点击「紧急停止」再启动新任务。"

            if self._log_reader is not None and self._log_reader.is_alive():
                return False, "上一任务正在收尾，请稍后再试。"
            if live_task_running(self.debug_dir):
                return False, "另一个实机任务正在运行，已保留其对局和暂停状态。"

            mode = str(payload.get("mode") or "check")
            if mode not in ("check", "dry", "single", "auto", "advisor"):
                return False, f"非法运行模式：{mode}"
            perception_mode = str(payload.get("perception_mode") or "ocr").strip().lower()
            if perception_mode not in VALID_PERCEPTION_MODES:
                return False, f"非法感知模式：{perception_mode}"
            packet_source, ps_err = _validate_packet_source(payload.get("packet_source"))
            if ps_err is not None or packet_source is None:
                return False, ps_err or "非法的抓包数据源参数"
            if perception_mode == "packet_fast" and packet_source in ("", "auto"):
                packet_source = "live://auto"
            packet_engine = str(payload.get("packet_engine") or "native").strip().lower()
            if packet_engine not in ("native", "node"):
                return False, "不支持的抓包后端，请选择原生或 Node.js。"
            if perception_mode != "packet_fast":
                packet_engine = "native"
            if packet_engine == "node":
                from agent.packet_bridge import node_backend, probe_node_sidecar
                try:
                    node_backend(packet_source)
                except ValueError as exc:
                    return False, str(exc)
                probe = probe_node_sidecar()
                if not probe["available"]:
                    return False, f"Node.js {probe['message']}，请补齐组件或切回原生。"
            if (perception_mode == "packet_fast" and packet_engine == "native"
                    and packet_source.lower() in ("live://npcap", "live://etw")):
                problem = _missing_capture_channel(packet_source.lower(), self.probe_packet_capture(force=True))
                if problem:
                    return False, problem
            device = str(payload.get("device") or "auto")
            if device not in ("auto", "adb", "win32", "adb-generic", "adb-native", "ldplayer9"):
                return False, "未知的设备通道，请重新选择。"
            try:
                adb_address = generic_adb.local_address(str(payload.get("adb_address") or ""))
            except ValueError as exc:
                return False, str(exc)
            ld_touch = str(payload.get("ld_touch") or "auto")
            if device == "ldplayer9":
                if not adb_address.startswith("emulator-"):
                    return False, "请先扫描并选择雷电 9 实例。"
                if ld_touch not in ld.TOUCH_MODES:
                    return False, "无效的雷电 9 触控方式。"
            elif ld_touch != "auto":
                return False, "只有雷电 9 通道支持指定雷电触控方式。"
            elif adb_address and device not in ("adb-generic", "adb-native"):
                return False, "指定模拟器实例时请选择「原生 ADB」「通用 ADB」或「雷电 9」。"
            raw_brain = str(payload.get("brain") or "").strip()
            brain = StrongholdAgentController._normalize_brain_mode(payload.get("brain"))
            raw_focus = str(payload.get("focus_faction") or "").strip()
            valid_cores = set(self._meta_cache.get("core_covenants") or ())
            focus_faction = raw_focus if raw_focus in valid_cores else ""
            model_sel = str(payload.get("model_path") or "").strip()
            if (self.root_dir / "alphaark.only").is_file() and model_sel != ALPHAARK_MODEL_ID:
                return False, "此版本仅运行 AlphaArk，请检查是否完整解压并重新扫描模型"
            play_mode = normalize_play_mode(
                payload.get("play_mode"),
                zone=payload.get("zone") or payload.get("brain_zone"),
                coop_flag=bool(payload.get("coop")),
                game_mode=payload.get("game_mode"),
            )
            strategy_fallbacks = parse_strategy_fallbacks(payload.get("strategy_fallbacks"))
            is_alphaark_req = (
                raw_brain.lower() == ALPHAARK_MODEL_ID
                or self._is_alphaark_model_intent(model_sel)
            )
            if is_alphaark_req:
                zone = str(payload.get("zone") or payload.get("brain_zone") or "").strip().lower()
                game_mode = str(payload.get("game_mode") or "").strip()
                err_msg = self._validate_alphaark_request(
                    raw_brain=raw_brain,
                    raw_model=model_sel,
                    raw_focus=raw_focus,
                    zone=zone,
                    game_mode=game_mode,
                    coop_flag=bool(payload.get("coop")),
                    play_mode=play_mode,
                )
                if err_msg:
                    return False, err_msg
                brain = "onnx"
                if model_sel not in NATIVE_IDS:
                    model_sel = ALPHAARK_MODEL_ID
            try:
                selected_mode = route_decision_mode(brain, model_sel, payload.get("decision_mode"))
            except ValueError as exc:
                return False, str(exc)
            if brain == "onnx" and not is_alphaark_req:
                if not model_sel:
                    avail = [
                        m
                        for m in (self.list_coop_models() if play_mode == PLAY_MODE_COOP else self.list_available_models())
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
                    if not resolved_rel and mode != "check" and (self.root_dir / "models.on-demand").is_file():
                        return False, "请先在模型库安装并选用模型，或在单人模式下选择规则脚本"
                    if not resolved_rel and mode != "check" and payload.get("model_path") and selected_mode == MODEL:
                        return False, "未找到选定的 ONNX 模型，请重新扫描。AI 原始决策不会改用其他模型"
                    model_sel = resolved_rel or "models/best.onnx"
                    try:
                        self.library.check_play_mode(model_sel, play_mode)
                    except ModelError as exc:
                        return False, str(exc)
            elif brain != "onnx":
                model_sel = f"{brain}:{focus_faction or 'auto'}"
            selectable = brain == "onnx" and model_sel not in NATIVE_IDS
            prefer_hotkeys = bool(payload.get("prefer_hotkeys", True))
            auto_next = bool(payload.get("auto_next", True))
            farm_badges = mode == "auto" and payload.get("farm_badges") is True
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
            lock_strategy = bool(payload.get("lock_strategy", False)) and bool(
                strategy_id and strategy_id.lower() not in ("auto", "default")
            )
            if farm_badges and lock_strategy:
                return False, "自动刷角标需要在刷满后切换策略，请先解除手选锁定"
            map_id = str(payload.get("map_id") or "").strip()
            avoid = payload.get("avoid_covenants")
            if isinstance(avoid, list):
                avoid_list = [str(x).strip() for x in avoid if str(x).strip()]
            else:
                avoid_list = sorted(DEFAULT_AVOID_COVENANTS)

            # 工作台保留用户选择，原始模型进程不接收阵营偏好。
            effective_avoid = [] if selected_mode == MODEL else avoid_list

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
                (",".join(effective_avoid) if effective_avoid else "none"),
            ]
            if selectable:
                cmd.extend(["--decision-mode", selected_mode])
            cmd.extend(["--perception-mode", perception_mode])
            if packet_source:
                cmd.extend(["--packet-source", packet_source])
            if adb_address:
                cmd.extend(["--adb-address", adb_address])
            if device == "ldplayer9":
                cmd.extend(["--ld-touch", ld_touch])
            if focus_faction:
                cmd.extend(["--focus-faction", focus_faction])
            if not prefer_hotkeys:
                cmd.append("--no-hotkeys")
            if not auto_next:
                cmd.append("--no-auto-next")
            if farm_badges:
                cmd.append("--farm-badges")
            if strategy_id:
                cmd.extend(["--strategy", strategy_id])
            if lock_strategy:
                cmd.append("--lock-strategy")
            if play_mode == PLAY_MODE_COOP:
                cmd.extend(["--play-mode", PLAY_MODE_COOP])
                if strategy_fallbacks:
                    cmd.extend(["--strategy-fallbacks", ",".join(strategy_fallbacks)])
            if map_id:
                cmd.extend(["--map", map_id])
            if packet_engine == "node":
                cmd.extend(["--packet-engine", "node"])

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
                    if mode == "auto":
                        mc_reset["pause_before_ready"] = False
                    self._write_manual_control(mc_reset)
            except OSError as exc:
                return False, f"初始化手动控制失败：{exc}"
            # 与 agent 的快照 ts 使用相同的毫秒精度。
            started_at = round(time.time(), 3)
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.root_dir),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                # 使用原始二进制管道，避免按行读取时因半行或未关闭的写端永久阻塞。
                bufsize=0,
                env=env,
                creationflags=creationflags,
            )
            self._job_guard.bind(self._proc)
            self._task_started_at = started_at
            self._status = "running"
            self._current_cfg = {
                "mode": mode,
                "perception_mode": perception_mode,
                "packet_source": packet_source,
                "device": device,
                "brain": brain,
                **({"decision_mode": selected_mode} if selectable else {}),
                "model_path": model_sel,
                "focus_faction": focus_faction,
                "prefer_hotkeys": prefer_hotkeys,
                "auto_next": auto_next,
                "farm_badges": farm_badges,
                "reset_memory": reset_memory,
                "ui_scale": ui_scale,
                "packet_engine": packet_engine,
                "play_mode": play_mode,
                "strategy_id": strategy_id,
                "lock_strategy": lock_strategy,
                "strategy_fallbacks": list(strategy_fallbacks) if play_mode == PLAY_MODE_COOP else [],
                "map_id": map_id,
                "avoid_covenants": avoid_list,
                "effective_avoid_covenants": effective_avoid,
            }
            self._live_metrics["steps"] = 0
            self._live_metrics["self_check"] = None
            if mode == "check":
                self._live_metrics.update(round="-", money="-", level="-")
            self._live_metrics["last_action"] = f"已启动 ({mode})"
            proc = self._proc

            if brain in RULE_BRAIN_MODES:
                engine_label = ASTRA_LABEL if brain == "astra" else (NANA_LABEL if brain == "nana" else "纯规则专家引擎")
                model_label = f"{engine_label}({'专精·' + focus_faction if focus_faction else '通才自动选阵'})"
            else:
                model_label = self._model_display_label(model_sel)
            if selectable:
                model_label = f"{model_label} · {DECISION_LABELS[selected_mode]}"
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
        if any(k in line for k in ("⚠️", "[WRN]", "防呆", "熔断", "🛑", "跳过", "未生效", "待复核", "已中断",
                                   "[安全暂停]", "[自动对账触发]", "[抓包回退]", "取消触控")):
            return "warn"
        if any(k in line for k in ("✅", "自检报告", "[升本已确认]", "[对局结算]", "[自动对账自愈]")):
            return "ok"
        return "info"

    def _pump_process_output(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            for raw in _live_output_lines(proc):
                line = _ANSI_COLOUR.sub("", raw.rstrip("\r\n"))
                if not line or self._is_noisy_mumu_ipc_line(line):
                    continue
                if _SKIPPED_GPU.fullmatch(line.strip()):
                    self.append_log("warn", f"[显卡检测] 读取设备路径失败，已跳过该显卡并继续检测。{line}")
                else:
                    self.append_log(self._process_log_level(line), line)
        except (OSError, ValueError) as exc:
            self.append_log("error", f"实机日志读取失败：{exc}")
        finally:
            if proc.stdout is not None and hasattr(proc.stdout, "close"):
                try:
                    proc.stdout.close()
                except OSError:
                    pass
            code = proc.wait()
            try:
                from agent.packet_capture import signal_active_live_capture_stop

                signal_active_live_capture_stop(debug_dir=self.debug_dir, wait_timeout=0.5)
            except Exception:
                pass
            with self._lock:
                try:
                    self.append_log("system", f"⏹️ 实机任务已退出（退出码={code}）。")
                    cleanup_debug_cache(self.debug_dir)
                    self._get_debug_cache_mb(force=True)
                except OSError as exc:
                    self.append_log("warn", f"实机收尾清理失败：{exc}")
                finally:
                    if self._proc is proc:
                        self._proc = None
                        self._log_reader = None
                        self._status = "idle"

    def stop_task(self) -> tuple[bool, str]:
        with self._lock:
            proc = self._proc
            if proc is None:
                self._status = "idle"
            else:
                reader = self._log_reader
                self._status = "stopping"
        if proc is None:
            try:
                if not live_task_running(self.debug_dir):
                    from agent.packet_capture import signal_active_live_capture_stop

                    signal_active_live_capture_stop(debug_dir=self.debug_dir, wait_timeout=0.5)
            except Exception:
                pass
            return True, "当前没有运行中的任务。"
        self.append_log("warn", "🛑 正在紧急停止实机任务...")
        try:
            from agent.packet_capture import signal_active_live_capture_stop

            if signal_active_live_capture_stop(debug_dir=self.debug_dir, wait_timeout=1.2):
                self.append_log("info", "📡 已向原生抓包器下发停止信号（live.stop），确保安全释放抓包会话。")
        except Exception:
            pass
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
        source = os.environ.get("STRONGHOLD_MODEL_SOURCE", "").strip()
        if not source:
            try:
                source = (self.root_dir / "config" / "model_source.local.txt").read_text(encoding="utf-8-sig").strip()
            except FileNotFoundError:
                return False, "同步前请设置 STRONGHOLD_MODEL_SOURCE 或填写 config/model_source.local.txt。"
            except (OSError, UnicodeError):
                return False, "无法读取本机模型同步配置，请检查文件权限和编码。"
        source = source.rstrip("/")
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*:(?:[A-Za-z]:)?/[^\\\r\n]+", source):
            return False, "模型同步地址格式错误，请使用 SSH 别名和远端 runs 绝对路径。"

        with self._lock:
            if self._syncing or (self._sync_proc is not None and self._sync_proc.poll() is None):
                return False, "正在同步模型，请稍候..."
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
                            "v8_v311_solo20_free_gen_u1000/checkpoints/upd_0800.onnx",
                            "v8_v311_pivot_generalist_w22/ppo_stage2/checkpoints/best.onnx",
                            "v7_2801_generalist/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "全阵营通用兜底",
                        "best.onnx",
                        (
                            "v6_4_stable_ppo/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "卡西米尔(2.8.01)",
                        "kazimierz_v7_grid.onnx",
                        (
                            "v7_2801_kazimierz/checkpoints/best.onnx",
                            "v7_big_kazimierz_nowaste/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "谢拉格(2.8.01)",
                        "kjerag_v7_grid.onnx",
                        (
                            "v7_2801_kjerag/checkpoints/best.onnx",
                            "v7_big_kjerag_nowaste/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "炎(2.8.01)",
                        "yan_v7_grid.onnx",
                        (
                            "v7_2801_yan/checkpoints/best.onnx",
                            "v7_big_yan_grid/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "伊比利亚(2.8.01)",
                        "iberia_v7_grid.onnx",
                        (
                            "v7_2801_iberia/checkpoints/best.onnx",
                            "v7_big_iberia_grid/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "阿戈尔(2.8.01)",
                        "aegir_v7_grid.onnx",
                        (
                            "v7_2801_aegir/checkpoints/best.onnx",
                            "v7_big_aegir_grid/checkpoints/best.onnx",
                        ),
                    ),
                    (
                        "乌萨斯(V7无废金)",
                        "ursus_v7_grid.onnx",
                        ("v7_big_ursus_nowaste/checkpoints/best.onnx",),
                    ),
                    (
                        "萨尔贡(V7无废金)",
                        "sargon_v7_grid.onnx",
                        ("v7_big_sargon_nowaste/checkpoints/best.onnx",),
                    ),
                    (
                        "莱塔尼亚(V7无废金)",
                        "leithanien_v7_grid.onnx",
                        ("v7_big_leithanien_nowaste/checkpoints/best.onnx",),
                    ),
                    (
                        "维多利亚(V7)",
                        "victoria_v7_grid.onnx",
                        ("v7_big_victoria_grid/checkpoints/best.onnx",),
                    ),
                    (
                        "叙拉古(V7)",
                        "siracusa_v7_grid.onnx",
                        ("v7_big_siracusa_grid/checkpoints/best.onnx",),
                    ),
                ]
                synced_count = 0
                for label, local_name, remotes in sync_plan:
                    dst_file = self.model_path if local_name == "best.onnx" else (models_dir / local_name)
                    for relative in remotes:
                        self.append_log("info", f"📡 正在同步 [{label}] ...")
                        # scp 的输出可能包含远端地址、本地用户目录和密钥文件名。
                        p = subprocess.Popen(
                            ["scp", "-o", "ConnectTimeout=8", "-o", "BatchMode=yes", "--", f"{source}/{relative}", str(tmp_dst)],
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        )
                        self._job_guard.bind(p)
                        with self._lock:
                            self._sync_proc = p
                        try:
                            p.wait(timeout=90.0)
                            reason = f"scp 退出码 {p.returncode}" if p.returncode else "文件为空或不存在"
                        except subprocess.TimeoutExpired:
                            p.kill()
                            p.wait()
                            reason = "scp 传输超时（90s）"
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
                        self.append_log("warn", f"未拉取到 {label}：{reason}")
                if synced_count == 0:
                    self.append_log("error", "❌ 未能拉取到模型，请检查同步配置、SSH 连接和训练进度。")
            except Exception as exc:
                self.append_log("error", f"❌ 同步模型过程发生异常：{type(exc).__name__}")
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
        return True, "已开始从训练机同步 ONNX 模型"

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
                if sid and sid not in VALID_STRATEGY_IDS:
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

        if "map_id" not in locked:
            # 旧快照在未识图时也会填入影子环境的随机初始地图。纠正其他字段不能把它锁定。
            if match_d.get("map_locked") is False:
                ctrl.match_map_id = None
            elif match_d.get("map_id") in self._catalog.maps:
                ctrl.match_map_id = str(match_d["map_id"])
        if "strategy_id" not in locked and "strategy_id" in match_d:
            sid = str(match_d.get("strategy_id") or "").strip()
            if sid == "":
                ctrl.match_strategy_id = None
            elif sid in VALID_STRATEGY_IDS:
                ctrl.match_strategy_id = sid
        if "play_mode" in match_d and match_d.get("play_mode") is not None:
            ctrl.set_play_mode(normalize_play_mode(match_d.get("play_mode")))
        if "alphaark_handoff_model" in match_d:
            hm = str(match_d.get("alphaark_handoff_model") or "").strip()
            ctrl._match_alphaark_handoff_model = hm or None
            ctrl._match_alphaark_handoff_reason = str(match_d.get("alphaark_handoff_reason") or "").strip()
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

    def _resolve_predict_brain(self, ctrl: StrongholdAgentController, selection: Any = None) -> Any:
        ctrl._preset_path = self.presets_file
        # 待机重算读取当前下拉框。实机任务仍使用启动时的配置，不能被界面临时切换。
        cfg = self._current_cfg
        if (isinstance(selection, dict)
                and (selection.get("brain") in ("onnx", *RULE_BRAIN_MODES)
                     or str(selection.get("brain") or "").strip().lower() == ALPHAARK_MODEL_ID
                     or self._is_alphaark_model_intent(selection.get("model_path")))
                and self._attached_controller is None and (self._proc is None or self._proc.poll() is not None)):
            cfg = selection
        raw_cfg_brain = str(cfg.get("brain") or "").strip()
        cfg_mp = str(cfg.get("model_path") or "").strip()
        snap = self.get_ai_memory_state()
        snap_match = snap.get("match") if isinstance(snap, dict) and isinstance(snap.get("match"), dict) else {}
        has_cfg_mode = (
            any(cfg.get(k) not in (None, "") for k in ("play_mode", "zone", "brain_zone", "game_mode"))
            or bool(cfg.get("coop"))
        )
        if has_cfg_mode:
            eff_play_mode = normalize_play_mode(
                cfg.get("play_mode"),
                zone=cfg.get("zone") or cfg.get("brain_zone"),
                coop_flag=bool(cfg.get("coop")),
                game_mode=cfg.get("game_mode"),
            )
        else:
            snap_pm = snap_match.get("play_mode")
            ctrl_pm = getattr(ctrl, "_play_mode", None)
            eff_play_mode = normalize_play_mode(
                snap_pm if isinstance(snap_pm, str) and snap_pm.strip() else (ctrl_pm if isinstance(ctrl_pm, str) else None)
            )
        eff_diff = "mode_multi_abyss" if eff_play_mode == PLAY_MODE_COOP else None
        if raw_cfg_brain.lower() == ALPHAARK_MODEL_ID or self._is_alphaark_model_intent(cfg_mp):
            err_msg = self._validate_alphaark_request(
                raw_brain=raw_cfg_brain,
                raw_model=cfg_mp,
                raw_focus=str(cfg.get("focus_faction") or "").strip(),
                zone=str(cfg.get("zone") or cfg.get("brain_zone") or "").strip().lower(),
                game_mode=str(cfg.get("game_mode") or "").strip(),
                coop_flag=bool(cfg.get("coop")),
                play_mode=eff_play_mode,
            )
            if err_msg:
                raise ValueError(err_msg)
            target_aa = (
                cfg_mp
                if cfg_mp in NATIVE_IDS
                else ALPHAARK_MODEL_ID
            )
            if eff_diff:
                return ctrl._get_brain("onnx", target_aa, difficulty_mode=eff_diff)
            return ctrl._get_brain("onnx", target_aa)

        cfg_brain = StrongholdAgentController._normalize_brain_mode(cfg.get("brain"))
        if cfg_brain in RULE_BRAIN_MODES:
            raw_focus = str(cfg.get("focus_faction") or "").strip()
            if not raw_focus:
                raw_mp = str(cfg.get("model_path") or "").strip()
                if raw_mp.lower().startswith(f"{cfg_brain}:"):
                    raw_focus = raw_mp.split(":", 1)[1].strip()
            focus = raw_focus if raw_focus in self._meta_cache["core_covenants"] else None
            return ctrl._get_brain(
                cfg_brain,
                f"{cfg_brain}:{focus or 'auto'}",
                focus_faction=focus,
            )

        selected_mode = route_decision_mode(cfg_brain, cfg_mp, cfg.get("decision_mode"))
        if cfg_mp == "auto":
            cfg_mp, _ = ctrl.resolve_specialist_model_path(
                "models/best.onnx", models_dir=self.root_dir / "models",
                avoid_covenants=[] if selected_mode == MODEL else cfg.get("avoid_covenants"),
            )
            if Path(cfg_mp).is_absolute():
                cfg_mp = Path(cfg_mp).relative_to(self.root_dir).as_posix()
        selected: Path | None = None
        if cfg_mp and cfg_mp != "auto":
            resolved_rel = self._resolve_allowed_model_rel(cfg_mp)
            if resolved_rel in self._VIRTUAL_PIVOT_LABELS:
                return ctrl._get_brain("onnx", resolved_rel, decision_mode=selected_mode)
            if not resolved_rel and selected_mode == MODEL:
                raise DecisionUnavailable("未找到选定模型，未切换其他模型或规则引擎")
            if resolved_rel:
                selected = self.root_dir / resolved_rel
        if selected is None and self.model_path.is_file() and self.model_path.name != "best.onnx":
            selected = self.model_path
        if selected is None:
            entries = self.list_coop_models() if eff_play_mode == PLAY_MODE_COOP else self.list_available_models()
            avail = [m for m in entries if m.get("exists") and int(m.get("obs_dim") or 0) > 0]
            v7_avail = [m for m in avail if int(m.get("obs_dim") or 0) in (2119, 1227)]
            if v7_avail:
                selected = self.root_dir / str(v7_avail[0]["id"])
            elif avail:
                selected = self.root_dir / str(avail[0]["id"])
            elif self.model_path.is_file():
                selected = self.model_path

        if selected is not None and selected.is_file():
            self.library.check_play_mode(selected, eff_play_mode)
            if eff_diff:
                brain = ctrl._get_brain("onnx", str(selected), decision_mode=selected_mode, difficulty_mode=eff_diff)
            else:
                brain = ctrl._get_brain("onnx", str(selected), decision_mode=selected_mode)
            if getattr(brain, "session", None) is not None:
                return brain
        if selected_mode == MODEL and (cfg_mp or raw_cfg_brain == "onnx"):
            raise DecisionUnavailable("重算缺少可用的 ONNX 模型，未改用规则动作")
        return ctrl._get_brain("rule", "rule:auto")

    def apply_ai_memory_patch(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        # 仅本次重算使用，不写入持久化记忆覆盖文件。
        selection = None
        if isinstance(raw_payload, dict) and "predict_config" in raw_payload:
            raw_payload = dict(raw_payload)
            selection = raw_payload.pop("predict_config")
        patch, trigger_predict, err = self._validate_ai_memory_payload(raw_payload)
        if err is not None or patch is None:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": err or "参数校验失败"}

        with self._lock:
            if trigger_predict and self._model_job["busy"]:
                return False, int(HTTPStatus.CONFLICT), {"ok": False, "error": "请等待模型库任务完成后再重算"}
            self._canonicalize_unlock_patch(patch)
            ctrl = self._get_or_create_shadow_controller()
            effective_locked = self._compute_effective_locked(ctrl, patch)
            if self._attached_controller is None:
                self._hydrate_shadow_from_disk_if_newer(ctrl, effective_locked=effective_locked)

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
                try:
                    brain = self._resolve_predict_brain(ctrl, selection)
                except ValueError as exc:
                    return False, int(HTTPStatus.CONFLICT), {"ok": False, "error": str(exc)}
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

            # 参数和模型均通过校验后再写入。重算配置错误时保留之前的纠正内容。
            self._write_memory_override_atomic(patch)
            res = ctrl.apply_memory_override(patch)
            snap = res.get("ai_memory") or ctrl.build_ai_memory_snapshot(phase="手动记忆覆盖")

            predicted_action: dict[str, Any] | None = None
            if trigger_predict and brain is not None and getattr(brain, "is_alphaark", False) is True:
                from agent.alphaark_runtime import AlphaArkError
                try:
                    predicted_action = brain.preview_correction(ctrl)
                    snap["decision"] = dict(brain.last_decision)
                except AlphaArkError as exc:
                    predicted_action = dict(action="—", confidence=0, engine="AlphaArk", logit=None,
                                            desc=f"已保存纠正，重算需要完整休整画面。{exc}")
                self._live_metrics["last_action"] = predicted_action["desc"]
            elif trigger_predict and brain is not None:
                try:
                    act, conf = brain.predict_action()
                except DecisionUnavailable as exc:
                    return False, int(HTTPStatus.CONFLICT), {
                        "ok": False, "saved": True, "ai_memory": snap,
                        "error": f"纠正已保存，未生成新的 AI 动作。{exc}",
                    }
                snap["decision"] = dict(brain.last_decision)
                act_i = int(act)
                predicted_action = {
                    "action": act_i,
                    "decision_mode": brain.last_decision.get("decision_mode"),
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

    def get_roi_config_payload(
        self, *, aspect_mode_preview: str | None = None,
        shop_expanded: bool = True, ui_scale: float = 1.0,
    ) -> dict[str, Any]:
        return self._roi_preview.payload(
            self.debug_img, self._roi_store.load(), aspect_mode_preview=aspect_mode_preview,
            shop_expanded=shop_expanded, ui_scale=ui_scale,
        )

    def preview_roi_draft(self, raw_obj: Any) -> dict[str, Any]:
        """预览草稿只计算几何位置，绝不写入校准文件或修改运行中任务。"""
        if not isinstance(raw_obj, dict) or not isinstance(raw_obj.get("config"), dict):
            raise ValueError("缺少识别区草稿")
        frame_id = raw_obj.get("frame_id")
        if frame_id is not None and not isinstance(frame_id, str):
            raise ValueError("无效的校准画面编号")
        return self._roi_preview.payload(
            self.debug_img, raw_obj["config"], frame_id=frame_id,
            shop_expanded=raw_obj.get("shop_expanded", True) is not False,
        )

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

    @staticmethod
    def _default_overlay_config() -> dict[str, Any]:
        return {
            "offset_x": 0,
            "offset_y": 0,
            "click_through": True,
            "target_filter": "",
        }

    def get_overlay_config(self) -> dict[str, Any]:
        with self._lock:
            cfg = dict(self._overlay_config)
            try:
                if self.overlay_config_file.is_file():
                    raw = json.loads(self.overlay_config_file.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        ox = self._strict_int(raw.get("offset_x"))
                        oy = self._strict_int(raw.get("offset_y"))
                        if ox is not None:
                            cfg["offset_x"] = max(-2000, min(2000, ox))
                        if oy is not None:
                            cfg["offset_y"] = max(-2000, min(2000, oy))
                        if "click_through" in raw and isinstance(raw["click_through"], bool):
                            cfg["click_through"] = bool(raw["click_through"])
                        if "target_filter" in raw and isinstance(raw["target_filter"], str):
                            cfg["target_filter"] = raw["target_filter"].strip()[:120]
                        self._overlay_config = dict(cfg)
            except Exception:
                pass
            return cfg

    def update_overlay_config(self, raw_payload: Any) -> tuple[bool, int, dict[str, Any]]:
        if not isinstance(raw_payload, dict) or not raw_payload:
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "请求体必须为非空 JSON 对象"}
        allowed_keys = {"offset_x", "offset_y", "click_through", "target_filter"}
        if not any(k in allowed_keys for k in raw_payload):
            return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "未提供有效悬浮窗配置字段"}
        with self._lock:
            cfg = self.get_overlay_config()
            if "offset_x" in raw_payload:
                ox = self._strict_int(raw_payload.get("offset_x"))
                if ox is None or not (-2000 <= ox <= 2000):
                    return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "offset_x 必须为 -2000 到 2000 的整数"}
                cfg["offset_x"] = ox
            if "offset_y" in raw_payload:
                oy = self._strict_int(raw_payload.get("offset_y"))
                if oy is None or not (-2000 <= oy <= 2000):
                    return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "offset_y 必须为 -2000 到 2000 的整数"}
                cfg["offset_y"] = oy
            if "click_through" in raw_payload:
                ct = self._strict_bool(raw_payload.get("click_through"))
                if ct is None:
                    return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "click_through 必须为布尔值"}
                cfg["click_through"] = ct
            if "target_filter" in raw_payload:
                tf = raw_payload.get("target_filter")
                if tf is None:
                    cfg["target_filter"] = ""
                elif not isinstance(tf, str) or any(c in tf for c in ("\x00", "\r", "\n")) or len(tf.strip()) > 120:
                    return False, int(HTTPStatus.BAD_REQUEST), {"ok": False, "error": "target_filter 非法或超过长度上限"}
                else:
                    cfg["target_filter"] = tf.strip()
            self._overlay_config = dict(cfg)
            self.overlay_config_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.overlay_config_file.with_name(f"{self.overlay_config_file.stem}.tmp.{os.getpid()}.json")
            try:
                tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(str(tmp), str(self.overlay_config_file))
            finally:
                if tmp.is_file():
                    try:
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
        return True, int(HTTPStatus.OK), {"ok": True, "config": cfg, "status": self.get_overlay_status()}

    def get_overlay_status(self) -> dict[str, Any]:
        cfg = self.get_overlay_config()
        avail = _check_overlay_available(self.root_dir)
        with self._lock:
            proc = self._overlay_proc
            running = proc is not None and proc.poll() is None
            if proc is not None and not running:
                self._overlay_proc = None
            err = self._overlay_error
        if not avail and not err:
            err = "当前环境未安装 PySide6，透明悬浮窗不可用"
        elif avail and err == "当前环境未安装 PySide6，透明悬浮窗不可用":
            err = ""
        return {
            "available": bool(avail),
            "running": bool(running),
            "click_through": bool(cfg.get("click_through", True)),
            "window_match_kind": "active" if running else "not_found",
            "offset_x": int(cfg.get("offset_x", 0)),
            "offset_y": int(cfg.get("offset_y", 0)),
            "target_filter": str(cfg.get("target_filter", "")),
            "error": str(err),
        }

    def stop_overlay(self) -> None:
        with self._lock:
            proc = self._overlay_proc
            self._overlay_proc = None
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=1.0)
            except Exception:
                pass

    def toggle_overlay(self, raw_payload: Any = None, *, api_url: str = "") -> tuple[bool, int, dict[str, Any]]:
        payload = raw_payload if isinstance(raw_payload, dict) else {}
        action = str(payload.get("action") or "").strip().lower()
        enabled_opt = payload.get("enabled")
        with self._lock:
            proc = self._overlay_proc
            is_running = proc is not None and proc.poll() is None
            if proc is not None and not is_running:
                self._overlay_proc = None

        if action == "stop" or enabled_opt is False or (not action and enabled_opt is None and is_running):
            self.stop_overlay()
            return True, int(HTTPStatus.OK), {
                "ok": True,
                "running": False,
                "status": self.get_overlay_status(),
            }

        if is_running:
            return True, int(HTTPStatus.OK), {
                "ok": True,
                "running": True,
                "status": self.get_overlay_status(),
            }

        if not _check_overlay_available(self.root_dir):
            msg = "当前环境未安装 PySide6，透明悬浮窗不可用"
            with self._lock:
                self._overlay_error = msg
            return False, int(HTTPStatus.SERVICE_UNAVAILABLE), {
                "ok": False,
                "running": False,
                "error": msg,
                "status": self.get_overlay_status(),
            }

        script = self.root_dir / "overlay_window.py"
        if not script.is_file():
            script = _ROOT / "overlay_window.py"
        cfg = self.get_overlay_config()
        eff_api = str(api_url or "http://127.0.0.1:8765").rstrip("/")
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            str(script),
            "--api",
            eff_api,
            "--offset-x",
            str(int(cfg["offset_x"])),
            "--offset-y",
            str(int(cfg["offset_y"])),
        ]
        if cfg.get("target_filter"):
            cmd.extend(["--target-filter", str(cfg["target_filter"])])
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc_new = subprocess.Popen(
                cmd,
                cwd=str(script.parent),
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            self._job_guard.bind(proc_new)
        except Exception as exc:
            msg = f"启动悬浮窗子进程失败：{exc}"
            with self._lock:
                self._overlay_error = msg
            return False, int(HTTPStatus.INTERNAL_SERVER_ERROR), {
                "ok": False,
                "running": False,
                "error": msg,
                "status": self.get_overlay_status(),
            }
        with self._lock:
            self._overlay_proc = proc_new
            self._overlay_error = ""
        return True, int(HTTPStatus.OK), {
            "ok": True,
            "running": True,
            "status": self.get_overlay_status(),
        }

    def get_overlay_state(self) -> dict[str, Any]:
        snap = self.get_ai_memory_state()
        cfg_pm = str(self._current_cfg.get("perception_mode") or "ocr")
        ov_cfg = self.get_overlay_config()
        if not isinstance(snap, dict):
            return {
                "empty": True,
                "round": None,
                "map_id": "",
                "map_locked": False,
                "shop_expanded": False,
                "play_mode": "solo",
                "is_battle": False,
                "board_mirrored": False,
                "bench_shifted_right": False,
                "routes": [],
                "board_cells": [],
                "shop_cards": [],
                "bench_slots": [],
                "battle_prediction": None,
                "hand_advice": None,
                "exusiai_mood": "idle",
                "perception_mode": cfg_pm,
                "packet_status": None,
                "packet_trace": None,
                "overlay_config": ov_cfg,
            }

        match = snap.get("match") if isinstance(snap.get("match"), dict) else {}
        ocr = snap.get("ocr") if isinstance(snap.get("ocr"), dict) else {}
        board = snap.get("board") if isinstance(snap.get("board"), dict) else {}
        map_id = str(match.get("map_id") or "").strip()
        map_locked = bool(match.get("map_locked", bool(map_id)))
        routes: list[dict[str, Any]] = []
        if map_id:
            for m_item in self._meta_cache.get("maps") or ():
                if isinstance(m_item, dict) and str(m_item.get("id") or "") == map_id:
                    routes = list(m_item.get("routes") or ())
                    break
        board_cells = board.get("cells") if isinstance(board.get("cells"), list) else []
        shop_cards = snap.get("shop") if isinstance(snap.get("shop"), list) else []
        bench_slots = snap.get("bench_slots") if isinstance(snap.get("bench_slots"), list) else []
        battle_prediction = snap.get("battle_prediction") if isinstance(snap.get("battle_prediction"), dict) else None
        hand_advice = snap.get("hand_advice") if isinstance(snap.get("hand_advice"), dict) else None
        exusiai_mood = str(snap.get("exusiai_mood") or "idle")
        perception_mode = str(snap.get("perception_mode") or cfg_pm or "ocr")
        packet_status = self._live_packet_status(snap)
        if packet_status is None and snap.get("packet_status"):
            exusiai_mood = "idle"
        packet_trace = snap.get("packet_trace") if isinstance(snap.get("packet_trace"), dict) else None
        rnd = ocr.get("round")

        has_board_units = any(isinstance(c, dict) and (c.get("live_occupied") or c.get("name")) for c in board_cells)
        has_shop = any(isinstance(s, dict) and not s.get("bought", True) and s.get("name") for s in shop_cards)
        has_bench = any(isinstance(b, dict) and (b.get("occupied") or b.get("name")) for b in bench_slots)
        empty = not (
            bool(map_id)
            or has_board_units
            or has_shop
            or has_bench
            or battle_prediction is not None
            or hand_advice is not None
            or rnd is not None
        )
        return {
            "empty": empty,
            "round": rnd,
            "map_id": map_id,
            "map_locked": map_locked,
            "shop_expanded": bool(ocr.get("shop_expanded", False)),
            "play_mode": match.get("play_mode") or "solo",
            "is_battle": ocr.get("is_battle") is True,
            "board_mirrored": ocr.get("board_mirrored") is True,
            "bench_shifted_right": ocr.get("bench_shifted_right") is True,
            "routes": routes,
            "board_cells": board_cells,
            "shop_cards": shop_cards,
            "bench_slots": bench_slots,
            "battle_prediction": battle_prediction,
            "hand_advice": hand_advice,
            "exusiai_mood": exusiai_mood,
            "perception_mode": perception_mode,
            "packet_status": packet_status,
            "packet_trace": packet_trace,
            "overlay_config": ov_cfg,
        }

    def probe_packet_capture(self, *, force: bool = False) -> dict[str, Any]:
        """探测本机实机纯被动抓包环境（Npcap / ETW / TUN 隧道 / 模拟器），供前端免填端口自动展示。"""
        try:
            from agent.packet_capture import probe_live_capture_environment

            native = dict(probe_live_capture_environment(force=bool(force)))
            try:
                from agent.packet_bridge import probe_node_sidecar
                native["node"] = probe_node_sidecar()
            except (OSError, ImportError) as exc:
                native["node"] = {"available": False, "message": f"可选组件未就绪，{exc}"}
            return native
        except Exception as exc:
            return {
                "ok": False,
                "capturer_ready": False,
                "npcap_ready": False,
                "etw_ready": False,
                "is_admin": False,
                "recommended_backend": "auto",
                "recommended_source": "live://auto",
                "recommended_if": "",
                "recommended_label": "抓包环境自检失败，建议切换 OCR 模式",
                "ports_spec": "6000-6009,6100-6109",
                "egress_ip": "",
                "tun_detected": False,
                "tun_name": "",
                "emulator_detected": False,
                "emulator_name": "",
                "proxy_proc": "Arknights.exe",
                "adapters": [],
                "error": str(exc),
            }

    def read_theme_asset(self, raw_name: Any) -> tuple[bytes | None, int, str]:
        name = str(raw_name or "").strip()
        if (
            not name
            or any(tok in name for tok in ("/", "\\", "..", "\x00"))
            or name not in ALLOWED_THEME_ASSETS
        ):
            return None, int(HTTPStatus.BAD_REQUEST), "非法的主题资源名称"
        for base_dir in (self.ui_dir / "assets", _ROOT / "ui" / "assets"):
            if not base_dir.is_dir():
                continue
            try:
                base_res = base_dir.resolve()
                cand = base_dir / name
                if not cand.exists() or cand.is_symlink() or not cand.is_file():
                    continue
                if cand.resolve().parent != base_res:
                    continue
                return cand.read_bytes(), int(HTTPStatus.OK), ""
            except OSError:
                continue
        return None, int(HTTPStatus.NOT_FOUND), f"主题资源不存在：{name}"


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
    upload_lock = threading.Lock()

    class _BadHttpRequest(ValueError):
        pass

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status)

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
            try:
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                # 切页或退出时，客户端可能已取消状态轮询。只结束本连接，不重放请求。
                self.close_connection = True

        def _parse_content_length(self, limit: int = _MAX_BODY_BYTES) -> int:
            raw_cl = self.headers.get("Content-Length")
            if raw_cl is None or not str(raw_cl).strip():
                return 0
            try:
                length = int(str(raw_cl).strip())
            except (TypeError, ValueError) as exc:
                raise _BadHttpRequest("请求头 Content-Length 非法") from exc
            if length < 0:
                raise _BadHttpRequest("请求头 Content-Length 不能为负数")
            if length > limit:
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

        @staticmethod
        def _is_loopback_host(host_val: str) -> bool:
            h = str(host_val or "").strip().lower()
            if h.startswith("[") and h.endswith("]"):
                h = h[1:-1]
            if h in ("127.0.0.1", "localhost", "::1", "::ffff:127.0.0.1"):
                return True
            if h.startswith("127."):
                parts = h.split(".")
                return len(parts) == 4 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts)
            return False

        def _validate_origin_url(self, raw_url: str, *, allow_path: bool = False) -> bool:
            txt = str(raw_url or "").strip()
            if not txt or txt.lower() == "null":
                return False
            try:
                p = urlparse(txt)
            except ValueError:
                return False
            if p.scheme not in ("http", "https"):
                return False
            if p.username or p.password:
                return False
            if not allow_path and ((p.path not in ("", "/")) or p.params or p.query or p.fragment):
                return False
            if not p.hostname or not self._is_loopback_host(p.hostname):
                return False
            try:
                origin_port = p.port
            except ValueError:
                return False
            if origin_port is None:
                origin_port = 443 if p.scheme == "https" else 80
            try:
                srv_port = int(self.server.server_address[1])
            except Exception:
                srv_port = 0
            if srv_port > 0 and origin_port != srv_port:
                return False
            return True

        def _check_local_origin(self) -> tuple[bool, str]:
            """校验本机回环来源与 Origin/Referer/Sec-Fetch-Site，防止跨站 CSRF 触发实机触控。"""
            client_ip = str(self.client_address[0] or "") if self.client_address else ""
            if not self._is_loopback_host(client_ip):
                return False, f"拒绝非本机来源访问（client={client_ip or 'unknown'}）"
            raw_host = str(self.headers.get("Host") or "").strip()
            if raw_host:
                try:
                    hp = urlparse(f"http://{raw_host}")
                    if not hp.hostname or not self._is_loopback_host(hp.hostname):
                        return False, f"非法 Host 头：{raw_host}"
                except ValueError:
                    return False, f"非法 Host 头：{raw_host}"
            sec_site = str(self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_site and sec_site not in ("same-origin", "none"):
                return False, f"拒绝跨站请求（Sec-Fetch-Site={sec_site}）"
            raw_origin = self.headers.get("Origin")
            if raw_origin is not None:
                if not self._validate_origin_url(raw_origin, allow_path=False):
                    return False, f"非法 Origin 来源：{raw_origin}"
            raw_referer = self.headers.get("Referer")
            if raw_referer is not None and str(raw_referer).strip():
                if not self._validate_origin_url(raw_referer, allow_path=True):
                    return False, f"非法 Referer 来源：{raw_referer}"
            return True, ""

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
            # Only bundled top-level assets are public. A custom UI root may
            # override a bundled module, but cannot publish arbitrary files.
            if re.fullmatch(r"/ui/[A-Za-z0-9_-]+\.(?:js|css)", path):
                name = path.rsplit("/", 1)[1]
                bundled = _ROOT / "ui" / name
                asset = ctrl.ui_dir / name
                if not asset.is_file():
                    asset = bundled
                if (not bundled.is_file() or bundled.is_symlink()
                        or asset.resolve().parent != asset.parent.resolve()):
                    self._send_bytes(b"UI asset missing", "text/plain", HTTPStatus.NOT_FOUND)
                    return
                mime = "text/css" if name.endswith(".css") else "text/javascript"
                self._send_bytes(asset.read_bytes(), mime + "; charset=utf-8")
                return
            if path in ("/api/model-library", "/api/program-updates"):
                valid, message = self._check_local_origin()
                if not valid:
                    self._send_json({"error": message}, HTTPStatus.FORBIDDEN)
                    return
                self._send_json(ctrl.model_library_state() if path == "/api/model-library"
                                else ctrl.program_updates.snapshot())
                return
            if path == "/api/meta":
                self._send_json(ctrl.get_meta())
                return
            if path == "/api/devices":
                device = parse_qs(parsed.query).get("device")
                if device == ["ldplayer9"]:
                    self._send_json(ctrl.discover_devices(ldplayer9=True))
                elif device in (["adb-generic"], ["adb-native"]):
                    self._send_json(ctrl.discover_devices(generic=True))
                else:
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
            if path == "/api/overlay-state":
                self._send_json(ctrl.get_overlay_state())
                return
            if path == "/api/overlay/status":
                self._send_json(ctrl.get_overlay_status())
                return
            if path == "/api/packet/probe":
                qs = parse_qs(parsed.query)
                raw_ref = (qs.get("refresh") or qs.get("force") or ["0"])[0].strip().lower()
                force_probe = raw_ref in ("1", "true", "yes")
                self._send_json(ctrl.probe_packet_capture(force=force_probe))
                return
            if path == "/api/theme-asset":
                qs = parse_qs(parsed.query)
                asset_name = (qs.get("name") or [""])[0]
                data, code, err_msg = ctrl.read_theme_asset(asset_name)
                if data is None:
                    self._send_json({"ok": False, "error": err_msg}, code)
                    return
                mime = "image/png" if asset_name.lower().endswith(".png") else "image/svg+xml; charset=utf-8"
                self._send_bytes(data, mime, HTTPStatus.OK, cache_control="public, max-age=3600")
                return
            if path == "/api/presets":
                qs = parse_qs(parsed.query)
                mid = (qs.get("map_id") or [""])[0]
                self._send_json(ctrl.get_presets_payload(map_id=mid or None))
                return
            if path == "/api/roi-frame":
                frame_id = (parse_qs(parsed.query).get("id") or [""])[0]
                png = ctrl._roi_preview.png(frame_id)
                self._send_bytes(png or b"", "image/png", HTTPStatus.OK if png else HTTPStatus.NOT_FOUND)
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

        def _model_upload(self, *, preview: bool) -> None:
            valid, message = self._check_local_origin()
            origin = self.headers.get("Origin") or ""
            same_origin = origin == "http://" + (self.headers.get("Host") or "")
            if (not valid or not same_origin or self.headers.get_content_type() != model_upload.MEDIA_TYPE
                    or self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) != 1):
                self._send_json({"error": message or "仅支持本机工作台的文件选择"}, HTTPStatus.FORBIDDEN)
                return
            if ctrl.library.protected("local_"):
                self._send_json({"error": "精简版不支持本地导入"}, HTTPStatus.FORBIDDEN)
                return
            length = self._parse_content_length(model_upload.MAX_UPLOAD)
            if not upload_lock.acquire(blocking=False):
                self._send_json({"error": "请等待上一次模型传输完成"}, HTTPStatus.CONFLICT)
                return
            try:
                self.connection.settimeout(30)
                with model_upload.receive(self.rfile, length, preview=preview) as upload:
                    if preview:
                        self._send_json(model_upload.preview_package(upload[0]))
                    else:
                        ok, msg = ctrl.start_model_job({}, upload=upload)
                        self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
            except ModelError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except OSError:
                self._send_json({"error": "无法接收文件，请检查磁盘空间并重试"}, HTTPStatus.BAD_REQUEST)
            finally:
                upload_lock.release()

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            try:
                if path in ("/api/model-library/preview", "/api/model-library/import"):
                    self._model_upload(preview=path.endswith("/preview"))
                    return
                if path == "/api/program-updates":
                    valid, message = self._check_local_origin()
                    if (not valid or self.headers.get_content_type() != "application/json"
                            or self.headers.get("Origin") != "http://" + (self.headers.get("Host") or "")
                            or self.headers.get("X-Stronghold-Update") != "1"):
                        self._send_json({"error": message or "请使用本机工作台更新"}, HTTPStatus.FORBIDDEN)
                        return
                    self._parse_content_length(limit=2048)
                    body, err = self._read_json_strict()
                    if err or body is None:
                        self._send_json({"error": err}, HTTPStatus.BAD_REQUEST)
                        return
                    ok, msg = ctrl.request_program_update(body)
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/model-library":
                    valid, message = self._check_local_origin()
                    if not valid or self.headers.get_content_type() != "application/json":
                        self._send_json({"error": message or "需要 JSON 请求"}, HTTPStatus.FORBIDDEN)
                        return
                    body, err = self._read_json_strict()
                    if err:
                        self._send_json({"error": err}, HTTPStatus.BAD_REQUEST)
                        return
                    ok, msg = ctrl.start_model_job(body)
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.ACCEPTED if ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/start":
                    ok, msg = ctrl.start_task(self._read_json())
                    self._send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
                    return
                if path == "/api/capture-frame":
                    body = self._read_json()
                    ok, msg = ctrl.capture_frame(
                        str(body.get("device") or "auto"), str(body.get("adb_address") or ""),
                        str(body.get("ld_touch") or "auto"),
                        play_mode=str(body.get("play_mode") or ""),
                    )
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
                if path == "/api/launch-settings":
                    ok_orig, orig_err = self._check_local_origin()
                    if not ok_orig:
                        self._send_json({"ok": False, "error": orig_err}, HTTPStatus.FORBIDDEN)
                        return
                    try:
                        save_launch_choices(ctrl.launch_file, self._read_json())
                    except OSError:
                        self._send_json({"ok": False, "error": "工作台设置保存失败"}, HTTPStatus.INTERNAL_SERVER_ERROR)
                        return
                    self._send_json({"ok": True})
                    return
                if path == "/api/manual/settings":
                    ok_orig, orig_err = self._check_local_origin()
                    if not ok_orig:
                        self._send_json({"ok": False, "error": orig_err}, HTTPStatus.FORBIDDEN)
                        return
                    ok, msg, st = ctrl.update_manual_control(self._read_json())
                    self._send_json({"ok": ok, "message": msg, "manual": st})
                    return
                if path == "/api/manual/command":
                    ok_orig, orig_err = self._check_local_origin()
                    if not ok_orig:
                        self._send_json({"ok": False, "error": orig_err}, HTTPStatus.FORBIDDEN)
                        return
                    ok, msg, st = ctrl.enqueue_manual_command(self._read_json())
                    self._send_json({"ok": ok, "message": msg, "manual": st}, HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST)
                    return
                if path == "/api/manual/tap":
                    ok_orig, orig_err = self._check_local_origin()
                    if not ok_orig:
                        self._send_json({"ok": False, "error": orig_err}, HTTPStatus.FORBIDDEN)
                        return
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.manual_tap(raw_obj)
                    self._send_json(resp_obj, status_code)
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
                if path in ("/api/roi-config/preview", "/api/roi-config/read"):
                    raw_obj, read_err = self._read_json_strict()
                    try:
                        if read_err is not None:
                            raise ValueError(read_err)
                        result = (ctrl._roi_preview.read_draft(raw_obj) if path == "/api/roi-config/read"
                                  else ctrl.preview_roi_draft(raw_obj))
                    except RuntimeError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)
                        return
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, HTTPStatus.BAD_REQUEST)
                        return
                    self._send_json(result)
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
                if path == "/api/overlay/toggle":
                    ok_orig, orig_err = self._check_local_origin()
                    if not ok_orig:
                        self._send_json({"ok": False, "error": orig_err}, HTTPStatus.FORBIDDEN)
                        return
                    length = self._parse_content_length()
                    body: dict[str, Any] = {}
                    if length > 0:
                        raw_bytes = self.rfile.read(length)
                        try:
                            parsed_body = json.loads(raw_bytes.decode("utf-8"))
                        except Exception:
                            self._send_json({"ok": False, "error": "请求体不是合法的 UTF-8 JSON"}, HTTPStatus.BAD_REQUEST)
                            return
                        if not isinstance(parsed_body, dict):
                            self._send_json({"ok": False, "error": "请求体顶层必须为 JSON 对象"}, HTTPStatus.BAD_REQUEST)
                            return
                        body = parsed_body
                    srv_host, srv_port = self.server.server_address[:2]
                    conn_host = "127.0.0.1" if str(srv_host) in ("", "0.0.0.0", "*") else str(srv_host)
                    _ok, status_code, resp_obj = ctrl.toggle_overlay(body, api_url=f"http://{conn_host}:{int(srv_port)}")
                    self._send_json(resp_obj, status_code)
                    return
                if path == "/api/overlay/config":
                    ok_orig, orig_err = self._check_local_origin()
                    if not ok_orig:
                        self._send_json({"ok": False, "error": orig_err}, HTTPStatus.FORBIDDEN)
                        return
                    raw_obj, read_err = self._read_json_strict()
                    if read_err is not None:
                        self._send_json({"ok": False, "error": read_err}, HTTPStatus.BAD_REQUEST)
                        return
                    _ok, status_code, resp_obj = ctrl.update_overlay_config(raw_obj)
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
    parser = argparse.ArgumentParser(description="StrongholdMAA 图形前端控制台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8765, help="监听端口")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    args = parser.parse_args()

    ctrl = StrongholdWebController()  # 只在启动任务时按前端选项清空记忆
    server = create_server(args.host, args.port, controller=ctrl)
    atexit.register(lambda: server.controller.stop_task())  # type: ignore[attr-defined]
    url = f"http://{args.host}:{args.port}/"
    atexit.register(lambda: server.controller.stop_overlay())  # type: ignore[attr-defined]
    print("=" * 68, flush=True)
    print(f"🐱 StrongholdMAA 图形控制台已启动：{url}", flush=True)
    print("   默认全十阵营开放（不避开任何阵营）；关闭本窗口即可安全退出。", flush=True)
    print("=" * 68, flush=True)

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n🛑 正在关闭控制台并安全停止后台任务...", flush=True)
        server.controller.stop_task()  # type: ignore[attr-defined]
        server.controller.stop_overlay()  # type: ignore[attr-defined]
        server.shutdown()
    finally:
        server.controller.stop_overlay()  # type: ignore[attr-defined]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
