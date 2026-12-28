# SPDX-License-Identifier: GPL-3.0-or-later
"""两套受信任社区原生 Rust CPU 运行器的构建合规与真实进程协议对拍测试。"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

def _env_dir(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_dir() else None


DIST_DIR = _env_dir("STRONGHOLD_COMMUNITY_RUNNERS_DIST")
COMMUNITY_MODELS_ROOT = _env_dir("STRONGHOLD_COMMUNITY_MODELS_DIR")
ALPHAARK_DATA_ROOT = _env_dir("STRONGHOLD_BASE_ALPHAARK_DIR")
COND_WEIGHTS_ROOT = (
    COMMUNITY_MODELS_ROOT / "jiyideshenke_alphaark_cond_v031"
    if COMMUNITY_MODELS_ROOT is not None
    else None
)
SIRACUSA_WEIGHTS_ROOT = (
    COMMUNITY_MODELS_ROOT / "jayzili_siracusa_v23"
    if COMMUNITY_MODELS_ROOT is not None
    else None
)
VICTORIA_WEIGHTS_ROOT = (
    COMMUNITY_MODELS_ROOT / "jayzili_victoria_v1"
    if COMMUNITY_MODELS_ROOT is not None
    else None
)

_SKIP_NO_DIST = pytest.mark.skipif(
    DIST_DIR is None,
    reason="未设置有效环境变量 STRONGHOLD_COMMUNITY_RUNNERS_DIST，跳过运行器产物校验测试",
)
_SKIP_NO_ALL_ASSETS = pytest.mark.skipif(
    not (DIST_DIR and COMMUNITY_MODELS_ROOT and ALPHAARK_DATA_ROOT),
    reason=(
        "未设置有效环境变量 STRONGHOLD_COMMUNITY_RUNNERS_DIST / "
        "STRONGHOLD_COMMUNITY_MODELS_DIR / STRONGHOLD_BASE_ALPHAARK_DIR，"
        "跳过真实运行器进程对拍测试"
    ),
)


def _forbidden_path_tokens() -> tuple[str, ...]:
    """生成不含硬编码个人字面量的通用敏感路径检测模式，并动态加入当前用户名。"""
    tokens = [
        "runner-build",
        "c:\\users\\",
        "c:/users/",
        "\\appdata\\",
        "/appdata/",
        "\\.cargo\\",
        "/.cargo/",
        "\\.gemini\\",
        "/.gemini/",
        "brain\\",
        "brain/",
        "gcc\\bin",
        "gcc/bin",
        "nvcuda.dll",
        "nvrtc64_120_0.dll",
    ]
    for candidate in (os.environ.get("USERNAME", ""), Path.home().name):
        name = candidate.strip().lower()
        if len(name) >= 2 and name not in {"root", "user", "admin"}:
            tokens.append(name)
    return tuple(dict.fromkeys(tokens))


def _dist_dir() -> Path:
    if DIST_DIR is None:
        raise RuntimeError("未设置有效环境变量 STRONGHOLD_COMMUNITY_RUNNERS_DIST")
    return DIST_DIR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_shared_alphaark_data(dst: Path) -> None:
    """复制共享的 2.8.01 游戏数据、基础表和摆位评分器到隔离测试目录。"""
    dst.mkdir(parents=True, exist_ok=True)
    for rel in ("tables_v3_1_1.json", "diy_v3_1_1.json", "placement-scorer-v0.1.0.bin"):
        shutil.copy2(ALPHAARK_DATA_ROOT / rel, dst / rel)
    shutil.copytree(ALPHAARK_DATA_ROOT / "data", dst / "data", dirs_exist_ok=True)
    shutil.copytree(ALPHAARK_DATA_ROOT / "training", dst / "training", dirs_exist_ok=True)


def _extract_zip(zip_path: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dst)


def _call_runner(exe: Path, requests: list[dict], *, extra_env: dict[str, str] | None = None) -> list[dict]:
    """启动真实运行器子进程，按 api:1 JSON-lines 协议依次发送请求并校验响应结构。"""
    env = os.environ.copy()
    # 故意注入污染环境变量，验证运行器启动时主动隔离并清空外部开关。
    env.update(
        {
            "SH_DATA_DIR": r"Z:\poisoned_data_dir",
            "SH_TABLES": r"Z:\poisoned_tables.json",
            "ECON_BAND": "band_poisoned",
            "OPS15_MAIN": "poisonedShip",
            "OPS15_GPU": "1",
        }
    )
    if extra_env:
        env.update(extra_env)
    payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n"
    proc = subprocess.run(
        [str(exe)],
        input=payload,
        text=True,
        encoding="utf-8",
        capture_output=True,
        cwd=str(exe.parent.parent),
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"运行器异常退出 rc={proc.returncode}\nstderr:\n{proc.stderr}"
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == len(requests), (
        f"响应行数不匹配：期望 {len(requests)}，实际 {len(lines)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    replies = []
    for raw in lines:
        obj = json.loads(raw)
        assert obj.get("api") == 1, obj
        replies.append(obj)
    return replies


def _assert_all_finite_rank(res: dict) -> None:
    assert math.isfinite(res["value"]), res
    ranked = res["ranked"]
    assert isinstance(ranked, list) and len(ranked) >= 1, res
    for row in ranked:
        assert math.isfinite(row["logit"]), row
        assert "kind" in row, row


def _assert_valid_layout(res: dict, expected_uids: set[int]) -> None:
    plan = res["plan"]
    assert isinstance(plan, list) and len(plan) == len(expected_uids), res
    seen_uids = set()
    seen_cells = set()
    for item in plan:
        seen_uids.add(item["uid"])
        cell = tuple(item["cell"])
        assert 0 <= cell[0] <= 6 and 0 <= cell[1] <= 3, item
        assert cell not in seen_cells, plan
        seen_cells.add(cell)
        assert item["dir"] in ("up", "right", "down", "left"), item
    assert seen_uids == expected_uids, (seen_uids, expected_uids)
    for score in res.get("scores", []):
        assert math.isfinite(score), res


@_SKIP_NO_DIST
def test_built_executables_contain_zero_local_build_paths(tmp_path: Path) -> None:
    """校验产物清单哈希、零本机构建路径泄露、零 CUDA DLL 引用及合规 GPL 源码包。"""
    dist = _dist_dir()
    manifest_path = dist / "build_manifest.json"
    assert manifest_path.is_file(), f"缺少构建清单：{manifest_path}"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    expected_zips = (
        "runtime-community-cond.zip",
        "runtime-community-siracusa.zip",
        "AlphaArk-cond-source.zip",
        "Siracusa-AI-source.zip",
    )
    for name in expected_zips:
        p = dist / name
        assert p.is_file(), f"缺少构建产物：{p}"
        meta = manifest["artifacts"][name]
        assert p.stat().st_size == meta["bytes"], name
        assert _sha256(p) == meta["sha256"], name

    # 检查运行包二进制不含本机构建路径、用户名或 GPU 动态库引用。
    for runner_key, zip_name in (
        ("cond", "runtime-community-cond.zip"),
        ("siracusa", "runtime-community-siracusa.zip"),
    ):
        extracted = tmp_path / runner_key
        _extract_zip(dist / zip_name, extracted)
        exe = extracted / "alphaark_cpu.exe"
        assert exe.is_file(), f"{zip_name} 缺少 alphaark_cpu.exe"
        assert _sha256(exe) == manifest["runners"][runner_key]["exe_sha256"]
        raw = exe.read_bytes().lower()
        for token in _forbidden_path_tokens():
            for codec in ("utf-8", "utf-16-le"):
                needle = token.lower().encode(codec)
                assert needle not in raw, f"{zip_name} 的 alphaark_cpu.exe 命中敏感字符串 {token!r} ({codec})"
        if runner_key == "siracusa":
            assert (extracted / "data" / "gain.json").is_file()

    # 检查两份 GPL 源码归档包含许可证、声明、构建说明、脚本与适配源码。
    for src_zip, adapter_name in (
        ("AlphaArk-cond-source.zip", "alphaark_cpu_cond.rs"),
        ("Siracusa-AI-source.zip", "siracusa_cpu.rs"),
    ):
        with zipfile.ZipFile(dist / src_zip, "r") as zf:
            names = set(zf.namelist())
        assert "LICENSE" in names, src_zip
        assert "NOTICE.md" in names, src_zip
        assert "BUILD.txt" in names, src_zip
        assert "build_community_runners.py" in names, src_zip
        assert f"engine/src/bin/{adapter_name}" in names or adapter_name in names, src_zip


@_SKIP_NO_ALL_ASSETS
def test_cond_runner_protocol_and_condition_sensitivity(tmp_path: Path) -> None:
    """真实进程验证 cond 运行器协议全集，并确认切换 band/bans 会可复现地改变输出。"""
    dist = _dist_dir()
    stage = tmp_path / "cond"
    _copy_shared_alphaark_data(stage)
    _extract_zip(dist / "runtime-community-cond.zip", stage)
    for name in ("cur", "cur.json", "placement-v0.2.0.genrs"):
        shutil.copy2(COND_WEIGHTS_ROOT / name, stage / name)

    base_seat = {
        "api": 1,
        "op": "rank",
        "round": 6,
        "level": 3,
        "money": 10,
        "hp": 25,
        "cap": 6,
        "upgrade": 4,
        "free": 0,
        "frozen": False,
        "map": "m02",
        "boss": "boss_1",
        "band": "band_bonus",
        "bans": ["yanShip", "egirShip", "sargonShip", "victoriaShip", "kjeragShip"],
        "layers": {"siracusaShip": 6, "swiftShip": 2},
        "board": [
            {"uid": 101, "name": "拉普兰德", "cell": [2, 1], "dir": "right", "items": []},
            {"uid": 102, "name": "奥斯塔", "cell": [3, 2], "dir": "right", "items": []},
        ],
        "bench": [
            {"uid": 103, "name": "忍冬", "slot": 0, "items": []},
        ],
        "bag": [],
        "shop": [
            {"idx": 0, "kind": "chess", "name": "角峰"},
            {"idx": 1, "kind": "chess", "name": "灰喉"},
            {"idx": 2, "kind": "equipment", "name": "动能单手弩"},
        ],
    }

    seat_alt_band = {**base_seat, "band": "band_gain"}
    seat_alt_bans = {
        **base_seat,
        "bans": ["siracusaShip", "kazimierzShip", "ursusShip", "iberiaShip", "lethaniaShip"],
    }
    seat_empty_bans = {**base_seat, "bans": []}
    seat_no_bans = {k: v for k, v in base_seat.items() if k != "bans"}
    promo_seat = {
        **base_seat,
        "promo": True,
        "width": 3,
        "shop": [
            {"idx": 0, "kind": "chess", "name": "拉普兰德"},
            {"idx": 1, "kind": "chess", "name": "奥斯塔"},
            {"idx": 2, "kind": "chess", "name": "忍冬"},
        ],
    }
    layout_seat = {
        **base_seat,
        "op": "layout",
        "seed": 42,
        "include_current": True,
        "match_identical": True,
    }
    tiles_seat = {**base_seat, "op": "tiles"}

    reqs = [
        {"api": 1, "op": "status"},
        {"api": 1, "op": "catalog"},
        tiles_seat,
        base_seat,
        base_seat,
        seat_alt_band,
        seat_alt_bans,
        seat_empty_bans,
        seat_no_bans,
        promo_seat,
        layout_seat,
    ]
    replies = _call_runner(stage / "alphaark_cpu.exe", reqs)
    for r in replies:
        assert "error" not in r, r

    status = replies[0]["result"]
    assert status["econ"] == "0.3.1-cond"
    assert status["placement"] == "0.2.0"
    assert status["scorer"] == "0.1.0"
    assert status["names"] > 50 and status["items"] > 10

    catalog = replies[1]["result"]
    assert "拉普兰德" in catalog["operators"]
    assert len(catalog["items"]) > 10

    tiles = replies[2]["result"]["tiles"]
    assert isinstance(tiles, list) and len(tiles) >= 8

    res_base_1 = replies[3]["result"]
    res_base_2 = replies[4]["result"]
    res_band = replies[5]["result"]
    res_bans = replies[6]["result"]
    res_empty_bans = replies[7]["result"]
    res_no_bans = replies[8]["result"]
    res_promo = replies[9]["result"]
    res_layout = replies[10]["result"]

    for r in (res_base_1, res_base_2, res_band, res_bans, res_empty_bans, res_no_bans, res_promo):
        _assert_all_finite_rank(r)

    # 相同输入必须完全可复现。
    assert res_base_1["value"] == res_base_2["value"]
    assert [x["logit"] for x in res_base_1["ranked"]] == [x["logit"] for x in res_base_2["ranked"]]

    def _signature(res: dict) -> tuple:
        by_idx = {x["index"]: x["logit"] for x in res["ranked"]}
        return (res["value"], tuple(by_idx[k] for k in sorted(by_idx)))

    assert _signature(res_base_1) != _signature(res_band), "切换 band 后 rank 输出未变化"
    assert _signature(res_base_1) != _signature(res_bans), "切换 bans 后 rank 输出未变化"
    # 空 bans=[] 与省略 bans 均编码未知 core_mask=0，须逐位一致且与合法 5 禁不同。
    assert _signature(res_empty_bans) == _signature(res_no_bans), "空 bans 与省略 bans 输出不一致"
    assert _signature(res_empty_bans) != _signature(res_base_1), "空 bans 与 5 禁 bans 输出未区分"

    _assert_valid_layout(res_layout, {101, 102})
    assert "candidates" in res_layout and len(res_layout["candidates"]) >= 1


@_SKIP_NO_ALL_ASSETS
def test_siracusa_and_victoria_shared_runner_protocol_and_suzuran_head(tmp_path: Path) -> None:
    """同一份 siracusa 运行器分别挂载 siracusa-v23 与 victoria-v1，并验证铃兰主动技头。"""
    dist = _dist_dir()
    base_bin_dir = tmp_path / "shared_bin"
    _extract_zip(dist / "runtime-community-siracusa.zip", base_bin_dir)
    shared_exe_sha = _sha256(base_bin_dir / "alphaark_cpu.exe")

    def _stage_profile(folder: str, src_root: Path, profile: dict, copy_files: list[str]) -> Path:
        stage = tmp_path / folder
        _copy_shared_alphaark_data(stage)
        shutil.copytree(base_bin_dir, stage, dirs_exist_ok=True)
        for rel in copy_files:
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_root / rel, target)
        (stage / "runner_profile.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        assert _sha256(stage / "alphaark_cpu.exe") == shared_exe_sha
        return stage

    sir_stage = _stage_profile(
        "siracusa_v23",
        SIRACUSA_WEIGHTS_ROOT,
        {
            "profile": "siracusa_v23",
            "econ_file": "siracusa-v23.bin",
            "econ_spec": "siracusa-v23.json",
            "placement_file": "placement/gen3.genrs",
            "placement_version": "gen3",
            "main_bond": "siracusaShip",
            "gain_file": "data/gain.json",
        },
        ["siracusa-v23.bin", "siracusa-v23.json", "placement/gen3.genrs"],
    )

    vic_stage = _stage_profile(
        "victoria_v1",
        VICTORIA_WEIGHTS_ROOT,
        {
            "profile": "victoria_v1",
            "econ_file": "victoria-v1.bin",
            "econ_spec": "victoria-v1.json",
            "placement_file": "placement/vic1.genrs",
            "placement_version": "vic1",
            "main_bond": "victoriaShip",
            "gain_file": "data/gain.json",
        },
        ["victoria-v1.bin", "victoria-v1.json", "placement/vic1.genrs"],
    )

    # 构造多组早中期 band_gain 真实局面，携带 <获得时> 干员以验证铃兰主动技头前向打分。
    gain_ops_cases = [
        {
            "round": 3,
            "level": 2,
            "money": 6,
            "hp": 30,
            "layers": {"siracusaShip": 2},
            "board": [
                {"uid": 201, "name": "拉普兰德", "cell": [2, 1], "dir": "right", "items": []},
                {"uid": 202, "name": "奥斯塔", "cell": [3, 2], "dir": "right", "items": []},
            ],
            "bench": [
                {"uid": 203, "name": "忍冬", "slot": 0, "items": []},
                {"uid": 204, "name": "锡人", "slot": 1, "items": []},
            ],
        },
        {
            "round": 6,
            "level": 3,
            "money": 8,
            "hp": 26,
            "layers": {"siracusaShip": 12, "swiftShip": 4},
            "board": [
                {"uid": 201, "name": "拉普兰德", "cell": [2, 1], "dir": "right", "items": []},
                {"uid": 202, "name": "奥斯塔", "cell": [3, 2], "dir": "right", "items": []},
                {"uid": 203, "name": "忍冬", "cell": [4, 1], "dir": "right", "items": []},
            ],
            "bench": [
                {"uid": 204, "name": "锡人", "slot": 0, "items": []},
                {"uid": 205, "name": "角峰", "slot": 1, "items": []},
            ],
        },
        {
            "round": 9,
            "level": 5,
            "money": 12,
            "hp": 22,
            "layers": {"siracusaShip": 40, "swiftShip": 12},
            "board": [
                {"uid": 201, "name": "拉普兰德", "cell": [2, 1], "dir": "right", "items": []},
                {"uid": 202, "name": "忍冬", "cell": [3, 1], "dir": "right", "items": []},
                {"uid": 203, "name": "逻各斯", "cell": [2, 2], "dir": "right", "items": []},
            ],
            "bench": [
                {"uid": 204, "name": "锡人", "slot": 0, "items": []},
                {"uid": 205, "name": "黍", "slot": 1, "items": []},
                {"uid": 206, "name": "锏", "slot": 2, "items": []},
            ],
        },
    ]

    sir_reqs: list[dict] = [
        {"api": 1, "op": "status"},
        {"api": 1, "op": "catalog"},
    ]
    base_sir = {
        "api": 1,
        "op": "rank",
        "cap": 6,
        "upgrade": 4,
        "free": 0,
        "frozen": False,
        "map": "m02",
        "boss": "boss_1",
        "band": "band_gain",
        "bans": ["yanShip", "egirShip", "sargonShip", "victoriaShip", "kjeragShip"],
        "bag": [],
        "shop": [
            {"idx": 0, "kind": "chess", "name": "拉普兰德"},
            {"idx": 1, "kind": "chess", "name": "奥斯塔"},
        ],
    }
    sir_reqs.append({**base_sir, **gain_ops_cases[0], "op": "tiles"})
    for case in gain_ops_cases:
        sir_reqs.append({**base_sir, **case, "strategy_skill_ready": True})
        sir_reqs.append({**base_sir, **case, "strategy_skill_ready": False})
    sir_reqs.append({**base_sir, **gain_ops_cases[1], "band": "band_bonus", "strategy_skill_ready": True})
    sir_reqs.append(
        {
            **base_sir,
            **gain_ops_cases[1],
            "op": "layout",
            "seed": 7,
            "include_current": True,
            "match_identical": True,
        }
    )

    sir_replies = _call_runner(sir_stage / "alphaark_cpu.exe", sir_reqs)
    for r in sir_replies:
        assert "error" not in r, r

    sir_status = sir_replies[0]["result"]
    assert sir_status["econ"] == "siracusa-v23"
    assert sir_status["placement"] == "gen3"
    assert sir_status["scorer"] == "0.1.0"
    assert sir_status["names"] > 50 and sir_status["items"] > 10
    assert "拉普兰德" in sir_replies[1]["result"]["operators"]
    assert len(sir_replies[2]["result"]["tiles"]) >= 8

    emitted_skills = []
    idx = 3
    for case in gain_ops_cases:
        valid_uids = {u["uid"] for u in case["board"]} | {u["uid"] for u in case["bench"]}
        r_ready = sir_replies[idx]["result"]
        r_off = sir_replies[idx + 1]["result"]
        idx += 2
        _assert_all_finite_rank(r_ready)
        _assert_all_finite_rank(r_off)
        # strategy_skill_ready=False 时严格禁止输出 strategy_skill。
        assert not any(a["kind"] == "strategy_skill" for a in r_off["ranked"]), r_off
        skill_acts = [a for a in r_ready["ranked"] if a["kind"] == "strategy_skill"]
        if skill_acts:
            non_skill_max = max(
                (a["logit"] for a in r_ready["ranked"] if a["kind"] != "strategy_skill"),
                default=float("-inf"),
            )
            for a in skill_acts:
                assert a["target_uid"] in valid_uids, a
                assert math.isfinite(a["score"]) and math.isfinite(a["wait_score"]), a
                assert math.isfinite(a["prob"]) and 0.0 < a["prob"] <= 1.0, a
                assert a["score"] > a["wait_score"], a
                assert a["logit"] > non_skill_max, a
            emitted_skills.extend(skill_acts)

    assert emitted_skills, "在早中期 band_gain + <获得时> 局面下，铃兰头未产出任何 strategy_skill 候选"

    # 非 band_gain 策略即使 strategy_skill_ready=True 也绝不输出 strategy_skill。
    r_wrong_band = sir_replies[idx]["result"]
    _assert_all_finite_rank(r_wrong_band)
    assert not any(a["kind"] == "strategy_skill" for a in r_wrong_band["ranked"]), r_wrong_band

    sir_layout = sir_replies[idx + 1]["result"]
    _assert_valid_layout(sir_layout, {201, 202, 203})
    assert "candidates" in sir_layout and len(sir_layout["candidates"]) >= 1

    # 同一份 exe 挂载 victoria-v1 + vic1.genrs。
    vic_base = {
        "api": 1,
        "op": "rank",
        "round": 6,
        "level": 3,
        "money": 10,
        "hp": 26,
        "cap": 6,
        "upgrade": 4,
        "free": 0,
        "frozen": False,
        "map": "m02",
        "boss": "boss_1",
        "band": "band_damaztic",
        "bans": ["yanShip", "egirShip", "sargonShip", "siracusaShip", "kjeragShip"],
        "layers": {"victoriaShip": 8},
        "board": [
            {"uid": 301, "name": "哈洛德", "cell": [2, 1], "dir": "right", "items": []},
            {"uid": 302, "name": "凯瑟琳", "cell": [3, 2], "dir": "right", "items": []},
        ],
        "bench": [],
        "bag": [],
        "shop": [
            {"idx": 0, "kind": "chess", "name": "角峰"},
            {"idx": 1, "kind": "chess", "name": "灰喉"},
        ],
        "strategy_skill_ready": True,
    }
    vic_with_morphs = {
        **vic_base,
        "round": 10,
        "level": 5,
        "board": [
            {"uid": 301, "name": "哈洛德", "cell": [2, 1], "dir": "right", "items": []},
            {"uid": 302, "name": "莫菲丝", "tier": 6, "cell": [3, 2], "dir": "right", "items": []},
        ],
    }
    vic_diy6 = {**vic_base, "op": "diy", "tier": 6}
    vic_reqs = [
        {"api": 1, "op": "status"},
        {"api": 1, "op": "catalog"},
        {**vic_base, "op": "tiles"},
        vic_base,
        vic_with_morphs,
        vic_diy6,
        {**vic_base, "op": "layout", "seed": 11, "include_current": True, "match_identical": True},
    ]
    vic_replies = _call_runner(vic_stage / "alphaark_cpu.exe", vic_reqs)
    for r in vic_replies:
        assert "error" not in r, r

    vic_status = vic_replies[0]["result"]
    assert vic_status["econ"] == "victoria-v1"
    assert vic_status["placement"] == "vic1"
    assert vic_status["scorer"] == "0.1.0"
    assert vic_status["names"] > 50 and vic_status["items"] > 10
    vic_ops = vic_replies[1]["result"]["operators"]
    assert len(vic_ops) > 50
    assert "莫菲丝" in vic_ops, "victoria_v1 catalog 未暴露自选干员莫菲丝"
    assert len(vic_replies[2]["result"]["tiles"]) >= 8

    vic_rank = vic_replies[3]["result"]
    _assert_all_finite_rank(vic_rank)
    assert not any(a["kind"] == "strategy_skill" for a in vic_rank["ranked"]), vic_rank

    vic_morphs_rank = vic_replies[4]["result"]
    _assert_all_finite_rank(vic_morphs_rank)

    vic_diy6_rank = vic_replies[5]["result"]
    _assert_all_finite_rank(vic_diy6_rank)
    assert any(a.get("name") == "莫菲丝" for a in vic_diy6_rank["ranked"]), "T6 DIY 候选缺少莫菲丝"

    vic_layout = vic_replies[6]["result"]
    _assert_valid_layout(vic_layout, {301, 302})
    assert "candidates" in vic_layout and len(vic_layout["candidates"]) >= 1


@_SKIP_NO_DIST
def test_runner_profile_rejects_path_traversal_and_absolute_paths(tmp_path: Path) -> None:
    """两套运行器必须拒绝包含目录穿越或绝对路径的 runner_profile.json 并以非零退出。"""
    dist = _dist_dir()
    cases = [
        ("cond", "runtime-community-cond.zip", {"econ_file": "../escape"}),
        ("cond", "runtime-community-cond.zip", {"placement_file": r"C:\Windows\System32\kernel32.dll"}),
        ("cond", "runtime-community-cond.zip", {"scorer_file": "/etc/passwd"}),
        ("siracusa", "runtime-community-siracusa.zip", {"econ_file": "../escape"}),
        ("siracusa", "runtime-community-siracusa.zip", {"econ_spec": r"C:\secret.json"}),
        ("siracusa", "runtime-community-siracusa.zip", {"tables_file": "../escape.json"}),
        ("siracusa", "runtime-community-siracusa.zip", {"diy_file": r"E:\outside\diy.json"}),
    ]
    for idx, (runner_key, zip_name, profile) in enumerate(cases):
        stage = tmp_path / f"bad_{runner_key}_{idx}"
        _extract_zip(dist / zip_name, stage)
        (stage / "runner_profile.json").write_text(json.dumps(profile), encoding="utf-8")
        proc = subprocess.run(
            [str(stage / "alphaark_cpu.exe")],
            input='{"api":1,"op":"status"}\n',
            text=True,
            encoding="utf-8",
            capture_output=True,
            cwd=str(stage),
            timeout=15,
            check=False,
        )
        assert proc.returncode != 0, f"{runner_key} 未拒绝非法 profile {profile}: stdout={proc.stdout} stderr={proc.stderr}"


@_SKIP_NO_ALL_ASSETS
def test_siracusa_runner_enforces_ops15_valid_filtering(tmp_path: Path) -> None:
    """验证 siracusa 运行器在 econ 阶段强制执行 ops15::valid 过滤且绝不静默回退。"""
    dist = _dist_dir()
    # 1) 源码契约检查：cands.retain(|c| ops15::valid(g, c)); 后紧跟空集报错且无回退分支。
    src_path = Path(__file__).resolve().parents[1] / "alphaark" / "siracusa_cpu.rs"
    src_txt = src_path.read_text(encoding="utf-8")
    retain_stmt = "cands.retain(|c| ops15::valid(g, c));"
    assert retain_stmt in src_txt, "siracusa_cpu.rs 缺少 cands.retain ops15::valid 过滤"
    assert "if !filtered.is_empty()" not in src_txt, "siracusa_cpu.rs 仍残留非法候选静默回退"
    after_retain = src_txt.split(retain_stmt, 1)[1].lstrip()
    assert after_retain.startswith('}\n        if cands.is_empty() {\n            return Err("no legal choices".into());'), (
        "ops15::valid 过滤后必须紧跟 cands.is_empty() 明确报错"
    )

    # 2) 真实进程对拍：同一含可 link 干员（渡桥/空弦）与精锐干员+博士投影的局面，
    #    cond 会产出 link 与精锐博士投影 equip 候选；siracusa 必须全部过滤掉。
    shared_seat = {
        "api": 1,
        "op": "rank",
        "round": 8,
        "level": 4,
        "money": 10,
        "hp": 25,
        "cap": 6,
        "upgrade": 6,
        "free": 0,
        "frozen": False,
        "map": "m02",
        "boss": "boss_1",
        "band": "band_gain",
        "bans": ["yanShip", "egirShip", "sargonShip", "victoriaShip", "kjeragShip"],
        "layers": {"visiShip": 4, "preciShip": 4},
        "board": [
            {"uid": 401, "name": "渡桥", "elite": True, "cell": [2, 1], "dir": "right", "items": []},
            {"uid": 402, "name": "空弦", "elite": True, "cell": [3, 1], "dir": "right", "items": []},
        ],
        "bench": [],
        "bag": [
            {"uid": 403, "name": "博士投影", "slot": 0},
        ],
        "shop": [
            {"idx": 0, "kind": "chess", "name": "灰喉"},
        ],
    }

    cond_stage = tmp_path / "cond_probe"
    _copy_shared_alphaark_data(cond_stage)
    _extract_zip(dist / "runtime-community-cond.zip", cond_stage)
    for name in ("cur", "cur.json", "placement-v0.2.0.genrs"):
        shutil.copy2(COND_WEIGHTS_ROOT / name, cond_stage / name)
    cond_res = _call_runner(cond_stage / "alphaark_cpu.exe", [shared_seat])[0]
    assert "error" not in cond_res, cond_res
    cond_ranked = cond_res["result"]["ranked"]
    assert any(a["kind"] == "link" for a in cond_ranked), "对照夹具未触发 link 候选"
    # 注：alpha-ark-cond 已在 enumerate_econ 内部禁止博士投影装备精锐干员，而 siracusa 经 ops15::valid 过滤。
    assert not any(
        a["kind"] == "equip" and a.get("item") == 403 and a.get("target") in (401, 402)
        for a in cond_ranked
    ), cond_ranked

    sir_stage = tmp_path / "sir_filter"
    _copy_shared_alphaark_data(sir_stage)
    _extract_zip(dist / "runtime-community-siracusa.zip", sir_stage)
    for rel in ("siracusa-v23.bin", "siracusa-v23.json", "placement/gen3.genrs"):
        target = sir_stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SIRACUSA_WEIGHTS_ROOT / rel, target)
    (sir_stage / "runner_profile.json").write_text(
        json.dumps(
            {
                "profile": "siracusa_v23",
                "econ_file": "siracusa-v23.bin",
                "econ_spec": "siracusa-v23.json",
                "placement_file": "placement/gen3.genrs",
                "placement_version": "gen3",
                "main_bond": "siracusaShip",
                "gain_file": "data/gain.json",
            }
        ),
        encoding="utf-8",
    )
    replies = _call_runner(
        sir_stage / "alphaark_cpu.exe",
        [
            shared_seat,
            {**shared_seat, "op": "card", "cards": []},
        ],
    )
    assert "error" not in replies[0], replies[0]
    sir_ranked = replies[0]["result"]["ranked"]
    _assert_all_finite_rank(replies[0]["result"])
    assert not any(a["kind"] == "link" for a in sir_ranked), sir_ranked
    assert not any(
        a["kind"] == "equip" and a.get("item") == 403 and a.get("target") in (401, 402)
        for a in sir_ranked
    ), sir_ranked
    assert "error" in replies[1], replies[1]

