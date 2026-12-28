# SPDX-License-Identifier: GPL-3.0-or-later
"""编译并打包两套受信任社区原生 Windows x64 CPU 运行器及其合规 GPL 源码归档。

支持目标：
- cond: jiyideshenke/alpha-ark-cond @ b2dc669abdbcca8a5cc58f16fdbeacd179997a1e
- siracusa: JayziLi/siracusa-ai @ e2fac1ba31b8ca6428cb7bc213f12292f289c4b4（同时支持 siracusa-v23 与 victoria-v1）

编译约束：
- 保持默认 release 配置（LTO=fat, codegen-units=1, debug=1），防止 0xC00000FD 栈溢出；
- 使用 RUSTFLAGS=-C link-self-contained=yes --remap-path-prefix=...，杜绝本机构建路径泄露；
- 禁用 UnixStream/TcpStream 远程推理与 gpu.rs CUDA 动态加载，保证纯离线 CPU 运行。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import zipfile

MAA = Path(__file__).resolve().parents[1]

UPSTREAMS = {
    "cond": {
        "repo": "https://github.com/jiyideshenke/alpha-ark-cond.git",
        "dir_name": "alpha-ark-cond",
        "commit": "b2dc669abdbcca8a5cc58f16fdbeacd179997a1e",
        "adapter": "alphaark_cpu_cond.rs",
        "runtime_zip": "runtime-community-cond.zip",
        "source_zip": "AlphaArk-cond-source.zip",
        "upstream_env": "STRONGHOLD_UPSTREAM_ALPHAARK_DIR",
    },
    "siracusa": {
        "repo": "https://github.com/JayziLi/siracusa-ai.git",
        "dir_name": "siracusa-ai",
        "commit": "e2fac1ba31b8ca6428cb7bc213f12292f289c4b4",
        "adapter": "siracusa_cpu.rs",
        "runtime_zip": "runtime-community-siracusa.zip",
        "source_zip": "Siracusa-AI-source.zip",
        "upstream_env": "STRONGHOLD_UPSTREAM_SIRACUSA_DIR",
    },
}

FORBIDDEN_BINARY_TOKENS = (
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
    "nvcuda.dll",
    "nvrtc64_120_0.dll",
)


def _require_path(cli_val: Path | None, env_name: str, label: str) -> Path:
    if cli_val is not None:
        return cli_val.resolve()
    raw = os.environ.get(env_name, "").strip()
    if raw:
        return Path(raw).resolve()
    raise SystemExit(f"缺少必填路径：{label}（请通过命令行参数或环境变量 {env_name} 指定）")


def _optional_path(cli_val: Path | None, env_name: str) -> Path | None:
    if cli_val is not None:
        return cli_val.resolve()
    raw = os.environ.get(env_name, "").strip()
    return Path(raw).resolve() if raw else None

SIRACUSA_GPU_MOD_STUB = """//! Windows 离线 CPU 构建存根：彻底禁用 CUDA 加载与 GPU 调度。
use crate::econ::{cands::Cand, nnk, tokens::{Toks, TI}};

pub mod cuda;

pub const ECONOMY: [usize; 4] = [128, 4, 3, 92];
pub const PLACE: [usize; 4] = [192, 6, 4, 96];
pub const PLACE_ROWS: [usize; 4] = [48, 196, 464, 8];

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Mat { pub w: cuda::Dev, pub b: cuda::Dev, pub i: i32, pub o: i32 }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Norm { pub g: cuda::Dev, pub b: cuda::Dev }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Enc { pub ln1: Norm, pub qkv: Mat, pub out: Mat, pub ln2: Norm, pub f1: Mat, pub f2: Mat }
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Economy {
    pub emb: cuda::Dev, pub temb: cuda::Dev, pub ta: cuda::Dev, pub tb: cuda::Dev,
    pub tc: cuda::Dev, pub ctemb: cuda::Dev, pub yemb: cuda::Dev, pub fproj: [Mat; 5],
    pub layers: [Enc; 3], pub ln: Norm, pub v1: Mat, pub v2: Mat, pub ldyn: Mat,
    pub q1: Mat, pub q2: Mat, pub qln: Norm, pub xq: Mat, pub xkv: Mat, pub xout: Mat,
    pub oln: Norm, pub o1: Mat, pub o2: Mat,
}
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Place {
    pub piece: [Mat; 2], pub tile: [Mat; 2], pub glob: [Mat; 2], pub layers: [Enc; PLACE[2]],
    pub norm: Norm, pub head: [Mat; 2], pub pu: Mat, pub tv: Mat, pub gg: Mat, pub fr: Mat,
    pub bh: Mat, pub gc: Mat, pub ph_ln: Norm, pub ph2: Mat, pub ph4: Mat,
    pub typ: cuda::Dev, pub demb: cuda::Dev, pub dd: cuda::Dev,
}
#[repr(C)]
pub struct PlaceHead {
    pub ticket: u32, pub sn: u32, pub nt: u32, pub pn: u32, pub prio: u32,
    pub pad: [u32; 3], pub at: [i8; 24], pub dir: [u8; 24], pub slot: [u8; 24],
    pub spare: [u8; 24], pub on: [u8; 128],
}

pub struct Card;
pub fn card() -> Option<&'static Card> { None }
pub fn opened() -> Option<&'static Card> { None }
pub fn marks() -> Vec<i64> { vec![] }

impl Card {
    pub fn name(&self) -> String { "cpu-only".into() }
    pub fn figures(&self) -> String { "cpu-only".into() }
    pub fn raw(&self) -> serde_json::Value { serde_json::Value::Null }
    pub fn split_words(&self) -> String { String::new() }
}

pub struct Blob;
impl Blob {
    pub fn new(_card: &'static Card, _head: usize, _room: usize) -> Result<Blob, String> {
        Err("CPU only build".into())
    }
    pub fn put(&mut self, _v: &[f32]) -> cuda::Dev { 0 }
    pub fn mat(&mut self, _m: &nnk::Mat) -> Mat { Mat { w: 0, b: 0, i: 0, o: 0 } }
    pub fn norm(&mut self, _n: &nnk::Norm) -> Norm { Norm { g: 0, b: 0 } }
    pub fn layer(&mut self, _l: &nnk::EncLayer) -> Enc {
        let m = Mat { w: 0, b: 0, i: 0, o: 0 };
        let n = Norm { g: 0, b: 0 };
        Enc { ln1: n, qkv: m, out: m, ln2: n, f1: m, f2: m }
    }
}

pub struct EconomyNet;
impl EconomyNet {
    pub fn new(_b: Blob, _head: &Economy, _off: [[i32; TI]; 5]) -> Result<EconomyNet, String> {
        Err("CPU only build".into())
    }
    pub fn forward(&self, _tk: &Toks, _cands: &[Cand]) -> Option<(Vec<f32>, f32)> { None }
}

pub struct PlaceAsk<'a> {
    pub head: &'a mut PlaceHead,
    pub near: &'a mut [u32],
    pub open: &'a mut [u32],
    pub fit: &'a mut [u32],
    pub pieces: &'a mut [f32],
    pub tiles: &'a mut [f32],
    pub glob: &'a mut [f32],
    pub geo: &'a mut [f32],
}

pub struct PlaceNet;
impl PlaceNet {
    pub fn new(_b: Blob, _head: &Place) -> Result<PlaceNet, String> {
        Err("CPU only build".into())
    }
    pub fn decode(
        &self,
        _sn: usize,
        _nt: usize,
        _pn: usize,
        _entries: usize,
        _fill: impl FnOnce(PlaceAsk),
    ) -> Option<(Vec<(i32, i32)>, Vec<u32>)> {
        None
    }
}

pub fn probe() -> Result<(), String> {
    Err("CPU only build".into())
}
"""

SIRACUSA_GPU_CUDA_STUB = """//! Windows 离线 CPU 构建存根：不包含任何动态库加载或驱动符号。
pub type Dev = u64;
"""

COND_REMOTE_STUB_HEADER = b"""// Community runner offline patch: Windows CPU only, no Unix socket or TCP server.
use std::fs::File as UnixStream;
fn disabled_server(_: &str) -> std::io::Result<UnixStream> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "Local CPU only"))
}"""

SIRACUSA_REMOTE_STUB = """//! Windows 离线 CPU 构建存根：禁用远程推理连接。
use super::cands::Cand;
use super::tokens::Toks;

pub struct Remote;

pub fn init(_net: &str, _dyn_w: usize) -> Option<&'static Remote> { None }
pub fn get() -> Option<&'static Remote> { None }
pub fn stats() -> (u64, u64, u64) { (0, 0, 0) }

impl Remote {
    pub fn forward(&self, _tk: &Toks, _cands: &[Cand]) -> (Vec<f32>, f32) {
        panic!("Remote inference is disabled in offline CPU build")
    }
}
"""

GAIN_RS_EXTRA_IMPL = """
impl Head {
    /// 查询目标干员是否存在于铃兰主动技特征表中。
    pub fn has_piece(&self, id: &str) -> bool {
        self.pieces.contains_key(id)
    }

    /// 读取目标干员静态特征：(golden, tier, bonds, hot_indices)。
    pub fn piece_features(&self, id: &str) -> Option<(bool, f64, &[String], &[usize])> {
        let m = self.pieces.get(id)?;
        Some((m.golden, m.tier, m.bonds.as_slice(), m.hot.as_slice()))
    }

    /// 前向计算各候选行（末行为 WAIT）的原始 logits。
    pub fn eval_logits(&self, rows: &[Vec<f32>]) -> Vec<f32> {
        self.logits(rows)
    }
}

/// 计算单行 log_softmax，供离线适配层评估铃兰主动技置信度。
pub fn eval_log_softmax(x: &[f32]) -> Vec<f32> {
    log_softmax(x)
}
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def put_file(dst: Path, data: bytes) -> None:
    if dst.is_file() and dst.read_bytes() == data:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(dst)


def ensure_upstream(
    target_key: str,
    src_root: Path,
    proxy: str,
    *,
    local_dir: Path | None = None,
) -> Path:
    cfg = UPSTREAMS[target_key]
    expected = cfg["commit"]
    if local_dir is not None:
        if not local_dir.is_dir():
            raise FileNotFoundError(f"指定的 {target_key} 上游源码目录不存在：{local_dir}")
        repo_dir = local_dir
    else:
        repo_dir = src_root / cfg["dir_name"]
        if not (repo_dir / ".git").is_dir():
            repo_dir.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            if proxy:
                env["HTTP_PROXY"] = proxy
                env["HTTPS_PROXY"] = proxy
            subprocess.run(["git", "init", str(repo_dir)], check=True, env=env)
            subprocess.run(
                ["git", "-C", str(repo_dir), "remote", "add", "origin", cfg["repo"]],
                check=True,
                env=env,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", expected],
                check=True,
                env=env,
            )
            subprocess.run(
                ["git", "-C", str(repo_dir), "checkout", "FETCH_HEAD"],
                check=True,
                env=env,
            )
    actual = (
        subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"])
        .decode("utf-8")
        .strip()
    )
    if actual != expected:
        raise RuntimeError(f"{target_key} commit 不匹配：期望 {expected}，实际 {actual}")
    return repo_dir


def copy_engine_tree(upstream_engine: Path, dst_engine: Path) -> list[Path]:
    copied: list[Path] = []
    for fn in sorted(upstream_engine.rglob("*")):
        if not fn.is_file():
            continue
        if fn.suffix not in (".rs", ".toml", ".lock", ".json"):
            continue
        rel = fn.relative_to(upstream_engine)
        if rel.parts and rel.parts[0] == "target":
            continue
        dst = dst_engine / rel
        put_file(dst, fn.read_bytes())
        copied.append(dst)
    return copied


def append_bin_entry(cargo_toml: Path, bin_name: str, bin_rel_path: str) -> None:
    text = cargo_toml.read_text(encoding="utf-8")
    marker = f'path = "{bin_rel_path}"'
    if marker in text:
        return
    block = (
        f'\n[[bin]]\nname = "{bin_name}"\npath = "{bin_rel_path}"\n'
    )
    cargo_toml.write_text(text + block, encoding="utf-8")


def prepare_shared_deps(work: Path, toolchain: Path, vendor: Path) -> None:
    for name, src in (("toolchain", toolchain), ("vendor", vendor)):
        dst = work / name
        if not dst.is_dir():
            if not src.is_dir():
                raise FileNotFoundError(f"找不到依赖目录：{src}")
            shutil.copytree(src, dst)


def prepare_cond(upstream: Path, work: Path) -> Path:
    build_dir = work / "cond"
    engine_dir = build_dir / "engine"
    copy_engine_tree(upstream / "engine", engine_dir)

    # tokens.rs 通过 include_str!("../../../data/strategy_ids.json") 内嵌冻结策略表。
    strategy_ids = upstream / "data" / "strategy_ids.json"
    put_file(build_dir / "data" / "strategy_ids.json", strategy_ids.read_bytes())

    # 离线去敏补丁：禁用 remote.rs 套接字，移除 CARGO_MANIFEST_DIR 字面路径。
    remote_rs = engine_dir / "src" / "econ" / "remote.rs"
    remote_data = remote_rs.read_bytes()
    remote_data = (
        remote_data.replace(
            b"#[cfg(unix)]\r\nuse std::os::unix::net::UnixStream;\r\n"
            b"#[cfg(not(unix))] // Windows build (local test only): the remote batcher is unused here\r\n"
            b"use std::net::TcpStream as UnixStream;",
            COND_REMOTE_STUB_HEADER,
        )
        .replace(
            b"#[cfg(unix)]\nuse std::os::unix::net::UnixStream;\n"
            b"#[cfg(not(unix))] // Windows build (local test only): the remote batcher is unused here\n"
            b"use std::net::TcpStream as UnixStream;",
            COND_REMOTE_STUB_HEADER,
        )
        .replace(b"use std::os::unix::net::UnixStream;", COND_REMOTE_STUB_HEADER)
        .replace(b"UnixStream::connect(&sock)", b"disabled_server(&sock)")
    )
    if b"os::unix::net::UnixStream" in remote_data or b"TcpStream" in remote_data:
        raise RuntimeError("cond remote.rs 仍残留网络套接字引用")
    put_file(remote_rs, remote_data)

    tables_rs = engine_dir / "src" / "econ" / "tables.rs"
    tables_data = tables_rs.read_bytes().replace(
        b'concat!(env!("CARGO_MANIFEST_DIR"), "/tables.json")', b'"./tables.json"'
    )
    if b"CARGO_MANIFEST_DIR" in tables_data:
        raise RuntimeError("cond tables.rs 仍残留 CARGO_MANIFEST_DIR")
    put_file(
        tables_rs,
        b"// Community runner offline patch: bundled relative tables.json.\n" + tables_data,
    )

    version_rs = engine_dir / "src" / "version.rs"
    version_data = (
        version_rs.read_bytes()
        .replace(
            b'concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/")',
            b'"./training/econ/"',
        )
        .replace(
            b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")',
            b'"./upstream/"',
        )
    )
    if b"CARGO_MANIFEST_DIR" in version_data:
        raise RuntimeError("cond version.rs 仍残留 CARGO_MANIFEST_DIR")
    put_file(
        version_rs,
        b"// Community runner offline patch: relative runtime paths.\n" + version_data,
    )

    adapter_src = MAA / "alphaark" / "alphaark_cpu_cond.rs"
    put_file(engine_dir / "src" / "bin" / "alphaark_cpu_cond.rs", adapter_src.read_bytes())
    append_bin_entry(engine_dir / "Cargo.toml", "alphaark_cpu", "src/bin/alphaark_cpu_cond.rs")

    cfg = (
        '[source.crates-io]\nreplace-with="local"\n'
        '[source.local]\ndirectory="../vendor"\n'
    ).encode("utf-8")
    put_file(build_dir / ".cargo" / "config.toml", cfg)
    return build_dir


def prepare_siracusa(upstream: Path, work: Path) -> Path:
    build_dir = work / "siracusa"
    engine_dir = build_dir / "engine"
    copy_engine_tree(upstream / "engine", engine_dir)

    # 离线 CPU 补丁：彻底禁用远程 TCP 推理与 CUDA/NVRTC 动态加载。
    put_file(engine_dir / "src" / "econ" / "remote.rs", SIRACUSA_REMOTE_STUB.encode("utf-8"))
    put_file(engine_dir / "src" / "gpu" / "mod.rs", SIRACUSA_GPU_MOD_STUB.encode("utf-8"))
    put_file(engine_dir / "src" / "gpu" / "cuda.rs", SIRACUSA_GPU_CUDA_STUB.encode("utf-8"))

    tables_rs = engine_dir / "src" / "econ" / "tables.rs"
    tables_data = tables_rs.read_bytes().replace(
        b'concat!(env!("CARGO_MANIFEST_DIR"), "/tables.json")', b'"./tables.json"'
    )
    if b"CARGO_MANIFEST_DIR" in tables_data:
        raise RuntimeError("siracusa tables.rs 仍残留 CARGO_MANIFEST_DIR")
    put_file(
        tables_rs,
        b"// Community runner offline patch: bundled relative tables.json.\n" + tables_data,
    )

    version_rs = engine_dir / "src" / "version.rs"
    version_data = (
        version_rs.read_bytes()
        .replace(
            b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/econ/")',
            b'"./training/econ/"',
        )
        .replace(
            b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")',
            b'"./upstream/"',
        )
    )
    if b"CARGO_MANIFEST_DIR" in version_data:
        raise RuntimeError("siracusa version.rs 仍残留 CARGO_MANIFEST_DIR")
    put_file(
        version_rs,
        b"// Community runner offline patch: relative runtime paths.\n" + version_data,
    )

    # 暴露铃兰主动技只读前向接口，保持原始模型数学行为完全不变。
    gain_rs = engine_dir / "src" / "gain.rs"
    gain_txt = gain_rs.read_text(encoding="utf-8")
    if "pub fn eval_logits(" not in gain_txt:
        anchor = "#[cfg(test)]\nmod tests"
        anchor_crlf = "#[cfg(test)]\r\nmod tests"
        if anchor in gain_txt:
            gain_txt = gain_txt.replace(anchor, GAIN_RS_EXTRA_IMPL + "\n" + anchor, 1)
        elif anchor_crlf in gain_txt:
            gain_txt = gain_txt.replace(
                anchor_crlf,
                GAIN_RS_EXTRA_IMPL.replace("\n", "\r\n") + "\r\n" + anchor_crlf,
                1,
            )
        else:
            gain_txt = gain_txt + "\n" + GAIN_RS_EXTRA_IMPL
        put_file(gain_rs, gain_txt.encode("utf-8"))

    # 保留原始 has_event 可见性 patch 的幂等处理。
    effects_rs = engine_dir / "src" / "effects.rs"
    effects_data = effects_rs.read_bytes()
    old_sig = b"pub(crate) fn has_event(&self, c: CId, event: &str) -> bool"
    new_sig = b"pub fn has_event(&self, c: CId, event: &str) -> bool"
    if old_sig in effects_data:
        put_file(effects_rs, effects_data.replace(old_sig, new_sig, 1))
    elif new_sig not in effects_data:
        raise RuntimeError("siracusa effects.rs 未找到预期 has_event 签名")

    # 拷贝运行时所需数据表（gain.json 与配套 tables/loadout/diy）。
    data_src = upstream / "data"
    put_file(build_dir / "data" / "gain.json", (data_src / "gain.json").read_bytes())
    for rel in ("tables.json", "loadout.json", "diy.json", "victoria/diy.json"):
        put_file(build_dir / "runner_data" / rel, (data_src / rel).read_bytes())

    adapter_src = MAA / "alphaark" / "siracusa_cpu.rs"
    put_file(engine_dir / "src" / "bin" / "siracusa_cpu.rs", adapter_src.read_bytes())
    append_bin_entry(engine_dir / "Cargo.toml", "alphaark_cpu", "src/bin/siracusa_cpu.rs")

    cfg = (
        '[source.crates-io]\nreplace-with="local"\n'
        '[source.local]\ndirectory="../vendor"\n'
    ).encode("utf-8")
    put_file(build_dir / ".cargo" / "config.toml", cfg)
    return build_dir


def build_binary(work: Path, build_dir: Path, gcc: Path) -> Path:
    if not gcc.is_file():
        raise RuntimeError(f"找不到 MinGW GCC：{gcc}")
    machine = subprocess.check_output([str(gcc), "-dumpmachine"]).decode("utf-8")
    if "mingw" not in machine.lower():
        raise RuntimeError(f"需要 Windows MinGW-w64 GCC，当前为：{machine.strip()}")
    tool = work / "toolchain" / "bin"
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper()
        in {
            "SYSTEMROOT",
            "COMSPEC",
            "WINDIR",
            "PATHEXT",
            "SYSTEMDRIVE",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
        }
    }
    target_dir = build_dir / "target"
    rustflags = " ".join(
        [
            "-C link-self-contained=yes",
            f"--remap-path-prefix={work}=.",
            f"--remap-path-prefix={work.as_posix()}=.",
            f"--remap-path-prefix={build_dir}=.",
            f"--remap-path-prefix={build_dir.as_posix()}=.",
            f"--remap-path-prefix={gcc.parent}=./gcc",
        ]
    )
    env.update(
        PATH=os.pathsep.join(
            map(
                str,
                (
                    tool,
                    gcc.parent,
                    Path(os.environ["WINDIR"]) / "System32",
                    os.environ["WINDIR"],
                ),
            )
        ),
        CARGO_HOME=str(work / "home"),
        CARGO_TARGET_DIR=str(target_dir),
        CARGO_NET_OFFLINE="true",
        TEMP=str(work),
        TMP=str(work),
        CC=str(gcc),
        AR=str(gcc.with_name("ar.exe")),
        # 严格保持 LTO=fat, codegen-units=1, debug=1 的默认 release 配置。
        RUSTFLAGS=rustflags,
    )
    subprocess.run(
        [
            str(tool / "cargo.exe"),
            "build",
            "--release",
            "--frozen",
            "--jobs",
            "5",
            "--bin",
            "alphaark_cpu",
        ],
        cwd=build_dir / "engine",
        env=env,
        stdin=subprocess.DEVNULL,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
    )
    exe = target_dir / "release" / "alphaark_cpu.exe"
    if not exe.is_file():
        raise RuntimeError(f"编译完成但未找到产物：{exe}")
    return exe


def verify_binary_sanitized(exe: Path, work: Path, extra_paths: tuple[Path, ...]) -> None:
    raw = exe.read_bytes().lower()
    checks: list[str] = list(FORBIDDEN_BINARY_TOKENS)
    for candidate in (os.environ.get("USERNAME", ""), Path.home().name):
        name = candidate.strip().lower()
        if len(name) >= 2 and name not in {"root", "user", "admin"}:
            checks.append(name)
    for p in (work, *extra_paths):
        checks.append(str(p))
        checks.append(p.as_posix())
    for needle in dict.fromkeys(checks):
        low = needle.lower()
        for codec in ("utf-8", "utf-16-le"):
            if low.encode(codec) in raw:
                raise RuntimeError(f"{exe.name} 命中禁止字符串 {needle!r} ({codec})")


def write_zip_runtime(target_key: str, exe: Path, build_dir: Path, dst_zip: Path) -> None:
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_zip.with_name(dst_zip.name + ".new")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(exe, "alphaark_cpu.exe")
        if target_key == "siracusa":
            zf.write(build_dir / "data" / "gain.json", "data/gain.json")
            for rel in ("tables.json", "loadout.json", "diy.json", "victoria/diy.json"):
                zf.write(build_dir / "runner_data" / rel, f"runner_data/{rel}")
    tmp.replace(dst_zip)


def write_zip_source(
    target_key: str,
    upstream: Path,
    work: Path,
    build_dir: Path,
    dst_zip: Path,
) -> None:
    cfg = UPSTREAMS[target_key]
    dst_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst_zip.with_name(dst_zip.name + ".new")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted((build_dir / "engine").rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(build_dir).as_posix())
        for f in sorted((build_dir / ".cargo").rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(build_dir).as_posix())
        for f in sorted((work / "vendor").rglob("*")):
            if f.is_file():
                zf.write(f, f"vendor/{f.relative_to(work / 'vendor').as_posix()}")
        if target_key == "cond":
            zf.write(build_dir / "data" / "strategy_ids.json", "data/strategy_ids.json")
        else:
            zf.write(build_dir / "data" / "gain.json", "data/gain.json")
            for rel in ("tables.json", "loadout.json", "diy.json", "victoria/diy.json"):
                zf.write(build_dir / "runner_data" / rel, f"runner_data/{rel}")
        for doc_name in ("LICENSE", "NOTICE.md", "LICENSE-CC-BY-NC-4.0.txt"):
            p = upstream / doc_name
            if p.is_file():
                zf.write(p, doc_name)
        zf.write(Path(__file__), "build_community_runners.py")
        zf.writestr(
            "BUILD.txt",
            (
                f"Upstream: {cfg['repo']} @ {cfg['commit']}\n"
                f"Adapter: engine/src/bin/{cfg['adapter']}\n"
                "Requires cargo/rustc 1.100.1 and MinGW-w64 gcc (x86_64-w64-mingw32).\n"
                "Vendored crates live in vendor/ with .cargo/config.toml offline config.\n"
                "Build command (from engine/):\n"
                "  cargo build --release --frozen --offline --bin alphaark_cpu\n"
                "Keep release profile (LTO=fat, codegen-units=1, debug=1) to avoid 0xC00000FD.\n"
                "Set RUSTFLAGS=-C link-self-contained=yes --remap-path-prefix=<work>=. to remove build paths.\n"
                "Windows CPU-only offline build: remote sockets and CUDA loading are disabled.\n"
            ),
        )
    tmp.replace(dst_zip)


def main() -> None:
    parser = argparse.ArgumentParser(description="编译并打包受信任社区原生 Rust CPU 运行器")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="输出产物目录（也可通过环境变量 STRONGHOLD_RUNNERS_OUT 指定）",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=None,
        help="纯 ASCII 构建工作目录（也可通过环境变量 STRONGHOLD_RUNNERS_WORK 指定）",
    )
    parser.add_argument(
        "--toolchain",
        type=Path,
        default=None,
        help="便携 Rust 工具链目录（也可通过环境变量 STRONGHOLD_RUST_TOOLCHAIN 指定）",
    )
    parser.add_argument(
        "--vendor",
        type=Path,
        default=None,
        help="vendored crates 目录（也可通过环境变量 STRONGHOLD_RUST_VENDOR 指定）",
    )
    parser.add_argument(
        "--gcc",
        type=Path,
        default=None,
        help="MinGW-w64 gcc.exe 路径（也可通过环境变量 STRONGHOLD_GCC_BIN 或 PATH 查找）",
    )
    parser.add_argument(
        "--upstream-alphaark-dir",
        type=Path,
        default=None,
        help="本地 alpha-ark-cond 源码目录（也可通过环境变量 STRONGHOLD_UPSTREAM_ALPHAARK_DIR 指定）",
    )
    parser.add_argument(
        "--upstream-siracusa-dir",
        type=Path,
        default=None,
        help="本地 siracusa-ai 源码目录（也可通过环境变量 STRONGHOLD_UPSTREAM_SIRACUSA_DIR 指定）",
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("STRONGHOLD_BUILD_PROXY", ""),
        help="拉取上游源码的可选 HTTP 代理（也可通过 STRONGHOLD_BUILD_PROXY 指定）",
    )
    parser.add_argument("--only", choices=("cond", "siracusa"), help="仅构建指定运行器")
    args = parser.parse_args()

    out = _require_path(args.out, "STRONGHOLD_RUNNERS_OUT", "输出产物目录 --out")
    work = _require_path(args.work, "STRONGHOLD_RUNNERS_WORK", "构建工作目录 --work")
    toolchain = _require_path(args.toolchain, "STRONGHOLD_RUST_TOOLCHAIN", "Rust 工具链目录 --toolchain")
    vendor = _require_path(args.vendor, "STRONGHOLD_RUST_VENDOR", "vendored crates 目录 --vendor")
    if not str(work).isascii():
        raise ValueError(f"构建工作目录必须是纯 ASCII 路径：{work}")
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    gcc_opt = _optional_path(args.gcc, "STRONGHOLD_GCC_BIN")
    if gcc_opt is not None and gcc_opt.is_file():
        gcc = gcc_opt
    else:
        found = shutil.which("gcc.exe")
        if not found:
            raise SystemExit(
                "未找到 MinGW-w64 gcc.exe（请通过 --gcc、环境变量 STRONGHOLD_GCC_BIN 或 PATH 指定）"
            )
        gcc = Path(found).resolve()

    prepare_shared_deps(work, toolchain, vendor)

    manifest_path = out / "build_manifest.json"
    if manifest_path.is_file() and args.only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"api": 1, "runners": {}, "artifacts": {}}

    upstream_overrides = {
        "cond": _optional_path(args.upstream_alphaark_dir, "STRONGHOLD_UPSTREAM_ALPHAARK_DIR"),
        "siracusa": _optional_path(args.upstream_siracusa_dir, "STRONGHOLD_UPSTREAM_SIRACUSA_DIR"),
    }
    targets = [args.only] if args.only else ["cond", "siracusa"]
    src_root = work / "src"
    src_root.mkdir(parents=True, exist_ok=True)

    for key in targets:
        cfg = UPSTREAMS[key]
        print(f"[{key}] 核验上游源码 {cfg['commit'][:12]} ...")
        upstream = ensure_upstream(key, src_root, args.proxy, local_dir=upstream_overrides[key])
        print(f"[{key}] 准备离线源码与 Windows CPU 补丁 ...")
        build_dir = prepare_cond(upstream, work) if key == "cond" else prepare_siracusa(upstream, work)
        print(f"[{key}] 开始 release 编译 (LTO=fat, codegen-units=1, debug=1) ...")
        exe = build_binary(work, build_dir, gcc)
        verify_binary_sanitized(exe, work, (toolchain, vendor, gcc))
        exe_sha = sha256_file(exe)
        exe_bytes = exe.stat().st_size

        runtime_zip = out / cfg["runtime_zip"]
        source_zip = out / cfg["source_zip"]
        write_zip_runtime(key, exe, build_dir, runtime_zip)
        write_zip_source(key, upstream, work, build_dir, source_zip)

        manifest["runners"][key] = {
            "upstream": cfg["repo"],
            "commit": cfg["commit"],
            "adapter": cfg["adapter"],
            "exe_bytes": exe_bytes,
            "exe_sha256": exe_sha,
            "runtime_zip": cfg["runtime_zip"],
            "source_zip": cfg["source_zip"],
        }
        for zpath in (runtime_zip, source_zip):
            manifest["artifacts"][zpath.name] = {
                "bytes": zpath.stat().st_size,
                "sha256": sha256_file(zpath),
            }
        # 每个目标完成后立即落盘清单，避免后续目标失败丢失已完成记录。
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[{key}] 完成！exe={exe_sha} ({exe_bytes} bytes)")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"构建清单已写入：{manifest_path}")


if __name__ == "__main__":
    main()
