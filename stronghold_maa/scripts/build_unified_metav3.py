"""离线导出并编译打包 UnifiedBrain-MetaV3 全合一独立实机包 models/unified_metav3/。

严格隔离与零 PyTorch 依赖特性：
  - 零修改 stronghold_maa/models/alphaark* 下任何已有目录与文件；
  - 内置纯标准库 + NumPy 的 PyTorch ZIP (.pt) 权重解析器（无需本地安装 torch），
    将单骨干 3.19M 全合一冠军权重 best_unified.pt 同时零误差代数折叠为：
      1) econ-v0.3.2 + econ-v0.3.2.json（temb.weight += task_emb[0]，spec 标记 "act": "relu"，含联机 team/pool 通路）
      2) placement-v0.2.0.genrs（typ.weight += task_emb[1]，SHGENRS4 原生 AVX2 逐格/朝向/召唤物摆位）
  - 在纯 ASCII 独立工作目录中离线编译支持 spec["act"]=="relu"（兼容原版 gelu）的 alphaark_cpu.exe；
  - 编译完成后校验二进制不包含本地构建目录路径，并写出 variant="unified_metav3" 的 manifest.json。
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import struct
import subprocess
from typing import Any
import zipfile

import numpy as np

MAA = Path(__file__).resolve().parents[1]
WS = MAA.parent
DEFAULT_SRC = WS / "stronghold_rl_ai" / "runs" / "alpha_verify_v032"
FALLBACK_NATIVE_SRC = WS / "stronghold_rl_ai" / "runs" / "alpha_verify_01a279ab"
DEFAULT_CKPT = (
    WS
    / "stronghold_rl_ai"
    / "unified_rust"
    / "checkpoints"
    / "meta_v3_abyss"
    / "best_unified.pt"
)
DEFAULT_META_CKPT = (
    WS
    / "stronghold_rl_ai"
    / "unified_rust"
    / "checkpoints"
    / "meta_v3_abyss"
    / "best_meta_v3.pt"
)
DEFAULT_DEST = MAA / "models" / "unified_metav3"
PIN = "7fe74d65d6de1d714be5e34b2bdf54d84c04758b"
SCORER_SHA256 = "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d60f4"
SCORER_SHA256 = "34b920377950dd3faa16dfab11d4a337c00a9f729dcb4034c5d5a070465d60f4"
SLUG = "act3autochess-v3_1_1"

TI, NTYPE = 12, 5
NCHESS, NITEM, NBOND = 313, 117, 27
TM_N, TM_UNITS, TM_UI, TM_F = 3, 24, 5, 64
ECON_SECS = [
    ("chess", NCHESS),
    ("item", NITEM),
    ("bond", NBOND),
    ("boss", 12),
    ("pair", 12),
    ("round", 17),
    ("phase", 5),
    ("cell", 37),
    ("slot", 9),
    ("face", 5),
    ("where", 4),
    ("hcboss", 7),
    ("stage", 11),
    ("tilecnt", 121),
]
ECON_MAP = {
    (0, 1): "boss", (0, 2): "pair", (0, 3): "round", (0, 4): "phase",
    (0, 5): "hcboss", (0, 6): "stage",
    (0, 7): "tilecnt", (0, 8): "tilecnt", (0, 9): "tilecnt", (0, 10): "tilecnt", (0, 11): "tilecnt",
    (1, 1): "chess", (1, 2): "item", (1, 3): "item", (1, 4): "item",
    (1, 5): "cell", (1, 6): "face",
    (1, 7): "bond", (1, 8): "bond", (1, 9): "bond", (1, 10): "bond", (1, 11): "where",
    (2, 1): "chess", (2, 2): "item", (2, 5): "slot",
    (2, 7): "bond", (2, 8): "bond", (2, 9): "bond", (2, 10): "bond",
    (3, 1): "bond",
    (4, 1): "item", (4, 11): "where",
}


def _put(dst: Path, data: bytes) -> None:
    if dst.is_file() and dst.read_bytes() == data:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".new")
    tmp.write_bytes(data)
    tmp.replace(dst)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


_STORAGE_DTYPES: dict[str, Any] = {
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
    "HalfStorage": np.float16,
    "BFloat16Storage": np.uint16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def _bf16_to_f32(u16_arr: np.ndarray) -> np.ndarray:
    u32 = u16_arr.astype(np.uint32) << 16
    return u32.view(np.float32)


def _rebuild_tensor_v2(
    storage: tuple[str, np.ndarray],
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    _requires_grad: bool = False,
    _backward_hooks: Any = None,
    *_extra: Any,
) -> np.ndarray:
    st_name, buf = storage
    if len(size) == 0:
        arr = np.array(buf[storage_offset])
    else:
        byte_strides = tuple(int(s) * int(buf.itemsize) for s in stride)
        arr = np.lib.stride_tricks.as_strided(
            buf[storage_offset:],
            shape=tuple(int(x) for x in size),
            strides=byte_strides,
        ).copy()
    if st_name == "BFloat16Storage":
        return _bf16_to_f32(arr)
    return arr


def load_pt_archive_numpy(pt_path: Path) -> dict[str, Any]:
    """纯标准库 + NumPy 读取 torch.save 生成的 ZIP 权重包（无需安装 PyTorch）。"""
    with zipfile.ZipFile(pt_path, "r") as zf:
        pkl_names = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_names:
            raise RuntimeError(f"{pt_path} 不是有效的 PyTorch ZIP 归档")
        pkl_entry = pkl_names[0]
        prefix = pkl_entry[: -len("/data.pkl")] if pkl_entry.endswith("/data.pkl") else ""

        class _PtUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if name in _STORAGE_DTYPES:
                    return (name, _STORAGE_DTYPES[name])
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module.startswith("torch"):
                    return lambda *a, **kw: (module, name, a, kw)
                return super().find_class(module, name)

            def persistent_load(self, saved_id: Any) -> tuple[str, np.ndarray]:
                assert isinstance(saved_id, tuple) and saved_id[0] == "storage"
                st_info, key, _loc, numel = saved_id[1], str(saved_id[2]), saved_id[3], int(saved_id[4])
                st_name, dtype = st_info
                data_path = f"{prefix}/data/{key}" if prefix else f"data/{key}"
                raw = zf.read(data_path)
                arr = np.frombuffer(raw, dtype=dtype, count=numel).copy()
                return (st_name, arr)

        return _PtUnpickler(io.BytesIO(zf.read(pkl_entry))).load()


def export_unified_from_numpy(
    ck: dict[str, Any],
    tpl_genrs: Path,
    econ_out: Path,
    place_out: Path,
) -> tuple[int, int, dict[str, Any]]:
    """从纯 NumPy 权重字典执行经济 + 摆位双路零误差代数折叠导出。"""
    sd: dict[str, np.ndarray] = ck["model"]
    cfg: dict[str, Any] = dict(ck["cfg"])
    d = int(cfg["d"])
    layers = int(cfg["layers"])
    heads = int(cfg["heads"])
    ffn = int(cfg["ffn"])
    dyn = int(cfg.get("dyn", 92))
    has_team = bool(cfg.get("team", False))
    has_pool = bool(cfg.get("pool", False))

    task_w = np.asarray(sd["task_emb.weight"], dtype=np.float32)
    task0 = task_w[0]
    task1 = task_w[1]

    # ---- 1. 导出 SHGENRS4 摆位包（typ.weight += task_emb[1]） ----
    raw_tpl = tpl_genrs.read_bytes()
    magic = raw_tpl[:8]
    assert magic == b"SHGENRS4", f"SHGENRS4 魔数不匹配: {magic!r}"
    hlen = struct.unpack("<Q", raw_tpl[8:16])[0]
    head_bytes = raw_tpl[16 : 16 + hlen]
    hdr = json.loads(head_bytes.decode("utf-8"))
    place_blobs: list[bytes] = []
    n_place = 0
    for name, shape, off in hdr["tensors"]:
        assert n_place == int(off), f"SHGENRS4 偏移不匹配 {name}: {n_place} != {off}"
        arr = np.asarray(sd[name], dtype=np.float32)
        if name == "typ.weight":
            arr = arr + task1[None, :]
        assert list(arr.shape) == list(shape), f"SHGENRS4 形状不匹配 {name}: {list(arr.shape)} != {shape}"
        flat = np.ascontiguousarray(arr, dtype="<f4").ravel()
        place_blobs.append(flat.tobytes())
        n_place += int(flat.size)

    place_out.parent.mkdir(parents=True, exist_ok=True)
    _put(place_out, magic + struct.pack("<Q", len(head_bytes)) + head_bytes + b"".join(place_blobs))

    # ---- 2. 导出原生 AttnNet 经济包（temb.weight += task_emb[0], act='relu'） ----
    sec_off: dict[str, int] = {}
    o = 1
    for sname, sn in ECON_SECS:
        sec_off[sname] = o - 1
        o += sn - 1
    off_mat = [[-1 for _ in range(TI)] for _ in range(NTYPE)]
    for (t_ix, c_ix), sname in ECON_MAP.items():
        off_mat[t_ix][c_ix] = int(sec_off[sname])

    pairs: list[tuple[str, np.ndarray]] = [
        ("emb.weight", np.asarray(sd["econ_emb.weight"], dtype=np.float32)),
        ("temb.weight", np.asarray(sd["econ_temb.weight"], dtype=np.float32) + task0[None, :]),
        ("fproj.weight", np.asarray(sd["econ_fproj.weight"], dtype=np.float32)),
        ("fproj.bias", np.asarray(sd["econ_fproj.bias"], dtype=np.float32)),
    ]
    for l in range(layers):
        p = f"enc.layers.{l}"
        for suf in (
            "self_attn.in_proj_weight",
            "self_attn.in_proj_bias",
            "self_attn.out_proj.weight",
            "self_attn.out_proj.bias",
            "linear1.weight",
            "linear1.bias",
            "linear2.weight",
            "linear2.bias",
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
        ):
            pairs.append((f"{p}.{suf}", np.asarray(sd[f"{p}.{suf}"], dtype=np.float32)))
    pairs.extend(
        [
            ("ln.weight", np.asarray(sd["norm.weight"], dtype=np.float32)),
            ("ln.bias", np.asarray(sd["norm.bias"], dtype=np.float32)),
            ("vhead.0.weight", np.asarray(sd["econ_vhead.0.weight"], dtype=np.float32)),
            ("vhead.0.bias", np.asarray(sd["econ_vhead.0.bias"], dtype=np.float32)),
            ("vhead.2.weight", np.asarray(sd["econ_vhead.2.weight"], dtype=np.float32)),
            ("vhead.2.bias", np.asarray(sd["econ_vhead.2.bias"], dtype=np.float32)),
            ("ctemb.weight", np.asarray(sd["ctemb.weight"], dtype=np.float32)),
            ("yemb.weight", np.asarray(sd["yemb.weight"], dtype=np.float32)),
            ("la.weight", np.asarray(sd["la.weight"], dtype=np.float32)),
            ("lb.weight", np.asarray(sd["lb.weight"], dtype=np.float32)),
            ("li.weight", np.asarray(sd["li.weight"], dtype=np.float32)),
            ("ldyn.weight", np.asarray(sd["ldyn.weight"], dtype=np.float32)),
            ("ldyn.bias", np.asarray(sd["ldyn.bias"], dtype=np.float32)),
            ("qmlp.0.weight", np.asarray(sd["qmlp.0.weight"], dtype=np.float32)),
            ("qmlp.0.bias", np.asarray(sd["qmlp.0.bias"], dtype=np.float32)),
            ("qmlp.2.weight", np.asarray(sd["qmlp.2.weight"], dtype=np.float32)),
            ("qmlp.2.bias", np.asarray(sd["qmlp.2.bias"], dtype=np.float32)),
            ("qln.weight", np.asarray(sd["qln.weight"], dtype=np.float32)),
            ("qln.bias", np.asarray(sd["qln.bias"], dtype=np.float32)),
            ("xattn.in_proj_weight", np.asarray(sd["xattn.in_proj_weight"], dtype=np.float32)),
            ("xattn.in_proj_bias", np.asarray(sd["xattn.in_proj_bias"], dtype=np.float32)),
            ("xattn.out_proj.weight", np.asarray(sd["xattn.out_proj.weight"], dtype=np.float32)),
            ("xattn.out_proj.bias", np.asarray(sd["xattn.out_proj.bias"], dtype=np.float32)),
            ("out.0.weight", np.asarray(sd["econ_out.0.weight"], dtype=np.float32)),
            ("out.0.bias", np.asarray(sd["econ_out.0.bias"], dtype=np.float32)),
            ("out.1.weight", np.asarray(sd["econ_out.1.weight"], dtype=np.float32)),
            ("out.1.bias", np.asarray(sd["econ_out.1.bias"], dtype=np.float32)),
            ("out.3.weight", np.asarray(sd["econ_out.3.weight"], dtype=np.float32)),
            ("out.3.bias", np.asarray(sd["econ_out.3.bias"], dtype=np.float32)),
        ]
    )
    if has_team:
        pairs.extend(
            [
                ("tm_board", np.asarray(sd["tm_board"], dtype=np.float32)),
                ("tm_lin.weight", np.asarray(sd["tm_lin.weight"], dtype=np.float32)),
                ("tm_lin.bias", np.asarray(sd["tm_lin.bias"], dtype=np.float32)),
                ("tm_proj.weight", np.asarray(sd["tm_proj.weight"], dtype=np.float32)),
                ("tm_proj.bias", np.asarray(sd["tm_proj.bias"], dtype=np.float32)),
            ]
        )
    if has_pool:
        pairs.append(("pool_emb.weight", np.asarray(sd["pool_emb.weight"], dtype=np.float32)))

    tensors_meta: list[list[Any]] = []
    econ_blobs: list[bytes] = []
    n_econ = 0
    for ename, arr in pairs:
        flat = np.ascontiguousarray(arr, dtype="<f4")
        tensors_meta.append([ename, list(flat.shape)])
        raw_b = flat.ravel().tobytes()
        econ_blobs.append(raw_b)
        n_econ += int(flat.size)

    spec: dict[str, Any] = {
        "kind": "attn",
        "d": d,
        "heads": heads,
        "layers": layers,
        "ffn": ffn,
        "dyn": dyn,
        "act": "relu",
        "off": off_mat,
        "chess_off": int(sec_off["chess"]),
        "item_off": int(sec_off["item"]),
    }
    if has_team:
        spec["team"] = {"n": TM_N, "units": TM_UNITS, "ui": TM_UI, "f": TM_F}
    spec["tensors"] = tensors_meta

    econ_out.parent.mkdir(parents=True, exist_ok=True)
    _put(econ_out, b"".join(econ_blobs))
    _put(Path(f"{econ_out}.json"), json.dumps(spec, separators=(",", ":")).encode("utf-8"))
    return n_econ, n_place, spec


def _patch_attn_relu(data: bytes) -> bytes:
    """为独立编译目录的 attn.rs 增加可选 spec['act']=='relu' 分支（缺省仍为原版 gelu）。"""
    t1 = b"    pub d: usize, pub heads: usize, pub dyn_w: usize,"
    r1 = b"    pub d: usize, pub heads: usize, pub dyn_w: usize, pub enc_relu: bool,"
    if t1 not in data:
        raise RuntimeError("attn.rs 缺少预期的 AttnNet 结构体头部")
    data = data.replace(t1, r1, 1)

    t2 = b'            d, heads, dyn_w: u("dyn"),'
    r2 = b'            d, heads, dyn_w: u("dyn"), enc_relu: spec["act"].as_str() == Some("relu"),'
    if t2 not in data:
        raise RuntimeError("attn.rs 缺少预期的 AttnNet 构造字段")
    data = data.replace(t2, r2, 1)

    t3 = b"            for a in w.z.iter_mut() { *a = gelu(*a); }"
    r3 = (
        b"            if self.enc_relu { for a in w.z.iter_mut() { *a = a.max(0.0); } } "
        b"else { for a in w.z.iter_mut() { *a = gelu(*a); } }"
    )
    if t3 not in data:
        raise RuntimeError("attn.rs 缺少预期的编码器 FFN 激活行")
    data = data.replace(t3, r3, 1)
    return data


# Keep the three model inputs in sync with the battle cap. Pinned upstream stays untouched.
_BOND_LAYER_INPUTS = {
    "engine/src/econ/tokens.rs": b"z(layers)",
    "engine/src/econ/encode.rs": b"layers",
    "engine/src/econ/team.rs": b"l",
}


def _patch_bond_layers(name: str, data: bytes) -> bytes:
    layers = _BOND_LAYER_INPUTS[name]
    old = b"crate::jsmath::min(3.0, " + layers + b" / 100.0)"
    new = b"crate::jsmath::min(crate::player::BOND_LAYER_CAP / 100.0, " + layers + b" / 100.0)"
    if data.count(old) != 1:
        raise RuntimeError(f"{name} 盟约叠层输入与固定版本不符")
    return data.replace(old, new, 1)


def _prepare(src: Path, work: Path) -> None:
    base_native = src if (src / "native").is_dir() else FALLBACK_NATIVE_SRC
    ark, native = src / "ark", base_native / "native"
    crate = work / "engine"
    tree = json.loads((src / "ark_tree.json").read_bytes())
    assert tree["sha"] == PIN and not tree["truncated"], "ark_tree.json 校验失败"
    blobs = {x["path"]: x["sha"] for x in tree["tree"] if x["type"] == "blob"}
    for fn in sorted((ark / "engine").rglob("*")):
        if not fn.is_file() or fn.suffix not in (".rs", ".toml", ".lock", ".json"):
            continue
        if fn.suffix == ".json" and "src" not in fn.relative_to(ark / "engine").parts:
            continue
        data = fn.read_bytes()
        name = fn.relative_to(ark).as_posix()
        assert blobs[name] == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest(), name
        if name.endswith("/remote.rs"):
            if b"UnixStream::connect(&sock)" not in data:
                raise RuntimeError("remote.rs 缺少预期的 UnixStream::connect(&sock)")
            stub = b"""// Workbench change 2026-12-25. Windows CPU only, no GPU socket.
fn disabled_server(_: &str) -> std::io::Result<UnixStream> {
    Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "Local CPU only"))
}
"""
            data = data.replace(b"UnixStream::connect(&sock)", b"disabled_server(&sock)")
            if b"pub fn init(" not in data:
                raise RuntimeError("remote.rs 缺少预期的 pub fn init(")
            data = data.replace(b"pub fn init(", stub + b"pub fn init(", 1)
        if name in _BOND_LAYER_INPUTS:
            data = _patch_bond_layers(name, data)
        if name == "engine/src/econ/attn.rs":
            data = _patch_attn_relu(data)
        if name == "engine/src/econ/tables.rs":
            data = data.replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/tables.json")',
                b'"./tables.json"',
            )
            if b"CARGO_MANIFEST_DIR" in data:
                raise RuntimeError("Unexpected absolute table path")
            data = b"// Workbench change 2026-12-16. Use the bundled tables directory.\n" + data
        if name.endswith("/version.rs"):
            data = data.replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../training/econ/")',
                b'"./training/econ/"',
            ).replace(
                b'concat!(env!("CARGO_MANIFEST_DIR"), "/../third_party/Stronghold-Protocol/")',
                b'"./upstream/"',
            )
            data = b"// Workbench change 2026-12-16. Resolve runtime data from the isolated runner directory.\n" + data
        _put(work / name, data)

    adapter = MAA / "alphaark" / "alphaark_cpu.rs"
    assert adapter.is_file(), f"缺少 {adapter}"
    _put(crate / "src/bin/alphaark_cpu.rs", adapter.read_bytes())
    for folder in ("vendor", "toolchain"):
        if not (work / folder).exists():
            shutil.copytree(native / folder, work / folder)
    config = b'[source.crates-io]\nreplace-with="local"\n[source.local]\ndirectory="vendor"\n'
    _put(work / ".cargo/config.toml", config)


def _build(work: Path) -> Path:
    gcc = Path(shutil.which("gcc.exe") or "")
    if not gcc.is_file() or "mingw" not in subprocess.check_output(
        [str(gcc), "-dumpmachine"], creationflags=subprocess.CREATE_NO_WINDOW
    ).decode():
        raise RuntimeError("需要 Windows MinGW GCC 工具链")
    tool = work / "toolchain/bin"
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
    env.update(
        PATH=os.pathsep.join(
            map(str, (tool, gcc.parent, Path(os.environ["WINDIR"]) / "System32", os.environ["WINDIR"]))
        ),
        CARGO_HOME=str(work / "home"),
        CARGO_TARGET_DIR=str(work / "target"),
        CARGO_NET_OFFLINE="true",
        CARGO_PROFILE_RELEASE_DEBUG="0",
        CARGO_PROFILE_RELEASE_STRIP="symbols",
        CARGO_PROFILE_RELEASE_LTO="off",
        CARGO_PROFILE_RELEASE_CODEGEN_UNITS="32",
        TEMP=str(work),
        TMP=str(work),
        CC=str(gcc),
        AR=str(gcc.with_name("ar.exe")),
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(
            ("-C", "link-self-contained=yes", f"--remap-path-prefix={work}=.")
        ),
    )
    subprocess.run(
        [str(tool / "cargo.exe"), "build", "--release", "--frozen", "--jobs", "5", "--bin", "alphaark_cpu"],
        cwd=work / "engine",
        env=env,
        stdin=subprocess.DEVNULL,
        check=True,
        creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
    )
    return work / "target/release/alphaark_cpu.exe"


def _export_unified_weights(ckpt_path: Path, src: Path, work: Path) -> tuple[Path, Path, Path]:
    ck = load_pt_archive_numpy(ckpt_path)
    econ_out = work / "exported_weights" / "econ-v0.3.2"
    place_out = work / "exported_weights" / "placement-v0.2.0.genrs"
    tpl_genrs = src / "models" / "placement-v0.2.0.genrs"
    assert tpl_genrs.is_file(), f"缺少 SHGENRS4 模板: {tpl_genrs}"

    n_econ, n_place, spec = export_unified_from_numpy(ck, tpl_genrs, econ_out, place_out)
    # 同步落盘一份到 checkpoints/meta_v3_abyss 目录以便本地存档备查
    ckpt_dir = ckpt_path.parent
    _put(ckpt_dir / "best_unified.genrs", place_out.read_bytes())
    _put(ckpt_dir / "best_unified.econrs", econ_out.read_bytes())
    _put(ckpt_dir / "best_unified.econrs.json", Path(f"{econ_out}.json").read_bytes())

    total_params = sum(int(np.asarray(v).size) for v in ck["model"].values())
    print(
        f"[build_unified_metav3] 零 PyTorch 纯 NumPy 双路折叠完成: "
        f"unified_params={total_params:,d} | econ_floats={n_econ:,d} "
        f"(d={spec['d']},L={spec['layers']},H={spec['heads']},act={spec['act']},team={'team' in spec}) | "
        f"place_floats={n_place:,d} | meta={ck.get('meta', {})}",
        flush=True,
    )
    return econ_out, Path(f"{econ_out}.json"), place_out


def _install(
    src: Path,
    work: Path,
    built_exe: Path,
    econ_bin: Path,
    econ_json: Path,
    place_genrs: Path,
    meta_ckpt: Path | None,
    dst: Path,
) -> dict[str, str]:
    binary = built_exe.read_bytes().lower()
    for prefix in (str(work), work.as_posix()):
        if any(prefix.lower().encode(codec) in binary for codec in ("utf8", "utf-16-le")):
            raise RuntimeError("alphaark_cpu.exe 包含本地构建目录路径")

    scorer_bin = src / "models" / "placement-scorer-v0.1.0.bin"
    if _sha(scorer_bin) != SCORER_SHA256:
        raise RuntimeError("placement-scorer-v0.1.0.bin SHA-256 校验失败")

    files: dict[str, Path] = {
        "alphaark_cpu.exe": built_exe,
        "econ-v0.3.2": econ_bin,
        "econ-v0.3.2.json": econ_json,
        "placement-v0.2.0.genrs": place_genrs,
        "placement-scorer-v0.1.0.bin": scorer_bin,
    }

    base_native = src if (src / "native").is_dir() else FALLBACK_NATIVE_SRC
    ark = src / "ark"
    for name in ("tables_v3_1_1.json", "diy_v3_1_1.json"):
        files[name] = ark / "engine" / name
    raw = base_native / "native/formal_data/data/versions" / SLUG
    assert len(list(raw.glob("*.json"))) == 16, "formal_data json 数量异常"
    for path in raw.glob("*.json"):
        files["data/" + path.name] = path
    econ = ark / "training/econ/versions/v3_1_1"
    for path in econ.rglob("*.json"):
        files[path.relative_to(ark).as_posix()] = path
    for name in ("LICENSE", "NOTICE.md"):
        files[name] = ark / name
        files["upstream-" + name] = base_native / "up" / name
    if meta_ckpt is not None and meta_ckpt.is_file():
        files["best_meta_v3.pt"] = meta_ckpt

    for name, path in files.items():
        _put(dst / name, path.read_bytes())

    srczip = work / "UnifiedBrain-MetaV3-source.zip"
    with zipfile.ZipFile(srczip, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(MAA / "alphaark" / "alphaark_cpu.rs", "alphaark_cpu.rs")
        for name in ("engine/src/econ/attn.rs", *_BOND_LAYER_INPUTS):
            z.write(work / name, name)
        z.write(Path(__file__), "build_unified_metav3.py")
        for name in ("LICENSE", "NOTICE.md", "upstream-LICENSE", "upstream-NOTICE.md"):
            z.write(dst / name, name)
        z.writestr(
            "BUILD.txt",
            "UnifiedBrain-MetaV3 all-in-one single-backbone adapter built from pin " + PIN + ".\n"
            "Economic bond features use min(BOND_LAYER_CAP / 100.0, layers / 100.0) in tokens, encode and team.\n"
            "Both econ-v0.3.2 (act=relu, team=True, pool=True) and placement-v0.2.0.genrs (SHGENRS4)\n"
            "are algebraically folded with zero error from a single 3.19M UnifiedBrain checkpoint.\n",
        )
    _put(dst / srczip.name, srczip.read_bytes())
    files[srczip.name] = srczip

    hashes = {name: _sha(path) for name, path in sorted(files.items())}
    manifest = {
        "commit": PIN,
        "api": 1,
        "variant": "unified_metav3",
        "arch": "UnifiedBrain-3.19M-MetaEvolverV3",
        "sha256": hashes,
    }
    _put(dst / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser(description="离线导出并编译打包 models/unified_metav3")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="UnifiedBrain PyTorch 权重路径")
    ap.add_argument("--meta-ckpt", type=Path, default=DEFAULT_META_CKPT, help="MetaEvolver V3 元控制器快照")
    ap.add_argument("--work", type=Path, default=None, help="纯 ASCII 编译工作目录")
    ap.add_argument("--keep-work", action="store_true", help="保留 Cargo 缓存目录以便增量编译")
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="输出模型目录")
    args = ap.parse_args()

    src = DEFAULT_SRC.resolve()
    ckpt = args.ckpt.resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"未找到 UnifiedBrain 权重: {ckpt}")
    dst = args.dest.resolve()

    if args.work is not None:
        work = args.work.resolve()
    else:
        work = Path(WS.anchor) / "aa_unified_metav3_bld"
    if not str(work).isascii():
        raise ValueError(f"编译目录必须为纯 ASCII 路径: {work}")
    work.mkdir(parents=True, exist_ok=True)
    try:
        print(f"[build_unified_metav3] 导出单骨干全合一权重: {ckpt}", flush=True)
        econ_bin, econ_json, place_genrs = _export_unified_weights(ckpt, src, work)
        print(f"[build_unified_metav3] 准备离线源码与工具链: {work}", flush=True)
        _prepare(src, work)
        print("[build_unified_metav3] 编译 alphaark_cpu.exe (jobs=5, BELOW_NORMAL)...", flush=True)
        built_exe = _build(work)
        hashes = _install(src, work, built_exe, econ_bin, econ_json, place_genrs, args.meta_ckpt, dst)
        print(
            f"[build_unified_metav3] 安装完成: {dst} | 文件数={len(hashes)} | "
            f"alphaark_cpu.exe={hashes['alphaark_cpu.exe'][:16]} | "
            f"econ={hashes['econ-v0.3.2'][:16]} | "
            f"place={hashes['placement-v0.2.0.genrs'][:16]}",
            flush=True,
        )
    finally:
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
