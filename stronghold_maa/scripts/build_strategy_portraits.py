"""
===============================================================================
卫戍协议 61 官方策略头像特征库构建脚本（build_strategy_portraits.py）
===============================================================================
将 third_party/StrongholdAssistant 中的 61 个官方策略头像（band_*.webp，96x96 RGBA）
合成至游戏选策页暗青底色后缩放为 32x32 BGR 数组，打包为单个轻量 .npz 文件
（~110 KB，零运行时 WebP 解码依赖，支持动态裁切掩码以识别滚动半截行）。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def build_portrait_bank(webp_dir: Path, out_paths: list[Path]) -> tuple[int, int]:
    """从 webp_dir 构建 32x32 BGR 策略头像库并原子写入所有目标 .npz 路径。"""
    files = sorted(webp_dir.glob("band_*.webp"))
    if not files:
        raise FileNotFoundError(f"未在 {webp_dir} 找到 band_*.webp 策略头像文件")

    ids: list[str] = []
    bgr_list: list[np.ndarray] = []
    # 游戏 2/3 选择策略页格内暗青底色（BGR ≈ 18, 22, 15）
    bg = np.array([18.0, 22.0, 15.0], dtype=np.float32)
    for fp in files:
        raw = np.fromfile(str(fp), dtype=np.uint8)
        im = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim != 3 or im.shape[2] < 3:
            continue
        if im.shape[2] >= 4:
            rgb = im[:, :, :3].astype(np.float32)
            alpha = im[:, :, 3:4].astype(np.float32) / 255.0
            comp = np.clip(rgb * alpha + bg * (1.0 - alpha), 0.0, 255.0).astype(np.uint8)
        else:
            comp = im[:, :, :3]
        small = cv2.resize(comp, (32, 32), interpolation=cv2.INTER_AREA)
        ids.append(fp.stem)
        bgr_list.append(small)

    ids_arr = np.array(ids, dtype="<U32")
    bgr_arr = np.stack(bgr_list, axis=0).astype(np.uint8)  # (N, 32, 32, 3)

    last_size = 0
    for dst in out_paths:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(str(tmp), ids=ids_arr, bgr32=bgr_arr)
        tmp.replace(dst)
        last_size = int(dst.stat().st_size)
    return len(ids), last_size


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="构建卫戍协议 61 策略头像特征库 (.npz)")
    parser.add_argument(
        "--webp-dir",
        type=Path,
        default=root / "third_party" / "StrongholdAssistant" / "src" / "ui" / "public" / "assets" / "data" / "strategies",
    )
    args = parser.parse_args()
    targets = [
        root / "stronghold_rl_ai" / "data" / "strategy_portraits_v2.npz",
        root / "stronghold_maa" / "resource" / "data" / "strategy_portraits_v2.npz",
    ]
    count, sz = build_portrait_bank(args.webp_dir, targets)
    print(f"已生成 {count} 个策略头像特征库 -> {[str(t) for t in targets]} ({sz:,} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
