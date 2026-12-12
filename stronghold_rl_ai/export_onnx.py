"""
离线将 stronghold_rl_ai 训练产出的 best.pt 导出为跨平台 ONNX（opset 17）文件。
用法：
  python -X utf8 export_onnx.py --ckpt runs/v5_strategy_attention/checkpoints/best.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="将 V6/V7/V8 StrongholdActorCritic 权重导出为 ONNX")
    parser.add_argument("--ckpt", type=str, required=True, help="输入 .pt 权重路径")
    parser.add_argument("--out", type=str, default="", help="输出 .onnx 路径（默认同名 .onnx）")
    args = parser.parse_args()

    import torch
    from checkpoint_config import load_model

    ckpt_path = Path(args.ckpt)
    out_path = Path(args.out) if args.out else ckpt_path.with_suffix(".onnx")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = load_model(payload, "cpu")
    exported = model.export_onnx(out_path)
    size_mb = exported.stat().st_size / (1024 * 1024)
    print(f"✅ 成功导出 ONNX：{exported} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
