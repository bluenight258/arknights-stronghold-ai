"""检查 5090 训练机上的 Python / PyTorch / RTX 5090 CUDA 算子是否就绪。"""

from __future__ import annotations

import importlib.util
import sys

print("PYTHON:", sys.executable, sys.version.split()[0])
for mod in ("numpy", "torch", "onnx"):
    print(f"HAS_{mod.upper()}:", importlib.util.find_spec(mod) is not None)

if importlib.util.find_spec("torch") is not None:
    import torch

    print("TORCH_VERSION:", torch.__version__)
    print("CUDA_VERSION:", torch.version.cuda)
    print("CUDA_AVAILABLE:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU_NAME:", torch.cuda.get_device_name(0))
        try:
            a = torch.randn((256, 256), device="cuda")
            b = (a @ a).sum().item()
            print("CUDA_MATMUL_OK:", True, round(b, 2))
        except Exception as exc:
            print("CUDA_MATMUL_OK:", False, repr(exc))
