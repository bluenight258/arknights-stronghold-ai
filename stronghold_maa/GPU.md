# Windows DirectML 推理

## 在作战台打开

在右上角「设备与偏好」展开「GPU 推理加速」。总开关默认关闭。可先点「性能测试」，再选择显卡和需要加速的模块。保存后，下次启动对局生效。自动选择会优先考虑支持 D3D12 且独立显存较大的设备。

- **原生经济**　统一的 Rust 引擎按需调用 DirectML 执行经济编码层。候选生成、模拟、摆位与排序仍在 CPU 上运行。支持的网络使用三份无权重模板，按当前模型在内存中生成计算图。切换经济模型无需导出另一套 ONNX 权重。
- **ONNX 策略**　通用策略、Solo20、AlphaStronghold 和 Garrison SP3 使用所选设备。若推理失败，将重建 CPU 会话并重试一次。
- **啊噗噜派 0.6**　含模型完整版的经济编码、摆位编码和落点朝向打分跟随「ONNX 策略」开关，使用 DirectML FP32。首次执行时，日志会分别显示这三项。特征处理、合法动作筛选和抽样仍在 CPU 上运行。该选项不改变 0.7 实验版的推理路径。
- **Maa OCR 和视觉识别**　Maa 使用自己的 DirectML 接口。视觉识别可独立开关，默认关闭。小模型的传输开销可能抵消加速收益。
- **性能测试**　在独立进程使用固定输入，比较一份已安装的经济编码器和一份视觉模型。各预热一次，显示七次耗时中位数和最大输出偏差。结果不含截图、游戏响应、进程通信或整轮决策。测试不会连接设备、启动对局或修改已保存的配置。

设备或运行库不可用时，请看模块状态和日志中的 CPU 回退提示。需要排查时可关掉对应模块，保存后重新启动对局。

## 源码构建

已带 `gpu/runtime` 与 `gpu/encoders` 的完整版可直接使用。作战台只保留 `bin/stronghold_engine_cpu.exe` 一份原生引擎，CPU 环境保留原有 onnxruntime。请勿向同一个 Python 环境混装两个 onnxruntime 包。

以下命令在 Windows x64 的 `stronghold_maa` 目录执行。使用 Python 3.14、项目依赖和 onnx 1.23.2。便携包内的构建脚本目录名为 `engine_build`。先准备统一引擎及模型。选用官方 Python wheel，脚本会核对文件名和摘要，仅提取运行需要的文件和许可声明。

```powershell
python -m pip download --only-binary=:all: --no-deps onnxruntime-directml==1.24.4 --dest .\wheels
python scripts/prepare_gpu_runtime.py .\wheels\onnxruntime_directml-1.24.4-cp314-cp314-win_amd64.whl
python scripts/export_gpu_encoder.py
python scripts/verify_gpu_encoder.py --models models --output gpu-check.json
```

运行最后一步需要可用的 DirectML 显卡。它比较本机模型在同一批模拟局面下的 CPU 和 GPU 候选分数及首选动作。打包时可向 `scripts/build_portable_release.py` 传入 `--gpu-runtime gpu`。发布校验会检查运行库与三份模板的摘要，并拒绝旧的独立 GPU 引擎。

## 含模型完整版的战斗建议

抓包自动托管使用其他模型决策时，啊噗噜派 0.6 在后台根据局面副本生成建议。每次只保留一份待算局面。发出建议前会复核对局、回合、席位和报文序号。手操模式以及由啊噗噜派 0.6 直接托管时仍同步计算。多个模型共用 DirectML 时，单次显卡调用互斥。

`scripts/build_featured_portable.py` 从已校验的预装包接入三个推理模块，并核对接入后的文件摘要。打包时只需仓库内的三份无权重模板。桌面端从本地已校验的 NPZ 在内存中组装计算图。

如需复核模板，使用上文的 onnx 版本和已经校验的 0.6 模型目录，执行以下命令。对照输出摘要与 `agent/gpu_assets.py` 中的 `UABQ_TEMPLATES`。

```powershell
python scripts/export_uabq.py models/uabq_gf_split build/uabq_graphs
```
