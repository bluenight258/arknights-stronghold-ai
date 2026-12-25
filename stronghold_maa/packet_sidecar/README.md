# 可选的 Node.js 抓包后端

「抓包加速」默认使用原生后端。选择「Node.js」才会启用本目录的辅助程序，纯视觉模式不需要它。请仅在本人有权操作的 Windows 设备上使用。控制台检查组件、驱动和权限配置，实际是否接入以对局日志为准。

## 使用 V8.3.4 发行包

安装版和免安装版均内置 Node.js v24.24.0、采集器和本版本的协议表。先运行「离线自检」，再选择「抓包加速 → Node.js · 实验」。切换后重新启动任务。使用 ETW 时请用管理员入口。Npcap 驱动需另装，运行时不会修改系统的 PATH。

选择原生后端时可在回执超时后通过画面和详情查名核实操作。Node.js 走独立的快照逻辑，数据不齐时使用 OCR。使用源码或其他版本时请对照以下说明。

## 从源码准备

1. 安装 Node.js 20 或更新版本。准备 [arknights-live v0.2.8](https://github.com/c-x-b/arknights-live/tree/63375f884d2e2caddcffd923b1934e25c8174cbe) 的固定版本源码，保留 src、data、native/ak-cap 和 scripts/fixtures/records 目录。
2. 进入本目录，在 PowerShell 设置参考仓路径并构建。把示例路径换成本机路径。

~~~powershell
$env:STRONGHOLD_REF_ROOT = (Resolve-Path 'D:\Source\arknights-live').Path
npm.cmd ci --ignore-scripts
npm.cmd run build
npm.cmd test
~~~

3. 使用参考仓 native/ak-cap 的原始源码构建 Windows 版 ak-cap.exe，将它放在本目录的 bin 下。生成的 dist/sidecar.cjs 和 bin/ak-cap.exe 不进入 Git。
4. 从设置了上述变量的终端启动工作台，或在本目录准备相同版本的 data 目录。运行时以 STRONGHOLD_REF_ROOT 下的 data 为先，未设置时读取本目录的 data。找不到 Node 时可以将 STRONGHOLD_NODE_PATH 设为 node.exe 的绝对路径。

## 使用与排查

- 在抓包加速设置中选择 Node.js，再选择自动、ETW 或 Npcap。需要权限时使用管理员入口。已安装的 Npcap 驱动明确允许普通用户访问时，选择 Npcap 会沿用当前进程权限。自动和 ETW 保留原有权限检查。自定义地址和离线回放请切回原生后端。
- 应用一次只会启动一个后端。当前局没有新鲜的可用数据时，保留画面识别。结算后清空上一局的状态，连打继续沿用所选策略。
- 每次运行使用独立的临时目录。确认采集器停止并读完末尾数据后，删除本次的 battle.pcapng。异常断电、强制结束或文件锁定可能留下临时文件。请勿公开上传抓包目录。
- npm test 使用上游本地记录检查联机结算、提前结束和下一局单人对战，不会连接设备。它不能证明实机捕获可用。
- 程序优先使用显式配置和 STRONGHOLD_NODE_PATH，其次是随包的 Node.js，最后才探测系统运行时。运行时无需 node_modules。
- 使用旧的本地试用包时请检查其组件是否完整。正式包从固定源码重新构建，不包含私人试用目录。

上游来源和随附源码的重建步骤见 [NOTICE.md](NOTICE.md)，许可全文见 [LICENSE](LICENSE)。
