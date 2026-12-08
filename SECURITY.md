# 安全策略 / Security Policy

## 支持的版本 / Supported Versions

| 版本 / Branch | 安全更新支持 |
| :--- | :---: |
| `main` / `v7.0-2.8.01` | ✅ 支持 |
| 历史旧版提交 | ❌ 不再维护 |

## 漏洞私密报告 / Reporting a Vulnerability

**请勿在公开 Issue 或 Pull Request 中直接披露尚未修复的安全漏洞细节。**

如发现安全隐患（例如路径穿越、命令注入、凭据泄露、依赖漏洞等），请通过以下方式私密提交：

1. 前往本仓库 **Security → Advisories → Report a vulnerability**（已开启 GitHub Private Vulnerability Reporting）提交私密漏洞报告；
2. 请尽量附上复现步骤、影响范围、相关文件路径及建议修复方案；
3. 仓库维护者通常会在 **7 天内**确认收到并评估修复优先级。

## 使用安全建议 / User Security Guidelines

- **仅限本机监听**：`stronghold_maa/web_ui.py` 与桌面端默认仅监听 `127.0.0.1` 本机回环地址。**切勿**在无身份鉴权与反向代理保护的情况下将其以 `--host 0.0.0.0` 直接暴露到局域网或公网。
- **核验模型权重完整性**：从 GitHub Releases 下载 `.zip` / `.onnx` 与 OCR 资源包后，建议对照同版本 `SHA256SUMS.txt` 校验哈希（PowerShell：`Get-FileHash <file> -Algorithm SHA256`）。
- **勿上传个人敏感数据**：提交 Issue / PR 或 Fork 开发时，请勿附带 `.env`、SSH 私钥、ADB/账号凭据，或包含个人隐私信息的 `stronghold_maa/debug/` 截图与日志。
- **合规声明**：本项目仅供个人学习与强化学习算法研究交流使用，请遵守相关游戏及第三方平台服务条款。
