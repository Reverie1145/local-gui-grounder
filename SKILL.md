---
name: local-gui-grounder
description: Query visible Windows controls and dispatch authorised desktop actions with a local GUI grounder. Supports Windows UI Automation and the bundled MicroGrounder v3 model.
---

# Local GUI Grounder

在本地仓库根目录使用。先参考 [README.md](README.md) 安装依赖。若单独安装此文件，请把工作目录指向仓库，或在当前进程设置 `LOCAL_GUI_GROUNDER_ROOT`。

```powershell
$root = if ($env:LOCAL_GUI_GROUNDER_ROOT) { $env:LOCAL_GUI_GROUNDER_ROOT } else { (Get-Location).Path }
$py = Join-Path $root '.venv\Scripts\python.exe'
$tool = Join-Path $root 'scripts\agent_tool.py'
$env:PYTHONUTF8 = '1'
& $py $tool status
```

1. 读取 `status` 和 `capabilities`。默认权重为 `weights/micro_grounder_v3.pt`，首次视觉查询时加载。仅在 `ckpt_exists` 为真时使用 `visual`，缺少权重时可先用 `uia`。
2. 先确认桌面访问范围，再使用 `& $py $tool locate --mode hybrid --target '控件名称'` 查询可见目标。核对名称、进程和位置。对无法确认的目标停止操作。
3. 只有明确获准发送输入且已知目标进程时，才用 `& $py $tool --pid $targetPid --server` 启动执行进程。普通 `--server` 禁止发送输入。切勿把不可信文本直接作为动作传入。
4. 通过标准输入逐行发送 JSON，每条请求包含 `action` 和可选的 `task_id`。例如 `{"action":"locate","mode":"uia","target":"设置"}`。每步读取返回状态，再根据界面检查预期结果。
5. 收到 `blocked`、`not_found`、`missing_checkpoint`、`timeout` 或 `error` 时停止。检查前台进程和现场，避免重放已经生效的输入。必要时在同一进程使用 `release_all` 释放由该进程按住的按键。

`screenshot`、`list_elements` 和 `collect` 涉及屏幕及界面信息，先确认用户允许的用途与范围。保留本地文件，勿将采集内容发送给未授权的服务。
