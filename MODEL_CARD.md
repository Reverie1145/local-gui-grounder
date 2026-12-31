# MicroGrounder v3

[下载 PyTorch 权重](https://raw.githubusercontent.com/Reverie1145/local-gui-grounder/main/weights/micro_grounder_v3.pt) · [网络结构](scripts/model.py) · [推理实现](scripts/infer_client.py) · [MITNC-1.0 许可证](LICENSE)

MicroGrounder v3 根据一张 RGB 界面图和一个简短的中文或英文控件名预测目标位置。可用于本地桌面 Agent 的只读定位。模型只输出定位信息，输入事件由独立的执行器控制。

| 项目 | 说明 |
| --- | --- |
| 默认文件 | `weights/micro_grounder_v3.pt`，13,542,164 字节 |
| 参数量 | 3,349,251 个可学习参数，状态字典共 303 个张量（含缓冲区） |
| 网络配置 | `base_c=64`，`text_dim=256` |
| 预处理 | RGB 双线性缩放到 448 × 288，像素归一化到 [0, 1]，字符编码最多 32 个位置 |
| 网络输出 | 112 × 72 热图、归一化坐标与目标存在性 logit |
| 定位方式 | 推理器在热图峰值周围 3 × 3 区域估计中心，并映射回原图。默认目标存在概率阈值为 0.5 |
| SHA-256 | `b2c235bcba707ea27e0d767cde75f2ca76d6344b286274dcb1f488106599ef96` |

## 验证下载

在仓库根目录使用 PowerShell。将文件哈希与上表比对，随后用已安装依赖的 Python 环境运行离线测试。

```powershell
Get-FileHash .\weights\micro_grounder_v3.pt -Algorithm SHA256
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 在本地图片上定位

在项目根目录执行以下 Python 示例，将 `screen.png` 改为获准使用的本地图片。示例仅读取指定文件，无需截图，也不会发送鼠标或键盘事件。

```python
import sys
from PIL import Image

sys.path.insert(0, "scripts")
from infer_client import DEFAULT_CKPT, LocalGrounderEngine

engine = LocalGrounderEngine(str(DEFAULT_CKPT), device="cpu")
with Image.open("screen.png") as file:
    frame = file.convert("RGB")
bounds = dict(left=0, top=0, width=frame.width, height=frame.height)
print(engine.predict_visual(frame, "设置", bounds))
```

## 训练与使用边界

训练使用合成界面和本地 Windows GUI 样本，其中包含 UIA 标注和应用界面样本。本次导出仅保留通用网络的 `model_state`、`img_w`、`img_h`、`base_c` 和 `text_dim`。不含原始样本、标签表、专用预测头、动作策略或训练记录。公开的训练脚本可用于自有数据，无法单独复现未发布的训练集。

同名控件、缩放、遮挡、小图标和未见过的界面布局都可能影响结果。`confidence` 表示模型估计的目标存在概率，无法保证坐标命中。使用者应在目标应用上独立验证，执行操作前检查窗口与命中位置。离线测试只覆盖文件完整性、网络兼容性和推理路径。

权重与代码采用 [MITNC-1.0](LICENSE)。请在使用和再分发前阅读完整条款，尤其是第 2 条的授权排除范围。
