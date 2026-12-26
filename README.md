# 单目手部 3D 姿态估计与实时手势识别系统

基于 **`WiLoR-mini` LoRA 单视角微调（`Exp-A`）** + **`SO(3)` 掌心规范化双源 5 类 `Hand-GCN v3`**（含官方 `bbox` IoU 清洗与真实 `Other` 负类）+ **逐关节自适应 `OneEuroFilter` 防抖**，支持左右手自动镜像适配、固定正视角/自由旋转切换与完整离线复现评测。

> 完整训练日志、消融曲线、低秩补丁格式与 P0 纠偏记录见 [TRAINING_LOG.md](TRAINING_LOG.md)。

---

## 核心评测结果

### 1. 3D 手部姿态估计（FreiHAND 官方全量 `3,960` 张，腕部相对 `MPJPE`）

| 模型 / 配置 | 样本数 | 腕部相对 MPJPE (mm) | PA-MPJPE (mm) | P95 / P99 (mm) | PCK@20mm | 第 3 号图 (mm) | 纯 GPU FPS（RTX 4060 实测） |
|---|---:|---:|---:|---:|---:|---:|---:|
| MediaPipe 轻量基线 | 39/40 | 44.67 | 16.32 | — | — | — | — |
| WiLoR 原版（`views=1`） | 3,960 | 10.90 | 5.52 | 19.14 / 27.32 | 90.59% | 14.55 | 43.33 ± 10.96 |
| WiLoR 原版（`views=5` TTA, 72°步长） | 3,960 | 10.65 | 5.47 | 18.54 / 28.13 | 91.12% | 61.60 | 7.62 ± 0.26 |
| **`Exp-A` LoRA（`views=1`，当前默认）** | **3,960** | **10.44** | **5.29** | **18.67 / 27.40** | **91.42%** | **15.66** | **38.05 ± 1.24** |

- 评价指标：预测与真值各自减去腕关节坐标，对 21 个关节计算三维欧氏距离均值（**无旋转/尺度拟合**）；目标 `< 12.0 mm`。
- **速度说明**：`Exp-A` 合并 LoRA 后与原版 `views=1` **网络结构完全同构，理论零额外推理开销**。原 RTX 3090 全量脚本报告的 `42.12 vs 38.01 FPS` 含磁盘读取、解码与 Procrustes SVD 耗时（属 I/O 抖动）；本表右列为本机 RTX 4060 Laptop GPU `torch.cuda.Event` 纯前向中位数实测（`baseline_1v` 3 次重复为 `[45.48, 21.24, 43.33] FPS`，`exp_a_1v` 为 `[37.12, 38.05, 40.08] FPS`，差异落在笔记本动态睿频波动范围内）。
- **TTA 诊断**（前 400 张原版 WiLoR）：小角度 3v `(-15°, 0°, +15°)` 将第 3 号图误差从原版 72° 5v 的 **`61.68 mm`** 压回 **`13.62 mm`**（均值 `10.67` vs `10.80 mm`，`10.40` vs `9.66 FPS`），证实 72° 步长把倒立/侧卧图送入正立预训练 ViT 会污染中位姿态共识。

#### `Exp-A` 抗遗忘与裁框扰动压力测试（FreiHAND eval 前 400 张，`seed=42`）

| 场景 | Baseline 1v (mm) | Exp-A 1v (mm) | Δ (Exp-A − Base) | Baseline PA | Exp-A PA |
|---|---:|---:|---:|---:|---:|
| `clean` | 10.83 | **10.42** | -0.40 | 5.36 | 5.14 |
| `shift_scale_black`（±10% 平移 / 0.8–1.2× 缩放 / 黑边） | 11.27 | **11.13** | -0.13 | 5.55 | 5.36 |
| `rotate_20`（±20° 同步旋转 / 黑边） | 11.02 | **10.95** | -0.07 | 5.36 | 5.16 |
| `blur_brightness`（5×5 模糊 + 亮度/对比度） | 11.92 | **11.45** | -0.47 | 5.83 | 5.52 |
| `combined_webcam`（综合模拟摄像头裁框） | 11.27 | **11.22** | -0.05 | 5.47 | 5.30 |

`Exp-A` 在全部 5 种扰动下均未出现灾难性遗忘（MPJPE 与 PA-MPJPE 全胜），但在几何裁框扰动下优势收窄至 `-0.05 ~ -0.13 mm`，说明单域微调部分适配了 FreiHAND 居中正立分布。原始数据见 [reports/wilor_robustness.json](reports/wilor_robustness.json)。

### 2. 手势识别（5 类：`OK / Rock / Paper / Scissors / Other`，同口径评测）

基于 HaGRID 官方 `bboxes` IoU 匹配清洗 + 排除视觉重叠 5 类后的 **`9` 类非重叠负手势 + `no_gesture` 第二只手**，按官方 `user_id` 严格 8:1:1 划分。测试集共 **`990` 张独立样本**（目标 4 类 **`729`** + 真实 `Other` 负类 **`261`**，**`test` 严格仅整图检测**，检出 `879` 张 = 目标 `663` + `Other` `216`）。完整报告见 [reports/gesture_fair_eval.json](reports/gesture_fair_eval.json)：

| 骨架后端 | 方法 | 5类总体 (N=879) | 目标4类检出 (N=663) | 目标4类端到端 (N=729) | OK | Rock | Paper | Scissors | 真实 Other 拒识 (N=216) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MediaPipe | 原版几何规则（15 行） | 77.47% | 87.63% | 79.70% | 58.3% | 97.5% | 99.4% | 97.5% | 46.30% (100/216) |
| **MediaPipe** | **`Hand-GCN v3`（部署 `0.55`）** | **97.04%** | **97.44%** | **88.61%** | **97.1%** | 96.9% | 98.8% | 96.8% | **95.83% (207/216)** |
| WiLoR Exp-A 1v | 原版几何规则（15 行） | 86.01% | 98.94% | 89.99% | 97.1% | 100.0% | 100.0% | 98.7% | 46.30% (100/216) |
| **WiLoR Exp-A 1v** | **`Hand-GCN v3`（部署 `0.55`）** | **98.75%** | **98.94%** | **89.99%** | **98.9%** | **99.4%** | **98.8%** | **98.7%** | **98.15% (212/216)** |

- **清洗与负类关键收益**：
  - 官方 `bbox` IoU 匹配重选了 **`771` 个非 0 号手**（旧 v1/v2 用 `num_hands=1` 抓错了大量多手图里的 `no_gesture` 放松手），使目标 4 类测试精度全面跃升；
  - 假阳性 `OK`（`FP → OK`）由旧 v2 的 `60/94（63.8%）` 降至部署态 **MediaPipe `0/26（0.0%）` / WiLoR `0/11（0.0%）`**；
  - 真实 `Other` 拒识率从规则的 `46.30%` 提升至 **`95.83%`（MediaPipe）/ `98.15%`（WiLoR）**；5 种合成 OOD 手势（`Pointing`/`Three`/`ThumbsUp`/`PinkyOnly`/`RockOn`）**5/5（100%）**高置信拒识（`0.932–0.973`）；
  - `SO(3)` 6 角度 3D 旋转实测全角度零掉点（MediaPipe 均 `97.04%`, `max_logit_diff=2.53e-06`；WiLoR 均 `98.75%`, `max_logit_diff=1.01e-06`）。
- 旧版小样本基线（100 张 HaGRID / 40 张 FreiHAND）保留于 [metrics.json](metrics.json)，原版 WiLoR 80 张记录保留于 [benchmark_rgb.json](benchmark_rgb.json) / [benchmark_holdout.json](benchmark_holdout.json)。

---

## 本机实时演示

- **GPU 高精度模式**：双击 `start_gpu.bat`（或直接运行 `python hand.py --gpu`，均自动检测 `weights/wilor_exp_a.ckpt` 并默认使用 `views=1`），支持双手机位主手优先选取（`num_hands=2` 面积×中心度打分）、左右手 2 帧防抖镜像翻转与**先滤波后裁剪/分类**因果防抖管线。左侧展示 MediaPipe 2D 关键点，右侧展示 WiLoR 3D 骨架与 `Hand-GCN v3` 5 类手势判定（含概率 EMA 平滑与滞回阈值）。
- **轻量 CPU 模式**：双击 `start.bat`（纯 MediaPipe + 纯 NumPy `Hand-GCN v3`，无需 PyTorch / GPU）。
- **快捷键**：`Space` / `R` 切换自动旋转，`F` 切换固定正视角，`A` / `D` 手动旋转，`S` 开关逐关节 `OneEuroFilter` 防抖，`Q` / `Esc` 退出。两种模式均仅在内存中处理画面，不保存摄像头录像。
- 命令行可传参：如 `python hand.py --gpu --front`、`python hand.py --gpu --views 1 --ckpt weights/wilor_exp_a.ckpt` 或 `start.bat --source 1`。

---

## 从 GitHub 复现

### 1. 基础环境与轻量模式

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe hand.py
```

首次运行 `start.bat` 会自动下载 `hand_landmarker.task`（约 7.5 MB）。

### 2. GPU 模式与 `Exp-A` 低秩补丁还原

推荐使用统一独立环境（见 [requirements-gpu.txt](requirements-gpu.txt)）以避免跨版本 `sys.path` 混用；`start_gpu.bat` 支持通过环境变量 `HAND_POSE_GPU_PYTHON` 指定 GPU Python，否则自动按 `.venv-gpu` → `PATH` → `CONDA_PREFIX` → `conda info --base` 顺序查找：

```powershell
# 先按本机 CUDA 版本安装 PyTorch + torchvision，再安装统一依赖
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt

# 一键拉取固定版本源码、校验基础权重并应用 39.28 MB 低秩补丁（可选 --patch-url 从 GitHub Releases 下载）
python setup_gpu.py --apply-patch

# 仅校验现有源码 commit 与全部权重/补丁 SHA-256
python setup_gpu.py --verify-only
```

- `setup_gpu.py` 将 [WiLoR-mini](https://github.com/warmshao/WiLoR-mini) 固定至指定 commit 并校验 `wilor_final.ckpt`（~2.39 GiB）、`mano_mean_params.npz` 与 `weights/wilor_exp_a_patch.pt`（`39.28 MB`，最大重构误差 `1.63e-05`）的 SHA-256。
- 若使用 GitHub Releases 分发补丁而本地不存在 `wilor_exp_a_patch.pt`，直接传 `python setup_gpu.py --apply-patch --patch-url <Release直链>` 即可。

### 3. 复现评测、图表与自动化单测

```powershell
# 轻量环境回归测试（零警告）
.\.venv\Scripts\python.exe -W error -m unittest discover -s tests -v

# GPU/PyTorch 环境全量测试（覆盖 PyTorch/NumPy 对齐、LoRA merge 与 patch 往返校验）
python -m pytest tests -v

# 同口径手势评测（无需 GPU）
.\.venv\Scripts\python.exe scripts/eval_gesture_fair.py

# FreiHAND 全量 3,960 评测（需 GPU 与官方数据集，已内置 CUDA Event 纯前向计时）
python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_a.ckpt --out reports/exp_a_1v.json

# 纯 GPU 测速、抗遗忘扰动压测与小角度 TTA 诊断
python scripts/eval_wilor_robustness.py

# 刷新全部 300 DPI PPT 图表与 reports/ppt_summary.md
.\.venv\Scripts\python.exe scripts/plot_ppt_charts.py
```

---

## 主要模块说明

| 路径 | 职责 |
|---|---|
| `hand.py` | 实时双屏主程序（双手机位主手优先选取、先 `OneEuroFilter` 滤波再裁剪/分类、左右手 2 帧防抖翻转、概率 EMA + 滞回手势状态机） |
| `precision.py` | `WiLoR-mini` GPU 推理封装（支持自定义 `--ckpt`、`views=1/5` 与残差返回） |
| `filters.py` | 纯 NumPy 逐关节自适应 `OneEuroFilter` |
| `models/hand_gcn.py` | `SO(3)` 掌心规范化特征提取（含共线姿态 Gram-Schmidt 正交兜底）、3 层残差 `HandGCN` 与 ONNX/纯 NumPy 统一推理封装 |
| `models/lora.py` | 教学级手写 `LoRALinear`、`inject_lora()`、`merge_lora()` |
| `scripts/prepare_and_extract_v3.py` | `Hand-GCN v3` 官方 `bbox` IoU 清洗、第 5 类 `Other` 采样与双源骨架提取（`prepare` / `extract-mp` / `extract-wilor`） |
| `scripts/eval_gesture_fair.py` | `Hand-GCN v3` 同口径评测（目标 4 类 + 真实 `Other` OOD + 6 角度 `SO(3)` + 合成 OOD + 旧 v2 集对照） |
| `scripts/eval_freihand_full.py` | FreiHAND 官方全量 3,960 张统一口径评测（含 CUDA Event 纯前向测速） |
| `scripts/eval_wilor_robustness.py` | 纯 GPU 测速、5 场景裁框扰动抗遗忘压测与 3v/5v TTA 诊断 |
| `scripts/wilor_patch.py` | LoRA 增量补丁提取与还原工具（`extract` / `apply`） |
| `requirements-gpu.txt` | GPU 完整模式与训练/评测统一依赖声明 |
| `setup_gpu.py` | 固定版本源码拉取、基础权重与补丁 SHA-256 校验（`--verify-only`）、一键还原补丁（`--apply-patch` / `--patch-url`） |
| `tests/` | 5 个回归测试模块（13 项单测：滤波、SO(3) Hand-GCN 共线正交安全与双端对齐、几何规则/主手选取/渲染、LoRA、patch 往返） |
| `scripts/plot_ppt_charts.py` | 自动生成 `reports/charts/fig1`–`fig6` 与 `reports/ppt_summary.md` |

---

## 上游来源与许可声明

- 本仓库**不分发**第三方预训练权重与原始数据集。
- **MANO 许可提醒**：`WiLoR-mini` 与本仓库衍生补丁 `wilor_exp_a_patch.pt` 基于 [MANO](https://mano.is.tue.mpg.de/) 参数化手部模型，使用及再分发须遵守 MANO 官方非商业研究许可条款。
- 上游引用：[warmshao/WiLoR-mini](https://github.com/warmshao/WiLoR-mini)、[Google MediaPipe Hand Landmarker](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)、[HaGRID 30k](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)、[FreiHAND Dataset](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)。
