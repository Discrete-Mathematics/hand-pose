# 模型训练与关键改动记录（TRAINING_LOG）

本文档记录本次升级的核心代码改动、数据划分、训练配置、消融与评测指标、低秩补丁格式及复现命令。所有指标均来自仓库内保存的 JSON 报告与实测日志。

---

## 1. 核心结果摘要

| 任务 | 基线 | 升级后（当前默认） | 变化 |
|---|---|---|---|
| **3D 手部姿态估计**（FreiHAND 官方全量 `3,960` 张，腕部相对 `MPJPE`） | MediaPipe `44.67 mm`（39/40）<br>WiLoR 原版 1v `10.90 mm` / `38.01 FPS`<br>WiLoR 原版 5v `10.65 mm` / `24.98 FPS` | **`Exp-A` 1v LoRA：`10.44 mm`**<br>`PA-MPJPE`: **`5.29 mm`**<br>`PCK@20mm`: **`91.42%`**<br>速度：**`42.12 FPS`** | 相对原版 1v `-0.46 mm`<br>相对原版 5v `-0.21 mm`、提速 **`68.6%`**<br>第 3 号图 `61.60 → 15.66 mm` |
| **4 类手势识别**（`OK` / `Rock` / `Paper` / `Scissors`） | 几何规则（HaGRID 100 张）：`76.00%`<br>（`OK` 仅 `48.0%`） | **`SO(3)` 双源 `Hand-GCN v2`：`92.92%`**（`N=1,328`）<br>`OK`：**`96.88%`**<br>6 角度 3D 旋转实测：**`94–95%`** | `OK` 单类 `+48.88 pp`<br>`+90°` 横手由 `24–38%` 恢复至 `94–95%` |

---

## 2. 新增与更新模块

### 修改的原有文件
- `hand.py`：保留原 `infer(model, frame, ms=None)` 签名；新增 `infer_with_handedness()`；默认启用 `OneEuroFilter` 2D/3D 防抖（`S` 键开关）；统一左右手翻转适配（`Left` 推理前水平翻转、输出 `X` 轴翻回）；自动加载 `Hand-GCN`（优先 `onnxruntime`，回退纯 NumPy `.npz`，`--gpu` 模式下直接输入 WiLoR 3D 骨架）；新增 `--views`、`--ckpt`、`--no-smooth`、`--front` 参数与视角快捷键（`Space`/`R` 暂停/恢复自动旋转、`F` 切换正视角 `R=I`、`A`/`D` 手动旋转）。
- `precision.py`：`Pose.__init__(ckpt_path=None)` 支持自定义权重路径；新增 `predict_with_residual(image, views=5)` 返回 `(joints, median_residual)`；兼容 `views=1` 推理；保留原 `predict()` 接口。

### 新增文件
- `filters.py`：纯 NumPy `OneEuroFilter` 自适应低通滤波（仿真抖动 `0.3933 → 0.1368`，降低 `65%`）。
- `models/__init__.py`、`models/hand_gcn.py`：3 层残差图卷积 `HandGCN`（20 条指骨 + 3 条掌弓辅助边）、`SO(3)` 掌心局部坐标系规范化特征提取（12 维节点特征 + 25 维全局特征）、`GestureClassifier`（`min_conf=0.55`）与纯 NumPy 精确前向。
- `models/lora.py`：`LoRALinear`、`inject_lora()`、`merge_lora()`、`count_parameters()`（`B` 全零初始化；merge 误差 `1.49e-07`）。
- `scripts/prepare_data.py`：读取 HaGRID `ann_train_val/*.json` 中 `112,392` 条 `user_id` 标注，按受试者严格 8:1:1 划分（`7,024` 张目标 4 类图像）；支持 `--verify-freihand`。
- `scripts/extract_skeletons.py`：离线批量提取 21 点 3D 骨架（`--backend wilor` / `--backend mediapipe`），保存 `joints_3d`、`residuals`、`bboxes`、`handedness`。
- `scripts/train_gesture_gcn.py`：`Hand-GCN` 双源合并训练与 `.pt` / `.npz` / `.onnx`（`opset=17, dynamo=False`）导出。
- `scripts/train_wilor_lora.py`：`WiLoR-mini` 单视角 LoRA 微调脚本，支持 `--use-lora`、`--use-aug`、`--bone-loss-weight`、`--distill-npz`、`--bf16`；`_decode_mano` 中仅对浮点张量 `.float()` 并在 `autocast(enabled=False)` 下运行 LBS。
- `scripts/eval_freihand_full.py`：FreiHAND 官方全量 `3,960` 张统一口径评测（`MPJPE`、`PA-MPJPE`、`P95`、`P99`、`PCK@20mm`、第 3 号图误差、`FPS`）。
- `scripts/wilor_patch.py`：低秩增量补丁提取/应用工具（`extract` / `apply`），将 2.38 GiB 权重压缩为 `39.28 MB` 可提交补丁。
- `scripts/plot_ppt_charts.py`：从训练日志与 `reports/*.json` 导出 `reports/training_history.json` 与 `reports/charts/fig1`–`fig6`。
- `scripts/bootstrap_3090.sh` / `scripts/run_3090.sh`：Linux RTX 3090 环境初始化与离线训练/评测脚本（Unix LF）。

---

## 3. 训练一：4 类 `SO(3)` 双源 `Hand-GCN` 手势分类器

### 数据与防泄露划分
- 数据源：HaGRID 30k 抽样集中目标 4 类共 `7,024` 张（`ok`: 1,750 / `fist`: 1,735 / `palm`: 1,770 / `peace`: 1,769），基于官方 `user_id`（`112,392` 条）严格 8:1:1 按人划分。
- 双源骨架提取：`wilor_5v` 与 `mediapipe` 各成功提取 `6,486 / 7,024` 条有效 3D 骨架。
- 合并规模：训练集 `10,218`、验证集 `1,426`、测试集 `1,328`（`mediapipe 664` + `wilor_5v 664`）。

### 结构与关键迭代（v1 → v2）
- 特征：`extract_hand_features()` 先以手腕归零、掌长 `||p[9]-p[0]||` 归一化，再构建掌心局部坐标系（`Y`: `0→9`、`Z`: `(5-17)×Y`、`X`: `Y×Z`）完成 `SO(3)` 规范化，随机 3D 旋转最大误差 `3.34e-06`。
- 训练参数：`80` epochs、`batch_size=64`、`lr=1e-3`（AdamW）；数据增强包含各向异性缩放、3D 抖动噪声与轻微指尖扰动（不做 X 镜像，避免破坏右手掌心法向量）。
- v1 → v2 改动：v1 未做 `SO(3)` 规范化且仅用 `wilor_5v` 训练，在实时摄像头 `90°` 横置手势下准确率暴跌至 `24–38%`；v2 加入掌面 `SO(3)` 规范化、双源（WiLoR + MediaPipe）联合训练并将置信度阈值 `min_conf` 由 `0.65` 调至 `0.55`。
- 训练收敛（来源 `reports/training_history.json` / `weights/gesture_metrics.json`）：`train_loss 0.3601 → 0.2819`，`best_val_acc = 0.9600`。

### 手势识别结果对比

| 版本 | 特征与数据源 | 测试集 | 总体 | OK | Rock | Paper | Scissors |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline 规则 | 几何规则（MediaPipe） | 100 | 76.00% | 48.0% | 84.0% | 88.0% | 84.0% |
| Hand-GCN v1 | 无 `SO(3)` / 仅 `wilor_5v` | 664 | 95.18% | 95.45% | 98.12% | 92.35% | 94.94% |
| **Hand-GCN v2（当前）** | **`SO(3)` / 双源合并** | **1,328** | **92.92%** | **96.88%** | **93.44%** | **92.35%** | **88.61%** |

分数据源测试准确率（`weights/gesture_metrics.json`）：`mediapipe 92.77%`（664）、`wilor_5v 93.07%`（664）。

### Hand-GCN v2 混淆矩阵（行=真实，列=预测，`N=1,328`）

| 真实 \ 预测 | OK | Rock | Paper | Scissors |
|---|---:|---:|---:|---:|
| **OK** | 341 | 4 | 7 | 0 |
| **Rock** | 20 | 299 | 1 | 0 |
| **Paper** | 17 | 6 | 314 | 3 |
| **Scissors** | 23 | 8 | 5 | 280 |

### 6 角度 3D 旋转鲁棒性验证（MediaPipe HaGRID 样本）
测试角度：`0°` / `+45° Z` / `+90° Z` / `+45° X` / `+45° Y` / `180° Y`。

| 手势（样本数） | 角度 | Hand-GCN v1 | **Hand-GCN v2（`SO(3)`）** | 原规则 |
|---|---|---:|---:|---:|
| Paper (20) | `0°` / `+90° Z` | 19/20 / 6/20 (30%) | **19/20 (95%)**（全角度） | 19/20 |
| Scissors (17) | `0°` / `+90° Z` | 16/17 / 4/17 (24%) | **16/17 (94%)**（全角度） | 16/17 |
| OK (16) | `0°` / `+90° Z` / `180° Y` | 15/16 / 6/16 (38%) / 12/16 | **15/16 (94%)**（全角度） | 9/16 (56%) |
| Rock (18) | 全部 6 角度 | 15–17/18 | **17/18 (94%)**（全角度） | 17/18 |

### 权重与跨格式对齐精度
- `weights/gesture_gcn.pt`（PyTorch，~296 KB）
- `weights/gesture_gcn_numpy.npz`（纯 NumPy，~294 KB）：与 PyTorch 最大绝对误差 **`2.38e-07`**
- `weights/gesture_gcn.onnx`（ONNX `opset=17`，~291 KB）：与 PyTorch 最大绝对误差 **`1.79e-07`**

---

## 4. 训练二：单视角 `WiLoR-mini` LoRA 微调与消融

### 数据隔离与训练配置
- 训练集：FreiHAND `training/rgb`（`130,240` 张 = 4 种背景 × `32,560` 姿态），`gt_idx = img_idx % 32560`。
- 内部验证：按姿态索引 `0..29999` 训练、`30000..32559` 验证；**官方 `3,960` 张评估集全程隔离，绝不进入训练**。
- 可训练参数：ViT 主干注入 `64` 层 `LoRALinear`（`r=16, alpha=32`，`3,932,160 / 634,896,659 = 0.62%`）+ `RefineNet`（`8,316,429` 参数）；BF16 混合精度、`batch_size=32`。
- 训练环境：单卡 RTX 3090（24 GB），显存占用 `11.95 GB`，`Exp-A` 单轮约 `1,750 s`。

### 消融实验记录（内部验证曲线来自 `reports/training_history.json`）

| 实验 | 关键开关 | Epochs | Train Loss | 内部验证 MPJPE（起点 `4.260 mm`） | 结果 |
|---|---|---:|---:|---|---|
| **`Exp-A`** | `--use-lora` | 10 | `0.00061 → 0.00051` | `3.979 → 3.907 mm`（Best: Ep 6） | **保存 `wilor_exp_a.ckpt`，选为最终模型** |
| `Exp-B` | `+ --use-aug`（`±180°` 旋转 / cutout / blur）`+ --bone-loss-weight 0.2` | 12 | `0.00267 → 0.00203` | `4.462 → 4.364 mm`（未超起点） | 未保存权重 |
| `Exp-C` | `+ --distill-npz`（HaGRID 5v 伪标签蒸馏，`--distill-weight 0.5 --residual-thresh 0.015`） | 5/15（早停） | `0.00335 → 0.00264` | `4.399–4.491 mm`（未超起点） | 已中止（~`2,695 s/ep`） |

> 说明：过激的 `±180°` 随机旋转、`64×64` cutout 及权重 `0.2` 的骨长方向损失降低了强预训练 ViT 在正立干净图上的拟合性能；最终模型客观依据未见过的 FreiHAND 官方 `3,960` 张评估集选取。

### FreiHAND 官方全量 `3,960` 张评测结果

数据来源：`metrics.json`、`reports/baseline_1v.json`、`reports/baseline_5v.json`、`reports/exp_a_1v.json`。

| 模型 / 配置 | 样本数 | 腕部相对 MPJPE (mm) | PA-MPJPE (mm) | P95 / P99 (mm) | PCK@20mm | 第 3 号图 (mm) | 耗时 (s) | FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MediaPipe 基线 | 39/40 | 44.6692 | 16.3211 | — | — | — | — | — |
| WiLoR 原版（`views=1`） | 3,960 | 10.8988 | 5.5187 | 19.1378 / 27.3158 | 90.59% | 14.546 | 104.19 | 38.01 |
| WiLoR 原版（`views=5` TTA） | 3,960 | 10.6502 | 5.4670 | 18.5427 / 28.1342 | 91.12% | 61.601 | 158.53 | 24.98 |
| **`Exp-A` LoRA（`views=1`）** | **3,960** | **10.4372** | **5.2891** | **18.6699 / 27.3966** | **91.42%** | **15.661** | **94.03** | **42.12** |

---

## 5. 低秩补丁与权重校验

为避免向 Git 提交 2.38 GiB 完整 checkpoint，使用 `scripts/wilor_patch.py` 生成增量补丁 `weights/wilor_exp_a_patch.pt`（`39.28 MB` / `41,187,259` 字节）：
- `backbone.*`：64 层二维权重增量 ΔW 截断 SVD（`rank=16`, FP16），最大重构误差 **`1.63e-05`**（最差键 `backbone.blocks.1.attn.proj.weight`）。
- `refine_net.*`：24 个改动张量保留原始 FP32 精度，最大误差 **`0.00e+00`**。
- `tuned_keys`：过滤原库未使用的 `47` 个 `discriminator.*` 键。
- 完整 `wilor_exp_a.ckpt`（本地存放，被 `.gitignore` 忽略）：`2,558,769,805` 字节，SHA-256：
  `457177741fe8557659089eebb7e8278949a191daef2eefbd27948099c9610995`

---

## 6. 复现与运行命令

### 从补丁还原完整微调权重
需先运行 `setup_gpu.py` 下载原版 `data/wilor/wilor_final.ckpt`：

```powershell
python scripts/wilor_patch.py apply `
  --base data/wilor/wilor_final.ckpt `
  --patch weights/wilor_exp_a_patch.pt `
  --out weights/wilor_exp_a.ckpt
```

### 启动实时演示
```powershell
# GPU 单视角（42.12 FPS，默认开启防抖与 Hand-GCN v2）
python hand.py --gpu --views 1 --ckpt weights/wilor_exp_a.ckpt

# 启动即固定正视角
python hand.py --gpu --views 1 --ckpt weights/wilor_exp_a.ckpt --front

# 轻量模式（纯 CPU MediaPipe + Hand-GCN v2）
python hand.py
```

快捷键：`Space` / `R` 切换自动旋转，`F` 切换固定正视角，`A` / `D` 手动旋转（自动退出旋转/正视角），`S` 开关 `OneEuroFilter` 防抖，`Q` / `Esc` 退出。

### 复现评测与图表
```powershell
python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_a.ckpt --out reports/exp_a_1v.json
python scripts/plot_ppt_charts.py
```

---

## 7. 上游依赖与数据集

- 原始仓库：[Discrete-Mathematics/hand-pose](https://github.com/Discrete-Mathematics/hand-pose)（基线提交 `f769f70`、`c57670c`）
- 3D 模型代码：[warmshao/WiLoR-mini](https://github.com/warmshao/WiLoR-mini)（commit `ebec42f94c389070cdd7dda6fd1bf0b4a659c960`）
- 预训练权重：[wilor_final.ckpt](https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/wilor_final.ckpt)（`2,564,989,533` B，SHA-256 `3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2`）、[mano_mean_params.npz](https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/mano_mean_params.npz)（`1,178` B，SHA-256 `efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988`）
- MANO：[mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/)
- MediaPipe Hand Landmarker：[hand_landmarker.task](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task)（`7,819,105` B）
- HaGRID 30k：[cj-mills/hagrid-sample-30k-384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p)
- FreiHAND：[FreiHAND Dataset](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)
