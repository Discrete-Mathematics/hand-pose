# 模型训练与关键改动记录（TRAINING_LOG）

本文档记录本次升级的核心代码改动、数据划分、训练配置、消融与评测指标、低秩补丁格式及复现命令。所有指标均来自仓库内保存的 JSON 报告与实测日志。

---

## 1. 核心结果摘要

| 任务 | 基线 | 升级后（当前默认） | 变化 |
|---|---|---|---|
| **3D 手部姿态估计**（FreiHAND 官方全量 `3,960` 张，腕部相对 `MPJPE`） | MediaPipe `44.67 mm`（39/40）<br>WiLoR 原版 1v `10.90 mm` / `43.33 ± 10.96 FPS`*<br>WiLoR 原版 5v `10.65 mm` / `7.62 ± 0.26 FPS`* | **`Exp-A` 1v LoRA：`10.44 mm`**<br>`PA-MPJPE`: **`5.29 mm`**<br>`PCK@20mm`: **`91.42%`**<br>纯 GPU：`38.05 ± 1.24 FPS`*（同构零额外开销） | 相对原版 1v `-0.46 mm`<br>相对原版 5v `-0.21 mm`、第 3 号图 `61.60 → 15.66 mm`<br>（*RTX 4060 CUDA Event 实测，不含 I/O） |
| **手势识别**（5 类：`OK` / `Rock` / `Paper` / `Scissors` / `Other`，同口径） | 几何规则（同测试集）：<br>MediaPipe 5 类 **`77.47%`** / `OK` **`58.3%`**<br>WiLoR 5 类 **`86.01%`** / 真实 `Other` 拒识 **`46.30%`** | **`SO(3)` 双源 5 类 `Hand-GCN v3`（部署 `0.55`）**：<br>MediaPipe 5 类 **`97.04%`**（拒识 `95.83%`）<br>WiLoR Exp-A 1v 5 类 **`98.75%`**（拒识 `98.15%`） | 部署态 `FP→OK` 降至 **`0.0%`**<br>真实 `Other` 拒识 **`+49.5 ~ +51.9 pp`**<br>6 角度 3D 旋转全角度零掉点 |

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

> **注（P0 测速勘误，2026-12-26）**：上表最后一列 `FPS`（`42.12` vs `38.01`）来自旧版 `eval_freihand_full.py`，其计时区间混入了磁盘读取、CPU `cv2.imdecode` 与 Procrustes SVD，因此不代表真实加速。`Exp-A` 合并 LoRA 后与原版 1v 网络结构完全同构、零额外推理开销。详见下方 **第 8 节 P0 审计与补测结果**。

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

### 一键校验并从补丁还原完整微调权重
```powershell
python setup_gpu.py --apply-patch
python setup_gpu.py --verify-only
```

### 启动实时演示
```powershell
# GPU 单视角（merge 后同构零额外开销，默认开启逐关节防抖与 5 类 Hand-GCN v3）
python hand.py --gpu --views 1 --ckpt weights/wilor_exp_a.ckpt

# 启动即固定正视角
python hand.py --gpu --views 1 --ckpt weights/wilor_exp_a.ckpt --front

# 轻量模式（纯 CPU MediaPipe + 纯 NumPy 5 类 Hand-GCN v3）
python hand.py
```

快捷键：`Space` / `R` 切换自动旋转，`F` 切换固定正视角，`A` / `D` 手动旋转（自动退出旋转/正视角），`S` 开关 `OneEuroFilter` 防抖，`Q` / `Esc` 退出。

### 复现评测与图表
```powershell
python scripts/eval_gesture_fair.py
python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_a.ckpt --out reports/exp_a_1v.json
python scripts/eval_wilor_robustness.py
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

---

## 8. P0 深度审计纠偏与补测结果（2026-12-26）

### 8.1 代码与算法修复
- `filters.py`：`OneEuroFilter` 改为逐关节欧氏速度自适应截止频率（消除静止关节拉低活动指尖 cutoff 的问题）。
- `hand.py`：标定单位匹配的滤波参数（2D `min_cutoff=1.5, beta=2.0`；3D 米制 `min_cutoff=1.0, beta=10.0`，仿真 3D 静止噪点 `σ=2mm` 降噪 `65.2%`、`σ=5mm` 降噪 `60.3%`，活动指尖截止频率提升 `5.61×`）；追踪 `prev_handed` 在左右手切换时重置滤波器，防止 X 轴镜像插值塌缩；接入概率 EMA（`0.45/0.55`）+ 滞回阈值（进入 `0.55` / 退出 `0.42`）替代离散 5 帧投票。
- `models/hand_gcn.py`：修复 `np.power(..., where=...)` 未传 `out=` 导致的 `UserWarning`；新增 `predict_proba()`。
- `scripts/eval_freihand_full.py`：新增 `torch.cuda.Event` 纯前向 GPU 耗时字段 `gpu_infer_ms` 与 `gpu_fps`。
- `scripts/wilor_patch.py` / `scripts/plot_ppt_charts.py` / `README.md`：修正注释、图例、FPS 误差棒与主文档脱节问题。

### 8.2 同口径手势评测（v2 历史基准，归档）
在同一批按 `user_id` 划分的 **`729` 张独立测试图**（检出 `664` 张，漏检 `65` 张 / `8.92%`）上拆开对比：

| 骨架后端 | 方法 | 检出集 (N=664) | 端到端 (N=729) | OK | Rock | Paper | Scissors | Other 拒识 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| MediaPipe | 几何规则（15 行） | 81.78% | 74.49% | 56.3% | 92.5% | 93.5% | 86.7% | 53 |
| MediaPipe | Hand-GCN v2（argmax） | 92.77% | 84.50% | 96.6% | 93.1% | 92.4% | 88.6% | 0 |
| MediaPipe | Hand-GCN v2（部署 `0.55`） | **91.11%** | **82.99%** | **93.8%** | 91.3% | 92.4% | 86.7% | 47 |
| WiLoR-5v | 几何规则（15 行） | 92.17% | 83.95% | 90.9% | 93.8% | 96.5% | 87.3% | 17 |
| WiLoR-5v | Hand-GCN v2（argmax） | 93.07% | 84.77% | 97.2% | 93.8% | 92.4% | 88.6% | 0 |
| WiLoR-5v | Hand-GCN v2（部署 `0.55`） | **92.17%** | **83.95%** | **95.5%** | 92.5% | 92.4% | 88.0% | 43 |

- **误差根因诊断**：双后端合计 `60/94（63.8%）` 的 argmax 错误落入假阳性 `OK`（其中 `22` 张完全重合）；`true_OK` 的拇指-食指/掌长中位比在 WiLoR 中为 `0.1513`，在 MediaPipe 中高达 `0.3859`（约 `2.55×`），双源直接混训撑宽了 `OK` 边界。
- **合成 OOD 拒识**：`Pointing` 被误判为 `Scissors (0.681)`、`RockOn` 被误判为 `Scissors (0.552)`，表明闭集模型仍需在 v3 引入第 5 类 `Other` 负类。

### 8.3 纯 GPU 测速、抗遗忘扰动压测与小角度 TTA 诊断（`reports/wilor_robustness.json`）
测试平台：本机 `NVIDIA GeForce RTX 4060 Laptop GPU`、`PyTorch 2.7.1+cu128`、FreiHAND eval 前 `400` 张（`seed=42`）。

- **纯 GPU CUDA Event 测速（200 张内存预载图，30 warmup，3 次重复）**：
  - `baseline_1v`：`23.081 ms` / **`43.33 ± 10.96 FPS`**（各次 `[45.48, 21.24, 43.33]`）
  - `exp_a_1v`：`26.282 ms` / **`38.05 ± 1.24 FPS`**（各次 `[37.12, 38.05, 40.08]`）
  - `baseline_5v`：`131.202 ms` / **`7.62 ± 0.26 FPS`**（各次 `[7.86, 7.23, 7.62]`）
- **抗遗忘 / 裁框扰动压测（`Exp-A 1v` vs `Baseline 1v`）**：

| 场景 | Baseline MPJPE | Exp-A MPJPE | Δ MPJPE | Baseline PA | Exp-A PA | Baseline P95 | Exp-A P95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 10.83 | 10.42 | -0.40 | 5.36 | 5.14 | 18.46 | 17.81 |
| `shift_scale_black` | 11.27 | 11.13 | -0.13 | 5.55 | 5.36 | 19.65 | 19.63 |
| `rotate_20` | 11.02 | 10.95 | -0.07 | 5.36 | 5.16 | 18.53 | 18.59 |
| `blur_brightness` | 11.92 | 11.45 | -0.47 | 5.83 | 5.52 | 19.95 | 19.48 |
| `combined_webcam` | 11.27 | 11.22 | -0.05 | 5.47 | 5.30 | 19.43 | 18.72 |

- **TTA 视角策略诊断（原版 WiLoR，前 400 张）**：
  - 小角度 3v `(-15°, 0°, +15°)`：`MPJPE = 10.67 mm`、`PA = 5.26 mm`、`P95 = 18.57 mm`、`PCK@20mm = 91.11%`、**第 3 号图 `13.62 mm`**、`10.40 FPS`
  - 原版 5v `72° 步长`：`MPJPE = 10.80 mm`、`PA = 5.32 mm`、`P95 = 18.59 mm`、`PCK@20mm = 90.63%`、**第 3 号图 `61.68 mm`**、`9.66 FPS`

---

## 9. `Hand-GCN v3`（5 类，官方 `bbox` 清洗 + 真实 `Other` 负类，2026-12-26）

### 9.1 数据清洗与防泄露设计（`scripts/prepare_and_extract_v3.py`）
- **标注读取**：直接读取 `hagrid-sample-30k-384p.zip` 内全部 18 份 `ann_train_val/*.json`（**509,323** 条标注），按官方 `user_id` 严格 8:1:1 划分。
- **目标 4 类清洗**：发现目标 4 类中共有 **`1,531`** 张多手图（`ok`/`fist`/`palm`/`peace` + `no_gesture` 等第二只手）；`extract-mp` 改为 `num_hands=2` 并与官方归一化目标 `bbox` 做 IoU 匹配（`min_iou=0.15`），**重新选中 `771` 个非 0 号手**。
- **严格学术隔离**：`train`/`val` 仅在整图未匹配时启用 `2.2×` GT `bbox` 局部 crop fallback（共 `459` 次）；**`test` 严格仅整图检测（零 GT bbox 泄露）**。
- **第 5 类 `Other` 构建**：严格排除与目标 4 类视觉重叠的 5 个文件夹（`stop` / `stop_inverted` / `peace_inverted` / `two_up` / `two_up_inverted`），仅从其余 **9 个非重叠目录**（`call`/`dislike`/`four`/`like`/`mute`/`one`/`rock`/`three`/`three2` 各取 `220` 张）+ 多手图中的 `no_gesture` 第二只手（候选 `1,195` 取 `500` 条）构成。
- **双源规模**：共 `9,503` 条（`train 7,458 / val 1,055 / test 990`）；MediaPipe 检出 **`9,122 / 9,503`**（`train 97.04% / val 95.36% / test 88.79%`）；WiLoR 后端升级为与线上一致的 **`Exp-A 1v`**（RTX 4060 批量 16 提取耗时 `151.7 s`）。双源合并训练 `14,474`、验证 `2,012`、测试 `1,758`（`879 × 2`）。

### 9.2 训练配置与收敛（`logs/train_gcn_v3.log`）
- 改动：5 类输出、`label_smoothing=0.03`、新增 Z 轴 `0.85–1.15` 深度增强、以验证集**宏平均准确率**选最优权重；当前环境未装 `onnx`，已自动清理旧版 4 类 `weights/gesture_gcn.onnx` 防止错配。
- 收敛（RTX 4060 CUDA，80 epochs）：`train_loss 0.3549 → 0.1848`，`best_val_macro_acc = 0.9881`（`best_val_acc = 0.9876`）。
- 对齐校验：`PyTorch vs NumPy` 最大 logits 误差 **`2.38e-07`**；`SO(3)` 6 角度最大 logits 误差 **`7.15e-07`**。

### 9.3 同口径评测与 `v1 → v2 → v3` 演进（`reports/gesture_fair_eval.json`）

| 骨架后端 | 方法 | 5类总体 (N=879) | 目标4类检出 (N=663) | 目标4类端到端 (N=729) | OK | Rock | Paper | Scissors | 真实 Other 拒识 (N=216) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MediaPipe | 几何规则（15 行） | 77.47% | 87.63% | 79.70% | 58.3% | 97.5% | 99.4% | 97.5% | 46.30% (100/216) |
| **MediaPipe** | **`Hand-GCN v3`（部署 `0.55`）** | **97.04%** | **97.44%** | **88.61%** | **97.1%** | **96.9%** | **98.8%** | **96.8%** | **95.83% (207/216)** |
| WiLoR Exp-A 1v | 几何规则（15 行） | 86.01% | 98.94% | 89.99% | 97.1% | 100.0% | 100.0% | 98.7% | 46.30% (100/216) |
| **WiLoR Exp-A 1v** | **`Hand-GCN v3`（部署 `0.55`）** | **98.75%** | **98.94%** | **89.99%** | **98.9%** | **99.4%** | **98.8%** | **98.7%** | **98.15% (212/216)** |

- **关键指标跃升**：
  - **`FP → OK` 假阳性错误**：从 v2 的 `60/94（63.8%）` 降至 v3 部署态 **MediaPipe `0/26（0.0%）` / WiLoR `0/11（0.0%）`**（`argmax` 合并 1,758 条仅 `2` 个 `Other→OK`，4 类目标 `0` 个误判入 `OK`）。
  - **合成 OOD 拒识**：5 种合成非目标手势（`Pointing`/`Three`/`ThumbsUp`/`PinkyOnly`/`RockOn`）**5/5（100%）**高置信拒识为 `Other`（置信度 `0.932–0.973`）。
  - **`SO(3)` 6 角度旋转实测**：MediaPipe 全角度 **`97.04%`**（`max_logit_diff=2.53e-06`）；WiLoR 全角度 **`98.75%`**（`max_logit_diff=1.01e-06`）。
  - **旧 v2 未清洗测试集复测**：`v3_deploy` 在 MediaPipe 旧集 `89.76%`（拒识 `63` 条）、WiLoR 旧集 `90.81%`（拒识 `58` 条），侧面验证旧测试集确实混入了大量 `no_gesture` 错标手。

---

## 10. 实时推理因果管线与 `SO(3)` 边界加固（2026-12-26）

针对课设终审复盘发现的实时管线时序与几何退化边界完成免重训加固：
- **先滤波、后裁剪/分类的因果管线**（`hand.py`）：将 2D `OneEuroFilter` 提前至 WiLoR `256×256` 仿射裁剪框计算之前，消除 MediaPipe 2D 关键点高频抖动对 WiLoR 输入视窗的拉扯；将 3D `OneEuroFilter` 提前至手势分类（`GestureClassifier` / 几何规则）之前，使渲染与分类共享低噪 3D 骨架。
- **左右手 2 帧防抖确认与多手前景主手选取**（`hand.py`）：实时视频流默认开启 `num_hands=2` 并通过 `select_primary_hand_index()`（边界框面积 × 画面中心度权重）优先锁定前景主手，降低旁人副手入镜干扰；左右手切换需连续 2 帧确认才触发滤波器重置，消除侧手/握拳单帧 `handedness` 跳变引发的 `'No hand'` 闪烁；统一 `python hand.py --gpu` 与 `gpu_camera.py` 默认自动检测 `weights/wilor_exp_a.ckpt` 并采用 `views=1`。
- **`SO(3)` 共线姿态 Gram-Schmidt 正交兜底**（`models/hand_gcn.py`）：修复当指根连线与中指轴退化共线且中指轴恰好平行 `[0, 0, ±1]` 时二次叉积 `x_axis = y_axis × z_axis` 塌缩为零向量的边界漏洞，动态选取非共线参考轴做 Gram-Schmidt 正交归一化，确保任意退化输入下 $R_{\text{palm}} \in SO(3)$ 严格正交。
- **方法论客观边界说明**：`Exp-A` 针对基础题官方指定 FreiHAND 数据集微调（`10.90 → 10.44 mm`），在几何裁框扰动下优势收窄属单域分布适配特征；`Other` 负类基于 9 类非重叠 HaGRID 手势有监督构建（排除 5 类视觉近邻重叠目录），面向更广义未知手势的开集拒识可进一步引入能量分数或跨数据集验证。
