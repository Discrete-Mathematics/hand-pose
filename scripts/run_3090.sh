#!/usr/bin/env bash
# 校内 Linux RTX 3090 (24 GB) 全流程一键训练与消融评测脚本（纯离线可运行）
set -euo pipefail

cd "$(dirname "$0")/.."

# 优先使用持久化挂载盘 /root/data1/miniconda3 中的 Python 环境
if [ -d "/root/data1/miniconda3/bin" ]; then
  export PATH="/root/data1/miniconda3/bin:$PATH"
fi

echo "=== [0/6] 检查环境与 GPU ==="
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

echo "=== [1/6] 解压 FreiHAND 并整理 4 类 HaGRID 标注数据 ==="
if [ ! -d "data/freihand/training/rgb" ]; then
  echo "正在从 data/freihand/FreiHAND_pub_v2.zip 解压训练/评估图片及标注..."
  python -c "
import zipfile
from pathlib import Path
root = Path('data/freihand')
zpath = root / 'FreiHAND_pub_v2.zip'
keep_jsons = {'training_xyz.json', 'training_scale.json'}
with zipfile.ZipFile(zpath, 'r') as zf:
    members = [m for m in zf.namelist() if m in keep_jsons or m.startswith(('training/rgb/', 'evaluation/rgb/'))]
    zf.extractall(root, members=members)
print(f'FreiHAND 解压完成（共 {len(members)} 项）')
"
fi

HAGRID_ZIP="data/hagrid-4cls.zip"
if [ ! -f "$HAGRID_ZIP" ] && [ -f "data/hagrid-sample-30k-384p.zip" ]; then
  HAGRID_ZIP="data/hagrid-sample-30k-384p.zip"
fi
echo "使用 HaGRID 压缩包: $HAGRID_ZIP"
python scripts/prepare_data.py \
  --hagrid-zip "$HAGRID_ZIP" \
  --max-per-class 0 \
  --verify-freihand

echo "=== [2/6] 全量 3,960 张基线评测（原版 WiLoR 1视角 vs 5视角） ==="
python scripts/eval_freihand_full.py --views 1 --out reports/baseline_1v.json
python scripts/eval_freihand_full.py --views 5 --out reports/baseline_5v.json

echo "=== [3/6] 离线提取 4 类 HaGRID 3D 骨架与 5 视角教师伪标签（一鱼两吃） ==="
python scripts/extract_skeletons.py \
  --backend wilor --views 5 \
  --annotations data/hagrid_4cls/annotations.json \
  --out data/hagrid_4cls/skeletons_3d.npz

echo "=== [4/6] 训练 4 类 Hand-GCN 手势分类模型 ==="
python scripts/train_gesture_gcn.py \
  --data data/hagrid_4cls/skeletons_3d.npz \
  --out-dir weights \
  --epochs 80 --batch-size 64 --lr 1e-3

echo "=== [5/6] 运行 WiLoR 单视角消融实验（3090 BF16 + LoRA） ==="
# Exp-A: 基础 LoRA 微调
python scripts/train_wilor_lora.py \
  --use-lora --bf16 --epochs 10 --batch-size 32 \
  --out weights/wilor_exp_a.ckpt

# Exp-B: + 同步域增强 + 骨长一致性损失
python scripts/train_wilor_lora.py \
  --use-lora --use-aug --bone-loss-weight 0.2 --bf16 --epochs 12 --batch-size 32 \
  --out weights/wilor_exp_b.ckpt

# Exp-C: + HaGRID 5 视角教师半监督自蒸馏
python scripts/train_wilor_lora.py \
  --use-lora --use-aug --bone-loss-weight 0.2 \
  --distill-npz data/hagrid_4cls/skeletons_3d.npz \
  --distill-weight 0.5 --residual-thresh 0.015 \
  --bf16 --epochs 15 --batch-size 32 \
  --out weights/wilor_student_merged.ckpt

echo "=== [6/6] 全量 3,960 张消融评测对比（均为单视角 views=1） ==="
python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_a.ckpt --out reports/exp_a_1v.json
python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_b.ckpt --out reports/exp_b_1v.json
python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_student_merged.ckpt --out reports/exp_c_student_1v.json

echo "=== 全部完成！请将 weights/ 与 reports/ 下载回本地部署 ==="
