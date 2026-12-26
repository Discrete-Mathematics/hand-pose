#!/usr/bin/env bash
# 校内 Linux RTX 3090 (24 GB) 全流程一键训练与消融评测脚本（纯离线可运行）
set -euo pipefail

cd "$(dirname "$0")/.."

# 优先使用环境变量或持久化挂载盘中的 Python 环境
CONDA_DIR="${CONDA_DIR:-/root/data1/miniconda3}"
if [ -d "$CONDA_DIR/bin" ]; then
  export PATH="$CONDA_DIR/bin:$PATH"
fi

echo "=== [0/6] 检查环境与 GPU ==="
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"

echo "=== [1/6] 解压 FreiHAND 并校验目录 ==="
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
python scripts/prepare_data.py --verify-freihand

# 优先使用完整 HaGRID 30k 包（Hand-GCN v3 需要全部 9 类非重叠 Other 目录）
HAGRID_ZIP="data/hagrid-sample-30k-384p.zip"
if [ ! -f "$HAGRID_ZIP" ]; then
  echo "[错误] 未找到完整 HaGRID 30k 压缩包: $HAGRID_ZIP"
  exit 1
fi
echo "使用 HaGRID 压缩包: $HAGRID_ZIP"

echo "=== [2/6] 全量 3,960 张基线评测（原版 WiLoR 1视角 vs 5视角） ==="
python scripts/eval_freihand_full.py --views 1 --out reports/baseline_1v.json
python scripts/eval_freihand_full.py --views 5 --out reports/baseline_5v.json

echo "=== [3/6] 运行 WiLoR 单视角消融实验（3090 BF16 + LoRA） ==="
# Exp-A: 基础 LoRA 微调
python scripts/train_wilor_lora.py \
  --use-lora --bf16 --epochs 10 --batch-size 32 \
  --out weights/wilor_exp_a.ckpt

# Exp-B: + 同步域增强 + 骨长一致性损失
python scripts/train_wilor_lora.py \
  --use-lora --use-aug --bone-loss-weight 0.2 --bf16 --epochs 12 --batch-size 32 \
  --out weights/wilor_exp_b.ckpt

echo "=== [4/6] 全量 3,960 张消融评测对比（均为单视角 views=1） ==="
if [ -f "weights/wilor_exp_a.ckpt" ]; then
  python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_a.ckpt --out reports/exp_a_1v.json
fi
if [ -f "weights/wilor_exp_b.ckpt" ]; then
  python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_exp_b.ckpt --out reports/exp_b_1v.json
fi
if [ -f "weights/wilor_student_merged.ckpt" ]; then
  python scripts/eval_freihand_full.py --views 1 --ckpt weights/wilor_student_merged.ckpt --out reports/exp_c_student_1v.json
fi

echo "=== [5/6] 官方 bbox IoU 清洗并提取双源 5 类骨架（MediaPipe + WiLoR Exp-A 1v） ==="
WILOR_GCN_CKPT="weights/wilor_exp_a.ckpt"
if [ ! -f "$WILOR_GCN_CKPT" ]; then
  WILOR_GCN_CKPT="data/wilor/wilor_final.ckpt"
fi
echo "提取骨架使用 WiLoR 权重: $WILOR_GCN_CKPT"
python scripts/prepare_and_extract_v3.py prepare --zip "$HAGRID_ZIP" --out-dir data/hagrid_v3
python scripts/prepare_and_extract_v3.py extract-mp --zip "$HAGRID_ZIP" --ann data/hagrid_v3/annotations_v3.json --out data/hagrid_v3/skeletons_mp_v3.npz
python scripts/prepare_and_extract_v3.py extract-wilor --zip "$HAGRID_ZIP" --mp-npz data/hagrid_v3/skeletons_mp_v3.npz --out data/hagrid_v3/skeletons_wilor_exp_a_v3.npz --ckpt "$WILOR_GCN_CKPT" --batch-size 32

echo "=== [6/6] 训练 5 类 SO(3) 双源 Hand-GCN v3 并执行同口径评测 ==="
python scripts/train_gesture_gcn.py \
  --data data/hagrid_v3/skeletons_wilor_exp_a_v3.npz data/hagrid_v3/skeletons_mp_v3.npz \
  --out-dir weights \
  --epochs 80 --batch-size 64 --lr 1e-3 --device cuda
python scripts/eval_gesture_fair.py

echo "=== 全部完成！请将 weights/ 与 reports/ 下载回本地部署 ==="
