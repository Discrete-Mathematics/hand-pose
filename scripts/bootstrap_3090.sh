#!/usr/bin/env bash
# 校内 RTX 3090 (Linux) 一键环境配置与高速镜像数据下载脚本
# 所有环境、权重、数据集全部存入持久化目录 /root/data1，关停作业不丢失。
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_DIR="$(pwd)"
CONDA_DIR="${CONDA_DIR:-/root/data1/miniconda3}"
PY="$CONDA_DIR/bin/python"

echo "=== [1/4] 检查/安装 Miniconda 到持久化盘 $CONDA_DIR ==="
if [ ! -x "$PY" ]; then
  INSTALLER="/root/data1/miniconda_installer.sh"
  curl -fL -C - --retry 5 \
    "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/Miniconda3-latest-Linux-x86_64.sh" \
    -o "$INSTALLER"
  bash "$INSTALLER" -b -p "$CONDA_DIR"
  rm -f "$INSTALLER"
else
  echo "已检测到 Miniconda: $CONDA_DIR"
fi

echo "=== [2/4] 使用清华源安装 PyTorch CUDA 与轻量依赖 ==="
"$PY" --version
"$PY" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
"$PY" -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
  torch torchvision timm==1.0.32 smplx==0.1.28 mediapipe opencv-python-headless onnx onnxruntime

echo "=== 验证 GPU / CUDA 可用性 ==="
"$PY" -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA 不可用！'; print('GPU:', torch.cuda.get_device_name(0))"

echo "=== [3/4] 从国内镜像/官网断点续传权重与数据集 ==="
mkdir -p data/wilor data/freihand

dl() {
  local url="$1"
  local dest="$2"
  local sha="${3:-}"
  if [ -f "$dest" ] && [ -n "$sha" ]; then
    if echo "$sha  $dest" | sha256sum -c --status; then
      echo "[跳过] $dest 已存在且 SHA256 校验通过"
      return 0
    fi
  elif [ -f "$dest" ] && [ -z "$sha" ]; then
    echo "[跳过] $dest 已存在（如需重下请先删除）"
    return 0
  fi
  echo "[下载] $dest <- $url"
  curl -fL -C - --retry 5 --retry-delay 3 -o "$dest" "$url"
  if [ -n "$sha" ]; then
    echo "[校验] SHA256: $dest"
    echo "$sha  $dest" | sha256sum -c -
  fi
}

# WiLoR-mini 权重（来自 hf-mirror.com，带 SHA-256 校验）
dl "https://hf-mirror.com/warmshao/WiLoR-mini/resolve/main/pretrained_models/wilor_final.ckpt" \
   "data/wilor/wilor_final.ckpt" \
   "3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2"

dl "https://hf-mirror.com/warmshao/WiLoR-mini/resolve/main/pretrained_models/mano_mean_params.npz" \
   "data/wilor/mano_mean_params.npz" \
   "efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988"

# HaGRID 30k 抽样集（含 ok / fist / palm / peace 与 user_id JSON）
dl "https://hf-mirror.com/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip" \
   "data/hagrid-sample-30k-384p.zip"

# FreiHAND 官方完整训练集与评估集
dl "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2.zip" \
   "data/freihand/FreiHAND_pub_v2.zip"

dl "https://lmb.informatik.uni-freiburg.de/data/freihand/FreiHAND_pub_v2_eval.zip" \
   "data/freihand/FreiHAND_pub_v2_eval.zip"

echo "=== [4/4] 提取 FreiHAND 官方评估真值 JSON ==="
if [ ! -f "data/freihand/evaluation_xyz.json" ] || [ ! -f "data/freihand/evaluation_scale.json" ]; then
  "$PY" -c "
import zipfile
from pathlib import Path
fh = Path('data/freihand')
with zipfile.ZipFile(fh / 'FreiHAND_pub_v2_eval.zip', 'r') as zf:
    for name in ('evaluation_xyz.json', 'evaluation_scale.json'):
        (fh / name).write_bytes(zf.read(name))
print('已提取 evaluation_xyz.json 和 evaluation_scale.json')
"
fi

echo "=== bootstrap_3090.sh 全部完成！项目目录: $PROJECT_DIR ==="
echo "下一步可执行: nohup bash scripts/run_3090.sh > train.log 2>&1 &"
