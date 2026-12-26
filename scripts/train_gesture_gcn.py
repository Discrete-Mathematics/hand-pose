"""4 类 Hand-GCN 手势分类器训练脚本（带详细中文注释，适合入门学习）。

完整的深度学习 5 步都在这里：
  1. SkeletonDataset：读骨架 + 3D 数据增强（旋转、缩放、镜像、加噪声）
  2. HandGCN 模型：3 层手部图卷积 + 全局池化 + 分类 MLP
  3. 训练主循环：前向传播 -> CrossEntropyLoss -> 反向传播 -> AdamW 更新权重
  4. 评测与混淆矩阵：按类别统计准确率（重点看 OK 手势）
  5. 模型导出：.pt（PyTorch）、.npz（纯 NumPy 零依赖推理）、.onnx（跨平台加速）

用法：
  python scripts/train_gesture_gcn.py --smoke-test           # 本地零数据快速冒烟测试
  python scripts/train_gesture_gcn.py --data data/hagrid_4cls/skeletons_3d.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.hand_gcn import (
    GESTURE_CLASSES,
    NUM_CLASSES,
    GestureClassifier,
    HandGCN,
    export_numpy_weights,
    extract_hand_features,
)


def _augment_3d(pts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """对单帧 (21, 3) 骨架做物理合理的 3D 数据增强（不做 X 镜像，避免破坏右手掌心法向量）。"""
    p = pts.astype(np.float32).copy()

    # 1. 各向异性微缩放（模拟不同人手掌宽窄、手指长短差异）+ 轻微 Z 深度缩放（桥接 MediaPipe/WiLoR 深度差异）
    aniso = rng.uniform(0.90, 1.10, size=(1, 3)).astype(np.float32)
    aniso[0, 2] *= float(rng.uniform(0.85, 1.15))
    p *= aniso

    # 2. 随机 3D 抖动噪声（模拟实时摄像头抖动与 MediaPipe/WiLoR 关节点误差）
    palm = max(float(np.linalg.norm(p[9] - p[0])), 1e-4)
    p += rng.normal(0.0, 0.03 * palm, size=p.shape).astype(np.float32)

    # 3. 轻微自然放松扰动：偶尔让四个指尖/远节微幅弯曲，提升自然手势容错
    if rng.random() < 0.4:
        jitter = rng.normal(0.0, 0.025 * palm, size=(4, 3)).astype(np.float32)
        for k, tip in enumerate((8, 12, 16, 20)):
            p[tip] += jitter[k]
            p[tip - 1] += 0.5 * jitter[k]
    return p


class SkeletonDataset(Dataset):
    """PyTorch 标准数据集封装：每次被取用时返回一个样本的 (节点特征, 全局特征, 标签)。"""

    def __init__(self, joints: np.ndarray, labels: np.ndarray, augment: bool = False, seed: int = 42):
        self.joints = joints.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        p = self.joints[idx]
        if self.augment:
            p = _augment_3d(p, self.rng)
        node_feat, global_feat = extract_hand_features(p)
        return (
            torch.from_numpy(node_feat),
            torch.from_numpy(global_feat),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def _evaluate(model: HandGCN, loader: DataLoader, device: torch.device) -> tuple[float, float, np.ndarray]:
    """关掉梯度（inference_mode）跑完一遍评估集，返回 (总体准确率, 宏平均准确率, 混淆矩阵)。"""
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.inference_mode():
        for nf, gf, y in loader:
            nf, gf, y = nf.to(device), gf.to(device), y.to(device)
            preds = model(nf, gf).argmax(dim=1)
            for t, pr in zip(y.cpu().tolist(), preds.cpu().tolist()):
                cm[t, pr] += 1
    total = int(cm.sum())
    acc = float(np.trace(cm) / total) if total > 0 else 0.0
    row_sums = cm.sum(axis=1)
    valid = row_sums > 0
    macro_acc = float(np.mean(np.diag(cm)[valid] / row_sums[valid])) if np.any(valid) else 0.0
    return acc, macro_acc, cm


def _so3_rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _export_onnx(model: HandGCN, onnx_path: Path) -> bool:
    """尝试导出 ONNX 格式；未安装 onnx 包时给出友好提示而不中断流程。"""
    try:
        model.eval()
        cpu_model = model.to('cpu')
        dummy_nf = torch.zeros(1, 21, 12, dtype=torch.float32)
        dummy_gf = torch.zeros(1, 25, dtype=torch.float32)
        torch.onnx.export(
            cpu_model,
            (dummy_nf, dummy_gf),
            str(onnx_path),
            input_names=['node_feat', 'global_feat'],
            output_names=['logits'],
            dynamic_axes={
                'node_feat': {0: 'batch'},
                'global_feat': {0: 'batch'},
                'logits': {0: 'batch'},
            },
            opset_version=17,
            dynamo=False,
        )
        print(f'已导出 ONNX 模型: {onnx_path}')
        return True
    except Exception as exc:
        print(f'[提示] 未导出 ONNX（{exc}）。已导出纯 NumPy 权重 `.npz`，`hand.py` 仍可零依赖直接加载。')
        return False


def _make_synthetic_dataset(n_per_class: int = 120, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """生成 4 类几何逼真的合成 21 点手部骨架（仅供 --smoke-test 冒烟验证用）。"""
    rng = np.random.default_rng(seed)

    def make_hand(ext_thumb: float, ext_index: float, ext_mid: float, ext_ring: float, ext_pinky: float, pinch: bool) -> np.ndarray:
        p = np.zeros((21, 3), np.float32)
        # 手掌 4 个指根 (MCP)
        bases = {
            1: np.array([-0.35, -0.25, 0.0]),
            5: np.array([-0.32, -0.95, 0.0]),
            9: np.array([0.00, -1.00, 0.0]),
            13: np.array([0.30, -0.92, 0.0]),
            17: np.array([0.55, -0.78, 0.0]),
        }
        exts = [(1, ext_thumb), (5, ext_index), (9, ext_mid), (13, ext_ring), (17, ext_pinky)]
        for start, ext in exts:
            b = bases[start]
            p[start] = b
            # ext=1 表示伸直（沿 -Y 向上），ext=0 表示向掌心弯曲（折向 +Z 和 +Y）
            for seg in (1, 2, 3):
                ang = (1.0 - ext) * (seg * 0.95)
                dx = -0.05 * seg if start == 1 else 0.0
                dy = -np.cos(ang) * 0.30
                dz = np.sin(ang) * 0.30
                p[start + seg] = p[start + seg - 1] + np.array([dx, dy, dz], np.float32)
        if pinch:
            # OK 手势：拇指尖(4)和食指尖(8)捏合在掌前上方
            target = np.array([-0.28, -1.18, 0.18], np.float32)
            p[4] = target + np.array([0.02, 0.0, 0.0], np.float32)
            p[3] = p[2] * 0.4 + p[4] * 0.6
            p[8] = target + np.array([-0.02, 0.0, 0.0], np.float32)
            p[7] = p[6] * 0.4 + p[8] * 0.6
        return p

    templates = [
        make_hand(0.4, 0.25, 1.0, 1.0, 1.0, pinch=True),   # 0: OK
        make_hand(0.1, 0.0, 0.0, 0.0, 0.0, pinch=False),   # 1: Rock
        make_hand(1.0, 1.0, 1.0, 1.0, 1.0, pinch=False),   # 2: Paper
        make_hand(0.2, 1.0, 1.0, 0.0, 0.0, pinch=False),   # 3: Scissors
        make_hand(0.1, 1.0, 0.0, 0.0, 0.0, pinch=False),   # 4: Other (Pointing)
    ]
    joints, labels, splits = [], [], []
    for cls_id, tpl in enumerate(templates):
        for i in range(n_per_class):
            j = tpl + rng.normal(0.0, 0.035, size=(21, 3)).astype(np.float32)
            joints.append(_augment_3d(j, rng))
            labels.append(cls_id)
            r = i / n_per_class
            splits.append('train' if r < 0.7 else ('val' if r < 0.85 else 'test'))
    return np.stack(joints), np.array(labels, np.int64), np.array(splits)


def train_pipeline(
    joints: np.ndarray,
    labels: np.ndarray,
    splits: np.ndarray,
    out_dir: Path,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    smoke_test: bool = False,
    device_name: str = 'auto',
    sources: np.ndarray | None = None,
    label_smoothing: float = 0.03,
) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    if device_name == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_name)
    print(f'训练设备: {device} | 类别数: {NUM_CLASSES} {GESTURE_CLASSES} | 总样本数: {len(labels)}')

    tr_mask = splits == 'train'
    va_mask = splits == 'val'
    te_mask = splits == 'test'
    # 兼容极端小样本：若 val 或 test 为空，则提示并用 train 占位防崩溃
    if va_mask.sum() == 0:
        va_mask = te_mask if te_mask.sum() > 0 else tr_mask
    if te_mask.sum() == 0:
        te_mask = va_mask

    tr_loader = DataLoader(SkeletonDataset(joints[tr_mask], labels[tr_mask], augment=True), batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(SkeletonDataset(joints[va_mask], labels[va_mask], augment=False), batch_size=batch_size)
    te_loader = DataLoader(SkeletonDataset(joints[te_mask], labels[te_mask], augment=False), batch_size=batch_size)

    # ===== 核心模型 / 损失函数 / 优化器 =====
    model = HandGCN(num_classes=NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_macro = -1.0
    best_val_acc = -1.0
    best_state = None
    first_loss, last_loss = None, None

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, seen = 0.0, 0
        for nf, gf, y in tr_loader:
            nf, gf, y = nf.to(device), gf.to(device), y.to(device)
            # 训练经典 4 步：清空旧梯度 -> 前向计算 -> 反向求导 -> 更新参数
            optimizer.zero_grad()
            logits = model(nf, gf)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(y)
            seen += len(y)

        scheduler.step()
        avg_loss = running_loss / max(seen, 1)
        if first_loss is None:
            first_loss = avg_loss
        last_loss = avg_loss

        val_acc, val_macro, _ = _evaluate(model, va_loader, device)
        if (val_macro > best_val_macro) or (abs(val_macro - best_val_macro) < 1e-9 and val_acc >= best_val_acc):
            best_val_macro = val_macro
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f'Epoch {epoch:3d}/{epochs} | train_loss={avg_loss:.4f} | '
                f'val_acc={val_acc:.4f} | val_macro={val_macro:.4f} | best={best_val_macro:.4f}',
                flush=True,
            )

    assert best_state is not None
    model.load_state_dict(best_state)
    test_acc, test_macro, cm = _evaluate(model, te_loader, device)

    per_class = {}
    for i, name in enumerate(GESTURE_CLASSES):
        denom = int(cm[i].sum())
        per_class[name] = round(float(cm[i, i] / denom), 4) if denom > 0 else 0.0

    per_source_acc = {}
    if sources is not None:
        for src_name in sorted(set(str(s) for s in sources.tolist())):
            smask = te_mask & (sources == src_name)
            if smask.sum() > 0:
                s_loader = DataLoader(SkeletonDataset(joints[smask], labels[smask], augment=False), batch_size=batch_size)
                s_acc, s_macro, s_cm = _evaluate(model, s_loader, device)
                s_per_cls = {
                    name: (round(float(s_cm[i, i] / s_cm[i].sum()), 4) if s_cm[i].sum() > 0 else 0.0)
                    for i, name in enumerate(GESTURE_CLASSES)
                }
                per_source_acc[src_name] = {
                    'test_samples': int(smask.sum()),
                    'test_acc': round(float(s_acc), 4),
                    'test_macro_acc': round(float(s_macro), 4),
                    'per_class_acc': s_per_cls,
                    'confusion_matrix': s_cm.tolist(),
                }
                print(f'  来源 [{src_name}] 测试准确率: {s_acc:.4f} | macro={s_macro:.4f} (N={int(smask.sum())}) | per_cls={s_per_cls}')

    print(f'\n=== 测试集结果 ===')
    print(f'总体准确率: {test_acc:.4f} | 宏平均: {test_macro:.4f} | 各类准确率: {per_class}')
    print(f'混淆矩阵 (行=真实, 列=预测, 顺序={GESTURE_CLASSES}):\n{cm}')

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / 'gesture_gcn.pt'
    npz_path = out_dir / 'gesture_gcn_numpy.npz'
    onnx_path = out_dir / 'gesture_gcn.onnx'

    torch.save({'state_dict': best_state, 'classes': GESTURE_CLASSES, 'test_acc': test_acc, 'test_macro_acc': test_macro}, str(pt_path))
    export_numpy_weights(model, npz_path)
    onnx_ok = _export_onnx(model, onnx_path)
    if not onnx_ok and onnx_path.exists():
        # 避免 weights/ 残留类别数不匹配的旧 ONNX 文件
        onnx_path.unlink()
        print(f'[清理] 已移除旧的过时 ONNX 文件: {onnx_path}')

    # ===== 对齐校验：确认纯 NumPy 推理与 PyTorch 误差 < 1e-4 =====
    sample_p = joints[te_mask][0]
    model.eval().to('cpu')
    nf0, gf0 = extract_hand_features(sample_p)
    with torch.inference_mode():
        pt_logits = model(torch.from_numpy(nf0[None]), torch.from_numpy(gf0[None]))[0].numpy()
    import models.hand_gcn as _hg
    data = np.load(str(npz_path), allow_pickle=False)
    np_w = {k: data[k] for k in data.files}
    np_logits = _hg._numpy_gcn_forward(np_w, nf0, gf0)
    max_diff = float(np.max(np.abs(pt_logits - np_logits)))
    print(f'PyTorch vs NumPy 最大 logits 误差: {max_diff:.2e}')
    if max_diff >= 1e-4:
        raise AssertionError(f'NumPy 推理与 PyTorch 不一致: max_diff={max_diff}')

    # ===== SO(3) 6 角度随机 3D 旋转不变性校验 =====
    rot_angles = [(0, 0, 0), (0, 0, 45), (0, 0, 90), (45, 0, 0), (0, 45, 0), (0, 180, 0)]
    so3_max_diff = 0.0
    for rx, ry, rz in rot_angles:
        R = _so3_rotation_matrix(rx, ry, rz)
        nf_r, gf_r = extract_hand_features(sample_p @ R.T)
        r_logits = _hg._numpy_gcn_forward(np_w, nf_r, gf_r)
        so3_max_diff = max(so3_max_diff, float(np.max(np.abs(np_logits - r_logits))))
    print(f'SO(3) 6 角度旋转最大 logits 误差: {so3_max_diff:.2e}')
    if so3_max_diff >= 1e-4:
        raise AssertionError(f'SO(3) 旋转不变性异常: so3_max_diff={so3_max_diff}')

    metrics = {
        'version': 'v3',
        'classes': GESTURE_CLASSES,
        'train_samples': int(tr_mask.sum()),
        'val_samples': int(va_mask.sum()),
        'test_samples': int(te_mask.sum()),
        'label_smoothing': float(label_smoothing),
        'first_loss': round(float(first_loss), 4),
        'last_loss': round(float(last_loss), 4),
        'best_val_acc': round(float(best_val_acc), 4),
        'best_val_macro_acc': round(float(best_val_macro), 4),
        'test_acc': round(float(test_acc), 4),
        'test_macro_acc': round(float(test_macro), 4),
        'per_class_acc': per_class,
        'per_source_acc': per_source_acc,
        'confusion_matrix': cm.tolist(),
        'onnx_exported': onnx_ok,
        'numpy_max_diff': max_diff,
        'so3_max_diff': so3_max_diff,
    }
    if not smoke_test:
        (out_dir / 'gesture_metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'已保存训练报告: {out_dir / "gesture_metrics.json"}')
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser(description='训练 Hand-GCN 手势分类模型')
    ap.add_argument('--data', type=Path, nargs='+', default=[ROOT / 'data' / 'hagrid_4cls' / 'skeletons_3d.npz'],
                    help='一个或多个 skeletons_3d*.npz 文件（支持 WiLoR + MediaPipe 双源合并训练）')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'weights')
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--label-smoothing', type=float, default=0.03)
    ap.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    ap.add_argument('--smoke-test', action='store_true', help='在临时目录用合成数据跑快速闭环自检')
    args = ap.parse_args()

    if args.smoke_test:
        print('=== 运行 Hand-GCN 冒烟测试（使用临时目录，不污染 weights/） ===')
        joints, labels, splits = _make_synthetic_dataset(n_per_class=100)
        with tempfile.TemporaryDirectory() as tmp:
            m = train_pipeline(
                joints, labels, splits, Path(tmp), epochs=25, batch_size=32, lr=3e-3,
                smoke_test=True, device_name=args.device, label_smoothing=args.label_smoothing,
            )
            assert m['last_loss'] < m['first_loss'], 'Loss 未下降！'
            assert m['test_acc'] >= 0.90, f"冒烟测试准确率过低: {m['test_acc']}"
        print('SMOKE_TEST_PASSED')
        return

    j_all, l_all, s_all, src_all = [], [], [], []
    for p in args.data:
        if not p.exists():
            raise FileNotFoundError(
                f'未找到骨架数据: {p}\n'
                '请先运行 scripts/prepare_and_extract_v3.py'
            )
        d = np.load(str(p), allow_pickle=False)
        backend = str(d['backend'].item()) if 'backend' in d else p.stem
        n = len(d['labels'])
        j_all.append(d['joints_3d'])
        l_all.append(d['labels'])
        s_all.append(d['splits'])
        src_all.append(np.array([backend] * n))
        print(f'已加载 {p} | backend={backend} | 样本数={n}')

    train_pipeline(
        np.concatenate(j_all, axis=0),
        np.concatenate(l_all, axis=0),
        np.concatenate(s_all, axis=0),
        args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_name=args.device,
        sources=np.concatenate(src_all, axis=0),
        label_smoothing=args.label_smoothing,
    )


if __name__ == '__main__':
    main()
