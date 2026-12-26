"""轻量级手部图卷积网络（Hand-GCN）——用于 4 类手势识别（OK / Rock / Paper / Scissors）。

设计思路（小白友好）：
- 21 个手部关节点 + 骨骼连线，天然是一张“图（Graph）”。
- 特征提取层完全用纯 NumPy 实现，不依赖 PyTorch；
  训练时使用 PyTorch 版 HandGCN；推理部署时既可走 ONNXRuntime，
  也可直接用导出的 `.npz` 在纯 NumPy 环境（如 `.venv`）中零依赖精确推理。
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

# 4 类目标手势与 5 类训练/推理顺序（训练、导出、推理严格共用此常量）
TARGET_CLASSES = ['OK', 'Rock', 'Paper', 'Scissors']
GESTURE_CLASSES = ['OK', 'Rock', 'Paper', 'Scissors', 'Other']
NUM_CLASSES = len(GESTURE_CLASSES)

# 每个关节点的父节点索引（0 号手腕指向自身）
HAND_PARENTS = [
    0,           # 0: Wrist
    0, 1, 2, 3,  # 1-4: 拇指
    0, 5, 6, 7,  # 5-8: 食指
    0, 9, 10, 11,    # 9-12: 中指
    0, 13, 14, 15,   # 13-16: 无名指
    0, 17, 18, 19,   # 17-20: 小指
]

# 手部图的无向边：20 条真实骨骼 + 3 条掌弓辅助边（帮助相邻指根交换空间信息）
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

FINGER_CHAINS = [
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (0, 9, 10, 11, 12),
    (0, 13, 14, 15, 16),
    (0, 17, 18, 19, 20),
]

FINGERTIPS = (4, 8, 12, 16, 20)
NODE_FEAT_DIM = 12
GLOBAL_FEAT_DIM = 25


def build_normalized_adjacency(num_nodes: int = 21) -> np.ndarray:
    """构建对称归一化邻接矩阵 A_hat = D^(-1/2) * (A + I) * D^(-1/2)。

    作用：让每个关节在图卷积时，均匀地聚合“自身 + 相邻关节”的特征，
    并防止度数大的节点（如手腕 0）在多层叠加后数值爆炸。
    """
    A = np.eye(num_nodes, dtype=np.float32)  # 自环 I
    for u, v in HAND_EDGES:
        A[u, v] = 1.0
        A[v, u] = 1.0
    deg = A.sum(axis=1)
    d_inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    np.power(deg, -0.5, out=d_inv_sqrt, where=deg > 0)
    return (d_inv_sqrt[:, None] * A * d_inv_sqrt[None, :]).astype(np.float32)


def extract_hand_features(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """从 21 个 3D 关节点提取尺度/平移不变的几何特征。

    支持输入：
    - 单帧：(21, 3)       -> 返回 node_feat (21, 12), global_feat (25,)
    - 批量：(N, 21, 3)    -> 返回 node_feat (N, 21, 12), global_feat (N, 25)
    """
    pts = np.asarray(p, dtype=np.float32)
    single = pts.ndim == 2
    if single:
        pts = pts[None, ...]
    if pts.ndim != 3 or pts.shape[1:] != (21, 3):
        raise ValueError(f'期望输入形状 (21, 3) 或 (N, 21, 3)，实际得到 {p.shape}')

    # 1. 平移归零（减手腕）+ 尺度归一化（除以掌长 ||p[9] - p[0]||）
    wrist = pts[:, 0:1, :]
    palm = np.linalg.norm(pts[:, 9, :] - pts[:, 0, :], axis=-1, keepdims=True)
    palm = np.maximum(palm, 1e-6)
    rel = (pts - wrist) / palm[:, None, :]  # (N, 21, 3)

    # 2. 掌心局部坐标系 SO(3) 规范化：让任意 3D 旋转（横拿、歪手、手背朝外）映射到同一标准朝向
    y_norm = np.linalg.norm(rel[:, 9, :], axis=-1, keepdims=True)
    y_zero = y_norm[:, 0] < 1e-6
    y_axis = rel[:, 9, :] / np.maximum(y_norm, 1e-6)
    if np.any(y_zero):
        y_axis = y_axis.copy()
        y_axis[y_zero] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    across = rel[:, 5, :] - rel[:, 17, :]
    z_raw = np.cross(across, y_axis)
    z_norm = np.linalg.norm(z_raw, axis=-1, keepdims=True)
    bad = z_norm[:, 0] < 1e-5
    if np.any(bad):
        # Gram-Schmidt 正交兜底：选择与 y_axis 不共线的参考轴，防止 y_axis ∥ [0,0,1] 时 x_axis 二次叉积塌缩为零
        z_raw = z_raw.copy()
        z_norm = z_norm.copy()
        yb = y_axis[bad]
        ref = np.zeros_like(yb, dtype=np.float32)
        use_x = np.abs(yb[:, 2]) > 0.9
        ref[use_x, 0] = 1.0
        ref[~use_x, 2] = 1.0
        ortho = ref - np.sum(ref * yb, axis=-1, keepdims=True) * yb
        ortho_norm = np.maximum(np.linalg.norm(ortho, axis=-1, keepdims=True), 1e-6)
        z_raw[bad] = ortho / ortho_norm
        z_norm[bad] = 1.0
    z_axis = z_raw / z_norm
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / np.maximum(np.linalg.norm(x_axis, axis=-1, keepdims=True), 1e-6)
    R_palm = np.stack([x_axis, y_axis, z_axis], axis=1)  # (N, 3, 3)
    coords = np.einsum('njc,nkc->njk', rel, R_palm)      # (N, 21, 3)

    # 2. 骨骼向量 & 单位方向向量（手腕的父节点是自己，所以为 0 向量）
    parents = coords[:, HAND_PARENTS, :]
    bone = coords - parents
    bone_len = np.linalg.norm(bone, axis=-1, keepdims=True)
    bone_dir = bone / np.maximum(bone_len, 1e-6)

    # 3. 各关节到手腕、拇指尖(4)、食指尖(8)的距离（专治 OK 手势与 Paper 混淆）
    dist_wrist = np.linalg.norm(coords, axis=-1, keepdims=True)
    dist_thumb = np.linalg.norm(coords - coords[:, 4:5, :], axis=-1, keepdims=True)
    dist_index = np.linalg.norm(coords - coords[:, 8:9, :], axis=-1, keepdims=True)

    node_feat = np.concatenate(
        [coords, bone, bone_dir, dist_wrist, dist_thumb, dist_index], axis=-1
    ).astype(np.float32)  # (N, 21, 12)

    # 4. 全局特征 1：5 根手指 × 每指 3 个相邻关节弯曲角余弦 = 15 维
    cos_list = []
    for chain in FINGER_CHAINS:
        for k in range(3):
            v1 = coords[:, chain[k + 1], :] - coords[:, chain[k], :]
            v2 = coords[:, chain[k + 2], :] - coords[:, chain[k + 1], :]
            denom = np.maximum(
                np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-6
            )
            cos_val = np.sum(v1 * v2, axis=-1) / denom
            cos_list.append(np.clip(cos_val, -1.0, 1.0))

    # 5. 全局特征 2：5 个指尖两两距离 C(5, 2) = 10 维
    tip_dists = []
    for i in range(len(FINGERTIPS)):
        for j in range(i + 1, len(FINGERTIPS)):
            d = np.linalg.norm(
                coords[:, FINGERTIPS[i], :] - coords[:, FINGERTIPS[j], :], axis=-1
            )
            tip_dists.append(d)

    global_feat = np.stack(cos_list + tip_dists, axis=-1).astype(np.float32)  # (N, 25)

    if single:
        return node_feat[0], global_feat[0]
    return node_feat, global_feat


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _numpy_gcn_forward(weights: dict[str, np.ndarray], node_feat: np.ndarray, global_feat: np.ndarray) -> np.ndarray:
    """用纯 NumPy 精确复现 HandGCN 的前向推理（无需安装 PyTorch）。"""
    A_hat = weights['A_hat']  # (21, 21)
    h = node_feat.astype(np.float32)
    if h.ndim == 2:
        h = h[None, ...]
        g = global_feat[None, ...].astype(np.float32)
        single = True
    else:
        g = global_feat.astype(np.float32)
        single = False

    num_blocks = int(weights['num_blocks'])
    for i in range(num_blocks):
        p = f'b{i}_'
        # 1. 线性映射 -> 图邻居聚合 -> BatchNorm（推理态用全局均值/方差）
        out = h @ weights[p + 'lin_w'].T + weights[p + 'lin_b']
        out = np.einsum('ij,bjk->bik', A_hat, out)
        out = (out - weights[p + 'bn_mean']) / np.sqrt(weights[p + 'bn_var'] + float(weights[p + 'bn_eps']))
        out = out * weights[p + 'bn_gamma'] + weights[p + 'bn_beta']
        # 2. 残差连接 + ReLU
        if p + 'res_w' in weights:
            res = h @ weights[p + 'res_w'].T + weights[p + 'res_b']
        else:
            res = h
        h = np.maximum(out + res, 0.0)

    # 3. 全局均值池化 + 最大池化，拼接 25 维全局几何特征
    h_mean = h.mean(axis=1)
    h_max = h.max(axis=1)
    feat = np.concatenate([h_mean, h_max, g], axis=-1)

    # 4. 两层分类 MLP
    feat = np.maximum(feat @ weights['fc1_w'].T + weights['fc1_b'], 0.0)
    logits = feat @ weights['fc2_w'].T + weights['fc2_b']
    return logits[0] if single else logits


class GestureClassifier:
    """统一手势推理封装：优先用 ONNXRuntime，否则自动回退到纯 NumPy 权重。"""

    def __init__(self, weights_dir: str | Path, min_conf: float = 0.55):
        self.weights_dir = Path(weights_dir)
        self.min_conf = float(min_conf)
        self.classes = list(GESTURE_CLASSES)
        self.backend = None
        self._sess = None
        self._np_weights = None

        onnx_path = self.weights_dir / 'gesture_gcn.onnx'
        npz_path = self.weights_dir / 'gesture_gcn_numpy.npz'

        if onnx_path.exists():
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
                out_shape = sess.get_outputs()[0].shape
                out_classes = out_shape[-1] if out_shape else None
                expected_classes = len(self.classes)
                if npz_path.exists():
                    meta = np.load(str(npz_path), allow_pickle=False)
                    if 'classes' in meta.files:
                        expected_classes = len(meta['classes'].tolist())
                if isinstance(out_classes, int) and out_classes != expected_classes:
                    raise ValueError(f'ONNX 类别数 ({out_classes}) 与权重 ({expected_classes}) 不一致')
                self._sess = sess
                self.backend = 'onnx'
                return
            except Exception:
                # 没装 onnxruntime 或旧 ONNX 类别数不匹配时无感回退到纯 NumPy
                pass

        if npz_path.exists():
            data = np.load(str(npz_path), allow_pickle=False)
            self._np_weights = {k: data[k] for k in data.files}
            if 'classes' in self._np_weights:
                self.classes = [str(c) for c in self._np_weights['classes'].tolist()]
            self.backend = 'numpy'
            return

        raise FileNotFoundError(f'在 {self.weights_dir} 中未找到 gesture_gcn.onnx 或 gesture_gcn_numpy.npz')

    def predict_logits(self, p: np.ndarray) -> np.ndarray:
        """返回原始 logits，便于测试和对齐校验。"""
        node_feat, global_feat = extract_hand_features(p)
        if self.backend == 'onnx':
            inputs = {
                'node_feat': node_feat[None, ...].astype(np.float32),
                'global_feat': global_feat[None, ...].astype(np.float32),
            }
            return self._sess.run(None, inputs)[0][0]
        return _numpy_gcn_forward(self._np_weights, node_feat, global_feat)

    def predict_proba(self, p: np.ndarray) -> np.ndarray:
        """返回类别概率分布（softmax），便于 EMA 时序平滑与滞回阈值决策。"""
        return _softmax(self.predict_logits(p))

    def predict(self, p: np.ndarray) -> tuple[str, float]:
        """输入 (21, 3) 坐标，返回 (手势名称, 置信度)。预测为 Other 或低于阈值返回 'Other'。"""
        probs = self.predict_proba(p)
        idx = int(np.argmax(probs))
        conf = float(probs[idx])
        name = self.classes[idx]
        if name == 'Other' or conf < self.min_conf:
            return 'Other', conf
        return name, conf


# ==================== 以下仅在安装 PyTorch 的训练环境中定义 ====================
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None


if torch is not None:
    class GraphConvBlock(nn.Module):
        """单层手部图卷积块：线性变换 -> 邻接矩阵聚合 -> BatchNorm -> 残差相加 -> ReLU。"""

        def __init__(self, in_c: int, out_c: int, dropout: float = 0.1):
            super().__init__()
            self.lin = nn.Linear(in_c, out_c)
            self.bn = nn.BatchNorm1d(out_c)
            self.res = nn.Identity() if in_c == out_c else nn.Linear(in_c, out_c)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor, A_hat: torch.Tensor) -> torch.Tensor:
            # x: (B, 21, in_c)
            h = self.lin(x)                            # 节点自身特征映射
            h = torch.einsum('ij,bjk->bik', A_hat, h)  # 按骨骼连线聚合邻居特征
            h = self.bn(h.transpose(1, 2)).transpose(1, 2)
            out = F.relu(h + self.res(x))
            return self.drop(out)


    class HandGCN(nn.Module):
        """轻量级 3 层 Hand-GCN（约 10 万参数，< 0.5 MB）。"""

        def __init__(
            self,
            node_dim: int = NODE_FEAT_DIM,
            global_dim: int = GLOBAL_FEAT_DIM,
            num_classes: int = NUM_CLASSES,
            dropout: float = 0.15,
        ):
            super().__init__()
            self.register_buffer('A_hat', torch.from_numpy(build_normalized_adjacency(21)))
            self.blocks = nn.ModuleList([
                GraphConvBlock(node_dim, 64, dropout=dropout),
                GraphConvBlock(64, 128, dropout=dropout),
                GraphConvBlock(128, 128, dropout=dropout),
            ])
            self.fc1 = nn.Linear(128 * 2 + global_dim, 128)
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(128, num_classes)

        def forward(self, node_feat: torch.Tensor, global_feat: torch.Tensor) -> torch.Tensor:
            h = node_feat
            for blk in self.blocks:
                h = blk(h, self.A_hat)
            h_mean = h.mean(dim=1)         # 全局平均池化：捕捉整体手形
            h_max = h.max(dim=1).values    # 全局最大池化：捕捉最突出的关键指尖
            feat = torch.cat([h_mean, h_max, global_feat], dim=-1)
            feat = self.drop(F.relu(self.fc1(feat)))
            return self.fc2(feat)


    def export_numpy_weights(model: HandGCN, path: str | Path) -> Path:
        """导出推理所需全部参数为 `.npz`，让无 PyTorch 环境也能精确运行。"""
        model.eval()
        out: dict[str, np.ndarray] = {
            'A_hat': model.A_hat.detach().cpu().numpy().astype(np.float32),
            'num_blocks': np.array(len(model.blocks), dtype=np.int32),
            'classes': np.array(GESTURE_CLASSES),
            'fc1_w': model.fc1.weight.detach().cpu().numpy().astype(np.float32),
            'fc1_b': model.fc1.bias.detach().cpu().numpy().astype(np.float32),
            'fc2_w': model.fc2.weight.detach().cpu().numpy().astype(np.float32),
            'fc2_b': model.fc2.bias.detach().cpu().numpy().astype(np.float32),
        }
        for i, blk in enumerate(model.blocks):
            p = f'b{i}_'
            out[p + 'lin_w'] = blk.lin.weight.detach().cpu().numpy().astype(np.float32)
            out[p + 'lin_b'] = blk.lin.bias.detach().cpu().numpy().astype(np.float32)
            out[p + 'bn_gamma'] = blk.bn.weight.detach().cpu().numpy().astype(np.float32)
            out[p + 'bn_beta'] = blk.bn.bias.detach().cpu().numpy().astype(np.float32)
            out[p + 'bn_mean'] = blk.bn.running_mean.detach().cpu().numpy().astype(np.float32)
            out[p + 'bn_var'] = blk.bn.running_var.detach().cpu().numpy().astype(np.float32)
            out[p + 'bn_eps'] = np.array(blk.bn.eps, dtype=np.float32)
            if isinstance(blk.res, nn.Linear):
                out[p + 'res_w'] = blk.res.weight.detach().cpu().numpy().astype(np.float32)
                out[p + 'res_b'] = blk.res.bias.detach().cpu().numpy().astype(np.float32)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(str(target), **out)
        return target
