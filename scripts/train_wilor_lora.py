"""单视角 WiLoR-mini 针对性微调与 5 视角自蒸馏脚本（专为 Linux RTX 3090 24 GB 设计）。

支持全部消融实验开关：
  - Exp-A（基础 LoRA 微调）：    --use-lora
  - Exp-B（+ 域增强 & 骨长损失）：--use-lora --use-aug --bone-loss-weight 0.2
  - Exp-C（+ 5 视角自蒸馏）：     --use-lora --use-aug --bone-loss-weight 0.2 --distill-npz ...

严守学术红线：
  - FreiHAND 训练集共 130,240 张（4 种背景 × 32,560 姿态），gt_idx = img_idx % 32560；
  - 内部严格按姿态索引划分：0..29999 训练，30000..32559 验证（挑最优权重）；
  - 全程绝不读取官方 3,960 张评估集（evaluation_xyz.json / evaluation/rgb）！
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WEIGHTS = ROOT / 'data' / 'wilor'
sys.path[:0] = [str(WEIGHTS / 'src'), str(WEIGHTS / 'lib')]

from models.hand_gcn import HAND_EDGES
from models.lora import count_parameters, inject_lora, merge_lora

# 20 条真实手指骨骼（不含掌弓辅助边）
BONE_PAIRS = HAND_EDGES[:20]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _augment_pair(
    img_bgr: np.ndarray,
    gt_xyz: np.ndarray,
    rng: np.random.Generator,
    use_aug: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """预处理图像到 256×256；开启 use_aug 时做图像 + 3D 标签严格同步增强。"""
    h, w = img_bgr.shape[:2]
    joints = gt_xyz.astype(np.float32).copy()
    joints -= joints[0:1]  # 腕部归零

    if not use_aug:
        resized = cv2.resize(img_bgr, (256, 256), interpolation=cv2.INTER_LINEAR)
        return resized, joints

    # 1. 随机平面旋转 + 缩放 + 平移（模拟 MediaPipe 裁框偏差和手腕歪斜）
    angle = float(rng.uniform(-180.0, 180.0))
    scale = float(rng.uniform(0.85, 1.15))
    shift_x = float(rng.uniform(-0.08, 0.08) * w)
    shift_y = float(rng.uniform(-0.08, 0.08) * h)

    affine = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale * 256.0 / max(w, h))
    affine[0, 2] += 128.0 - w / 2.0 + shift_x
    affine[1, 2] += 128.0 - h / 2.0 + shift_y
    out_img = cv2.warpAffine(img_bgr, affine, (256, 256), borderMode=cv2.BORDER_REFLECT_101)

    # 关键：将原图坐标系的 3D (x, y) 按同一 2D 旋转矩阵同步旋转到新图像坐标系！
    # precision.py 中逆旋转用 `xy_rot @ R_back`，这里正旋转乘以 `R_fwd.T`（即正交旋转部分）。
    rot_2d = affine[:, :2] / (scale * 256.0 / max(w, h))
    joints[:, :2] = joints[:, :2] @ rot_2d.T

    # 2. 随机亮度/对比度抖动
    if rng.random() < 0.7:
        alpha = float(rng.uniform(0.75, 1.25))
        beta = float(rng.uniform(-20.0, 20.0))
        out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. 轻微模糊（模拟摄像头运动拖影）
    if rng.random() < 0.25:
        out_img = cv2.GaussianBlur(out_img, (3, 3), 0)

    # 4. 随机局部遮挡（Cutout，专治 61 mm 这类自遮挡极端误差）
    if rng.random() < 0.35:
        cw = int(rng.uniform(24, 64))
        ch = int(rng.uniform(24, 64))
        x0 = int(rng.integers(0, 256 - cw))
        y0 = int(rng.integers(0, 256 - ch))
        out_img[y0:y0 + ch, x0:x0 + cw] = int(rng.integers(0, 255))

    return out_img, joints


def _to_tensor(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = img_bgr[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


class FreiHandDataset(Dataset):
    """FreiHAND 训练集（仅使用 training/rgb 和 training_xyz.json，严禁读 evaluation）。"""

    def __init__(self, fh_dir: Path, pose_ids: list[int], use_aug: bool, include_all_bg: bool = True, seed: int = 42):
        self.rgb_dir = fh_dir / 'training' / 'rgb'
        self.xyz = np.array(json.loads((fh_dir / 'training_xyz.json').read_text(encoding='utf-8')), dtype=np.float32)
        self.use_aug = use_aug
        self.rng = np.random.default_rng(seed)

        # 4 种背景版本：img_idx = bg * 32560 + pose_id
        bgs = range(4) if include_all_bg else range(1)
        self.img_ids = [bg * 32560 + pid for bg in bgs for pid in pose_ids]

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int):
        img_id = self.img_ids[idx]
        gt = self.xyz[img_id % 32560]
        path = self.rgb_dir / f'{img_id:08d}.jpg'
        img = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        aug_img, aug_gt = _augment_pair(img, gt, self.rng, self.use_aug)
        return _to_tensor(aug_img), torch.from_numpy(aug_gt), torch.tensor(1.0, dtype=torch.float32)


class HaGridDistillDataset(Dataset):
    """HaGRID 5 视角教师伪标签数据集（仅保留残差低于阈值的高置信度样本）。"""

    def __init__(self, npz_path: Path, residual_thresh: float = 0.015, use_aug: bool = True, seed: int = 123):
        data = np.load(str(npz_path), allow_pickle=False)
        residuals = data['residuals']
        splits = data['splits']
        # 仅使用 train 划分 + 高置信度（5 视角高度一致）样本
        mask = (splits == 'train') & (residuals <= residual_thresh)

        self.paths = data['paths'][mask]
        self.joints = data['joints_3d'][mask].astype(np.float32)
        self.bboxes = data['bboxes'][mask].astype(np.float32)
        self.handed = data['handedness'][mask]
        self.weights = (1.0 / np.maximum(residuals[mask], 0.005)).astype(np.float32)
        # 归一化权重均值到 1，防止影响主学习率尺度
        self.weights /= max(float(self.weights.mean()), 1e-6)
        self.use_aug = use_aug
        self.rng = np.random.default_rng(seed)
        print(f'HaGRID 蒸馏集已过滤: 保留 {len(self.paths)}/{int((splits == "train").sum())} 张高置信度样本 (res <= {residual_thresh})')

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = Path(str(self.paths[idx]))
        if not p.is_absolute():
            p = ROOT / p
        frame = cv2.imdecode(np.frombuffer(p.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise FileNotFoundError(p)
        cx, cy, side = self.bboxes[idx]
        k = 256.0 / float(side)
        mat = np.column_stack((np.eye(2) * k, np.array([128.0 - cx * k, 128.0 - cy * k])))
        crop = cv2.warpAffine(frame, mat, (256, 256))
        if str(self.handed[idx]) == 'Left':
            crop = cv2.flip(crop, 1)
        aug_img, aug_gt = _augment_pair(crop, self.joints[idx], self.rng, self.use_aug)
        return _to_tensor(aug_img), torch.from_numpy(aug_gt), torch.tensor(float(self.weights[idx]), dtype=torch.float32)


def _bone_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """20 条真实手指骨骼的长度误差 + 方向余弦误差。"""
    src_idx = torch.tensor([u for u, _ in BONE_PAIRS], device=pred.device)
    dst_idx = torch.tensor([v for _, v in BONE_PAIRS], device=pred.device)

    pb = pred[:, dst_idx] - pred[:, src_idx]
    tb = target[:, dst_idx] - target[:, src_idx]
    plen = torch.norm(pb, dim=-1)
    tlen = torch.norm(tb, dim=-1)

    len_loss = F.smooth_l1_loss(plen, tlen, beta=0.005)
    cos_sim = (pb * tb).sum(dim=-1) / (plen * tlen).clamp_min(1e-6)
    dir_loss = (1.0 - cos_sim).mean()
    return len_loss + 0.1 * dir_loss


def _decode_mano(mano_dict: dict[str, torch.Tensor], params: dict[str, torch.Tensor]):
    """保持 FP32 执行 LBS 蒙皮解码，与 precision.py 严格一致。"""
    from smplx.lbs import lbs

    with torch.amp.autocast('cuda', enabled=False):
        pose = torch.cat([params['global_orient'], params['hand_pose']], 1).float()
        v, j = lbs(
            params['betas'].float(),
            pose,
            mano_dict['v_template'],
            mano_dict['shapedirs'],
            mano_dict['posedirs'],
            mano_dict['J_regressor'],
            mano_dict['parents'],
            mano_dict['lbs_weights'],
            pose2rot=False,
        )
        tips = v[:, mano_dict['extra_joints_idxs']]
        return v, torch.cat([j, tips], 1)[:, mano_dict['joint_map']]


def _save_merged_ckpt(backbone: nn.Module, refine_net: nn.Module, mano_dict: dict, out_path: Path, use_lora: bool) -> None:
    """合并 LoRA 并按 WiLoR-mini 原始 state_dict 前缀打包保存，让 precision.py 无缝加载。"""
    import copy

    bb = copy.deepcopy(backbone).cpu()
    if use_lora:
        merged_n = merge_lora(bb)
        print(f'已合并 {merged_n} 个 LoRA 层回主干权重。')

    state: dict[str, torch.Tensor] = {}
    for k, v in bb.state_dict().items():
        state[f'backbone.{k}'] = v.detach().cpu()
    for k, v in refine_net.state_dict().items():
        state[f'refine_net.{k}'] = v.detach().cpu()
    for k, v in mano_dict.items():
        state[f'mano.{k}'] = v.detach().cpu()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': state}, str(out_path))
    print(f'已保存合并后权重: {out_path}')


def _validate(backbone, refine_net, mano_dict, val_loader, device, use_bf16: bool) -> float:
    backbone.eval()
    refine_net.eval()
    errs = []
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    with torch.inference_mode():
        for x, gt, _ in val_loader:
            x, gt = x.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype):
                params, cam, features, maps = backbone(x[:, :, :, 32:-32].contiguous())
                v, _ = _decode_mano(mano_dict, params)
                focal = cam.new_full((x.size(0), 2), 5000.0)
                final = refine_net(maps, v.to(maps.dtype), cam, features, focal)
            _, j = _decode_mano(mano_dict, final)
            pred = j - j[:, :1]
            mpjpe = torch.norm(pred - gt, dim=-1).mean(dim=-1) * 1000.0
            errs.append(mpjpe.cpu())
    return float(torch.cat(errs).mean().item())


def main() -> None:
    ap = argparse.ArgumentParser(description='单视角 WiLoR-mini LoRA 微调与 5 视角自蒸馏')
    ap.add_argument('--freihand-dir', type=Path, default=ROOT / 'data' / 'freihand')
    ap.add_argument('--ckpt', type=Path, default=WEIGHTS / 'wilor_final.ckpt')
    ap.add_argument('--out', type=Path, default=ROOT / 'weights' / 'wilor_student_merged.ckpt')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--lora-lr', type=float, default=1e-4)
    ap.add_argument('--head-lr', type=float, default=5e-5)
    ap.add_argument('--use-lora', action='store_true')
    ap.add_argument('--lora-r', type=int, default=16)
    ap.add_argument('--lora-alpha', type=float, default=32.0)
    ap.add_argument('--use-aug', action='store_true')
    ap.add_argument('--bone-loss-weight', type=float, default=0.0)
    ap.add_argument('--beta-reg', type=float, default=1e-4)
    ap.add_argument('--distill-npz', type=Path, default=None, help='HaGRID 5 视角教师伪标签 npz')
    ap.add_argument('--distill-weight', type=float, default=0.5)
    ap.add_argument('--residual-thresh', type=float, default=0.015)
    ap.add_argument('--bf16', action='store_true', help='RTX 3090 推荐开启 BF16 混合精度')
    ap.add_argument('--val-size', type=int, default=2560, help='从 32560 姿态末尾留作验证集')
    args = ap.parse_args()

    from wilor_mini.models.refinement_net import RefineNet
    from wilor_mini.models.vit import vit

    device = torch.device('cuda')
    print(f'加载 WiLoR-mini 起点权重: {args.ckpt}')
    state = torch.load(str(args.ckpt), weights_only=True, map_location='cpu', mmap=True)['state_dict']

    def group(name: str):
        prefix = name + '.'
        return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}

    backbone = vit(mano_mean_path=str(WEIGHTS / 'mano_mean_params.npz'))
    refine_net = RefineNet()
    backbone.load_state_dict(group('backbone'), strict=True, assign=True)
    refine_net.load_state_dict(group('refine_net'), strict=True, assign=True)
    backbone.to(device).float()
    refine_net.to(device).float()
    # 仅将浮点张量转为 FP32；索引张量（parents / extra_joints_idxs / joint_map）必须保留整数类型！
    mano_dict = {
        k: v.to(device).float() if v.is_floating_point() else v.to(device)
        for k, v in group('mano').items()
    }

    if args.use_lora:
        replaced = inject_lora(backbone, target_suffixes=('qkv', 'proj'), r=args.lora_r, alpha=args.lora_alpha)
        print(f'已给 ViT 注入 LoRA: {len(replaced)} 层 (r={args.lora_r}, alpha={args.lora_alpha})')
    else:
        for p in backbone.parameters():
            p.requires_grad_(False)
        print('未启用 LoRA：仅微调 RefineNet。')

    bb_train, bb_total = count_parameters(backbone)
    hd_train, hd_total = count_parameters(refine_net)
    print(f'参数统计 | Backbone 可训练 {bb_train:,}/{bb_total:,} | RefineNet 可训练 {hd_train:,}/{hd_total:,}')

    # 严格内部划分（绝不接触 official evaluation_xyz.json！）
    split_cut = 32560 - args.val_size
    train_ids = list(range(split_cut))
    val_ids = list(range(split_cut, 32560))
    train_ds = FreiHandDataset(args.freihand_dir, train_ids, use_aug=args.use_aug, include_all_bg=True)
    val_ds = FreiHandDataset(args.freihand_dir, val_ids, use_aug=False, include_all_bg=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    distill_loader = None
    if args.distill_npz is not None and args.distill_npz.exists():
        distill_ds = HaGridDistillDataset(args.distill_npz, residual_thresh=args.residual_thresh, use_aug=args.use_aug)
        if len(distill_ds) > 0:
            distill_loader = DataLoader(distill_ds, batch_size=max(8, args.batch_size // 2), shuffle=True, num_workers=max(1, args.num_workers // 2), pin_memory=True, drop_last=True)

    param_groups = [{'params': [p for p in refine_net.parameters() if p.requires_grad], 'lr': args.head_lr}]
    bb_trainable_params = [p for p in backbone.parameters() if p.requires_grad]
    if bb_trainable_params:
        param_groups.append({'params': bb_trainable_params, 'lr': args.lora_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(500, max(10, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    amp_dtype = torch.bfloat16 if args.bf16 else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=(not args.bf16))

    best_val = _validate(backbone, refine_net, mano_dict, val_loader, device, args.bf16)
    print(f'Epoch   0 | 初始内部验证集 MPJPE = {best_val:.3f} mm', flush=True)

    distill_iter = iter(distill_loader) if distill_loader is not None else None
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        backbone.train()
        refine_net.train()
        loss_sum, steps = 0.0, 0

        for x, gt, _ in train_loader:
            x, gt = x.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', dtype=amp_dtype):
                params, cam, features, maps = backbone(x[:, :, :, 32:-32].contiguous())
                v, _ = _decode_mano(mano_dict, params)
                focal = cam.new_full((x.size(0), 2), 5000.0)
                final = refine_net(maps, v.to(maps.dtype), cam, features, focal)
            _, j = _decode_mano(mano_dict, final)
            pred = j - j[:, :1]

            loss = F.smooth_l1_loss(pred, gt, beta=0.01)
            if args.bone_loss_weight > 0:
                loss = loss + args.bone_loss_weight * _bone_loss(pred, gt)
            betas = final.get('betas', params['betas']).float()
            loss = loss + args.beta_reg * (betas ** 2).mean()

            # 半监督自蒸馏分支：使用 5 视角教师生成的 HaGRID 高置信度伪标签
            if distill_iter is not None:
                try:
                    dx, dgt, dw = next(distill_iter)
                except StopIteration:
                    distill_iter = iter(distill_loader)
                    dx, dgt, dw = next(distill_iter)
                dx, dgt, dw = dx.to(device, non_blocking=True), dgt.to(device, non_blocking=True), dw.to(device, non_blocking=True)
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    d_params, d_cam, d_feat, d_maps = backbone(dx[:, :, :, 32:-32].contiguous())
                    dv, _ = _decode_mano(mano_dict, d_params)
                    d_focal = d_cam.new_full((dx.size(0), 2), 5000.0)
                    d_final = refine_net(d_maps, dv.to(d_maps.dtype), d_cam, d_feat, d_focal)
                _, dj = _decode_mano(mano_dict, d_final)
                d_pred = dj - dj[:, :1]
                d_loss_per = F.smooth_l1_loss(d_pred, dgt, beta=0.01, reduction='none').mean(dim=(1, 2))
                loss = loss + args.distill_weight * (d_loss_per * dw).mean()

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for g in param_groups for p in g['params']], max_norm=1.0
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            loss_sum += float(loss.item())
            steps += 1
            global_step += 1

        val_mpjpe = _validate(backbone, refine_net, mano_dict, val_loader, device, args.bf16)
        elapsed = time.monotonic() - t0
        tag = ''
        if val_mpjpe < best_val:
            best_val = val_mpjpe
            _save_merged_ckpt(backbone, refine_net, mano_dict, args.out, args.use_lora)
            tag = ' [BEST]'
        print(f'Epoch {epoch:3d}/{args.epochs} | loss={loss_sum/max(steps,1):.5f} | val_mpjpe={val_mpjpe:.3f} mm | {elapsed:.1f}s{tag}', flush=True)

    print(f'训练结束！最佳内部验证集 MPJPE = {best_val:.3f} mm | 权重已保存到 {args.out}')


if __name__ == '__main__':
    main()
