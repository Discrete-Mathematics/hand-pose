"""FreiHAND 全量官方评估集（3,960 张）评测脚本。

输出权威指标：
- 腕部相对 MPJPE (mm)       <- 题目核心指标 (< 12 mm)
- 诊断用 PA-MPJPE (mm)      <- 仅用于学术对比参考，不替代原指标
- P95 / P99 长尾误差 (mm)   <- 衡量极端遮挡/怪角度的稳定性
- PCK@20mm (%)              <- 误差小于 20 mm 的关节点比例
- 第 3 号极端图误差 (mm)    <- 与原仓库 benchmark_rgb.json 形成闭环对比
- 单张平均耗时 / FPS        <- 衡量“单视角蒸馏”带来的真实加速比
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from precision import Pose


def _pa_mpjpe_single(pred: np.ndarray, gt: np.ndarray) -> float:
    """Procrustes 对齐后的 MPJPE（mm），仅供学术诊断。"""
    a = pred - pred.mean(0)
    b = gt - gt.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= sign
    s[-1] *= sign
    aligned = a @ u @ vt * s.sum() / max(float((a * a).sum()), 1e-8)
    return float(np.linalg.norm(aligned - b, axis=1).mean() * 1000.0)


def _locate_eval_data(fh_dir: Path) -> tuple[Path, Path]:
    """自动兼容完整 3,960 集 (`data/freihand/evaluation/rgb`) 与本地小样本 (`data/rgb`)。"""
    full_rgb = fh_dir / 'evaluation' / 'rgb'
    full_xyz = fh_dir / 'evaluation_xyz.json'
    if full_rgb.exists() and full_xyz.exists():
        return full_rgb, full_xyz
    local_rgb = ROOT / 'data' / 'rgb'
    local_xyz = ROOT / 'data' / 'evaluation_xyz.json'
    if local_rgb.exists() and local_xyz.exists():
        return local_rgb, local_xyz
    raise FileNotFoundError(f'未找到 FreiHAND 评估图片或 evaluation_xyz.json（已检查 {fh_dir} 与 {ROOT / "data"}）')


def main() -> None:
    ap = argparse.ArgumentParser(description='FreiHAND 全量评估脚本')
    ap.add_argument('--freihand-dir', type=Path, default=ROOT / 'data' / 'freihand')
    ap.add_argument('--ckpt', type=str, default=None, help='待测权重路径（默认原版 wilor_final.ckpt）')
    ap.add_argument('--views', type=int, default=5, help='1=单视角快速模式，5=原版多视角融合')
    ap.add_argument('--limit', type=int, default=0, help='仅测前 N 张（0=全量）')
    ap.add_argument('--out', type=Path, required=True, help='输出报告 JSON 路径')
    args = ap.parse_args()

    rgb_dir, xyz_path = _locate_eval_data(args.freihand_dir)
    gt_all = np.array(json.loads(xyz_path.read_text(encoding='utf-8')), dtype=np.float64)
    gt_all -= gt_all[:, :1].copy()

    files = sorted(rgb_dir.glob('*.jpg'))
    if args.limit > 0:
        files = files[:args.limit]
    print(f'开始评测: {len(files)} 张图 | views={args.views} | ckpt={args.ckpt or "default(wilor_final.ckpt)"}', flush=True)

    model = Pose(ckpt_path=args.ckpt)

    # 预热 CUDA，确保 FPS 统计准确
    warm_img = cv2.imdecode(np.frombuffer(files[0].read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    _ = model.predict(warm_img, views=args.views)
    torch.cuda.synchronize()

    per_frame_mm = []
    pa_frame_mm = []
    all_joint_errs = []
    frame_3_mm = None
    gpu_ms_list = []

    t0 = time.monotonic()
    for idx, f in enumerate(files):
        img = cv2.imdecode(np.frombuffer(f.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f)
        img_id = int(f.stem)
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        pred = model.predict(img, views=args.views)
        ev_end.record()
        torch.cuda.synchronize()
        gpu_ms_list.append(ev_start.elapsed_time(ev_end))
        gt = gt_all[img_id]

        j_err = np.linalg.norm(pred - gt, axis=-1) * 1000.0
        mpjpe = float(j_err.mean())
        per_frame_mm.append(mpjpe)
        pa_frame_mm.append(_pa_mpjpe_single(pred, gt))
        all_joint_errs.append(j_err)
        if img_id == 3:
            frame_3_mm = round(mpjpe, 3)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(files):
            print(f'  进度 {idx + 1}/{len(files)} | 当前均值 {np.mean(per_frame_mm):.3f} mm', flush=True)

    torch.cuda.synchronize()
    elapsed = time.monotonic() - t0
    fps = len(files) / max(elapsed, 1e-6)
    gpu_infer_ms = float(np.mean(gpu_ms_list))
    gpu_fps = 1000.0 / max(gpu_infer_ms, 1e-6)

    arr = np.array(per_frame_mm)
    joints_arr = np.concatenate(all_joint_errs)
    report = {
        'ckpt': str(args.ckpt or 'data/wilor/wilor_final.ckpt'),
        'views': args.views,
        'count': len(files),
        'wrist_relative_mpjpe_mm': round(float(arr.mean()), 4),
        'pa_mpjpe_mm': round(float(np.mean(pa_frame_mm)), 4),
        'p95_mm': round(float(np.percentile(arr, 95)), 4),
        'p99_mm': round(float(np.percentile(arr, 99)), 4),
        'pck_20mm': round(float(np.mean(joints_arr < 20.0)), 4),
        'frame_3_mm': frame_3_mm,
        'elapsed_sec': round(elapsed, 2),
        'fps': round(fps, 2),
        'gpu_infer_ms': round(gpu_infer_ms, 3),
        'gpu_fps': round(gpu_fps, 2),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('\n=== 评测汇总 ===')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
