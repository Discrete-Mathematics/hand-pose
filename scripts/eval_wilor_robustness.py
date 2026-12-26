"""WiLoR 纯 GPU CUDA Event 测速、Exp-A 抗遗忘/裁框扰动压测与小角度 TTA 诊断脚本。

直接从本地官方 zip 归档内存读取 FreiHAND 评估图与真值，无需解压 3.88 GB 到磁盘：
  - E:/antigravity/alldata/FreiHAND_pub_v2.zip       (evaluation/rgb/{i:08d}.jpg)
  - E:/antigravity/alldata/FreiHAND_pub_v2_eval.zip  (evaluation_xyz.json)

输出 reports/wilor_robustness.json（不覆盖原有 3090 全量 JSON）。
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2  # noqa: F401
except ImportError:
    sys.path.append(str(ROOT / '.venv' / 'Lib' / 'site-packages'))
    import cv2

import numpy as np
import torch

from precision import Pose

ALLDATA = ROOT.parent / 'alldata'
FH_RGB_ZIP = ALLDATA / 'FreiHAND_pub_v2.zip'
FH_EVAL_ZIP = ALLDATA / 'FreiHAND_pub_v2_eval.zip'


def _pa_mpjpe_single(pred: np.ndarray, gt: np.ndarray) -> float:
    a = pred - pred.mean(0)
    b = gt - gt.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= sign
    s[-1] *= sign
    aligned = a @ u @ vt * s.sum() / max(float((a * a).sum()), 1e-8)
    return float(np.linalg.norm(aligned - b, axis=1).mean() * 1000.0)


def _load_eval_subset(count: int) -> tuple[list[np.ndarray], np.ndarray]:
    with zipfile.ZipFile(FH_EVAL_ZIP, 'r') as zf:
        gt_all = np.array(json.loads(zf.read('evaluation_xyz.json').decode('utf-8')), dtype=np.float32)
    gt_all -= gt_all[:, :1].copy()

    imgs: list[np.ndarray] = []
    with zipfile.ZipFile(FH_RGB_ZIP, 'r') as zf:
        for i in range(count):
            raw = zf.read(f'evaluation/rgb/{i:08d}.jpg')
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f'无法解码 evaluation/rgb/{i:08d}.jpg')
            imgs.append(img)
    return imgs, gt_all[:count]


def _predict_angles(model: Pose, image: np.ndarray, angles: list[float]) -> tuple[np.ndarray, float]:
    """自定义视角列表的旋转 TTA（用于对比小角度 3v vs 72° 5v）。"""
    h, w = image.shape[:2]
    crops = []
    rotations = []
    for angle in angles:
        affine = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 256.0 / max(w, h))
        affine[:, 2] += [128.0 - w / 2.0, 128.0 - h / 2.0]
        crops.append(cv2.warpAffine(image, affine, (256, 256)))
        rotations.append(affine[:, :2] * max(w, h) / 256.0)
    points = model.forward(crops)
    points[:, :, :2] = points[:, :, :2] @ np.array(rotations)
    if len(angles) <= 1:
        return points[0], 0.0
    residual = np.linalg.norm(points - np.median(points, axis=0), axis=-1).mean(1)
    fused = np.average(points, axis=0, weights=1.0 / np.maximum(residual, 0.005))
    return fused, float(np.median(residual))


def _perturb_pair(img: np.ndarray, gt: np.ndarray, scenario: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if scenario == 'clean':
        return img, gt

    h, w = img.shape[:2]
    out_img = img.copy()
    out_gt = gt.copy()

    if scenario == 'shift_scale_black':
        scale = float(rng.uniform(0.80, 1.20))
        tx = float(rng.uniform(-0.10, 0.10) * w)
        ty = float(rng.uniform(-0.10, 0.10) * h)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out_img = cv2.warpAffine(out_img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        return out_img, out_gt

    if scenario == 'rotate_20':
        angle = float(rng.uniform(-20.0, 20.0))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        out_img = cv2.warpAffine(out_img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        out_gt[:, :2] = out_gt[:, :2] @ mat[:, :2].T
        return out_img, out_gt

    if scenario == 'blur_brightness':
        out_img = cv2.GaussianBlur(out_img, (5, 5), 0)
        alpha = float(rng.uniform(0.7, 1.3))
        beta = float(rng.uniform(-20.0, 20.0))
        out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return out_img, out_gt

    if scenario == 'combined_webcam':
        angle = float(rng.uniform(-15.0, 15.0))
        scale = float(rng.uniform(0.82, 1.18))
        tx = float(rng.uniform(-0.08, 0.08) * w)
        ty = float(rng.uniform(-0.08, 0.08) * h)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty
        out_img = cv2.warpAffine(out_img, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        rot_2d = mat[:, :2] / scale
        out_gt[:, :2] = out_gt[:, :2] @ rot_2d.T
        alpha = float(rng.uniform(0.75, 1.25))
        beta = float(rng.uniform(-20.0, 20.0))
        out_img = np.clip(out_img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        return out_img, out_gt

    raise ValueError(f'未知场景: {scenario}')


def _benchmark_pure_gpu(model: Pose, imgs: list[np.ndarray], views: int, warmup: int = 30, repeats: int = 3) -> dict:
    for i in range(warmup):
        _ = model.predict(imgs[i % len(imgs)], views=views)
    torch.cuda.synchronize()

    ms_per_rep = []
    fps_per_rep = []
    for _ in range(repeats):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        for img in imgs:
            _ = model.predict(img, views=views)
        ev_end.record()
        torch.cuda.synchronize()
        total_ms = ev_start.elapsed_time(ev_end)
        avg_ms = total_ms / len(imgs)
        ms_per_rep.append(avg_ms)
        fps_per_rep.append(1000.0 / max(avg_ms, 1e-6))

    return {
        'views': views,
        'num_images': len(imgs),
        'warmup': warmup,
        'repeats': repeats,
        'gpu_ms_median': round(float(np.median(ms_per_rep)), 3),
        'gpu_fps_median': round(float(np.median(fps_per_rep)), 2),
        'gpu_fps_std': round(float(np.std(fps_per_rep)), 2),
        'per_repeat_fps': [round(float(x), 2) for x in fps_per_rep],
    }


def _eval_scenario(
    model: Pose,
    imgs: list[np.ndarray],
    gts: np.ndarray,
    views: int,
    angles: list[float] | None = None,
) -> dict:
    per_frame_mm = []
    pa_mm = []
    all_joint_errs = []
    frame_3_mm = None

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    ev_start.record()
    preds = []
    for img in imgs:
        if angles is not None:
            pred, _ = _predict_angles(model, img, angles)
        else:
            pred = model.predict(img, views=views)
        preds.append(pred)
    ev_end.record()
    torch.cuda.synchronize()
    gpu_ms = ev_start.elapsed_time(ev_end) / max(len(imgs), 1)
    gpu_fps = 1000.0 / max(gpu_ms, 1e-6)

    for i, (pred, gt) in enumerate(zip(preds, gts)):
        j_err = np.linalg.norm(pred - gt, axis=-1) * 1000.0
        mpjpe = float(j_err.mean())
        per_frame_mm.append(mpjpe)
        pa_mm.append(_pa_mpjpe_single(pred, gt))
        all_joint_errs.append(j_err)
        if i == 3:
            frame_3_mm = round(mpjpe, 3)

    arr = np.array(per_frame_mm)
    j_arr = np.concatenate(all_joint_errs)
    return {
        'count': len(imgs),
        'mpjpe_mm': round(float(arr.mean()), 4),
        'pa_mpjpe_mm': round(float(np.mean(pa_mm)), 4),
        'p95_mm': round(float(np.percentile(arr, 95)), 4),
        'pck_20mm': round(float(np.mean(j_arr < 20.0)), 4),
        'frame_3_mm': frame_3_mm,
        'gpu_ms': round(float(gpu_ms), 3),
        'gpu_fps': round(float(gpu_fps), 2),
    }


def main() -> None:
    t_all = time.monotonic()
    N_ROBUST = 400
    N_SPEED = 200
    print(f'从本地 zip 加载 FreiHAND 前 {N_ROBUST} 张评估图与真值...', flush=True)
    imgs, gts = _load_eval_subset(N_ROBUST)
    speed_imgs = imgs[:N_SPEED]

    # 预先生成确定性的扰动集，确保 baseline 与 Exp-A 吃完全一模一样的像素与 GT
    scenarios = ['clean', 'shift_scale_black', 'rotate_20', 'blur_brightness', 'combined_webcam']
    perturbed: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    for s_idx, sc in enumerate(scenarios):
        rng = np.random.default_rng(42 + s_idx * 100)
        p_imgs, p_gts = [], []
        for i in range(N_ROBUST):
            pi, pg = _perturb_pair(imgs[i], gts[i], sc, rng)
            p_imgs.append(pi)
            p_gts.append(pg)
        perturbed[sc] = (p_imgs, np.stack(p_gts, axis=0))

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f'GPU: {gpu_name} | torch: {torch.__version__}', flush=True)

    base_ckpt = str(ROOT / 'data' / 'wilor' / 'wilor_final.ckpt')
    exp_a_ckpt = str(ROOT / 'weights' / 'wilor_exp_a.ckpt')

    # --- 模型 1: 原版 WiLoR ---
    print('\n=== 加载原版 WiLoR-mini ===', flush=True)
    m_base = Pose(ckpt_path=base_ckpt)
    print('[Part A] 纯 GPU CUDA Event 测速: baseline_1v & baseline_5v...', flush=True)
    t_base_1v = _benchmark_pure_gpu(m_base, speed_imgs, views=1)
    t_base_5v = _benchmark_pure_gpu(m_base, speed_imgs, views=5)
    print(f'  baseline_1v: {t_base_1v["gpu_fps_median"]:.2f} ± {t_base_1v["gpu_fps_std"]:.2f} FPS ({t_base_1v["gpu_ms_median"]:.2f} ms)', flush=True)
    print(f'  baseline_5v: {t_base_5v["gpu_fps_median"]:.2f} ± {t_base_5v["gpu_fps_std"]:.2f} FPS ({t_base_5v["gpu_ms_median"]:.2f} ms)', flush=True)

    print('[Part B] 扰动压测: baseline_1v...', flush=True)
    rob_base: dict[str, dict] = {}
    for sc in scenarios:
        res = _eval_scenario(m_base, perturbed[sc][0], perturbed[sc][1], views=1)
        rob_base[sc] = res
        print(f'  {sc:18s}: MPJPE={res["mpjpe_mm"]:6.2f}mm | PA={res["pa_mpjpe_mm"]:5.2f}mm | P95={res["p95_mm"]:6.2f}mm | F3={res["frame_3_mm"]:5.2f}mm', flush=True)

    print('[Part C] 小角度 3v TTA (-15, 0, +15) vs 原版 72° 5v TTA...', flush=True)
    tta_3v = _eval_scenario(m_base, imgs, gts, views=3, angles=[-15.0, 0.0, 15.0])
    tta_5v = _eval_scenario(m_base, imgs, gts, views=5, angles=[0.0, 72.0, 144.0, 216.0, 288.0])
    print(f'  3v (-15,0,+15): MPJPE={tta_3v["mpjpe_mm"]:6.2f}mm | P95={tta_3v["p95_mm"]:6.2f}mm | F3={tta_3v["frame_3_mm"]:6.2f}mm | {tta_3v["gpu_fps"]:5.2f} FPS', flush=True)
    print(f'  5v (72°步长)  : MPJPE={tta_5v["mpjpe_mm"]:6.2f}mm | P95={tta_5v["p95_mm"]:6.2f}mm | F3={tta_5v["frame_3_mm"]:6.2f}mm | {tta_5v["gpu_fps"]:5.2f} FPS', flush=True)

    del m_base
    torch.cuda.empty_cache()

    # --- 模型 2: Exp-A LoRA ---
    print('\n=== 加载 Exp-A LoRA 微调权重 ===', flush=True)
    m_exp_a = Pose(ckpt_path=exp_a_ckpt)
    print('[Part A] 纯 GPU CUDA Event 测速: exp_a_1v...', flush=True)
    t_exp_a_1v = _benchmark_pure_gpu(m_exp_a, speed_imgs, views=1)
    print(f'  exp_a_1v   : {t_exp_a_1v["gpu_fps_median"]:.2f} ± {t_exp_a_1v["gpu_fps_std"]:.2f} FPS ({t_exp_a_1v["gpu_ms_median"]:.2f} ms)', flush=True)

    print('[Part B] 扰动压测: exp_a_1v...', flush=True)
    rob_exp_a: dict[str, dict] = {}
    for sc in scenarios:
        res = _eval_scenario(m_exp_a, perturbed[sc][0], perturbed[sc][1], views=1)
        rob_exp_a[sc] = res
        delta = res['mpjpe_mm'] - rob_base[sc]['mpjpe_mm']
        print(f'  {sc:18s}: MPJPE={res["mpjpe_mm"]:6.2f}mm ({delta:+.2f}) | PA={res["pa_mpjpe_mm"]:5.2f}mm | P95={res["p95_mm"]:6.2f}mm | F3={res["frame_3_mm"]:5.2f}mm', flush=True)

    # 汇总差值
    delta_summary = {}
    for sc in scenarios:
        delta_summary[sc] = {
            'mpjpe_delta_mm': round(rob_exp_a[sc]['mpjpe_mm'] - rob_base[sc]['mpjpe_mm'], 4),
            'pa_mpjpe_delta_mm': round(rob_exp_a[sc]['pa_mpjpe_mm'] - rob_base[sc]['pa_mpjpe_mm'], 4),
            'p95_delta_mm': round(rob_exp_a[sc]['p95_mm'] - rob_base[sc]['p95_mm'], 4),
        }

    report = {
        'gpu_name': gpu_name,
        'torch_version': torch.__version__,
        'seed': 42,
        'subset_count': N_ROBUST,
        'pure_gpu_timing': {
            'baseline_1v': t_base_1v,
            'exp_a_1v': t_exp_a_1v,
            'baseline_5v': t_base_5v,
        },
        'robustness_stress_test': {
            'baseline_1v': rob_base,
            'exp_a_1v': rob_exp_a,
            'exp_a_minus_baseline': delta_summary,
        },
        'tta_diagnostic': {
            'baseline_3v_small_angle': tta_3v,
            'baseline_5v_72deg': tta_5v,
        },
        'total_elapsed_sec': round(time.monotonic() - t_all, 2),
    }

    out_path = ROOT / 'reports' / 'wilor_robustness.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n已保存报告: {out_path} (总耗时 {report["total_elapsed_sec"]:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
