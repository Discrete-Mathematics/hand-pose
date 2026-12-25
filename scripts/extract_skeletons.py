"""离线提取 4 类 HaGRID 图片的 21 点 3D 手部骨架（一鱼两吃）。

两种用途：
1. 保存 `joints_3d` -> 拿去训练轻量 Hand-GCN 手势分类器；
2. 当使用 `--backend wilor` 时，同时保存 5 视角融合的 `residuals`（置信度指标）
   和手部裁剪框 `bboxes`，拿去给单视角 WiLoR 做半监督自蒸馏！

兼容 Linux 无头服务器：使用 cv2.imdecode + 绝对/相对路径自动解析，不调用任何 GUI。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.hand_gcn import GESTURE_CLASSES


def _read_image(path: Path) -> np.ndarray | None:
    if not path.exists():
        return None
    buf = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _extract_mediapipe(records: list[dict], out_path: Path) -> None:
    from hand import detector, infer_with_handedness

    label_to_id = {c: i for i, c in enumerate(GESTURE_CLASSES)}
    joints_list, labels_list, splits_list, paths_list = [], [], [], []
    handed_list = []

    missing = 0
    with detector(video=False) as model:
        for idx, r in enumerate(records):
            img_path = Path(r['path'])
            if not img_path.is_absolute():
                img_path = ROOT / img_path
            frame = _read_image(img_path)
            if frame is None:
                missing += 1
                continue
            uv, p, handed = infer_with_handedness(model, frame)
            if p is None:
                missing += 1
                continue
            # 统一对齐到标准右手坐标系，方便 GCN 学习左右手通用手势
            p_rel = (p - p[0:1]).astype(np.float32)
            if handed == 'Left':
                p_rel[:, 0] *= -1.0
            joints_list.append(p_rel)
            labels_list.append(label_to_id[r['label']])
            splits_list.append(r['split'])
            paths_list.append(r['path'])
            handed_list.append(handed)

            if (idx + 1) % 200 == 0 or (idx + 1) == len(records):
                print(f'[MediaPipe] 进度 {idx + 1}/{len(records)} | 有效 {len(joints_list)} | 漏检 {missing}', flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        joints_3d=np.stack(joints_list, axis=0) if joints_list else np.zeros((0, 21, 3), np.float32),
        labels=np.array(labels_list, dtype=np.int64),
        splits=np.array(splits_list),
        paths=np.array(paths_list),
        handedness=np.array(handed_list),
        backend=np.array('mediapipe'),
    )
    print(f'已保存 MediaPipe 3D 骨架到 {out_path}（有效 {len(joints_list)}/{len(records)}）')


def _extract_wilor(records: list[dict], out_path: Path, views: int = 5, ckpt: str | None = None) -> None:
    from hand import detector, infer_with_handedness
    from precision import Pose

    label_to_id = {c: i for i, c in enumerate(GESTURE_CLASSES)}
    estimator = Pose(ckpt_path=ckpt)

    joints_list, labels_list, splits_list, paths_list = [], [], [], []
    handed_list, res_list, bbox_list = [], [], []

    missing = 0
    with detector(video=False) as mp_model:
        for idx, r in enumerate(records):
            img_path = Path(r['path'])
            if not img_path.is_absolute():
                img_path = ROOT / img_path
            frame = _read_image(img_path)
            if frame is None:
                missing += 1
                continue
            uv, mp_p, handed = infer_with_handedness(mp_model, frame)
            if uv is None or mp_p is None:
                missing += 1
                continue

            h, w = frame.shape[:2]
            xy = uv[:, :2] * np.array([w, h])
            center = (xy.min(0) + xy.max(0)) / 2.0
            side = float(max(32.0, 1.55 * np.ptp(xy, axis=0).max()))
            k = 256.0 / side
            mat = np.column_stack((np.eye(2) * k, 128.0 - center * k))
            crop = cv2.warpAffine(frame, mat, (256, 256))

            # WiLoR 默认建模右手：非镜像静态图中遇到 Left 手需先水平翻成右手
            if handed == 'Left':
                crop_in = cv2.flip(crop, 1)
            else:
                crop_in = crop

            joints, residual = estimator.predict_with_residual(crop_in, views=views)
            joints = (joints - joints[0:1]).astype(np.float32)

            # 注意：此时 joints 是统一右手坐标系的 3D 骨架，正好同时满足：
            # ① 训练 Hand-GCN；② 蒸馏时对应 crop_in（已翻为右手）的伪标签！
            joints_list.append(joints)
            res_list.append(float(residual))
            bbox_list.append(np.array([center[0], center[1], side], dtype=np.float32))
            labels_list.append(label_to_id[r['label']])
            splits_list.append(r['split'])
            paths_list.append(r['path'])
            handed_list.append(handed)

            if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
                print(f'[WiLoR-{views}v] 进度 {idx + 1}/{len(records)} | 有效 {len(joints_list)} | 漏检 {missing}', flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        joints_3d=np.stack(joints_list, axis=0) if joints_list else np.zeros((0, 21, 3), np.float32),
        residuals=np.array(res_list, dtype=np.float32),
        bboxes=np.stack(bbox_list, axis=0) if bbox_list else np.zeros((0, 3), np.float32),
        labels=np.array(labels_list, dtype=np.int64),
        splits=np.array(splits_list),
        paths=np.array(paths_list),
        handedness=np.array(handed_list),
        backend=np.array(f'wilor_{views}v'),
    )
    print(f'已保存 WiLoR {views} 视角 3D 骨架与伪标签到 {out_path}（有效 {len(joints_list)}/{len(records)}）')


def main() -> None:
    ap = argparse.ArgumentParser(description='批量提取 4 类 HaGRID 3D 骨架')
    ap.add_argument('--annotations', type=Path, default=ROOT / 'data' / 'hagrid_4cls' / 'annotations.json')
    ap.add_argument('--out', type=Path, default=ROOT / 'data' / 'hagrid_4cls' / 'skeletons_3d.npz')
    ap.add_argument('--backend', choices=['mediapipe', 'wilor'], default='wilor')
    ap.add_argument('--views', type=int, default=5)
    ap.add_argument('--ckpt', type=str, default=None)
    ap.add_argument('--limit', type=int, default=0, help='仅处理前 N 张（调试用，0 表示全部）')
    args = ap.parse_args()

    records = json.loads(args.annotations.read_text(encoding='utf-8'))
    if args.limit > 0:
        records = records[:args.limit]
    print(f'准备从 {len(records)} 张图片中提取 3D 骨架（后端: {args.backend}）...')

    if args.backend == 'mediapipe':
        _extract_mediapipe(records, args.out)
    else:
        _extract_wilor(records, args.out, views=args.views, ckpt=args.ckpt)


if __name__ == '__main__':
    main()
