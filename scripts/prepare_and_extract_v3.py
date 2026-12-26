"""Hand-GCN v3 数据准备与双源骨架提取脚本（官方 bbox IoU 清洗 + 第 5 类 Other 负类）。

子命令：
  1. prepare        ：直接读取 E:/antigravity/alldata/hagrid-sample-30k-384p.zip 内 18 份 JSON 与目录，
                      生成 data/hagrid_v3/annotations_v3.json（零解压原图到磁盘）。
  2. extract-mp     ：在 .venv (MediaPipe) 下按 num_hands=2 + 官方 bbox IoU 匹配提取骨架；
                      仅在 train/val 启用 2.2× crop fallback，test 严格仅整图检测！
  3. extract-wilor  ：在 CUDA Python (RTX 4060) 下复用同一套 bboxes_mp 与 handedness，
                      使用当前部署模型 weights/wilor_exp_a.ckpt (views=1) 批量提取骨架。

严格排除与目标 4 类视觉重叠的 5 个 HaGRID 文件夹：
  stop / stop_inverted / peace_inverted / two_up / two_up_inverted
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np

try:
    import cv2  # noqa: F401
except ImportError:
    sys.path.append(str(ROOT / '.venv' / 'Lib' / 'site-packages'))
    import cv2

from models.hand_gcn import GESTURE_CLASSES

HAGRID_ZIP = ROOT.parent / 'alldata' / 'hagrid-sample-30k-384p.zip'
OUT_DIR = ROOT / 'data' / 'hagrid_v3'

TARGET_FOLDERS = {
    'train_val_ok': ('ok', 'OK'),
    'train_val_fist': ('fist', 'Rock'),
    'train_val_palm': ('palm', 'Paper'),
    'train_val_peace': ('peace', 'Scissors'),
}

# 严格仅使用与 OK / Rock / Paper / Scissors 语义无重叠的 9 类负样本
OTHER_FOLDERS = {
    'train_val_one': 'one',
    'train_val_like': 'like',
    'train_val_dislike': 'dislike',
    'train_val_call': 'call',
    'train_val_rock': 'rock',
    'train_val_three': 'three',
    'train_val_three2': 'three2',
    'train_val_four': 'four',
    'train_val_mute': 'mute',
}

EXCLUDED_OVERLAP_FOLDERS = [
    'train_val_stop',
    'train_val_stop_inverted',
    'train_val_peace_inverted',
    'train_val_two_up',
    'train_val_two_up_inverted',
]

IMG_EXTS = {'.jpg', '.jpeg', '.png'}


def _group_split(group_key: str) -> str:
    bucket = int(hashlib.md5(group_key.encode('utf-8')).hexdigest()[:8], 16) % 10
    if bucket < 8:
        return 'train'
    if bucket == 8:
        return 'val'
    return 'test'


def _iou_xyxy(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-8 else 0.0


def cmd_prepare(zip_path: Path, out_dir: Path, max_other_per_folder: int = 220, max_no_gesture: int = 500) -> None:
    if not zip_path.exists():
        raise FileNotFoundError(f'找不到 HaGRID 压缩包: {zip_path}')
    print(f'读取 HaGRID 压缩包标注: {zip_path}', flush=True)
    ann_map: dict[str, dict] = {}
    folder_members: dict[str, list[str]] = {}

    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            low = name.lower()
            if low.endswith('.json') and '/ann_train_val/' in low:
                data = json.loads(zf.read(info).decode('utf-8'))
                if isinstance(data, dict):
                    for img_id, meta in data.items():
                        if isinstance(meta, dict) and 'user_id' in meta and 'bboxes' in meta and 'labels' in meta:
                            ann_map[str(img_id)] = {
                                'user_id': str(meta['user_id']),
                                'bboxes': meta['bboxes'],
                                'labels': meta['labels'],
                            }
            elif Path(name).suffix.lower() in IMG_EXTS:
                folder = Path(name).parent.name
                folder_members.setdefault(folder, []).append(name)

    print(f'已加载标注条目: {len(ann_map)} | 排除重叠目录: {EXCLUDED_OVERLAP_FOLDERS}', flush=True)

    records: list[dict] = []
    no_gesture_candidates: list[dict] = []
    missing_ann = 0
    missing_label = 0
    multi_hand_targets = 0

    # 1. 目标 4 类 + 收集 multi-hand 中的 no_gesture 第二只手
    for folder, (orig_lbl, cls_name) in sorted(TARGET_FOLDERS.items()):
        members = sorted(folder_members.get(folder, []))
        for m in members:
            img_id = Path(m).stem
            meta = ann_map.get(img_id)
            if meta is None:
                missing_ann += 1
                continue
            bboxes = meta['bboxes']
            labels = meta['labels']
            uid = meta['user_id']
            split = _group_split(uid)
            is_multi = len(bboxes) > 1

            target_idx = None
            for idx, lb in enumerate(labels):
                if lb == orig_lbl:
                    target_idx = idx
                    break
            if target_idx is None:
                missing_label += 1
                continue
            if is_multi:
                multi_hand_targets += 1

            records.append({
                'zip_member': m,
                'img_id': img_id,
                'label': cls_name,
                'orig_label': orig_lbl,
                'bbox': [round(float(v), 6) for v in bboxes[target_idx]],
                'group': uid,
                'split': split,
                'multi_hand': is_multi,
            })

            for idx, lb in enumerate(labels):
                if lb == 'no_gesture':
                    bx, by, bw, bh = bboxes[idx]
                    if bw * bh >= 0.004:
                        no_gesture_candidates.append({
                            'zip_member': m,
                            'img_id': img_id,
                            'label': 'Other',
                            'orig_label': 'no_gesture',
                            'bbox': [round(float(v), 6) for v in bboxes[idx]],
                            'group': uid,
                            'split': split,
                            'multi_hand': True,
                        })

    # 确定性采样 no_gesture 第二只手
    no_gesture_candidates.sort(key=lambda r: (r['img_id'], r['bbox'][0], r['bbox'][1]))
    no_gesture_picked = no_gesture_candidates[:max_no_gesture]
    records.extend(no_gesture_picked)

    # 2. 9 个非重叠 Other 文件夹（每类确定性取最多 max_other_per_folder 张）
    other_per_folder_counts: dict[str, int] = {}
    for folder, orig_lbl in sorted(OTHER_FOLDERS.items()):
        members = sorted(folder_members.get(folder, []))
        picked = 0
        for m in members:
            if picked >= max_other_per_folder:
                break
            img_id = Path(m).stem
            meta = ann_map.get(img_id)
            if meta is None:
                continue
            bboxes = meta['bboxes']
            labels = meta['labels']
            target_idx = None
            for idx, lb in enumerate(labels):
                if lb == orig_lbl:
                    target_idx = idx
                    break
            if target_idx is None:
                continue
            uid = meta['user_id']
            records.append({
                'zip_member': m,
                'img_id': img_id,
                'label': 'Other',
                'orig_label': orig_lbl,
                'bbox': [round(float(v), 6) for v in bboxes[target_idx]],
                'group': uid,
                'split': _group_split(uid),
                'multi_hand': len(bboxes) > 1,
            })
            picked += 1
        other_per_folder_counts[orig_lbl] = picked

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'annotations_v3.json'
    out_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')

    print(f'\n已保存 v3 标注文件: {out_file} （共 {len(records)} 条）')
    print(f'  缺失标注: {missing_ann} | 缺失标签: {missing_label} | 目标 4 类多手图: {multi_hand_targets}')
    print(f'  no_gesture 候选: {len(no_gesture_candidates)} -> 选取: {len(no_gesture_picked)}')
    print(f'  Other 9 类各取数量: {other_per_folder_counts}')
    for sp in ('train', 'val', 'test'):
        cnt = Counter(r['label'] for r in records if r['split'] == sp)
        ordered = {c: cnt.get(c, 0) for c in GESTURE_CLASSES}
        print(f'  {sp:5s}: {sum(ordered.values()):5d} -> {ordered}')


def _detect_match_hand(model, frame: np.ndarray, target_xyxy: list[float], min_iou: float = 0.15):
    import mediapipe as mp

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = model.detect(img)
    if not res.hand_landmarks:
        return None

    best = None
    best_iou = -1.0
    best_idx = -1
    for i, lm in enumerate(res.hand_landmarks):
        uv = np.array([[t.x, t.y, t.z] for t in lm], dtype=np.float32)
        det_xyxy = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]
        iou = _iou_xyxy(det_xyxy, target_xyxy)
        if iou > best_iou:
            best_iou = iou
            best_idx = i
            p = np.array([[t.x, t.y, t.z] for t in res.hand_world_landmarks[i]], dtype=np.float32)
            handed = 'Right'
            if getattr(res, 'handedness', None) and i < len(res.handedness) and res.handedness[i]:
                handed = res.handedness[i][0].category_name or 'Right'
            best = (uv, p, handed, iou, i)

    if best is None or best_iou < min_iou:
        return None
    return best


def cmd_extract_mp(zip_path: Path, ann_path: Path, out_path: Path, min_iou: float = 0.15) -> None:
    import mediapipe as mp

    records = json.loads(ann_path.read_text(encoding='utf-8'))
    label_to_id = {c: i for i, c in enumerate(GESTURE_CLASSES)}

    v = mp.tasks.vision
    opts = v.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(ROOT / 'hand_landmarker.task').read_bytes()),
        running_mode=v.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
    )

    joints_list, labels_list, splits_list, members_list = [], [], [], []
    orig_labels_list, handed_list, bboxes_mp_list = [], [], []
    ious_list, fallback_list = [], []

    split_total = Counter()
    split_ok = Counter()
    reselected_hand1 = 0
    multi_hand_matched = 0
    fallback_ok = 0

    t0 = time.monotonic()
    with zipfile.ZipFile(str(zip_path), 'r') as zf, v.HandLandmarker.create_from_options(opts) as model:
        for idx, r in enumerate(records):
            sp = r['split']
            split_total[sp] += 1
            raw = zf.read(r['zip_member'])
            frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            bx, by, bw, bh = r['bbox']
            target_xyxy = [bx, by, bx + bw, by + bh]

            match = _detect_match_hand(model, frame, target_xyxy, min_iou=min_iou)
            used_fb = False

            # 学术铁律：仅在 train/val 启用 GT bbox 2.2× 局部 crop fallback，test 严格仅整图检测！
            if match is None and sp in ('train', 'val'):
                cx_px = (bx + bw / 2.0) * w
                cy_px = (by + bh / 2.0) * h
                side_px = max(48.0, 2.2 * max(bw * w, bh * h))
                x1 = max(0, int(round(cx_px - side_px / 2.0)))
                y1 = max(0, int(round(cy_px - side_px / 2.0)))
                x2 = min(w, int(round(cx_px + side_px / 2.0)))
                y2 = min(h, int(round(cy_px + side_px / 2.0)))
                if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                    crop = frame[y1:y2, x1:x2]
                    cw, ch = float(x2 - x1), float(y2 - y1)
                    rel_xyxy = [
                        (bx * w - x1) / cw,
                        (by * h - y1) / ch,
                        ((bx + bw) * w - x1) / cw,
                        ((by + bh) * h - y1) / ch,
                    ]
                    sub_match = _detect_match_hand(model, crop, rel_xyxy, min_iou=min_iou)
                    if sub_match is not None:
                        uv_sub, p, handed, _, hand_idx = sub_match
                        uv = uv_sub.copy()
                        uv[:, 0] = (uv_sub[:, 0] * cw + x1) / float(w)
                        uv[:, 1] = (uv_sub[:, 1] * ch + y1) / float(h)
                        det_xyxy = [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]
                        iou_full = _iou_xyxy(det_xyxy, target_xyxy)
                        match = (uv, p, handed, iou_full, hand_idx)
                        used_fb = True
                        fallback_ok += 1

            if match is None:
                continue

            uv, p, handed, iou, hand_idx = match
            if hand_idx > 0:
                reselected_hand1 += 1
            if r.get('multi_hand'):
                multi_hand_matched += 1

            p_rel = (p - p[0:1]).astype(np.float32)
            if handed == 'Left':
                p_rel[:, 0] *= -1.0

            xy = uv[:, :2] * np.array([w, h], dtype=np.float32)
            center = (xy.min(0) + xy.max(0)) / 2.0
            side = float(max(32.0, 1.55 * np.ptp(xy, axis=0).max()))

            joints_list.append(p_rel)
            labels_list.append(label_to_id[r['label']])
            splits_list.append(sp)
            members_list.append(r['zip_member'])
            orig_labels_list.append(r['orig_label'])
            handed_list.append(handed)
            bboxes_mp_list.append(np.array([center[0], center[1], side], dtype=np.float32))
            ious_list.append(float(iou))
            fallback_list.append(bool(used_fb))
            split_ok[sp] += 1

            if (idx + 1) % 500 == 0 or (idx + 1) == len(records):
                print(
                    f'[MediaPipe v3] {idx + 1}/{len(records)} | 有效 {len(joints_list)} | '
                    f'重选hand#1={reselected_hand1} | fallback={fallback_ok} | {time.monotonic()-t0:.1f}s',
                    flush=True,
                )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        joints_3d=np.stack(joints_list, axis=0),
        labels=np.array(labels_list, dtype=np.int64),
        splits=np.array(splits_list),
        zip_members=np.array(members_list),
        orig_labels=np.array(orig_labels_list),
        handedness=np.array(handed_list),
        bboxes_mp=np.stack(bboxes_mp_list, axis=0),
        ious=np.array(ious_list, dtype=np.float32),
        used_fallback=np.array(fallback_list, dtype=bool),
        backend=np.array('mediapipe'),
    )
    print(f'\n已保存 MediaPipe v3 骨架: {out_path} （总有效 {len(joints_list)}/{len(records)}，耗时 {time.monotonic()-t0:.1f}s）')
    for sp in ('train', 'val', 'test'):
        tot = split_total[sp]
        ok = split_ok[sp]
        print(f'  {sp:5s}: 检出 {ok}/{tot} ({ok/max(tot,1)*100:.2f}%) | 漏检 {tot-ok} ({(tot-ok)/max(tot,1)*100:.2f}%)')
    print(f'  IoU 匹配选中非 0 号手 (hand #1): {reselected_hand1} | 多手图成功匹配: {multi_hand_matched} | train/val crop fallback: {fallback_ok}')


def cmd_extract_wilor(zip_path: Path, mp_npz: Path, out_path: Path, ckpt: Path, batch_size: int = 16) -> None:
    from precision import Pose

    d = np.load(str(mp_npz), allow_pickle=False)
    members = d['zip_members']
    bboxes = d['bboxes_mp']
    handed = d['handedness']
    n = len(members)
    print(f'加载 Exp-A 权重: {ckpt} | 待提取样本: {n} | batch_size={batch_size}', flush=True)
    estimator = Pose(ckpt_path=str(ckpt))

    joints_out = np.zeros((n, 21, 3), dtype=np.float32)
    t0 = time.monotonic()

    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            crops = []
            for i in range(start, end):
                raw = zf.read(str(members[i]))
                frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(f'无法解码 {members[i]}')
                cx, cy, side = float(bboxes[i, 0]), float(bboxes[i, 1]), float(bboxes[i, 2])
                k = 256.0 / side
                mat = np.column_stack((np.eye(2) * k, np.array([128.0 - cx * k, 128.0 - cy * k])))
                crop = cv2.warpAffine(frame, mat, (256, 256))
                if str(handed[i]) == 'Left':
                    crop = cv2.flip(crop, 1)
                crops.append(crop)
            pts = estimator.forward(crops)
            joints_out[start:end] = pts.astype(np.float32)

            if end % 640 == 0 or end == n:
                elapsed = time.monotonic() - t0
                fps = end / max(elapsed, 1e-6)
                print(f'[WiLoR Exp-A 1v] {end}/{n} ({fps:.1f} img/s, {elapsed:.1f}s)', flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(out_path),
        joints_3d=joints_out,
        labels=d['labels'],
        splits=d['splits'],
        zip_members=d['zip_members'],
        orig_labels=d['orig_labels'],
        handedness=d['handedness'],
        bboxes_mp=d['bboxes_mp'],
        backend=np.array('wilor_exp_a_1v'),
    )
    print(f'\n已保存 WiLoR Exp-A 1v 骨架: {out_path} （共 {n} 条，耗时 {time.monotonic()-t0:.1f}s）')


def main() -> None:
    ap = argparse.ArgumentParser(description='Hand-GCN v3 官方 bbox 清洗与双源 5 类骨架提取')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_prep = sub.add_parser('prepare')
    p_prep.add_argument('--zip', type=Path, default=HAGRID_ZIP)
    p_prep.add_argument('--out-dir', type=Path, default=OUT_DIR)
    p_prep.add_argument('--max-other-per-folder', type=int, default=220)
    p_prep.add_argument('--max-no-gesture', type=int, default=500)

    p_mp = sub.add_parser('extract-mp')
    p_mp.add_argument('--zip', type=Path, default=HAGRID_ZIP)
    p_mp.add_argument('--ann', type=Path, default=OUT_DIR / 'annotations_v3.json')
    p_mp.add_argument('--out', type=Path, default=OUT_DIR / 'skeletons_mp_v3.npz')
    p_mp.add_argument('--min-iou', type=float, default=0.15)

    p_wl = sub.add_parser('extract-wilor')
    p_wl.add_argument('--zip', type=Path, default=HAGRID_ZIP)
    p_wl.add_argument('--mp-npz', type=Path, default=OUT_DIR / 'skeletons_mp_v3.npz')
    p_wl.add_argument('--out', type=Path, default=OUT_DIR / 'skeletons_wilor_exp_a_v3.npz')
    p_wl.add_argument('--ckpt', type=Path, default=ROOT / 'weights' / 'wilor_exp_a.ckpt')
    p_wl.add_argument('--batch-size', type=int, default=16)

    args = ap.parse_args()
    if args.cmd == 'prepare':
        cmd_prepare(args.zip, args.out_dir, args.max_other_per_folder, args.max_no_gesture)
    elif args.cmd == 'extract-mp':
        cmd_extract_mp(args.zip, args.ann, args.out, args.min_iou)
    else:
        cmd_extract_wilor(args.zip, args.mp_npz, args.out, args.ckpt, args.batch_size)


if __name__ == '__main__':
    main()
