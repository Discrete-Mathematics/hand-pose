"""Fixed small-sample FreiHAND benchmark (40+40 images).

For the authoritative full 3,960-image benchmark with CUDA Event timing,
use `scripts/eval_freihand_full.py`.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def run(split: str, views: int, ckpt: str | None = None, out: Path | None = None) -> None:
    from precision import ROOT, Pose, calibrate

    ids = range(40) if split == 'rgb' else range(40, 80)
    model = Pose(ckpt_path=ckpt)
    raw = []
    for i in ids:
        file = ROOT / 'data' / split / f'{i:08d}.jpg'
        img = cv2.imdecode(np.frombuffer(file.read_bytes(), dtype=np.uint8), 1)
        if img is None:
            raise ValueError(file)
        raw.append(model.predict(img, views))
    raw = np.stack(raw)
    assert raw.shape == (40, 21, 3) and np.isfinite(raw).all()
    scales = json.loads((ROOT / 'data/evaluation_scale.json').read_text())
    calibrated = np.stack([calibrate(p, scales[i]) for p, i in zip(raw, ids)])
    # Evaluation only, after freezing all predictions.
    gt = np.array(json.loads((ROOT / 'data/evaluation_xyz.json').read_text()))[list(ids)]
    gt -= gt[:, :1].copy()
    result = dict(split=split, ids=list(ids), views=views, ckpt=str(ckpt or 'data/wilor/wilor_final.ckpt'))
    for name, points in [('rgb', raw), ('with_reference_length', calibrated)]:
        errors = np.linalg.norm(points - gt, axis=-1) * 1000
        result[name] = dict(
            wrist_relative_mpjpe_mm=float(errors.mean()),
            per_frame_mm=errors.mean(1).round(3).tolist(),
        )
        print(name, errors.mean(), flush=True)
    target = Path(out) if out is not None else ROOT / f'benchmark_{split}.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('--split', choices=['rgb', 'holdout'], default='rgb')
    args.add_argument('--views', type=int, default=5)
    args.add_argument('--ckpt', type=str, default=None, help='Optional WiLoR checkpoint path')
    args.add_argument('--out', type=Path, default=None, help='Optional output JSON path')
    run(**vars(args.parse_args()))
