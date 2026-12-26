"""Legacy small-sample MediaPipe evaluator (100 HaGRID + 40 FreiHAND).

For the full bbox-cleaned 5-class Hand-GCN benchmark, use `scripts/eval_gesture_fair.py`.
"""
import argparse
import json
from collections import Counter

import cv2
import numpy as np

from hand import ROOT, detector, gesture, infer, infer_with_handedness


def shape_error(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    # Diagnostic only. Rotation, scale and translation use ground truth.
    a = p - p.mean(0)
    b = y - y.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, -1] *= sign
    s[-1] *= sign
    return np.linalg.norm(a @ u @ vt * s.sum() / (a * a).sum() - b, axis=1) * 1000


def evaluate(use_gcn: bool = False) -> None:
    clf = None
    if use_gcn:
        from models.hand_gcn import GestureClassifier
        clf = GestureClassifier(ROOT / 'weights')
        print(f'Using Hand-GCN ({clf.backend}) classes={clf.classes}')

    out: dict = {}
    with detector() as model:
        for tag in ['OK', 'Rock', 'Paper', 'Scissors']:
            counts: Counter[str] = Counter()
            for f in sorted((ROOT / 'data' / tag).glob('*.jpg')):
                img = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), 1)
                _, p, handed = infer_with_handedness(model, img)
                if p is None:
                    counts['Missing'] += 1
                elif clf is not None:
                    p_canon = p.copy()
                    if handed == 'Left':
                        p_canon[:, 0] *= -1
                    pred, _ = clf.predict(p_canon)
                    counts[pred] += 1
                else:
                    counts[gesture(p)] += 1
            out[tag] = dict(counts)
            print(tag, counts, flush=True)
        total = sum(sum(v.values()) for v in out.values())
        correct = sum(v.get(k, 0) for k, v in out.items())
        out['accuracy'] = correct / total if total else 0.0
        gt = np.array(json.loads((ROOT / 'data/evaluation_xyz.json').read_text()))
        files = sorted((ROOT / 'data/rgb').glob('*.jpg'))
        errors = []
        aligned = []
        for file in files:
            _, p = infer(model, cv2.imdecode(np.frombuffer(file.read_bytes(), np.uint8), 1))
            if p is None:
                continue
            y = gt[int(file.stem)]
            aligned.append(shape_error(p, y))
            errors.append(np.linalg.norm((p - p[0]) - (y - y[0]), axis=1) * 1000)
        out.update(
            images=len(files),
            detected=len(errors),
            wrist_relative_mpjpe_mm=float(np.mean(errors)) if errors else None,
            diagnostic_pa_mpjpe_mm=float(np.mean(aligned)) if aligned else None,
        )
    print(out)
    out_file = ROOT / ('metrics_gcn.json' if use_gcn else 'metrics.json')
    out_file.write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Evaluate lightweight MediaPipe baseline on local small samples')
    ap.add_argument('--use-gcn', action='store_true', help='Use trained Hand-GCN instead of geometric rules')
    args = ap.parse_args()
    evaluate(use_gcn=args.use_gcn)
