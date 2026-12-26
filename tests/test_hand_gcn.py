"""Unit tests for SO(3) Hand-GCN features, classifier, OOD rejection, and PyTorch/NumPy parity."""
from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import models.hand_gcn as hg

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _rot_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]], dtype=np.float32)
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]], dtype=np.float32)
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def _synth_hand(ext: list[float]) -> np.ndarray:
    p = np.zeros((21, 3), dtype=np.float32)
    bases = {
        1: np.array([-0.35, -0.25, 0.0], dtype=np.float32),
        5: np.array([-0.32, -0.95, 0.0], dtype=np.float32),
        9: np.array([0.00, -1.00, 0.0], dtype=np.float32),
        13: np.array([0.30, -0.92, 0.0], dtype=np.float32),
        17: np.array([0.55, -0.78, 0.0], dtype=np.float32),
    }
    for s, e in zip((1, 5, 9, 13, 17), ext):
        p[s] = bases[s]
        for k in (1, 2, 3):
            ang = (1.0 - e) * (k * 0.95)
            dx = -0.05 * k if s == 1 else 0.0
            dy = -float(np.cos(ang)) * 0.30
            dz = float(np.sin(ang)) * 0.30
            p[s + k] = p[s + k - 1] + np.array([dx, dy, dz], dtype=np.float32)
    return p


class TestHandGCN(unittest.TestCase):
    def test_adjacency_zero_warnings_and_symmetric(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            A = hg.build_normalized_adjacency(21)
        self.assertEqual(len(caught), 0)
        self.assertEqual(A.shape, (21, 21))
        self.assertTrue(np.isfinite(A).all())
        np.testing.assert_allclose(A, A.T, atol=1e-6)

    def test_feature_so3_translation_scale_invariance_and_zero_safety(self) -> None:
        p = _synth_hand([1.0, 1.0, 1.0, 0.0, 0.0])
        nf_ref, gf_ref = hg.extract_hand_features(p)

        # Translation and uniform scale invariance
        nf_ts, gf_ts = hg.extract_hand_features(p * 3.7 + np.array([1.2, -0.8, 0.4], dtype=np.float32))
        np.testing.assert_allclose(nf_ref, nf_ts, atol=1e-5)
        np.testing.assert_allclose(gf_ref, gf_ts, atol=1e-5)

        # SO(3) rotation invariance across 6 angles
        for rx, ry, rz in [(0, 0, 0), (0, 0, 45), (0, 0, 90), (45, 0, 0), (0, 45, 0), (0, 180, 0)]:
            R = _rot_matrix(rx, ry, rz)
            nf_r, gf_r = hg.extract_hand_features(p @ R.T)
            self.assertLess(float(np.max(np.abs(nf_ref - nf_r))), 1e-5)
            self.assertLess(float(np.max(np.abs(gf_ref - gf_r))), 1e-5)

        # Degenerate zero input must not produce NaN/Inf
        nf_z, gf_z = hg.extract_hand_features(np.zeros((21, 3), dtype=np.float32))
        self.assertTrue(np.isfinite(nf_z).all())
        self.assertTrue(np.isfinite(gf_z).all())

        # Collinear Z-axis degenerate skeleton (y_axis || [0,0,1] and across || y_axis) must retain non-zero orthogonal basis
        p_col = np.zeros((21, 3), dtype=np.float32)
        p_col[9] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        p_col[5] = np.array([0.0, 0.0, 0.5], dtype=np.float32)
        p_col[17] = np.array([0.0, 0.0, -0.5], dtype=np.float32)
        p_col[8] = np.array([1.0, 0.0, 1.5], dtype=np.float32)
        nf_c, gf_c = hg.extract_hand_features(p_col)
        self.assertTrue(np.isfinite(nf_c).all())
        self.assertTrue(np.isfinite(gf_c).all())
        # Joint 8 has X=1.0 orthogonal to Z, so its projected X/Z coordinate must not collapse to zero
        self.assertAlmostEqual(float(np.linalg.norm(nf_c[8, :3])), float(np.linalg.norm([1.0, 0.0, 1.5])), places=4)

    def test_classifier_5cls_so3_and_ood_rejection(self) -> None:
        clf = hg.GestureClassifier(ROOT / 'weights')
        self.assertEqual(clf.classes, ['OK', 'Rock', 'Paper', 'Scissors', 'Other'])

        p = _synth_hand([1.0, 1.0, 1.0, 1.0, 1.0])
        probs = clf.predict_proba(p)
        self.assertEqual(probs.shape, (5,))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)

        ref_logits = clf.predict_logits(p)
        R = _rot_matrix(30, -40, 90)
        rot_logits = clf.predict_logits(p @ R.T)
        self.assertLess(float(np.max(np.abs(ref_logits - rot_logits))), 1e-5)

        ood_poses = {
            'Pointing': [0.1, 1.0, 0.0, 0.0, 0.0],
            'Three': [0.1, 1.0, 1.0, 1.0, 0.0],
            'ThumbsUp': [1.0, 0.0, 0.0, 0.0, 0.0],
            'PinkyOnly': [0.0, 0.0, 0.0, 0.0, 1.0],
            'RockOn': [0.1, 1.0, 0.0, 0.0, 1.0],
        }
        for name, ext in ood_poses.items():
            pred, conf = clf.predict(_synth_hand(ext))
            self.assertEqual(pred, 'Other', f'OOD pose {name} got {pred} (conf={conf:.3f})')

    @unittest.skipUnless(HAS_TORCH, 'requires torch')
    def test_pytorch_numpy_parity(self) -> None:
        pt_path = ROOT / 'weights' / 'gesture_gcn.pt'
        npz_path = ROOT / 'weights' / 'gesture_gcn_numpy.npz'
        ckpt = torch.load(str(pt_path), map_location='cpu', weights_only=True)
        model = hg.HandGCN(num_classes=len(ckpt['classes']))
        model.load_state_dict(ckpt['state_dict'])
        model.eval()

        data = np.load(str(npz_path), allow_pickle=False)
        np_w = {k: data[k] for k in data.files}
        p = _synth_hand([0.1, 1.0, 1.0, 0.0, 0.0])
        nf, gf = hg.extract_hand_features(p)
        with torch.inference_mode():
            pt_logits = model(torch.from_numpy(nf[None]), torch.from_numpy(gf[None]))[0].numpy()
        np_logits = hg._numpy_gcn_forward(np_w, nf, gf)
        self.assertLess(float(np.max(np.abs(pt_logits - np_logits))), 1e-5)


if __name__ == '__main__':
    unittest.main()
