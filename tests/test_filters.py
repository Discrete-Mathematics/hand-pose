"""Unit tests for per-joint adaptive OneEuroFilter."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from filters import OneEuroFilter, _smoothing_factor


class TestOneEuroFilter(unittest.TestCase):
    def test_smoothing_factor_scalar_and_array(self) -> None:
        a_scalar = _smoothing_factor(1 / 30.0, 1.5)
        self.assertIsInstance(a_scalar, float)
        self.assertGreater(a_scalar, 0.0)
        self.assertLessEqual(a_scalar, 1.0)

        cutoffs = np.array([[0.5], [2.0], [10.0]], dtype=np.float64)
        a_arr = _smoothing_factor(1 / 30.0, cutoffs)
        self.assertEqual(a_arr.shape, (3, 1))
        self.assertTrue(np.all((a_arr > 0.0) & (a_arr <= 1.0)))
        self.assertTrue(a_arr[0, 0] < a_arr[1, 0] < a_arr[2, 0])

    def test_reset_clears_state(self) -> None:
        flt = OneEuroFilter(min_cutoff=1.0, beta=10.0)
        x = np.ones((21, 3), dtype=np.float64)
        flt(x, 0.0)
        self.assertIsNotNone(flt._x_prev)
        flt.reset()
        self.assertIsNone(flt._x_prev)
        self.assertIsNone(flt._dx_prev)
        self.assertIsNone(flt._t_prev)

    def test_stationary_noise_reduction_metric_3d(self) -> None:
        base = np.zeros((21, 3), dtype=np.float64)
        base[9] = [0.0, -0.10, 0.0]
        for sigma in (0.002, 0.005):
            rng = np.random.default_rng(42)
            flt = OneEuroFilter(min_cutoff=1.0, beta=10.0)
            raw_errs, filt_errs = [], []
            for k in range(150):
                t = k / 30.0
                noisy = base + rng.normal(0.0, sigma, size=(21, 3))
                out = flt(noisy, t)
                if k >= 30:
                    raw_errs.append(np.linalg.norm(noisy - base, axis=-1).mean())
                    filt_errs.append(np.linalg.norm(out - base, axis=-1).mean())
            reduction = 1.0 - float(np.mean(filt_errs)) / float(np.mean(raw_errs))
            self.assertGreater(reduction, 0.60, f'sigma={sigma}: reduction={reduction:.3f}')

    def test_per_joint_adaptive_cutoff(self) -> None:
        base = np.zeros((21, 3), dtype=np.float64)
        base[9] = [0.0, -0.10, 0.0]
        flt = OneEuroFilter(min_cutoff=1.0, beta=10.0)
        for k in range(20):
            t = k / 30.0
            pts = base.copy()
            pts[8, 0] = 0.25 * t
            flt(pts, t)
        speed = np.linalg.norm(flt._dx_prev, axis=-1, keepdims=True)
        cutoffs = flt.min_cutoff + flt.beta * speed
        moving_tip = float(cutoffs[8, 0])
        stationary_med = float(np.median(np.delete(cutoffs[:, 0], 8)))
        self.assertGreater(moving_tip / stationary_med, 3.0)


if __name__ == '__main__':
    unittest.main()
