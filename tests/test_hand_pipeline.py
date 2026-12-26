"""Unit tests for hand.py geometric gesture rules and visualization renderer."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import cv2  # noqa: F401
    import mediapipe  # noqa: F401
    import hand
    HAS_VISION = True
except ImportError:
    HAS_VISION = False


def _synth_hand(ext: list[float], pinch: bool = False) -> np.ndarray:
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
    if pinch:
        target = np.array([-0.28, -1.18, 0.18], dtype=np.float32)
        p[4] = target + np.array([0.02, 0.0, 0.0], dtype=np.float32)
        p[3] = p[2] * 0.4 + p[4] * 0.6
        p[8] = target + np.array([-0.02, 0.0, 0.0], dtype=np.float32)
        p[7] = p[6] * 0.4 + p[8] * 0.6
    return p


@unittest.skipUnless(HAS_VISION, 'requires cv2 and mediapipe')
class TestHandPipeline(unittest.TestCase):
    def test_gesture_rules_and_mirror_invariance(self) -> None:
        cases = {
            'OK': _synth_hand([0.4, 0.25, 1.0, 1.0, 1.0], pinch=True),
            'Rock': _synth_hand([0.1, 0.0, 0.0, 0.0, 0.0]),
            'Paper': _synth_hand([1.0, 1.0, 1.0, 1.0, 1.0]),
            'Scissors': _synth_hand([0.2, 1.0, 1.0, 0.0, 0.0]),
            'Other': _synth_hand([0.1, 1.0, 0.0, 0.0, 0.0]),
        }
        for expected, pose in cases.items():
            self.assertEqual(hand.gesture(pose), expected)
            mirrored = pose.copy()
            mirrored[:, 0] *= -1.0
            self.assertEqual(hand.gesture(mirrored), expected)

    def test_view_render_shape_and_modes(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        uv = np.full((21, 3), 0.5, dtype=np.float32)
        p = _synth_hand([1.0, 1.0, 1.0, 1.0, 1.0])

        img_none = hand.view(frame, None, None, 'No hand', 0.0, 30.0)
        self.assertEqual(img_none.shape, (640, 1200, 3))
        self.assertEqual(img_none.dtype, np.uint8)

        for front, smooth in [(True, True), (False, True), (False, False)]:
            img = hand.view(frame, uv, p, 'Paper', 0.58, 38.0, smooth=smooth, front=front, auto=not front)
            self.assertEqual(img.shape, (640, 1200, 3))
            self.assertEqual(img.dtype, np.uint8)

    def test_select_primary_hand_index(self) -> None:
        # Small background hand near corner vs larger centered foreground hand
        bg_hand = np.zeros((21, 3), dtype=np.float32)
        bg_hand[:, 0] = np.linspace(0.02, 0.08, 21)
        bg_hand[:, 1] = np.linspace(0.02, 0.08, 21)

        fg_hand = np.zeros((21, 3), dtype=np.float32)
        fg_hand[:, 0] = np.linspace(0.35, 0.65, 21)
        fg_hand[:, 1] = np.linspace(0.30, 0.70, 21)

        self.assertEqual(hand.select_primary_hand_index([fg_hand]), 0)
        self.assertEqual(hand.select_primary_hand_index([bg_hand, fg_hand]), 1)
        self.assertEqual(hand.select_primary_hand_index([fg_hand, bg_hand]), 0)


if __name__ == '__main__':
    unittest.main()
