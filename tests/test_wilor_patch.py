"""Unit tests for scripts/wilor_patch.py extract/apply round-trip."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch
    from scripts.wilor_patch import apply_patch, extract_patch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TestWilorPatch(unittest.TestCase):
    def test_extract_apply_round_trip(self) -> None:
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            base_sd = {
                'backbone.block.weight': torch.randn(32, 16, dtype=torch.float32),
                'refine_net.head.weight': torch.randn(12, 8, dtype=torch.float32),
                'mano.parents': torch.tensor([0, 0, 1, 2], dtype=torch.int64),
                'discriminator.w': torch.randn(4, 4, dtype=torch.float32),
            }
            # Exact rank-4 delta on backbone, exact FP32 edit on refine_net, omit discriminator from tuned
            delta = torch.randn(32, 4, dtype=torch.float32) @ torch.randn(4, 16, dtype=torch.float32) * 0.05
            tuned_sd = {
                'backbone.block.weight': base_sd['backbone.block.weight'] + delta,
                'refine_net.head.weight': base_sd['refine_net.head.weight'] + 0.01 * torch.randn(12, 8),
                'mano.parents': base_sd['mano.parents'].clone(),
            }

            base_p = td / 'base.ckpt'
            tuned_p = td / 'tuned.ckpt'
            patch_p = td / 'patch.pt'
            out_p = td / 'restored.ckpt'
            torch.save({'state_dict': base_sd}, str(base_p))
            torch.save({'state_dict': tuned_sd}, str(tuned_p))

            extract_patch(base_p, tuned_p, patch_p, rank=4)
            apply_patch(base_p, patch_p, out_p)

            restored_sd = torch.load(str(out_p), map_location='cpu', weights_only=True)['state_dict']
            self.assertEqual(set(restored_sd.keys()), set(tuned_sd.keys()))
            self.assertNotIn('discriminator.w', restored_sd)

            bb_err = float((restored_sd['backbone.block.weight'] - tuned_sd['backbone.block.weight']).abs().max().item())
            self.assertLess(bb_err, 1e-3)

            rf_err = float((restored_sd['refine_net.head.weight'] - tuned_sd['refine_net.head.weight']).abs().max().item())
            self.assertEqual(rf_err, 0.0)

            self.assertEqual(restored_sd['mano.parents'].dtype, torch.int64)
            self.assertTrue(torch.equal(restored_sd['mano.parents'], tuned_sd['mano.parents']))


if __name__ == '__main__':
    unittest.main()
