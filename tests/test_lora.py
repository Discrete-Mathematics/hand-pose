"""Unit tests for educational LoRALinear, inject_lora, and zero-overhead merge_lora."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import torch
    import torch.nn as nn
    from models.lora import LoRALinear, count_parameters, inject_lora, merge_lora
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, 'requires torch')
class TestLoRA(unittest.TestCase):
    def test_zero_init_gradients_and_merge_equivalence(self) -> None:
        torch.manual_seed(0)

        class TinyBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.qkv = nn.Linear(16, 48)
                self.proj = nn.Linear(48, 16)
                self.other = nn.Linear(16, 16)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.other(self.proj(self.qkv(x)))

        model = TinyBlock()
        x = torch.randn(4, 16)
        base_out = model(x).detach()

        replaced = inject_lora(model, target_suffixes=('qkv', 'proj'), r=4, alpha=8.0)
        self.assertEqual(replaced, ['qkv', 'proj'])
        self.assertIsInstance(model.qkv, LoRALinear)
        self.assertIsInstance(model.proj, LoRALinear)
        self.assertIsInstance(model.other, nn.Linear)

        # At step 0, B is zero -> output must match base exactly
        lora_out0 = model(x).detach()
        self.assertLess(float((lora_out0 - base_out).abs().max().item()), 1e-6)

        trainable, total = count_parameters(model)
        self.assertGreater(trainable, 0)
        self.assertLess(trainable, total)

        # One backward step: base frozen, LoRA A/B trainable
        loss = model(x).sum()
        loss.backward()
        self.assertIsNone(model.qkv.orig.weight.grad)
        self.assertIsNotNone(model.qkv.B.grad)
        with torch.no_grad():
            model.qkv.B.fill_(0.05)
            model.proj.B.fill_(-0.03)

        before_merge = model(x).detach()
        merged_copy = copy.deepcopy(model)
        n_merged = merge_lora(merged_copy)
        self.assertEqual(n_merged, 2)
        self.assertIsInstance(merged_copy.qkv, nn.Linear)
        after_merge = merged_copy(x).detach()
        self.assertLess(float((after_merge - before_merge).abs().max().item()), 1e-5)


if __name__ == '__main__':
    unittest.main()
