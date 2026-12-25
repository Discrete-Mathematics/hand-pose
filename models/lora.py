"""手写极简 LoRA（Low-Rank Adaptation）模块——专为教学与 WiLoR-mini 微调设计。

核心公式：
    y = x @ W_frozen^T + (x @ A @ B) * (alpha / r)
- A: (in_features, r)  用小高斯随机数初始化
- B: (r, out_features) 全零初始化 -> 第 0 步 ΔW = A @ B = 0，完全不破坏原模型！
- 训练完成后调用 merge_lora()，把 ΔW^T 直接加进原 nn.Linear.weight，推理零额外开销。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """给现有的 nn.Linear 挂载一条极瘦的 LoRA 旁路。"""

    def __init__(self, orig: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        if not isinstance(orig, nn.Linear):
            raise TypeError(f'LoRALinear 只能包裹 nn.Linear，收到 {type(orig)}')
        self.orig = orig
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.r

        # 锁死原权重和偏置（不参与梯度计算，大幅省显存并防止灾难性遗忘）
        self.orig.weight.requires_grad_(False)
        if self.orig.bias is not None:
            self.orig.bias.requires_grad_(False)

        in_f, out_f = orig.in_features, orig.out_features
        dtype = orig.weight.dtype
        device = orig.weight.device

        self.A = nn.Parameter(torch.randn(in_f, self.r, device=device, dtype=dtype) * 0.01)
        self.B = nn.Parameter(torch.zeros(self.r, out_f, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.orig(x)
        delta = (x @ self.A @ self.B) * self.scale
        return base + delta

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        """把 LoRA 补丁合并回普通 nn.Linear（注意 PyTorch 权重布局是 (out_f, in_f)，需要转置）。"""
        merged = nn.Linear(
            self.orig.in_features,
            self.orig.out_features,
            bias=self.orig.bias is not None,
            device=self.orig.weight.device,
            dtype=self.orig.weight.dtype,
        )
        delta_w = (self.A @ self.B) * self.scale  # (in_f, out_f)
        merged.weight.copy_(self.orig.weight + delta_w.T)
        if self.orig.bias is not None:
            merged.bias.copy_(self.orig.bias)
        return merged


def _get_parent_and_attr(root: nn.Module, name: str) -> tuple[nn.Module, str]:
    parts = name.split('.')
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def inject_lora(
    model: nn.Module,
    target_suffixes: tuple[str, ...] = ('qkv', 'proj'),
    r: int = 16,
    alpha: float = 32.0,
) -> list[str]:
    """遍历模型，把名字以 target_suffixes 结尾的 nn.Linear 替换为 LoRALinear。

    返回被替换的层名列表，方便打印核对。
    """
    replaced: list[str] = []
    # 先冻结整棵模块，随后新挂上的 A、B 默认 requires_grad=True
    for p in model.parameters():
        p.requires_grad_(False)

    targets = [
        name for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and any(name.endswith(suf) for suf in target_suffixes)
    ]
    for name in targets:
        parent, attr = _get_parent_and_attr(model, name)
        setattr(parent, attr, LoRALinear(getattr(parent, attr), r=r, alpha=alpha))
        replaced.append(name)
    return replaced


def merge_lora(model: nn.Module) -> int:
    """原地将模型中所有 LoRALinear 合并回普通 nn.Linear，返回合并的层数。"""
    targets = [name for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]
    for name in targets:
        parent, attr = _get_parent_and_attr(model, name)
        setattr(parent, attr, getattr(parent, attr).merge())
    return len(targets)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """返回 (可训练参数量, 总参数量)。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
