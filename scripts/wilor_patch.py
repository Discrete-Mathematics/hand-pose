"""WiLoR-mini 轻量化增量补丁工具（解决 GitHub 单文件 100 MB 限制）。

原理：
- `Exp-A` 只修改了 ViT 主干中 64 层 `rank=16` 的 LoRA 矩阵与 `RefineNet` 细化头，
  其余 6.3 亿参数完全未动。
- `extract`：将 `backbone.*` 二维权重的增量 ΔW 做截断 SVD（rank=16）保存为 FP16 低秩因子 `(L, R)`，
  将 `refine_net.*` 改动张量保留原始 FP32 精度（避免 FP16 量化引入 ~3.8e-3 误差），整体补丁约 39.28 MB（可直接提交至 GitHub）。
- `apply`：将补丁叠加回开源原版 `data/wilor/wilor_final.ckpt`，数秒即可还原完整 `wilor_exp_a.ckpt`。

用法：
  python scripts/wilor_patch.py extract --base data/wilor/wilor_final.ckpt --tuned weights/wilor_exp_a.ckpt --out weights/wilor_exp_a_patch.pt --rank 16
  python scripts/wilor_patch.py apply   --base data/wilor/wilor_final.ckpt --patch weights/wilor_exp_a_patch.pt --out weights/wilor_exp_a.ckpt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import torch


DTYPE_MAP = {
    'torch.float32': torch.float32,
    'torch.float16': torch.float16,
    'torch.bfloat16': torch.bfloat16,
    'torch.float64': torch.float64,
    'torch.int64': torch.int64,
    'torch.int32': torch.int32,
    'torch.bool': torch.bool,
}


def extract_patch(base_path: Path, tuned_path: Path, out_path: Path, rank: int = 16) -> None:
    print(f'加载基础权重: {base_path}')
    base_sd = torch.load(str(base_path), weights_only=True, map_location='cpu')['state_dict']
    print(f'加载微调权重: {tuned_path}')
    tuned_sd = torch.load(str(tuned_path), weights_only=True, map_location='cpu')['state_dict']

    lora_factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    replace_tensors: dict[str, torch.Tensor] = {}
    orig_dtypes: dict[str, str] = {}

    bb_max_err = 0.0
    rf_max_err = 0.0
    unchanged = 0

    for k, t in tuned_sd.items():
        b = base_sd[k]
        if t.is_floating_point():
            diff = (t.float() - b.float()).abs().max().item()
            if diff == 0.0:
                unchanged += 1
                continue
        else:
            if torch.equal(t, b):
                unchanged += 1
                continue

        orig_dtypes[k] = str(t.dtype)

        if k.startswith('backbone.') and t.ndim == 2 and t.is_floating_point():
            delta = t.float() - b.float()
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            r = min(rank, S.numel())
            sqrt_s = S[:r].sqrt()
            L = (U[:, :r] * sqrt_s[None, :]).half()
            R = (sqrt_s[:, None] * Vh[:r, :]).half()
            recon = L.float() @ R.float()
            err = (delta - recon).abs().max().item()
            bb_max_err = max(bb_max_err, err)
            lora_factors[k] = (L, R)
        else:
            # 保留 refine_net 等直接替换张量的原始精确精度（避免 FP16 量化引入 3e-3 误差，仅增 ~16 MB）
            replace_tensors[k] = t.clone()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'format': 'wilor_lora_patch_v1',
            'rank': int(rank),
            'lora_factors': lora_factors,
            'replace_tensors': replace_tensors,
            'orig_dtypes': orig_dtypes,
            'tuned_keys': list(tuned_sd.keys()),
        },
        str(out_path),
    )
    size_mb = out_path.stat().st_size / 1024 / 1024
    print(f'补丁已生成: {out_path} ({size_mb:.2f} MB)')
    print(f'  未改动张量: {unchanged}')
    print(f'  LoRA SVD 低秩因子层数: {len(lora_factors)} (max_abs_err={bb_max_err:.2e})')
    print(f'  直接替换张量数: {len(replace_tensors)} (max_abs_err={rf_max_err:.2e})')


def apply_patch(base_path: Path, patch_path: Path, out_path: Path) -> None:
    print(f'加载基础权重: {base_path}')
    base_sd = torch.load(str(base_path), weights_only=True, map_location='cpu')['state_dict']
    print(f'加载增量补丁: {patch_path}')
    patch = torch.load(str(patch_path), weights_only=True, map_location='cpu')
    assert patch.get('format') == 'wilor_lora_patch_v1', f"未知补丁格式: {patch.get('format')}"

    orig_dtypes = patch['orig_dtypes']
    keep_keys = patch.get('tuned_keys')
    if keep_keys is not None:
        out_sd = {k: base_sd[k].clone() for k in keep_keys if k in base_sd}
    else:
        out_sd = {k: v.clone() for k, v in base_sd.items()}

    for k, (L, R) in patch['lora_factors'].items():
        dtype = DTYPE_MAP.get(orig_dtypes[k], base_sd[k].dtype)
        recon = base_sd[k].float() + (L.float() @ R.float())
        out_sd[k] = recon.to(dtype)

    for k, val in patch['replace_tensors'].items():
        dtype = DTYPE_MAP.get(orig_dtypes[k], base_sd[k].dtype)
        out_sd[k] = val.to(dtype) if val.is_floating_point() else val.clone()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': out_sd}, str(out_path))
    print(f'已还原完整微调权重: {out_path} ({out_path.stat().st_size/1024/1024/1024:.2f} GiB)')
    print(f'  已应用 LoRA 层: {len(patch["lora_factors"])} | 替换张量: {len(patch["replace_tensors"])}')


def main() -> None:
    ap = argparse.ArgumentParser(description='WiLoR-mini 低秩增量补丁提取与还原工具')
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_ext = sub.add_parser('extract', help='从原权重与微调权重提取轻量化增量补丁')
    p_ext.add_argument('--base', type=Path, required=True)
    p_ext.add_argument('--tuned', type=Path, required=True)
    p_ext.add_argument('--out', type=Path, required=True)
    p_ext.add_argument('--rank', type=int, default=16)

    p_app = sub.add_parser('apply', help='将增量补丁还原为完整 .ckpt 权重')
    p_app.add_argument('--base', type=Path, required=True)
    p_app.add_argument('--patch', type=Path, required=True)
    p_app.add_argument('--out', type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == 'extract':
        extract_patch(args.base, args.tuned, args.out, rank=args.rank)
    else:
        apply_patch(args.base, args.patch, args.out)


if __name__ == '__main__':
    main()
