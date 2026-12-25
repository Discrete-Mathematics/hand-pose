"""Run with a CUDA-enabled Python, reusing the local lightweight installation."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / '.venv/Lib/site-packages'))

if __name__ == '__main__':
    from hand import run

    tuned = ROOT / 'weights' / 'wilor_exp_a.ckpt'
    default_ckpt = str(tuned) if tuned.exists() else None
    default_views = 1 if tuned.exists() else 5

    arg = argparse.ArgumentParser()
    arg.add_argument('--source', default='0')
    arg.add_argument('--views', type=int, default=default_views)
    arg.add_argument('--ckpt', type=str, default=default_ckpt)
    arg.add_argument('--bone-mm', type=float, default=None)
    arg.add_argument('--no-smooth', action='store_true')
    arg.add_argument('--front', action='store_true')
    args = arg.parse_args()

    if args.bone_mm is not None and not 0 < args.bone_mm < 100:
        arg.error('Use a measured middle MCP to PIP length in mm (0 < bone-mm < 100)')

    ckpt_label = args.ckpt if args.ckpt else 'data/wilor/wilor_final.ckpt (default)'
    print(f'[GPU] ckpt: {ckpt_label} | views: {args.views}')
    run(
        args.source,
        gpu=True,
        bone_mm=args.bone_mm,
        views=args.views,
        ckpt=args.ckpt,
        smooth=not args.no_smooth,
        front=args.front,
    )
