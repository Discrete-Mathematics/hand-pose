"""GPU 实时摄像头启动入口：优先使用当前统一 GPU 环境，必要时兼容回退至 .venv。"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
ROOT = Path(__file__).resolve().parent


def _ensure_vision_deps() -> None:
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        return
    except ImportError:
        pass

    venv_site = ROOT / '.venv' / 'Lib' / 'site-packages'
    if venv_site.exists():
        print(
            '[提示] 当前 GPU Python 缺少 cv2/mediapipe，临时回退挂载 .venv/Lib/site-packages。'
            ' 建议执行 pip install -r requirements-gpu.txt 构建统一环境以消除跨版本 ABI 风险。'
        )
        sys.path.append(str(venv_site))
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
        return

    raise RuntimeError('当前环境缺少 opencv-contrib-python 或 mediapipe，请执行: pip install -r requirements-gpu.txt')


if __name__ == '__main__':
    _ensure_vision_deps()
    from hand import run

    tuned = ROOT / 'weights' / 'wilor_exp_a.ckpt'
    patch = ROOT / 'weights' / 'wilor_exp_a_patch.pt'
    if not tuned.exists() and patch.exists():
        print('[提示] 未检测到 weights/wilor_exp_a.ckpt，可运行 `python setup_gpu.py --apply-patch` 一键从 39 MB 补丁还原。')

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
