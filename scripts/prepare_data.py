"""跨平台数据整理与校验脚本（支持 Windows 本地测试与 Linux 3090 离线服务器）。

功能：
1. 将 HaGRID 4 类手势图片（OK / Rock / Paper / Scissors）整理为统一的标注文件
   `data/hagrid_4cls/annotations.json`，并按文件前缀/用户分组做 8:1:1 划分（防泄露）。
2. 支持 `--from-existing` 直接整理当前已有的 `data/OK` 等 100 张小样本用于本地练手。
3. 支持 `--verify-freihand` 检查 FreiHAND 训练集与全量 3,960 评估集目录是否完整。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# HaGRID 官方目录名 -> 统一 4 类标签名
HAGRID_MAP = {
    'ok': 'OK',
    'train_val_ok': 'OK',
    'fist': 'Rock',
    'train_val_fist': 'Rock',
    'palm': 'Paper',
    'train_val_palm': 'Paper',
    'peace': 'Scissors',
    'train_val_peace': 'Scissors',
}
IMG_EXTS = {'.jpg', '.jpeg', '.png'}


def _group_split(group_key: str) -> str:
    """确定性哈希划分：同一组图片必定落入同一子集，避免训练/测试泄露。"""
    bucket = int(hashlib.md5(group_key.encode('utf-8')).hexdigest()[:8], 16) % 10
    if bucket < 8:
        return 'train'
    if bucket == 8:
        return 'val'
    return 'test'


def _infer_label(path: Path) -> str | None:
    """从父目录名推断标准 4 类标签。"""
    for part in reversed(path.parts[:-1]):
        low = part.lower()
        if low in ('ok', 'rock', 'paper', 'scissors'):
            return {'ok': 'OK', 'rock': 'Rock', 'paper': 'Paper', 'scissors': 'Scissors'}[low]
        if low in HAGRID_MAP:
            return HAGRID_MAP[low]
    return None


def _group_key_for_image(path: Path, user_map: dict[str, str] | None) -> str:
    if user_map and path.stem in user_map:
        return user_map[path.stem]
    # 没有官方 user_id 时，用文件名本身做稳定哈希
    return path.stem


def _load_hagrid_user_map(ann_dir: Path | None) -> dict[str, str]:
    """如果用户同时上传了 HaGRID 的 ann_subsample/*.json，读取其中的 user_id 做严格按人划分。"""
    mapping: dict[str, str] = {}
    if not ann_dir or not ann_dir.exists():
        return mapping
    for jf in ann_dir.rglob('*.json'):
        try:
            data = json.loads(jf.read_text(encoding='utf-8'))
            if isinstance(data, dict):
                for img_id, meta in data.items():
                    if isinstance(meta, dict) and 'user_id' in meta:
                        mapping[str(img_id)] = str(meta['user_id'])
        except Exception:
            continue
    return mapping


def prepare_from_dir(src_dir: Path, out_dir: Path, ann_dir: Path | None = None, max_per_class: int = 0) -> None:
    """扫描本地目录，生成 data/hagrid_4cls/annotations.json（不复制原图，节省硬盘）。"""
    if not src_dir.exists():
        raise FileNotFoundError(f'找不到图片目录: {src_dir}')

    user_map = _load_hagrid_user_map(ann_dir)
    if user_map:
        print(f'已加载 HaGRID user_id 标注 {len(user_map)} 条，将严格按受试者划分数据集。')
    else:
        print('未检测到 user_id 标注 JSON，将按图片 ID 确定性哈希划分（8:1:1）。')

    buckets: dict[str, list[Path]] = {'OK': [], 'Rock': [], 'Paper': [], 'Scissors': []}
    for p in sorted(src_dir.rglob('*')):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            label = _infer_label(p)
            if label in buckets:
                buckets[label].append(p)

    records = []
    for label, files in buckets.items():
        if max_per_class > 0:
            files = files[:max_per_class]
        for p in files:
            gkey = _group_key_for_image(p, user_map)
            try:
                rel = p.resolve().relative_to(ROOT.resolve()).as_posix()
            except ValueError:
                rel = p.resolve().as_posix()
            records.append({
                'path': rel,
                'label': label,
                'group': gkey,
                'split': _group_split(gkey),
            })

    _save_annotations(records, out_dir)


def prepare_from_zip(zip_path: Path, out_dir: Path, max_per_class: int = 0) -> None:
    """直接从 HaGRID 压缩包中仅解压 4 类目标图片（Linux/Windows 通用，纯离线）。

    自动读取压缩包内 `ann_train_val/*.json`（或含 user_id 的 JSON）用于严格按受试者划分。
    """
    if not zip_path.exists():
        raise FileNotFoundError(f'找不到压缩包: {zip_path}')

    img_root = out_dir / 'images'
    counts = {'OK': 0, 'Rock': 0, 'Paper': 0, 'Scissors': 0}
    records = []
    user_map: dict[str, str] = {}

    with zipfile.ZipFile(str(zip_path), 'r') as zf:
        # 1. 先读取压缩包内 JSON 标注中的 user_id（用于防止同一受试者泄露到测试集）
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith('.json'):
                continue
            try:
                data = json.loads(zf.read(info).decode('utf-8'))
                if isinstance(data, dict):
                    for img_id, meta in data.items():
                        if isinstance(meta, dict) and 'user_id' in meta:
                            user_map[str(img_id)] = str(meta['user_id'])
            except Exception:
                continue

        if user_map:
            print(f'已从压缩包加载 HaGRID user_id 标注 {len(user_map)} 条，将严格按受试者划分数据集。')
        else:
            print('压缩包内未检测到 user_id 标注 JSON，将按图片 ID 确定性哈希划分（8:1:1）。')

        # 2. 解压目标 4 类图片
        for info in zf.infolist():
            if info.is_dir():
                continue
            p = Path(info.filename)
            if p.suffix.lower() not in IMG_EXTS:
                continue
            label = _infer_label(p)
            if label is None:
                continue
            if max_per_class > 0 and counts[label] >= max_per_class:
                continue

            dest = img_root / label / p.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(zf.read(info))
            counts[label] += 1
            gkey = _group_key_for_image(dest, user_map)
            try:
                rel = dest.resolve().relative_to(ROOT.resolve()).as_posix()
            except ValueError:
                rel = dest.resolve().as_posix()
            records.append({
                'path': rel,
                'label': label,
                'group': gkey,
                'split': _group_split(gkey),
            })
            if max_per_class > 0 and all(v >= max_per_class for v in counts.values()):
                break

    _save_annotations(records, out_dir)


def _save_annotations(records: list[dict], out_dir: Path) -> None:
    if not records:
        raise RuntimeError('未找到任何匹配的 4 类手势图片（OK / Rock / Paper / Scissors）。')
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'annotations.json'
    out_file.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')

    # 打印清晰统计摘要
    summary: dict[str, dict[str, int]] = {}
    for r in records:
        sp = r['split']
        lb = r['label']
        summary.setdefault(sp, {}).setdefault(lb, 0)
        summary[sp][lb] += 1
    print(f'\n标注文件已保存: {out_file} （共 {len(records)} 张）')
    for sp in ('train', 'val', 'test'):
        row = summary.get(sp, {})
        total = sum(row.values())
        print(f'  {sp:5s}: {total:5d} -> {row}')


def verify_freihand(fh_dir: Path) -> None:
    """检查 FreiHAND 官方训练集与全量评估集是否已正确放置。"""
    print(f'\n=== 校验 FreiHAND 目录: {fh_dir} ===')
    checks = [
        ('training_xyz.json', fh_dir / 'training_xyz.json'),
        ('training_scale.json', fh_dir / 'training_scale.json'),
        ('evaluation_xyz.json', fh_dir / 'evaluation_xyz.json'),
        ('evaluation_scale.json', fh_dir / 'evaluation_scale.json'),
    ]
    for name, path in checks:
        if path.exists():
            data = json.loads(path.read_text(encoding='utf-8'))
            print(f'  [OK]   {name}: {len(data)} 条记录')
        else:
            print(f'  [缺少] {name}: {path}')

    train_rgb = fh_dir / 'training' / 'rgb'
    eval_rgb = fh_dir / 'evaluation' / 'rgb'
    if train_rgb.exists():
        n_tr = sum(1 for _ in train_rgb.glob('*.jpg'))
        print(f'  [OK]   training/rgb: {n_tr} 张图片 (完整应为 130240)')
    else:
        print(f'  [缺少] training/rgb: {train_rgb}')

    if eval_rgb.exists():
        n_ev = sum(1 for _ in eval_rgb.glob('*.jpg'))
        print(f'  [OK]   evaluation/rgb: {n_ev} 张图片 (完整应为 3960)')
    else:
        print(f'  [缺少] evaluation/rgb: {eval_rgb}')


def main() -> None:
    ap = argparse.ArgumentParser(description='整理 4 类 HaGRID 标注数据并校验 FreiHAND 目录')
    ap.add_argument('--from-existing', action='store_true', help='直接整理 data/OK 等已有小样本')
    ap.add_argument('--hagrid-dir', type=Path, help='已解压的 HaGRID 图片根目录')
    ap.add_argument('--hagrid-zip', type=Path, help='HaGRID 原始压缩包路径（离线解压 4 类）')
    ap.add_argument('--hagrid-ann-dir', type=Path, help='可选：HaGRID JSON 标注目录（用于按 user_id 划分）')
    ap.add_argument('--max-per-class', type=int, default=0, help='每类最多抽取图片数（0 表示全部）')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'data' / 'hagrid_4cls')
    ap.add_argument('--verify-freihand', action='store_true')
    ap.add_argument('--freihand-dir', type=Path, default=ROOT / 'data' / 'freihand')
    args = ap.parse_args()

    if args.from_existing:
        prepare_from_dir(ROOT / 'data', args.out_dir, max_per_class=0)
    elif args.hagrid_zip:
        prepare_from_zip(args.hagrid_zip, args.out_dir, max_per_class=args.max_per_class)
    elif args.hagrid_dir:
        prepare_from_dir(args.hagrid_dir, args.out_dir, args.hagrid_ann_dir, args.max_per_class)

    if args.verify_freihand:
        verify_freihand(args.freihand_dir)

    if not any([args.from_existing, args.hagrid_zip, args.hagrid_dir, args.verify_freihand]):
        ap.print_help()


if __name__ == '__main__':
    main()
