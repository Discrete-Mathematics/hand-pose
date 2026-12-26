"""Fetch pinned upstream inference code, verify SHA-256 of weights, and optionally apply Exp-A patch."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT = PROJECT_ROOT / 'data/wilor'
REV = 'ebec42f94c389070cdd7dda6fd1bf0b4a659c960'
FILES = {
    'wilor_final.ckpt': '3e97aafc7dd08d883a4cc5a027df61fdb6fda6136dbd1319405413862ada6bb2',
    'mano_mean_params.npz': 'efc0ec58e4a5cef78f3abfb4e8f91623b8950be9eff8b8e0dbb0d036ebc63988',
}
PATCH_PATH = PROJECT_ROOT / 'weights/wilor_exp_a_patch.pt'
PATCH_SHA256 = 'e6fba88606e97eef3ea27f1a4d32646c5f095e52946ee95c8466cd4031419990'
TUNED_CKPT = PROJECT_ROOT / 'weights/wilor_exp_a.ckpt'


def _sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _download_file(url: str, dest: Path, expected_sha256: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    subprocess.run(['curl', '-fL', '--retry', '2', '-o', str(part), url], check=True)
    actual = _sha256(part)
    if actual != expected_sha256:
        part.unlink(missing_ok=True)
        raise ValueError(f'SHA-256 mismatch for {dest.name}: got {actual}, expected {expected_sha256}')
    part.replace(dest)


def verify_all() -> None:
    if not (ROOT / 'src').exists():
        raise FileNotFoundError(f'Missing upstream source: {ROOT / "src"}')
    sha = subprocess.check_output(['git', '-C', str(ROOT / 'src'), 'rev-parse', 'HEAD'], text=True).strip()
    if sha != REV:
        raise ValueError(f'Unexpected WiLoR-mini revision: {sha} != {REV}')
    print(f'Verified WiLoR-mini revision: {sha}')

    for name, digest in FILES.items():
        target = ROOT / name
        if not target.exists():
            raise FileNotFoundError(f'Missing base file: {target}')
        actual = _sha256(target)
        if actual != digest:
            raise ValueError(f'SHA-256 mismatch for {name}: got {actual}, expected {digest}')
        print(f'Verified {name} ({target.stat().st_size} bytes)')

    if PATCH_PATH.exists():
        actual = _sha256(PATCH_PATH)
        if actual != PATCH_SHA256:
            raise ValueError(f'SHA-256 mismatch for {PATCH_PATH.name}: got {actual}, expected {PATCH_SHA256}')
        print(f'Verified {PATCH_PATH.name} ({PATCH_PATH.stat().st_size} bytes)')
    else:
        print(f'[Note] Optional patch not found: {PATCH_PATH}')


def apply_exp_a_patch(patch_url: str | None = None, force: bool = False) -> None:
    if not PATCH_PATH.exists():
        if not patch_url:
            raise FileNotFoundError(
                f'Missing patch file: {PATCH_PATH}\n'
                'Pass --patch-url <GitHub Release URL> to download it.'
            )
        print(f'Downloading {PATCH_PATH.name} from {patch_url} ...')
        _download_file(patch_url, PATCH_PATH, PATCH_SHA256)

    actual = _sha256(PATCH_PATH)
    if actual != PATCH_SHA256:
        raise ValueError(f'SHA-256 mismatch for {PATCH_PATH.name}: got {actual}, expected {PATCH_SHA256}')
    print(f'Verified {PATCH_PATH.name}')

    if TUNED_CKPT.exists() and not force:
        print(f'[Skip] {TUNED_CKPT} already exists (use --force-patch to rebuild).')
        return

    patch_script = PROJECT_ROOT / 'scripts' / 'wilor_patch.py'
    subprocess.run(
        [
            sys.executable, str(patch_script), 'apply',
            '--base', str(ROOT / 'wilor_final.ckpt'),
            '--patch', str(PATCH_PATH),
            '--out', str(TUNED_CKPT),
        ],
        check=True,
    )


def setup(apply_patch: bool = False, patch_url: str | None = None, force_patch: bool = False, verify_only: bool = False) -> None:
    if verify_only:
        verify_all()
        return

    ROOT.mkdir(exist_ok=True, parents=True)
    if not (ROOT / 'src').exists():
        subprocess.run(['git', 'clone', 'https://github.com/warmshao/WiLoR-mini.git', str(ROOT / 'src')], check=True)
        subprocess.run(['git', '-C', str(ROOT / 'src'), 'checkout', REV], check=True)
    sha = subprocess.check_output(['git', '-C', str(ROOT / 'src'), 'rev-parse', 'HEAD'], text=True).strip()
    if sha != REV:
        raise ValueError('Unexpected WiLoR-mini revision')

    for name, digest in FILES.items():
        target = ROOT / name
        if not target.exists():
            _download_file(
                'https://huggingface.co/warmshao/WiLoR-mini/resolve/main/pretrained_models/' + name,
                target,
                digest,
            )
        elif _sha256(target) != digest:
            raise ValueError(name)
        print('Verified', name)

    if apply_patch:
        apply_exp_a_patch(patch_url=patch_url, force=force_patch)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Setup pinned WiLoR-mini code, verify weights, and optionally apply Exp-A patch.')
    ap.add_argument('--apply-patch', action='store_true', help='Verify and apply weights/wilor_exp_a_patch.pt to restore weights/wilor_exp_a.ckpt')
    ap.add_argument('--patch-url', type=str, default=None, help='Optional URL (e.g. GitHub Releases) to download wilor_exp_a_patch.pt if missing')
    ap.add_argument('--force-patch', action='store_true', help='Rebuild weights/wilor_exp_a.ckpt even if it already exists')
    ap.add_argument('--verify-only', action='store_true', help='Verify existing code revision and weight SHA-256 without downloading')
    args = ap.parse_args()
    setup(
        apply_patch=args.apply_patch,
        patch_url=args.patch_url,
        force_patch=args.force_patch,
        verify_only=args.verify_only,
    )
