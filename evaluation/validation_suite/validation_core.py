"""Shared integrity, image, and score utilities for the QAMR validation suite."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone

import numpy as np
from PIL import Image

PATTERNS = {'.png', '.jpg', '.jpeg', '.bmp', '.PNG', '.JPG'}
DATASETS = {
    'LIVE1': ('LIVE1', 29),
    'BSDS500': ('BSDS500_testsets/testsets/BSDS500_color', 200),
    'Urban100': ('Urban100', 100),
    'Kodak24': ('Kodak24', 24),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(pending, path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else [])
    pending = path.with_name(path.name + '.pending')
    with pending.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(pending, path)


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def image_paths(root):
    """Match the source loader's six extensions, including file/dir symlinks.

    Track ancestor directory inodes to stop cycles without silently removing
    duplicate logical image paths or different aliases of the same directory.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError('Image directory not found: ' + str(root))
    files, excluded = [], []
    stack = [(root, frozenset())]
    while stack:
        folder, ancestors = stack.pop()
        stat = folder.stat()
        inode = (stat.st_dev, stat.st_ino)
        if inode in ancestors:
            excluded.append({'path': str(folder), 'reason': 'directory_symlink_cycle'})
            continue
        ancestry = ancestors | {inode}
        for entry in sorted(folder.iterdir()):
            if entry.name.startswith('.'):
                continue
            if entry.is_symlink() and not entry.exists():
                excluded.append({'path': str(entry), 'reason': 'broken_symlink'})
            elif entry.is_dir():
                stack.append((entry, ancestry))
            elif entry.is_file() and entry.suffix in PATTERNS:
                files.append(entry)
    return sorted(files), excluded


def read_rgb(path, decoder='opencv'):
    if decoder == 'opencv':
        import cv2
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('OpenCV cannot decode ' + str(path))
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if decoder == 'pillow':
        with Image.open(path) as image:
            return np.asarray(image.convert('RGB')).copy()
    raise ValueError('Unknown decoder: ' + decoder)


def pixel_digest(rgb):
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    h = hashlib.sha256()
    h.update(np.asarray(rgb.shape, dtype=np.int64).tobytes())
    h.update(rgb.tobytes())
    return h.hexdigest()


def ensure_space(directory, min_free_mib=256):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free / 1024**2
    if free < min_free_mib:
        raise OSError(f'Only {free:.1f} MiB free at {directory}; '
                      f'this operation requires a {min_free_mib} MiB reserve.')
    return free


def score_images(reference, restored):
    """Use the exact existing RGB/Y PSNR, RGB SSIM and local PSNR-B formulas."""
    from frozen.benchmark_metrics import psnr, ycbcr, ssim
    from frozen.psnrb_local import calculate_psnrb
    if reference.shape != restored.shape:
        raise ValueError(f'Shape mismatch {reference.shape} versus {restored.shape}')
    if reference.dtype != np.uint8 or restored.dtype != np.uint8:
        raise TypeError('Metrics require uint8 RGB images')
    if reference.ndim != 3 or reference.shape[2] != 3 or min(reference.shape[:2]) < 11:
        raise ValueError('Expected RGB image at least 11x11')
    return {
        'psnr_rgb': float(psnr(reference, restored)),
        'psnr_y': float(psnr(ycbcr(reference)[0], ycbcr(restored)[0])),
        'ssim_rgb': float(ssim(reference, restored)),
        'psnr_b_local': float(calculate_psnrb(reference, restored)),
    }


def mean_scores(rows, fields=('psnr_rgb', 'psnr_y', 'ssim_rgb', 'psnr_b_local')):
    if not rows:
        raise ValueError('Cannot summarize an empty group')
    result = {'n_images': len(rows)}
    for name in fields:
        values = [float(row[name]) for row in rows]
        if not all(math.isfinite(v) for v in values):
            raise ValueError(f'Nonfinite {name}; inspect per-image CSV before aggregating')
        result[name] = math.fsum(values) / len(values)
    return result


def dataset_root(data_root, name):
    if name not in DATASETS:
        raise ValueError('Unknown benchmark ' + name)
    relative, expected = DATASETS[name]
    return Path(data_root)/relative, expected
