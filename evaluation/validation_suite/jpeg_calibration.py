#!/usr/bin/env python3
"""Create shared JPEG bitstreams and score their decoded RGB observations.

Uses the existing metric functions and saved PSNR-B implementation. A mismatch
with published JPEG rows is reported; the script never chooses another metric
or changes the codec to force a match.
"""
import argparse
import csv
import json
import platform
import re
from pathlib import Path
import time

import numpy as np
from PIL import Image, JpegImagePlugin

from validation_core import (atomic_json, write_csv, sha256, pixel_digest,
    image_paths, read_rgb, score_images, mean_scores, ensure_space, dataset_root, utc_now, read_csv)


def prepare_record(source, image_id, jpeg_path, qf):
    import cv2
    source_hash = sha256(source)
    original = read_rgb(source)
    height, width = original.shape[:2]
    padded = np.pad(original, ((0, (-height) % 16), (0, (-width) % 16), (0, 0)), mode='edge')
    jpeg_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(jpeg_path), cv2.cvtColor(padded, cv2.COLOR_RGB2BGR),
                       [int(cv2.IMWRITE_JPEG_QUALITY), int(qf)]):
        raise OSError('JPEG encoding failed: ' + str(jpeg_path))
    with Image.open(jpeg_path) as image:
        sampling = JpegImagePlugin.get_sampling(image)
        encoded_size = image.size
        tables = image.quantization
    if sampling != 2:
        raise ValueError(f'Expected the original 4:2:0 protocol, got sampling code {sampling}')
    decoded = read_rgb(jpeg_path)
    if decoded.shape != padded.shape or encoded_size != (padded.shape[1], padded.shape[0]):
        raise ValueError('Encoded/decoded dimensions disagree')
    if sha256(source) != source_hash:
        raise RuntimeError('Reference changed during encoding: ' + str(source))
    restored = np.ascontiguousarray(decoded[:height, :width])
    record = {
        'name': image_id, 'source': str(source.absolute()), 'source_sha256': source_hash,
        'reference_pixel_sha256': pixel_digest(original),
        'height': height, 'width': width,
        'jpeg_height': decoded.shape[0], 'jpeg_width': decoded.shape[1],
        'jpeg_path': str(jpeg_path.absolute()), 'jpeg_sha256': sha256(jpeg_path),
        'jpeg_bytes': jpeg_path.stat().st_size, 'sampling': '4:2:0',
        'quantization_tables': {str(k): v for k, v in tables.items()},
    }
    scores = score_images(original, restored)
    return record, scores


def main():
    import cv2
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data-root', type=Path, default=Path.home()/'jpeg_artifact/data/val_datasets')
    ap.add_argument('--benches', default='LIVE1,BSDS500,Urban100')
    ap.add_argument('--qfs', default='10,20,30,40')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--min-free-mib', type=int, default=256)
    args = ap.parse_args()
    args.data_root=args.data_root.expanduser().absolute()
    args.out = args.out.expanduser().absolute()
    if args.out.exists() and not args.resume:
        raise FileExistsError('Output exists; use --resume for this same calibration')
    args.out.mkdir(parents=True, exist_ok=True)
    ensure_space(args.out, args.min_free_mib)
    qfs = [int(x) for x in args.qfs.split(',')]
    if not qfs or len(qfs) != len(set(qfs)) or any(not 1 <= q <= 100 for q in qfs):
        ap.error('QFs must be distinct values in 1..100')
    names = [n.strip() for n in args.benches.split(',') if n.strip()]
    protocol = {
        'reference_decoder': 'OpenCV IMREAD_COLOR converted BGR to RGB',
        'jpeg_encoder': 'OpenCV imwrite with quality only, same as original dataset',
        'padding': 'right/bottom edge replication to multiple of 16 BEFORE encoding',
        'sampling': 'verified 4:2:0 for every saved JPEG',
        'scored_extent': 'original full image; no border crop for PSNR',
        'PSNR_RGB': 'uint8 RGB MSE pooled before log; original evaluator uses 99 if MSE=0',
        'PSNR_Y': 'full-range 0.299R+0.587G+0.114B',
        'SSIM_RGB': 'valid 11x11 Gaussian sigma 1.5; mean over RGB channels',
        'PSNR_B_LOCAL': 'exact frozen implementation; RGB MSE plus rounded limited-Y BEF; fractional count normalization',
        'metric_source_sha256': sha256(Path(__file__).parent/'frozen/benchmark_metrics.py'),
        'psnrb_source_sha256': sha256(Path(__file__).parent/'frozen/psnrb_local.py'),
    }
    import hashlib
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    manifest = {'schema': 1, 'created_utc': utc_now(), 'complete': False,
                'protocol_id': protocol_id, 'protocol': protocol,
                'request': {'datasets': names, 'qfs': qfs, 'data_root': str(args.data_root.expanduser().absolute())},
                'environment': {'python': platform.python_version(), 'opencv': cv2.__version__,
                                'numpy': np.__version__,
                                'opencv_build_sha256': hashlib.sha256(cv2.getBuildInformation().encode()).hexdigest()}, 'groups': []}
    completed = {}
    all_rows, summaries = [], []
    saved_path = args.out/'manifest.json'
    if args.resume and saved_path.is_file():
        old = json.loads(saved_path.read_text())
        if any(old[k] != manifest[k] for k in ['request','protocol_id','environment']):
            raise ValueError('Requested calibration, metric code or environment changed; use a fresh directory')
        completed = {(g['dataset'],g['qf']):g for g in old['groups'] if g.get('complete')}
        all_rows = read_csv(args.out/'jpeg_per_image.csv') if completed else []
        manifest = old
        manifest['complete'] = False
    (args.out/'opencv_build_information.txt').write_text(cv2.getBuildInformation())
    atomic_json(args.out/'manifest.json', manifest)
    for name in names:
        folder, expected = dataset_root(args.data_root, name)
        files, excluded = image_paths(folder)
        if len(files) != expected:
            raise ValueError(f'{name}: expected {expected} images, found {len(files)}. '
                             'Do not publish a partial split under the full dataset name.')
        for qf in qfs:
            if (name,qf) in completed:
                group = completed[name,qf]
                subset = [r for r in all_rows if r['dataset']==name and int(r['qf'])==qf]
                if len(subset)!=expected or {r['image'] for r in subset}!={r['name'] for r in group['images']}:
                    raise ValueError('Saved calibration scores are incomplete')
                if {str(p.absolute()) for p in files}!={r['source'] for r in group['images']}:
                    raise ValueError('Dataset file inventory changed since calibration')
                for item in group['images']:
                    if sha256(item['source'])!=item['source_sha256'] or sha256(item['jpeg_path'])!=item['jpeg_sha256']:
                        raise ValueError('Saved calibration input or reference changed')
                summaries.append(dict(dataset=name,qf=qf,**mean_scores(subset)))
                print('Verified existing calibration group:',name,qf,flush=True)
                continue
            started = time.perf_counter()
            group = {'dataset': name, 'qf': qf, 'expected_count': expected,
                     'source_root': str(folder.absolute()), 'excluded_paths': excluded,
                     'complete': False, 'images': []}
            group_rows = []
            for i, path in enumerate(files, 1):
                ensure_space(args.out, args.min_free_mib)
                stem = re.sub(r'[^a-zA-Z0-9_.-]', '_', path.stem)
                image_id = f'{i:04d}_{stem}'
                jpeg = args.out/'shared_jpeg'/name/f'QF{qf}'/(image_id+'.jpg')
                item, scores = prepare_record(path, image_id, jpeg, qf)
                item['source_relative_path'] = str(path.relative_to(folder))
                group['images'].append(item)
                row = dict(dataset=name, qf=qf, image=image_id, method='JPEG',
                           input_sha256=item['jpeg_sha256'],
                           reference_sha256=item['reference_pixel_sha256'],
                           protocol_id=protocol_id, **scores)
                all_rows.append(row); group_rows.append(row)
                print(f'{name} QF{qf} [{i}/{expected}] RGB={scores["psnr_rgb"]:.6f} '
                      f'SSIM={scores["ssim_rgb"]:.6f} PSNR-B-local={scores["psnr_b_local"]:.6f}', flush=True)
            group['complete'] = True
            group['seconds'] = time.perf_counter()-started
            manifest['groups'].append(group)
            summary = dict(dataset=name, qf=qf, **mean_scores(group_rows))
            summaries.append(summary)
            atomic_json(args.out/'manifest.json', manifest)
            write_csv(args.out/'jpeg_per_image.csv', all_rows)
            write_csv(args.out/'jpeg_summary.csv', summaries)
    published = {(r['dataset'], int(r['qf'])): r for r in read_csv(
        Path(__file__).parent/'published_jpeg_rows.csv')}
    comparison = []
    for row in summaries:
        pub = published.get((row['dataset'], row['qf']))
        if not pub:
            continue
        comparison.append(dict(dataset=row['dataset'], qf=row['qf'],
            local_psnr_rgb=row['psnr_rgb'], published_psnr=float(pub['PSNR']),
            delta_psnr=row['psnr_rgb']-float(pub['PSNR']),
            local_ssim=row['ssim_rgb'], published_ssim=float(pub['SSIM']),
            delta_ssim=row['ssim_rgb']-float(pub['SSIM']),
            local_psnrb=row['psnr_b_local'], published_psnrb=float(pub['PSNR_B']),
            delta_psnrb=row['psnr_b_local']-float(pub['PSNR_B'])))
    write_csv(args.out/'jpeg_vs_published.csv', comparison)
    manifest['complete'] = True
    manifest['calibration_interpretation'] = (
        'Differences are diagnostics. They do not justify selecting another metric to match published values. '
        'Even agreement is not proof of identical baseline evaluation protocols.')
    atomic_json(args.out/'manifest.json', manifest)
    print('COMPLETE:', args.out/'manifest.json', flush=True)


if __name__ == '__main__':
    main()
