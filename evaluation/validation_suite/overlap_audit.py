#!/usr/bin/env python3
"""Inventory current training/test files and screen exact/near duplicates.

No images are removed or moved. A pHash candidate is not proof of leakage,
and no pHash matches is not proof of training/test independence.
"""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.fftpack import dct

from validation_core import (atomic_json, write_csv, image_paths, read_rgb,
                             pixel_digest, sha256, dataset_root, utc_now, ensure_space)


def phash(rgb):
    """64-bit median-thresholded 8x8 low-frequency DCT of a 32x32 gray image.

    Standard pHash construction; DC is retained in the median, matching the
    ImageHash phash convention. This implementation uses no ImageHash package.
    """
    gray = Image.fromarray(rgb).convert('L').resize((32, 32), Image.Resampling.LANCZOS)
    transformed = dct(dct(np.asarray(gray, dtype=np.float64), axis=0), axis=1)[:8, :8]
    flags = transformed > np.median(transformed)
    return int.from_bytes(np.packbits(flags.ravel()).tobytes(), 'big')


def orientations(rgb):
    for k in range(4):
        rotated = np.rot90(rgb, k)
        yield 'rotate_' + str(90*k), rotated
        yield 'rotate_' + str(90*k) + '_mirror', np.fliplr(rotated)


def fingerprint(path, root, dataset, decoder, add_orientations=False):
    file_hash = sha256(path)
    rgb = read_rgb(path, decoder)
    if sha256(path) != file_hash:
        raise ValueError('Source changed during fingerprinting: '+str(path))
    record = {
        'dataset': dataset, 'relative_path': str(path.relative_to(root)),
        'path': str(path.absolute()), 'resolved_path': str(path.resolve()),
        'file_sha256': file_hash, 'pixel_sha256': pixel_digest(rgb),
        'width': rgb.shape[1], 'height': rgb.shape[0],
        'phash_hex': f'{phash(rgb):016x}',
    }
    if add_orientations:
        record['phash_orientations'] = {name: f'{phash(value):016x}'
                                        for name, value in orientations(rgb)}
    return record


def compare(training, tests, threshold=8):
    exact, candidates = [], []
    pixel_map, byte_map = defaultdict(list), defaultdict(list)
    for row in training:
        pixel_map[row['pixel_sha256']].append(row)
        byte_map[row['file_sha256']].append(row)
    for test in tests:
        exact_paths = set()
        for train in pixel_map.get(test['pixel_sha256'], []):
            exact_paths.add(train['path'])
            exact.append({'dataset': test['dataset'], 'test_path': test['path'],
                          'train_path': train['path'], 'kind': 'exact_decoded_pixels',
                          'same_file_bytes': train['file_sha256'] == test['file_sha256']})
        for train in byte_map.get(test['file_sha256'], []):
            if train['path'] not in exact_paths:
                exact.append({'dataset': test['dataset'], 'test_path': test['path'],
                              'train_path': train['path'], 'kind': 'exact_file_bytes',
                              'same_file_bytes': True})
        hashes = test.get('phash_orientations', {'identity': test['phash_hex']})
        for train in training:
            value = int(train['phash_hex'], 16)
            distance, orientation = min(((value ^ int(h, 16)).bit_count(), name)
                                        for name, h in hashes.items())
            if distance <= threshold:
                candidates.append({'dataset': test['dataset'], 'test_path': test['path'],
                                   'train_path': train['path'], 'hamming_distance': distance,
                                   'test_orientation': orientation,
                                   'exact_pixels': train['pixel_sha256'] == test['pixel_sha256']})
    return exact, sorted(candidates, key=lambda r: (r['dataset'], r['test_path'], r['hamming_distance'], r['train_path']))


def main():
    root = Path.home()/'jpeg_artifact'
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-root', type=Path, default=root/'pro/data/train_extended')
    ap.add_argument('--data-root', type=Path, default=root/'data/val_datasets')
    ap.add_argument('--benches', default='LIVE1,BSDS500,Urban100')
    ap.add_argument('--include-kodak', action='store_true')
    ap.add_argument('--phash-threshold', type=int, default=8)
    ap.add_argument('--decoder', choices=['opencv', 'pillow'], default='opencv')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    for key in ('train_root','data_root','out'):
        setattr(args,key,getattr(args,key).expanduser().absolute())
    if not 0 <= args.phash_threshold <= 64:
        ap.error('pHash threshold must be between 0 and 64')
    args.out.mkdir(parents=True, exist_ok=False)
    ensure_space(args.out,64)
    report = {'created_utc': utc_now(), 'complete': False,
              'train_root': str(args.train_root.absolute()), 'decoder': args.decoder,
              'phash_bits': 64, 'phash_threshold': args.phash_threshold,
              'test_orientations': 'all eight right-angle rotations/reflections',
              'limitations': ['pHash candidates require inspection.',
                             'No pHash matches does not prove independence.',
                             'Cropped/resized training derivatives may escape this screening.',
                             'A current inventory does not establish historical checkpoint training contents.']}
    training, tests, errors, excluded = [], [], [], []
    try:
        train_files, skip = image_paths(args.train_root)
        excluded.extend(skip)
        if not train_files:
            raise ValueError('No valid training-image paths were found')
        for i, path in enumerate(train_files, 1):
            try:
                training.append(fingerprint(path, args.train_root, 'TRAIN', args.decoder))
            except Exception as exc:
                errors.append({'path': str(path), 'error': str(exc)})
            if i % 100 == 0 or i == len(train_files):
                print(f'Training: {i}/{len(train_files)}', flush=True)
        names = [n.strip() for n in args.benches.split(',') if n.strip()]
        if args.include_kodak and 'Kodak24' not in names:
            names.append('Kodak24')
        counts = {}
        for name in names:
            folder, expected = dataset_root(args.data_root, name)
            files, skip = image_paths(folder)
            excluded.extend(skip)
            count = 0
            for path in files:
                try:
                    tests.append(fingerprint(path, folder, name, args.decoder, True))
                    count += 1
                except Exception as exc:
                    errors.append({'path': str(path), 'error': str(exc)})
            counts[name] = {'expected': expected, 'decoded': count, 'paths': len(files),
                            'role': 'validation' if name=='Kodak24' else 'test'}
            print(f'{name}: {count}/{expected}', flush=True)
        report.update(train_logical_paths=len(train_files), train_decoded=len(training),
                      train_unique_pixel_images=len({r['pixel_sha256'] for r in training}),
                      test_counts=counts)
        exact, candidates = compare(training, tests, args.phash_threshold)
        write_csv(args.out/'exact_matches.csv', exact,
                  ['dataset', 'test_path', 'train_path', 'kind', 'same_file_bytes'])
        write_csv(args.out/'perceptual_candidates.csv', candidates,
                  ['dataset', 'test_path', 'train_path', 'hamming_distance', 'test_orientation', 'exact_pixels'])
        complete = bool(training) and not errors and all(v['decoded'] == v['expected'] for v in counts.values())
        report.update(complete=complete, exact_matches=len(exact), perceptual_candidates=len(candidates),
                      outcome=('incomplete' if not complete else
                               'exact_overlap_detected' if exact else
                               'perceptual_candidates_need_review' if candidates else
                               'no_matches_detected_not_proof_of_independence'))
        atomic_json(args.out/'fingerprints.json', {'training': training, 'tests': tests})
    except Exception as exc:
        report['failure'] = str(exc)
        report['outcome'] = 'incomplete'
    write_csv(args.out/'decode_errors.csv', errors, ['path', 'error'])
    write_csv(args.out/'excluded_paths.csv', excluded, ['path', 'reason'])
    atomic_json(args.out/'report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if not report['complete']:
        raise SystemExit(2)
    if report.get('exact_matches'):
        raise SystemExit(3)


if __name__ == '__main__':
    main()
