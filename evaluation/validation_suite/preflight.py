#!/usr/bin/env python3
"""Check known workstation paths and available runtime without running models."""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys
from validation_core import DATASETS, atomic_json, utc_now


def main():
    root = Path.home()/'jpeg_artifact'
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project', type=Path, default=root/'pro')
    ap.add_argument('--data-root', type=Path, default=root/'data/val_datasets')
    ap.add_argument('--train-root', type=Path, default=root/'pro/data/train_extended')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {'created_utc': utc_now(), 'python': sys.executable,
              'train_root': str(args.train_root), 'train_root_exists': args.train_root.is_dir(),
              'data_roots': {}, 'packages': {},
              'free_mib': shutil.disk_usage(args.out).free/1024**2}
    for name, (relative, count) in DATASETS.items():
        path = args.data_root/relative
        report['data_roots'][name] = {'path': str(path), 'exists': path.is_dir(), 'expected': count}
    for name in ['numpy', 'PIL', 'scipy', 'cv2', 'torch', 'jpegio']:
        try:
            module = importlib.import_module(name)
            entry = {'available': True, 'version': str(getattr(module, '__version__', 'not_exposed'))}
            if name == 'torch':
                entry['cuda'] = module.cuda.is_available()
                entry['gpu'] = module.cuda.get_device_name(0) if entry['cuda'] else None
            report['packages'][name] = entry
        except Exception as exc:
            report['packages'][name] = {'available': False, 'error': str(exc)}
    paths = {
        'qamr_checkpoint': root/'project/checkpoints/v12_etaexp_qc01_20261015_best.pth',
        'fbcnn_checkpoint': root/'baselines/FBCNN/model_zoo/fbcnn_color.pth',
        'jdec_checkpoint': root/'baselines/JDEC/jdec.pth',
        'jdec_local_adapter': root/'baselines/JDEC/infer_jdec_qf10.py',
        'qamr_evaluator': args.project/'benchmark_qamr_recheck.py',
    }
    report['model_paths'] = {k: {'path': str(p), 'exists': p.is_file()} for k,p in paths.items()}
    report['cpu_checks_ready'] = all(report['packages'][n]['available'] for n in ['numpy','PIL','scipy','cv2'])
    report['training_space_warning'] = report['free_mib'] < 4096
    atomic_json(args.out/'preflight.json', report)
    print(json.dumps(report, indent=2))
    if not report['cpu_checks_ready']:
        raise SystemExit('CPU checks need NumPy, Pillow, SciPy and OpenCV in jpeg_restoration.')
    if report['free_mib']<256:
        raise SystemExit('Less than 256 MiB is free. Choose a real writable output drive or free space before collecting experiment files.')


if __name__ == '__main__':
    main()
