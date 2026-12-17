#!/usr/bin/env python3
"""Run known working FBCNN/JDEC/EARN/QAMR adapters on frozen shared JPEGs.

Each model runs in an isolated process. This prevents the unrelated baseline
repositories' `models` packages from shadowing one another. No weights are
downloaded, no image is resized, and no failed image is silently omitted.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from validation_core import (atomic_json, write_csv, sha256, pixel_digest,
                             read_rgb, score_images, mean_scores, ensure_space, utc_now, read_csv)

METHODS = ('FBCNN', 'JDEC', 'EARN', 'QAMR')


def worker(args):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('These validated adapters require CUDA in jpeg_restoration.')
    from frozen.proven_visual_adapter import run_worker
    run = argparse.Namespace(worker=args.worker, pro=args.pro, baselines=args.baselines,
                             ckpt=args.checkpoint, out=args.worker_out)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    run_worker(run)
    torch.cuda.synchronize()
    atomic_json(args.worker_out/(args.worker+'_runtime.json'), {
        'method': args.worker, 'seconds_including_load_decode_and_export': time.perf_counter()-start,
        'peak_allocated_mib': torch.cuda.max_memory_allocated()/1024**2,
        'peak_reserved_mib': torch.cuda.max_memory_reserved()/1024**2,
        'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__),
        'precision': 'float32, no AMP',
        'note': 'This is a complete adapter-run measurement, not isolated forward latency.'})


def attach_input(source, destination, expected_hash):
    if sha256(source) != expected_hash:
        raise ValueError('Shared JPEG hash changed: ' + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != expected_hash:
            raise ValueError('Conflicting existing shared input: ' + str(destination))
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)
    if sha256(destination) != expected_hash:
        raise ValueError('Shared-input transfer failed integrity check')


def main():
    root = Path.home()/'jpeg_artifact'
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--project', '--pro', dest='pro', type=Path, default=root/'pro')
    ap.add_argument('--baselines', type=Path, default=root/'baselines')
    ap.add_argument('--checkpoint', type=Path, default=root/'project/checkpoints/v12_etaexp_qc01_20261015_best.pth')
    ap.add_argument('--benches', default='LIVE1')
    ap.add_argument('--qfs', default='10')
    ap.add_argument('--methods', default='FBCNN,JDEC,QAMR')
    ap.add_argument('--out', type=Path)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--min-free-mib', type=int, default=256)
    ap.add_argument('--worker', choices=METHODS, help=argparse.SUPPRESS)
    ap.add_argument('--worker-out', type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    for key in ('pro','baselines','checkpoint','worker_out','manifest','out'):
        value = getattr(args,key)
        if value is not None:
            setattr(args,key,value.expanduser().absolute())
    if args.worker:
        if not args.worker_out:
            ap.error('Missing worker output directory')
        worker(args)
        return
    if args.manifest is None or args.out is None:
        ap.error('--manifest and --out are required')
    source = json.loads(args.manifest.read_text())
    if not source.get('complete'):
        raise ValueError('Calibration manifest is incomplete. Finish calibration first.')
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    if len(methods) != len(set(methods)) or any(m not in METHODS for m in methods):
        ap.error('Methods must be distinct values from ' + ','.join(METHODS))
    benches, qfs = set(args.benches.split(',')), set(map(int,args.qfs.split(',')))
    groups = [g for g in source['groups'] if g['dataset'] in benches and g['qf'] in qfs]
    expected_groups = {(d,q) for d in benches for q in qfs}
    if {(g['dataset'],g['qf']) for g in groups} != expected_groups:
        raise ValueError('Requested dataset/QF groups are missing from the shared manifest')
    required = {
        'QAMR': [args.checkpoint, args.pro/'model_qamr_v12.py', args.pro/'cubic_bspline_kan.py',
                 args.pro/'dataset_bitstream_libjpeg.py', args.pro/'benchmark_qamr_recheck.py'],
        'FBCNN': [args.baselines/'FBCNN/model_zoo/fbcnn_color.pth',
                  args.baselines/'FBCNN/models/network_fbcnn.py'],
        'JDEC': [args.baselines/'JDEC/jdec.pth', args.baselines/'JDEC/models/JDEC.py',
                 args.baselines/'JDEC/models/swinirv2.py', args.baselines/'JDEC/infer_jdec_qf10.py'],
        'EARN': [args.baselines/'EARN/model_RGB.pth', args.baselines/'EARN/Network.py'],
    }
    sources = {}
    for method in methods:
        for path in required[method]:
            if not path.is_file():
                raise FileNotFoundError(f'{method} dependency missing: {path}')
            sources[str(path)] = sha256(path)
    config = {'manifest_sha256': sha256(args.manifest), 'protocol_id': source['protocol_id'],
              'benches': sorted(benches), 'qfs': sorted(qfs), 'methods': methods,
              'model_and_adapter_sources': sources,
              'suite_adapter_sha256': sha256(Path(__file__).parent/'frozen/proven_visual_adapter.py')}
    state_path = args.out/'run_state.json'
    if args.out.exists() and not args.resume:
        raise FileExistsError('Output exists; use --resume only for this same experiment')
    args.out.mkdir(parents=True, exist_ok=True)
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text())
        if state['config'] != config:
            raise ValueError('Resume configuration, checkpoint, code or inputs changed; use a new output directory')
    else:
        state = {'created_utc': utc_now(), 'complete': False, 'config': config, 'completed_jobs': []}
    all_rows = []
    csv_path = args.out/'paired_scores.csv'
    if args.resume and csv_path.is_file():
        all_rows = read_csv(csv_path)
        if state.get('complete') and state.get('scores_sha256') and sha256(csv_path)!=state['scores_sha256']:
            raise ValueError('Completed score file changed since finalization')
        committed=set(state['completed_jobs'])
        all_rows=[r for r in all_rows if f"{r['dataset']}/QF{int(r['qf'])}/{r['method']}" in committed]
    atomic_json(state_path,state)
    for group in groups:
        if not group['complete'] or len(group['images']) != group['expected_count']:
            raise ValueError('Partial shared-input group encountered')
        folder = args.out/group['dataset']/('QF'+str(group['qf']))
        folder.mkdir(parents=True, exist_ok=True)
        local = {'qf': group['qf'], 'sample_scope': 'full benchmark split',
                 'dataset': group['dataset'], 'images': group['images']}
        atomic_json(folder/'manifest.json',local)
        for image in group['images']:
            attach_input(Path(image['jpeg_path']),folder/'input_jpeg'/(image['name']+'.jpg'),image['jpeg_sha256'])
        for method in ['JPEG', *methods]:
            job = f"{group['dataset']}/QF{group['qf']}/{method}"
            if job in state['completed_jobs']:
                rows=[r for r in all_rows if r['dataset']==group['dataset'] and int(r['qf'])==group['qf'] and r['method']==method]
                if len(rows)!=len(group['images']) or {r['image'] for r in rows} != {r['name'] for r in group['images']}:
                    raise ValueError('Completed job has incomplete score records: '+job)
                print('Verified existing scores:',job,flush=True)
                continue
            ensure_space(args.out,args.min_free_mib)
            if method != 'JPEG':
                for path in required[method]:
                    if sha256(path)!=sources[str(path)]:
                        raise ValueError('Model or code changed during the experiment: '+str(path))
                (folder/method).mkdir(exist_ok=True)
                command=[sys.executable,'-u',str(Path(__file__).absolute()),'--worker',method,
                         '--worker-out',str(folder),'--project',str(args.pro),
                         '--baselines',str(args.baselines),'--checkpoint',str(args.checkpoint)]
                print('Running',job,flush=True)
                with (folder/(method+'.log')).open('w') as log:
                    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1) as child:
                        for line in child.stdout:
                            print(line,end='',flush=True);log.write(line);log.flush()
                        status=child.wait()
                if status:
                    state['failed_job']=job;atomic_json(state_path,state)
                    raise RuntimeError(f'{job} failed; inspect {folder/(method+".log")}. '
                                       'No image will be silently skipped or resized.')
                for path in required[method]:
                    if sha256(path)!=sources[str(path)]:
                        raise ValueError('Model or code changed during the experiment: '+str(path))
            rows=[]
            for image in group['images']:
                if sha256(image['jpeg_path'])!=image['jpeg_sha256']:
                    raise ValueError('Shared JPEG changed during scoring')
                if sha256(image['source']) != image['source_sha256']:
                    raise ValueError('Reference file changed: '+image['source'])
                reference=read_rgb(image['source'])
                if pixel_digest(reference) != image['reference_pixel_sha256']:
                    raise ValueError('Decoded reference differs from calibration; check OpenCV environment')
                if method=='JPEG':
                    restored=read_rgb(image['jpeg_path'])[:image['height'],:image['width']]
                else:
                    restored=read_rgb(folder/method/(image['name']+'.png'))
                row=dict(dataset=group['dataset'],qf=group['qf'],image=image['name'],method=method,
                         input_sha256=image['jpeg_sha256'],reference_sha256=image['reference_pixel_sha256'],
                         protocol_id=source['protocol_id'],**score_images(reference,restored))
                rows.append(row)
            all_rows.extend(rows)
            write_csv(csv_path,all_rows)
            state['completed_jobs'].append(job)
            state.pop('failed_job',None);atomic_json(state_path,state)
            print(job,mean_scores(rows),flush=True)
    summaries=[]
    for group in groups:
        for method in ['JPEG',*methods]:
            subset=[r for r in all_rows if r['dataset']==group['dataset'] and int(r['qf'])==group['qf'] and r['method']==method]
            summaries.append(dict(dataset=group['dataset'],qf=group['qf'],method=method,**mean_scores(subset)))
    write_csv(args.out/'summary.csv',summaries)
    state['complete']=True;state['scores_sha256']=sha256(csv_path);atomic_json(state_path,state)
    print('COMPLETE:',csv_path,flush=True)


if __name__=='__main__':
    main()
