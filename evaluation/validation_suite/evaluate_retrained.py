#!/usr/bin/env python3
"""Evaluate completed retrained variants on the same saved JPEG bitstreams."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from validation_core import (read_rgb, score_images, mean_scores, sha256,
                             pixel_digest, write_csv, atomic_json, utc_now)
from retrain_ablation import configure_variant
from paired_analysis import paired_differences, interval


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--experiment',type=Path,required=True)
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--benches',default='LIVE1')
    ap.add_argument('--qfs',default='10')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    manifest=json.loads(args.manifest.read_text())
    if not manifest.get('complete'):raise ValueError('Shared JPEG preparation is incomplete')
    jobs=json.loads((args.experiment/'jobs.json').read_text())
    if not jobs or any(j['state']!='complete' for j in jobs):
        raise ValueError('Every requested training job must finish before reporting the experiment')
    wanted={(d,int(q)) for d in args.benches.split(',') for q in args.qfs.split(',')}
    groups=[g for g in manifest['groups'] if (g['dataset'],g['qf']) in wanted]
    if {(g['dataset'],g['qf']) for g in groups}!=wanted:raise ValueError('Missing shared JPEG groups')
    args.out.mkdir(parents=True,exist_ok=False)
    import torch
    if not torch.cuda.is_available():raise RuntimeError('CUDA is required for these trained models')
    frozen=Path(__file__).parent/'frozen';sys.path.insert(0,str(frozen))
    import model_qamr_v12 as architecture
    from benchmark_qamr_recheck import tiled_forward
    from dataset_bitstream_libjpeg import read_jpeg_bitstream
    device=torch.device('cuda');rows=[];summaries=[]
    sources={p.name:sha256(p) for p in frozen.glob('*.py')}
    for job in jobs:
        checkpoint_path=Path(job['best_checkpoint'])
        checkpoint_hash=sha256(checkpoint_path)
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        metadata=checkpoint['experiment'];variant=checkpoint['variant'];seed=checkpoint['seed']
        if metadata['config']['training_and_variant_source_sha256']!=sha256(Path(__file__).parent/'retrain_ablation.py'):
            raise ValueError('Training/variant source changed after training')
        if metadata['config']['source_sha256']!=sources:
            raise ValueError('Training/evaluation frozen source differs')
        if variant!=job['variant'] or seed!=job['seed']:raise ValueError('Checkpoint/job identity mismatch')
        model=configure_variant(architecture.QAMRNetBitstreamV11(checkpoint['base_dim']),variant,seed)
        model.load_state_dict(checkpoint['model'],strict=True)
        model=model.to(device).eval();method=variant+'_seed'+str(seed)
        with torch.no_grad():
            for group in groups:
                if not group['complete'] or len(group['images'])!=group['expected_count']:
                    raise ValueError('Partial evaluation split')
                subset=[]
                for item in group['images']:
                    if sha256(item['jpeg_path'])!=item['jpeg_sha256'] or sha256(item['source'])!=item['source_sha256']:
                        raise ValueError('Shared input/reference changed')
                    rgb=read_rgb(item['jpeg_path']);gt=read_rgb(item['source'])
                    if pixel_digest(gt)!=item['reference_pixel_sha256']:
                        raise ValueError('Decoded reference changed')
                    x=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0).to(device)/255
                    ql,qc,yq,cq=read_jpeg_bitstream(item['jpeg_path'])
                    yq=torch.from_numpy(yq).float();stats=torch.zeros(10)
                    stats[0]=group['qf']/100;stats[1]=yq[:1].abs().mean()/1000;stats[2]=yq[1:].abs().mean()/50
                    inp=[yq,torch.from_numpy(cq).float(),torch.from_numpy(ql).float(),torch.from_numpy(qc).float(),stats]
                    inp=[v.unsqueeze(0).to(device) for v in inp]
                    pred=tiled_forward(model,x,*inp,tile_size=192,overlap=32)
                    pred=pred[0,:,:item['height'],:item['width']].cpu().permute(1,2,0).numpy()
                    if not np.isfinite(pred).all():raise ValueError('Nonfinite prediction')
                    pred=np.rint(np.clip(pred,0,1)*255).astype(np.uint8)
                    row=dict(dataset=group['dataset'],qf=group['qf'],image=item['name'],method=method,
                             variant=variant,seed=seed,checkpoint_sha256=checkpoint_hash,
                             input_sha256=item['jpeg_sha256'],reference_sha256=item['reference_pixel_sha256'],
                             protocol_id=manifest['protocol_id'],**score_images(gt,pred))
                    subset.append(row);rows.append(row)
                    print(method,group['dataset'],group['qf'],item['name'],row['psnr_rgb'],flush=True)
                summaries.append(dict(dataset=group['dataset'],qf=group['qf'],variant=variant,seed=seed,
                                      method=method,**mean_scores(subset)))
                write_csv(args.out/'retrained_per_image.csv',rows)
                write_csv(args.out/'retrained_per_seed.csv',summaries)
        del model,checkpoint;torch.cuda.empty_cache()
    across=defaultdict(list)
    for row in summaries:across[row['dataset'],row['qf'],row['variant']].append(row)
    seed_summary=[]
    for (dataset,qf,variant),values in sorted(across.items()):
        row=dict(dataset=dataset,qf=qf,variant=variant,n_seeds=len(values))
        for metric in ['psnr_rgb','psnr_y','ssim_rgb','psnr_b_local']:
            vals=np.array([v[metric] for v in values])
            row[metric+'_mean']=float(vals.mean())
            row[metric+'_std_seeds']=float(vals.std(ddof=1))
        seed_summary.append(row)
    write_csv(args.out/'retrained_seed_summary.csv',seed_summary)
    comparisons=[]
    for dataset,qf in sorted(wanted):
        subset=[r for r in rows if r['dataset']==dataset and r['qf']==qf]
        for job in jobs:
            if job['variant']=='full':continue
            candidate='full_seed'+str(job['seed'])
            baseline=job['variant']+'_seed'+str(job['seed'])
            for metric in ['psnr_rgb','ssim_rgb','psnr_b_local']:
                d=paired_differences(subset,candidate,baseline,metric)
                lo,hi,kind=interval(d,20261118,20000,.95)
                comparisons.append(dict(dataset=dataset,qf=qf,seed=job['seed'],full_minus=job['variant'],
                                        metric=metric,mean_difference=float(d.mean()),ci_low=lo,ci_high=hi,method=kind))
    write_csv(args.out/'retrained_within_seed_image_intervals.csv',comparisons)
    atomic_json(args.out/'evaluation.json',{'complete':True,'created_utc':utc_now(),
        'manifest_sha256':sha256(args.manifest),'rows':len(rows),
        'interpretation':'Seed standard deviations summarize separately trained models. '
                         'Within-seed intervals resample images and are a separate uncertainty measure.'})


if __name__=='__main__':main()
