#!/usr/bin/env python3
"""Analyze paired image scores, with strict identity and protocol checks."""
import argparse
import csv
import inspect
import math
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import bootstrap
from validation_core import atomic_json, write_csv, utc_now, read_csv, sha256


def paired_differences(rows,candidate,baseline,metric):
    def index(method):
        out={}
        for row in rows:
            if row['method'] != method:
                continue
            name=row['image']
            if name in out:
                raise ValueError('Duplicate image record: '+method+'/'+name)
            out[name]=row
        return out
    left,right=index(candidate),index(baseline)
    if not left or set(left)!=set(right):
        raise ValueError(f'Incomplete pairing for {candidate} versus {baseline}')
    differences=[]
    for name in sorted(left):
        a,b=left[name],right[name]
        for key in ['input_sha256','reference_sha256','protocol_id']:
            if not a.get(key) or a[key]!=b.get(key):
                raise ValueError(f'Unmatched {key} for {name}')
        va,vb=float(a[metric]),float(b[metric])
        if not math.isfinite(va) or not math.isfinite(vb):
            raise ValueError('Nonfinite metric for '+name)
        differences.append(va-vb)
    return np.asarray(differences,dtype=float)


def interval(values,seed,resamples,confidence):
    if len(values)<2:
        raise ValueError('At least two paired images are required')
    if np.ptp(values)==0:
        return float(values[0]),float(values[0]),'constant differences'
    kwargs=dict(n_resamples=resamples,confidence_level=confidence,method='BCa',batch=512)
    kwargs['rng' if 'rng' in inspect.signature(bootstrap).parameters else 'random_state']=np.random.default_rng(seed)
    result=bootstrap((values,),np.mean,**kwargs)
    low,high=map(float,result.confidence_interval)
    if not math.isfinite(low) or not math.isfinite(high):
        raise ValueError('BCa interval is degenerate; inspect the score distribution')
    return low,high,'BCa'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--csv',type=Path,required=True)
    ap.add_argument('--candidate',default='QAMR')
    ap.add_argument('--baselines',default='FBCNN,JDEC')
    ap.add_argument('--metrics',default='psnr_rgb,ssim_rgb,psnr_b_local')
    ap.add_argument('--resamples',type=int,default=20000)
    ap.add_argument('--confidence',type=float,default=.95)
    ap.add_argument('--seed',type=int,default=20261118)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.resamples<1000 or not 0<args.confidence<1:
        ap.error('Use at least 1000 resamples and confidence in (0,1)')
    rows=read_csv(args.csv)
    groups=sorted({(r['dataset'],int(r['qf'])) for r in rows})
    baselines=args.baselines.split(',');metrics=args.metrics.split(',')
    summaries=[]
    for dataset,qf in groups:
        subset=[r for r in rows if r['dataset']==dataset and int(r['qf'])==qf]
        for baseline in baselines:
            for metric in metrics:
                d=paired_differences(subset,args.candidate,baseline,metric)
                low,high,method=interval(d,args.seed,args.resamples,args.confidence)
                row=dict(dataset=dataset,qf=qf,candidate=args.candidate,baseline=baseline,
                         metric=metric,n_images=len(d),mean_difference=float(np.mean(d)),
                         ci_low=low,ci_high=high,confidence=args.confidence,bootstrap_method=method,
                         wins=int(np.sum(d>0)),ties=int(np.sum(d==0)),losses=int(np.sum(d<0)))
                summaries.append(row)
                print(f'{dataset} QF{qf} {metric}: {args.candidate}-{baseline} '
                      f'{row["mean_difference"]:+.6f} [{low:+.6f}, {high:+.6f}], n={len(d)}')
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(args.out/'paired_confidence_intervals.csv',summaries)
    atomic_json(args.out/'analysis.json',{
        'created_utc':utc_now(),'scipy':scipy.__version__,'seed':args.seed,'input_csv_sha256':sha256(args.csv),
        'resamples':args.resamples,'rows':summaries,
        'interval_scope':'pointwise; no correction for multiple comparisons',
        'interpretation':'Intervals describe resampling images conditional on these trained checkpoints. '
                         'They do not estimate training-seed variability, establish unseen-image independence, '
                         'or repair different codec/metric protocols.'})


if __name__=='__main__':
    main()
