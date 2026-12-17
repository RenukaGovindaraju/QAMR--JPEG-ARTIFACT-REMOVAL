#!/usr/bin/env python3
"""Controlled new QAMR training experiments; no existing checkpoints are edited.

The global conditioner is the scope of conditioner_mlp. Offset spline layers
are retained in that variant. A full model is trained at every requested seed.
Scratch training and checkpoint adaptation have different interpretations.
All variants here use the same corrected raster-packed QC mask implementation;
this does not retroactively change the original checkpoint's training history.
"""
import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from validation_core import atomic_json, sha256, utc_now, ensure_space

VARIANTS=('full','offsets_off','conditioner_mlp')
QFS=(10,15,20,25,30,40,50,60,70,80,90)


def capacity(in_features=138,out_features=128):
    target=12*(in_features*128+128*out_features)
    hidden=max(1,round((target-out_features)/(in_features+out_features+1)))
    actual=(in_features+1)*hidden+(hidden+1)*out_features
    return {'original_spline_parameters':target,'mlp_hidden':hidden,
            'mlp_parameters':actual,'difference':actual-target,
            'relative_difference_percent':100*(actual-target)/target}


def seed_all(torch,seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def configure_variant(model,variant,seed=0):
    """Used by both training and strict checkpoint evaluation."""
    import torch
    from torch import nn
    class NoOffset(nn.Module):
        def forward(self,indices,table):return indices,torch.zeros_like(indices)
    if variant=='offsets_off':
        model.luma_subbin=NoOffset();model.chroma_subbin=NoOffset()
    elif variant=='conditioner_mlp':
        seed_all(torch,seed+1000000)
        hidden=capacity()['mlp_hidden']
        model.kan=nn.Sequential(nn.Linear(138,hidden),nn.GELU(),nn.Linear(hidden,128))
        if sum(p.numel() for p in model.kan.parameters())!=capacity()['mlp_parameters']:
            raise ValueError('MLP capacity calculation mismatch')
    elif variant!='full':
        raise ValueError('Unknown model variant '+variant)
    return model


def main():
    root=Path.home()/'jpeg_artifact'
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-root',type=Path,default=root/'pro/data/train_extended')
    ap.add_argument('--val-root',type=Path,default=root/'data/val_datasets/Kodak24')
    ap.add_argument('--overlap-report',type=Path)
    ap.add_argument('--epochs',type=int,required=True)
    ap.add_argument('--lr',type=float,required=True)
    ap.add_argument('--initialization',choices=['scratch','checkpoint'],default='scratch')
    ap.add_argument('--init-checkpoint',type=Path)
    ap.add_argument('--variants',default=','.join(VARIANTS))
    ap.add_argument('--seeds',default='20261009,20261010')
    ap.add_argument('--crop',type=int,default=128)
    ap.add_argument('--batch',type=int,default=1)
    ap.add_argument('--accum',type=int,default=8)
    ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--base-dim',type=int,default=128)
    ap.add_argument('--sub-lr-multiplier',type=float,default=5.)
    ap.add_argument('--qc-weight',type=float,default=.01)
    ap.add_argument('--min-free-mib',type=int,default=4096)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--plan',action='store_true')
    args=ap.parse_args()
    for key in ('train_root','val_root','overlap_report','init_checkpoint','out'):
        value=getattr(args,key)
        if value is not None:setattr(args,key,value.expanduser().absolute())
    variants=args.variants.split(',');seeds=list(map(int,args.seeds.split(',')))
    if 'full' not in variants or any(v not in VARIANTS for v in variants) or len(set(variants))!=len(variants):
        ap.error('Include full and distinct recognized variants')
    if len(seeds)<2 or len(set(seeds))!=len(seeds):
        ap.error('Use at least two distinct seeds for this requested experiment')
    if args.base_dim!=128:
        ap.error('This capacity-matched comparison is defined for the reviewed base_dim=128 model')
    if args.epochs<1 or args.lr<=0 or args.batch<1 or args.accum<1 or args.crop%16 or args.crop<32:
        ap.error('Invalid training schedule or crop geometry')
    if args.workers!=0:
        ap.error('Use workers=0 for deterministic crop sequences and isolated temporary-file ownership')
    if args.initialization=='checkpoint' and args.init_checkpoint is None:
        ap.error('--init-checkpoint is required for checkpoint adaptation')
    config={k:str(v.absolute()) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='plan'}
    config.update(capacity=capacity(),qfs=list(QFS),
                  auxiliary_chroma_center=0.5,
                  loss_protocol='same losses for all variants, corrected raster-packed QC masks',
                  conditioner_mlp_scope='global 138-input conditioner only; coefficient spline predictors unchanged',
                  interpretation=('new controlled training from scratch' if args.initialization=='scratch' else
                    'matched adaptation from one existing checkpoint; MLP starts newly initialized, '
                    'so this does not isolate from-scratch architecture merit'))
    jobs=[{'variant':v,'seed':s,'state':'not_started'} for s in seeds for v in variants]
    if args.plan:
        print(json.dumps({'plan_only':True,'config':config,'jobs':jobs},indent=2));return
    if args.overlap_report is None:
        ap.error('Run the overlap audit first and supply --overlap-report')
    audit=json.loads(args.overlap_report.read_text())
    if not audit.get('complete') or audit.get('exact_matches',0):
        raise ValueError('The overlap audit is incomplete or contains exact matches. '
                         'Resolve the training split and run a fresh audit before training.')
    if Path(audit['train_root']).resolve()!=args.train_root.resolve():
        raise ValueError('Training root differs from the audited root')
    fingerprints=json.loads((args.overlap_report.parent/'fingerprints.json').read_text())['training']
    print('Verifying the audited training files have not changed...',flush=True)
    for i,row in enumerate(fingerprints,1):
        if sha256(row['path'])!=row['file_sha256']:
            raise ValueError('Training file changed since audit: '+row['path'])
        if i%500==0:print('Verified',i,'training files',flush=True)
    if args.out.exists():
        raise FileExistsError('Use a fresh output directory; training will not overwrite prior experiments')
    args.out.mkdir(parents=True)
    ensure_space(args.out,args.min_free_mib)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for these full-sized training runs')
    frozen=Path(__file__).parent/'frozen'
    sys.path.insert(0,str(frozen))
    import model_qamr_v12 as architecture
    from dataset_bitstream_libjpeg import RealBitstreamJPEGDataset
    from losses_joint_metric_etaexp import JointMetricLoss
    from losses_qc_experiment import quantization_cell_loss
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    device=torch.device('cuda')
    config.update(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0),
                  training_and_variant_source_sha256=sha256(Path(__file__)),
                  determinism='fixed RNG seeds, deterministic cuDNN, deterministic algorithms requested with warn_only; '
                              'CUDA bilinear backward can remain nondeterministic',
                  audited_training_files=len(fingerprints),
                  overlap_report_sha256=sha256(args.overlap_report),
                  perceptual_candidates_unresolved=audit.get('perceptual_candidates',0),
                  source_sha256={p.name:sha256(p) for p in frozen.glob('*.py')},
                  initialization_sha256=sha256(args.init_checkpoint) if args.init_checkpoint else None)
    atomic_json(args.out/'experiment_config.json',config)
    atomic_json(args.out/'jobs.json',jobs)

    def datasets():
        train=RealBitstreamJPEGDataset(str(args.train_root),crop_size=args.crop,train=True,
                    qf_list=QFS,tmp_dir=str(args.out/'temporary_jpeg'))
        val=RealBitstreamJPEGDataset(str(args.val_root),crop_size=args.crop,train=True,
                    qf_override=10,qf_list=(10,),crop_seed=20261009,
                    tmp_dir=str(args.out/'temporary_jpeg'))
        audited={str(Path(r['path']).absolute()) for r in fingerprints}
        if set(map(lambda p:str(Path(p).absolute()),train.files))!=audited:
            raise ValueError('Actual training loader paths differ from the audited inventory')
        if len(val)!=24:raise ValueError('Expected Kodak24 validation split')
        return train,val

    @torch.no_grad()
    def validate(model,loader):
        model.eval();sse=0.;pixels=0
        for batch in loader:
            jpeg,gt,yq,cq,ql,qc,stats,*_=batch
            jpeg,gt,yq,cq,ql,qc,stats=[x.to(device,non_blocking=True) for x in (jpeg,gt,yq,cq,ql,qc,stats)]
            pred=model(jpeg,yq,cq,ql,qc,stats)[0].clamp(0,1)
            sse+=float((pred.float()-gt.float()).square().sum());pixels+=gt.numel()
        if not pixels:raise ValueError('Validation has no pixels')
        return 99. if sse==0 else -10*math.log10(sse/pixels)

    for job in jobs:
        variant,seed=job['variant'],job['seed']
        run=args.out/(variant+'_seed'+str(seed));run.mkdir()
        seed_all(torch,seed)
        model=architecture.QAMRNetBitstreamV11(args.base_dim)
        if args.initialization=='checkpoint':
            checkpoint=torch.load(args.init_checkpoint,map_location='cpu',weights_only=False)
            state=checkpoint.get('model',checkpoint.get('state_dict',checkpoint))
            model.load_state_dict(state,strict=True)
        common_initialization_hash=__import__('hashlib').sha256()
        for name,value in model.state_dict().items():
            common_initialization_hash.update(name.encode());common_initialization_hash.update(value.cpu().numpy().tobytes())
        model=configure_variant(model,variant,seed)
        model=model.to(device)
        train,val=datasets()
        generator=torch.Generator().manual_seed(seed)
        train_loader=DataLoader(train,batch_size=args.batch,shuffle=True,num_workers=0,generator=generator)
        val_loader=DataLoader(val,batch_size=1,shuffle=False,num_workers=0)
        sub=[p for n,p in model.named_parameters() if 'subbin' in n]
        ids={id(p) for p in sub};base=[p for p in model.parameters() if id(p) not in ids]
        groups=[{'params':base,'lr':args.lr}]
        if sub:groups.append({'params':sub,'lr':args.lr*args.sub_lr_multiplier})
        optimizer=torch.optim.AdamW(groups,weight_decay=1e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs,eta_min=args.lr*.05)
        lossfn=JointMetricLoss(metric_scale=5e-4)
        initial_validation=validate(model,val_loader)
        metadata=dict(variant=variant,seed=seed,parameters=sum(p.numel() for p in model.parameters()),
                      common_initialization_sha256=common_initialization_hash.hexdigest(),
                      initial_kodak_crop_psnr=initial_validation,config=config)
        atomic_json(run/'metadata.json',metadata)
        job['state']='running';atomic_json(args.out/'jobs.json',jobs)
        best=-float('inf')
        with (run/'training.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=['epoch','mean_loss','kodak_crop_psnr','seconds']);writer.writeheader()
            for epoch in range(1,args.epochs+1):
                ensure_space(args.out,args.min_free_mib)
                seed_all(torch,seed+epoch*1000)
                model.train();optimizer.zero_grad(set_to_none=True);total=0.;start=time.perf_counter()
                batches=len(train_loader)
                for step,batch in enumerate(train_loader):
                    jpeg,gt,yq,cq,ql,qc,stats,*_=batch
                    jpeg,gt,yq,cq,ql,qc,stats=[x.to(device,non_blocking=True) for x in (jpeg,gt,yq,cq,ql,qc,stats)]
                    pred,oy,_,oc,crgb,_=model(jpeg,yq,cq,ql,qc,stats)
                    loss,_=lossfn(pred,gt,yq,cq,ql,qc,oy,oc,crgb)
                    qc_loss,_,_=quantization_cell_loss(pred,gt,yq,cq,ql,qc)
                    loss=loss+args.qc_weight*qc_loss
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                    group_start=(step//args.accum)*args.accum
                    group_size=min(args.accum,batches-group_start)
                    (loss/group_size).backward();total+=float(loss.detach())
                    if (step+1)%args.accum==0 or step+1==batches:
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step();optimizer.zero_grad(set_to_none=True)
                    if (step+1)%100==0:print(variant,seed,epoch,step+1,'/',batches,flush=True)
                scheduler.step();score=validate(model,val_loader)
                record=dict(epoch=epoch,mean_loss=total/max(1,batches),kodak_crop_psnr=score,seconds=time.perf_counter()-start)
                writer.writerow(record);stream.flush();print(record,flush=True)
                if score>best:
                    best=score
                    pending=run/'best.pending.pth'
                    torch.save({'model':model.state_dict(),'epoch':epoch,'variant':variant,'seed':seed,
                                'val_kodak_crop_psnr':score,'base_dim':args.base_dim,'experiment':metadata},pending)
                    os.replace(pending,run/'best.pth')
        job.update(state='complete',best_kodak_crop_psnr=best,best_checkpoint=str((run/'best.pth').absolute()))
        atomic_json(args.out/'jobs.json',jobs)
        del model,optimizer,scheduler,train_loader,val_loader,train,val
        del groups,base,sub,lossfn,loss,qc_loss,pred,oy,oc,crgb,batch,jpeg,gt,yq,cq,ql,qc,stats
        gc.collect();torch.cuda.empty_cache()
    print('Training complete. Evaluate each best checkpoint on frozen test JPEGs; '
          'Kodak crop selection scores are not test results.',flush=True)


if __name__=='__main__':
    main()
