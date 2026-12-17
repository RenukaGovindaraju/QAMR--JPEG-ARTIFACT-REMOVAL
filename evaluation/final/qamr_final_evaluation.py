#!/usr/bin/env python3
"""QAMR release-oriented evaluation. Run on the original workstation, not ChatGPT.
No original files are edited or deleted. All new outputs go under --out.
"""
import argparse, csv, hashlib, json, os, shutil, subprocess, sys, time, math
from pathlib import Path

EXPECTED='9e502437a6942a153456833baaf54188d37f629f7f75b1894fd750a467183726'
JDEC_SHA='ab71edd4351d69cb08628a8b1310ddb8ec36f5cb052695230bbdddae1441015b'
COUNTS={'LIVE1':29,'BSDS500':200,'Urban100':100}
QFS=(10,20,30,40)
METRICS=('psnr_rgb','psnr_y','ssim_rgb','psnr_b_local','ms_ssim','lpips','dists','musiq')
BASE=('JPEG','FBCNN','EARN','QAMR')
VARIANTS=tuple(f'A{i}' for i in range(14))
PRIORITY=VARIANTS[:8]
WRONG_QF={10:40,20:30,30:20,40:10}
DESCRIPTIONS=dict(zip(VARIANTS, ['full','zero luma offsets','zero chroma offsets','zero both offsets','zero frequency output','zero conditioning vector','aux RGB replaced by JPEG RGB','aux RGB replaced plus zero frequency','leave-one-image-out dataset mean conditioning across QFs','wrong-QF full descriptor','cross-fitted tile-relative mean frequency map','wrong-QF QF entry only','wrong-QF coefficient statistics only','wrong-QF table entries only']))

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def dump(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); t.replace(p)

def load(p): return json.loads(Path(p).read_text())

def copy(p,d,expected=None):
    p,d=Path(p),Path(d)
    if not p.is_file(): raise FileNotFoundError(p)
    digest=sha(p)
    if expected and digest!=expected: raise RuntimeError(f'Input hash mismatch: {p}')
    d.parent.mkdir(parents=True,exist_ok=True)
    if d.exists():
        if sha(d)!=digest: raise RuntimeError(f'Existing file differs: {d}')
    else:
        t=d.with_suffix(d.suffix+'.tmp'); shutil.copy2(p,t); t.replace(d)
    return digest

def rows_write(p,rows):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(p.suffix+'.tmp')
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    t.replace(p)

def rows_read(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))

def free(p): return shutil.disk_usage(p).free

def run(cmd,log):
    log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('w') as f:
        proc=subprocess.Popen([str(x) for x in cmd],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in proc.stdout: print(line,end='',flush=True);f.write(line);f.flush()
        if proc.wait(): raise RuntimeError(f'Failed: {log}')

def groups_from(man):
    m=load(man)
    if not m.get('complete'): raise RuntimeError('Incomplete calibration manifest')
    groups=[g for g in m['groups'] if g['dataset'] in COUNTS and int(g['qf']) in QFS]
    if len(groups)!=12 or {(g['dataset'],int(g['qf'])) for g in groups}!={(d,q) for d in COUNTS for q in QFS}:raise RuntimeError('Expected 12 unique dataset/QF groups')
    for g in groups:
        names=[i['name'] for i in g['images']]
        if not g['complete'] or len(names)!=COUNTS[g['dataset']] or len(names)!=len(set(names)):raise RuntimeError('Bad group inventory')
        if any(Path(n).name!=n or n in ('.','..') for n in names):raise RuntimeError('Unsafe image name')
    return m,groups

def archive(args,m,groups):
    r,o=args.root,args.out; a=o/'research'; pro=r/'pro'; s=pro/'qamr_validation_suite'
    # Explicit source scope; do not recursively copy unrelated compression projects.
    required=['model_qamr_v12.py','cubic_bspline_kan.py','dataset_bitstream_libjpeg.py','benchmark_qamr_recheck.py','psnrb_ijcn.py','losses_joint_metric_etaexp.py','losses_sota_v11.py','losses_qc_experiment.py','offset_supervision.py','train_qamr_v12_finetune_etaexp.py','export_qamr_perceptual_images.py']
    for n in required:copy(pro/n,a/'pro'/n)
    for n in ('benchmark_ijcn_psnrb.py','benchmark_ijcn_psnrb_iqa.py','run_ablation_full.py','measure_qamr_complexity_final.py','measure_qamr_complexity.py','plot_qamr_verified.py','train_qamr_v12.py'):
        if (pro/n).is_file():copy(pro/n,a/'pro'/n)
    for sub in ('ablation/run_diagnostic_ablation.py','qamr_perceptual_comparison/run_final_perceptual.py'):
        if (pro/sub).is_file():copy(pro/sub,a/'pro'/sub)
    for p in s.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts and p.suffix.lower() in ('.py','.md','.sh','.json','.csv','.txt','.yaml','.yml'):
            copy(p,a/'pro/qamr_validation_suite'/p.relative_to(s))
    copy(r/'baselines/run_visual_single_jpeg.py',a/'baselines/run_visual_single_jpeg.py')
    # Baseline source + exact evaluated weights, no baseline datasets or training runs.
    for method,weight in [('FBCNN','model_zoo/fbcnn_color.pth'),('EARN','model_RGB.pth'),('JDEC','jdec.pth')]:
        if method=='JDEC' and args.no_jdec:continue
        src=r/'baselines'/method; dst=a/'baselines'/method
        for p in src.rglob('*'):
            rel=p.relative_to(src)
            if not p.is_file() or any(x in ('.git','__pycache__','runs','outputs','bin','static','data','checkpoints') for x in rel.parts):continue
            if p.suffix.lower() in ('.py','.yaml','.yml','.txt','.md','.json','.c','.cpp','.h','.hpp','.so','.toml','.cfg','.ini','.sh','.pyx','.pxd') or p.name.lower().startswith(('license','notice','copying')):
                copy(p,dst/rel)
        copy(src/weight,dst/weight,JDEC_SHA if method=='JDEC' else None)
    ck=r/'project/checkpoints/v12_etaexp_qc01_20261015_best.pth'
    copy(ck,a/'project/checkpoints'/ck.name,EXPECTED)
    stage=r/'QAMR_GitHub_20261217_075115'
    for n in ('README.md','CITATION.cff','requirements.txt','requirements-evaluation.txt','inference.py','verify_checkpoint.py','.gitignore'):
        if (stage/n).is_file():copy(stage/n,a/'github_preview'/n)
    for sub in ('assets','docs'):
        if (stage/sub).is_dir():
            for p in (stage/sub).rglob('*'):
                if p.is_file():copy(p,a/'github_preview'/p.relative_to(stage))
    # Preserve historical tables and manifests separately; not relabelled as new results.
    for sub in ('ablation_full_LIVE1_qf10_20261118_084700','paper_perceptual_final_20261201','qamr_validation_20261118_124900/paired_live1_qf10_40'):
        for p in (pro/sub).glob('*'):
            if p.is_file() and p.suffix in ('.csv','.json','.tex','.md','.txt'):copy(p,o/'historical'/sub/p.name)
    for p in (pro/'results').glob('*complexity*.json'):copy(p,o/'historical/complexity'/p.name)
    for p in (pro/'results').glob('*latency*.json'):copy(p,o/'historical/complexity'/p.name)
    for p in (pro/'results').glob('*flops*.json'):copy(p,o/'historical/complexity'/p.name)
    if (pro/'qamr_complexity.json').is_file():copy(pro/'qamr_complexity.json',o/'historical/complexity/qamr_complexity.json')
    copy(args.manifest,o/'provenance/original_calibration.json')
    copy(Path(__file__),o/'qamr_final_evaluation.py') if Path(__file__).resolve()!=(o/'qamr_final_evaluation.py').resolve() else None
    # Copy each original reference once and each frozen JPEG once. Keep relative inventory.
    inventory=[]
    for g in groups:
        for im in g['images']:
            d,q,n=g['dataset'],int(g['qf']),im['name']; ref=Path(im['source']); jpg=Path(im['jpeg_path'])
            rp=Path('inputs/references')/d/(n+ref.suffix.lower()); jp=Path('inputs/jpeg')/d/f'QF{q}'/(n+'.jpg')
            copy(ref,o/rp,im['source_sha256']);copy(jpg,o/jp,im['jpeg_sha256'])
            inventory.append(dict(dataset=d,qf=q,name=n,height=int(im['height']),width=int(im['width']),source=str(rp),jpeg_path=str(jp),source_sha256=im['source_sha256'],jpeg_sha256=im['jpeg_sha256'],reference_pixel_sha256=im['reference_pixel_sha256']))
    dump(o/'provenance/inputs.json',inventory)
    # Source hashes, including all copied baseline files and checkpoints.
    hashes={str(p.relative_to(o)):sha(p) for p in sorted(a.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    dump(o/'provenance/source_hashes.json',hashes)
    (o/'provenance/pip-freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
    print('ARCHIVE INPUTS AND SOURCE COMPLETE',flush=True)

def verify_sources(o):
    for n,h in load(o/'provenance/source_hashes.json').items():
        if sha(o/n)!=h:raise RuntimeError(f'Archived source changed: {n}')

def get_group(o,d,q):
    ims=[i for i in load(o/'provenance/inputs.json') if i['dataset']==d and i['qf']==q]
    if len(ims)!=COUNTS[d]:raise RuntimeError('Bad archived input count')
    return ims

def prepare_group(o,d,q,kind):
    folder=o/'work'/kind/d/f'QF{q}';folder.mkdir(parents=True,exist_ok=True)
    ims=get_group(o,d,q); local=[]
    for im in ims:
        src=o/im['jpeg_path']; dest=folder/'input_jpeg'/(im['name']+'.jpg'); dest.parent.mkdir(exist_ok=True)
        if sha(src)!=im['jpeg_sha256']:raise RuntimeError('Archived JPEG changed')
        if not dest.exists():
            try:os.link(src,dest)
            except OSError:copy(src,dest,im['jpeg_sha256'])
        if sha(dest)!=im['jpeg_sha256']:raise RuntimeError('Working JPEG changed')
        local.append(im)
    dump(folder/'manifest.json',dict(qf=q,dataset=d,images=local,sample_scope='full benchmark split'))
    return folder,ims

def selected(ims):
    names=sorted(i['name'] for i in ims)
    return set(n for n in ('buildings','caps','carnivaldolls') if n in names) if ims[0]['dataset']=='LIVE1' else set(names[:3])

def config_at(o): return load(o/'provenance/config.json')

def accumulate_offsets(dst,plane,a):
    import torch,numpy as np
    a=a.detach().float();assert a.ndim==4 and a.shape[1]==(64 if plane=='Y' else 128)
    if not torch.isfinite(a).all() or a.abs().max().item()>.500001:raise RuntimeError('Offset outside bounded bin')
    for k,part in enumerate(a.split(64,dim=1)):
        name=plane if plane=='Y' else ('Cb' if k==0 else 'Cr');v=part.abs();n=v.shape[0]*v.shape[2]*v.shape[3]
        z=dst.setdefault(name,dict(count=np.zeros(64,dtype=np.int64),sum_abs=np.zeros(64),above=np.zeros(64,dtype=np.int64),hist=np.zeros((64,10),dtype=np.int64)))
        z['count']+=n;z['sum_abs']+=v.sum((0,2,3),dtype=torch.float64).cpu().numpy();z['above']+=(v>.05).sum((0,2,3)).cpu().numpy()
        for j in range(10):z['hist'][:,j]+=((v>=j*.05)&((v<(j+1)*.05) if j<9 else (v<=.500001))).sum((0,2,3)).cpu().numpy()

def pack_offsets(records):return {k:{kk:vv.tolist() for kk,vv in v.items()} for k,v in records.items()}

def offset_chunk(module,coeff,qt,chunk=12,halo=2):
    # Two-block receptive radius: one directional shift plus the 3x3 context convolution.
    # Reconstruct the full padded coefficient grid without changing original network weights.
    import torch
    B,C,H,W=coeff.shape
    result=torch.empty_like(coeff)
    for y in range(0,H,chunk):
        for x in range(0,W,chunk):
            y1,x1=min(y+chunk,H),min(x+chunk,W);a,b=max(0,y-halo),max(0,x-halo);c,d=min(H,y1+halo),min(W,x1+halo)
            t=coeff[:,:,a:c,b:d];q=qt.expand_as(t);_,v=module(t,q)
            result[:,:,y:y1,x:x1]=v[:,:,y-a:y1-a,x-b:x1-b]
    return result

def unique_offsets(model,ts,h,w,check):
    import torch
    y,c,ql,qc,_=ts;ql=ql.reshape(1,64,1,1);qc=qc.reshape(1,64,1,1).repeat(1,2,1,1)
    dst={}
    for plane,module,x,q,block in [('Y',model.luma_subbin,y,ql,8),('C',model.chroma_subbin,c,qc,16)]:
        if check:
            small=x[:,:,:min(x.shape[2],9),:min(x.shape[3],9)].contiguous();_,direct=module(small,q.expand_as(small));chunked=offset_chunk(module,small,q,chunk=4)
            err=(direct-chunked).abs().max().item()
            if err>2e-5:raise RuntimeError(f'Full-grid offset halo verification failed {plane}: {err}')
            print('OFFSET HALO CHECK',plane,err,flush=True)
        v=offset_chunk(module,x,q);hh=(h+block-1)//block;ww=(w+block-1)//block
        if v.shape[2]<hh or v.shape[3]<ww:raise RuntimeError('Offset grid smaller than original extent')
        accumulate_offsets(dst,plane,v[:,:,:hh,:ww]);del v
    return dst

def offset_summary(folder):
    records=[];allstats={}
    for path in sorted((folder/'A0_diagnostics').glob('*.json')):
        if path.name=='inventory.json':continue
        x=load(path)
        for scope,key in [('actual_tiled_occurrences','offsets'),('unique_original_extent_blocks_full_grid','unique_offsets')]:
            for plane,a in x[key].items():
                for k,(n,v,t) in enumerate(zip(a['count'],a['sum_abs'],a['above'])):
                    z=allstats.setdefault((scope,plane,k),[0,0.,0]);z[0]+=n;z[1]+=v;z[2]+=t
    for (scope,plane,k),(n,v,t) in sorted(allstats.items()):records.append(dict(scope=scope,plane=plane,frequency_u=k//8,frequency_v=k%8,count=n,mean_abs_delta=v/n,fraction_above_005=t/n))
    if records:rows_write(folder/'offset_frequency.csv',records)

def diagnostics_for(o,d,q):
    folder=o/'work/ablation'/d/f'QF{q}'/'A0_diagnostics'
    records={p.stem:load(p) for p in folder.glob('*.json') if p.name!='inventory.json'}
    if set(records)!={i['name'] for i in get_group(o,d,q)}:raise RuntimeError(f'Incomplete A0 calibration: {d} {q}')
    return records

def independent_metrics(ref,pred):
    import numpy as np
    r=ref.astype(np.float64);p=pred.astype(np.float64)
    mse=float(np.mean((r-p)**2)); yl=(r-p)@np.array([.299,.587,.114]);ymse=float(np.mean(yl**2))
    # Historical Appendix A: nominal fractional counts, rounded limited-range luma.
    y=np.rint(np.dot(pred, [65.481,128.553,24.966])/255.0+16.0)
    h,w=y.shape; dx=np.diff(y,axis=1)**2;dy=np.diff(y,axis=0)**2
    ix=np.arange(w-1)%8==7;iy=np.arange(h-1)%8==7
    sb=dx[:,ix].sum()+dy[iy,:].sum();sn=dx[:,~ix].sum()+dy[~iy,:].sum()
    nb=h*(w/8-1)+w*(h/8-1);nn=h*(w-1)+w*(h-1)-nb
    if min(nb,nn)<=0:raise RuntimeError('PSNR-B undefined for this image size')
    bef=max(0.,float(sb/nb-sn/nn))*math.log2(8)/math.log2(min(h,w))
    # Actual integer boundary counts are reported as an additional audit, not substituted.
    nb2=h*int(ix.sum())+w*int(iy.sum());nn2=h*(w-1)+w*(h-1)-nb2
    bef2=max(0.,float(sb/nb2-sn/nn2))*math.log2(8)/math.log2(min(h,w))
    def ps(e):return 99. if e==0 else 10*math.log10(255**2/e)
    return dict(rgb=ps(mse),y=ps(ymse),local_b=ps(mse+bef),integer_count_b=ps(mse+bef2),bef=bef)

def metric_selftest():
    import numpy as np
    a=np.full((24,32,3),100,np.uint8);b=a.copy();b[:,8:16]=150;b[:,24:32]=150
    z=independent_metrics(a,a);v=independent_metrics(a,b)
    assert z['bef']==0 and v['bef']>0 and v['local_b']<v['rgb']
    assert abs(v['local_b']-v['integer_count_b'])<1e-10
    c=np.full((23,31,3),100,np.uint8);e=c.copy();e[:,8:16]=150;e[:,24:]=150
    assert abs(independent_metrics(c,e)['local_b']-independent_metrics(c,e)['integer_count_b'])>1e-6
    print('INDEPENDENT CLASSICAL METRIC SYNTHETIC TESTS PASSED',flush=True)

def worker(args):
    import torch, numpy as np, cv2
    from PIL import Image
    from types import SimpleNamespace
    o=args.out; a=o/'research'; pro=a/'pro'; base=a/'baselines'; ck=a/'project/checkpoints/v12_etaexp_qc01_20261015_best.pth'; folder=args.folder
    method=args.method; (folder/method).mkdir(parents=True,exist_ok=True)
    if method in ('FBCNN','EARN','QAMR','JDEC'):
        sys.path.insert(0,str(pro/'qamr_validation_suite'))
        from frozen.proven_visual_adapter import run_worker
        run_worker(SimpleNamespace(worker=method,pro=pro,baselines=base,ckpt=ck,out=folder));return
    ims=load(folder/'manifest.json')['images']; q=load(folder/'manifest.json')['qf']
    if method=='JDEC_native_AMP':
        sys.path.insert(0,str(base/'JDEC'));sys.path.insert(0,str(base));os.chdir(base/'JDEC')
        import dct_manip as dm
        from run_visual_single_jpeg import load_jdec
        model=load_jdec(base/'JDEC',torch.device('cuda'))
        for im in ims:
            bgr=cv2.imread(str(o/im['source']),cv2.IMREAD_COLOR);h,w=bgr.shape[:2]; p=bgr
            for axis in (0,1,0,1):p=np.concatenate([p,np.flip(p,axis)],axis=axis)
            p=p[:1120,:1120];assert p.shape[:2]==(1120,1120) and h<=1120 and w<=1120
            jp=folder/method/(im['name']+'.jpg')
            if not cv2.imwrite(str(jp),p,[cv2.IMWRITE_JPEG_QUALITY,q]):raise RuntimeError('JPEG encoding failed')
            _,qt,y,c=dm.read_coefficients(str(jp))
            def arr(x):return np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x,dtype=np.float32)
            qt,y,c=map(arr,(qt,y,c));assert qt.shape==(3,8,8) and np.array_equal(qt[1],qt[2])
            vs=(np.clip(y*qt[0],-1024,1016),np.clip(c*qt[1],-1024,1016),np.stack((qt[0],qt[1])))
            ts=[torch.from_numpy(np.ascontiguousarray(2*(v+1024)/2040-1)).unsqueeze(0).cuda() for v in vs]
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):pred=model(*ts)+.5
            save_pred(pred,h,w,folder/method/(im['name']+'.png'))
            del pred,ts;torch.cuda.empty_cache();print(method,q,im['name'],flush=True)
        return
    # Fixed-weight interventions; same exact input and tiled inference as QAMR adapter.
    sys.path.insert(0,str(pro));from model_qamr_v12 import QAMRNetBitstreamV11
    from dataset_bitstream_libjpeg import read_jpeg_bitstream
    from benchmark_qamr_recheck import tiled_forward
    model=QAMRNetBitstreamV11(128);checkpoint=torch.load(ck,map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint.get('model',checkpoint.get('state_dict',checkpoint)),strict=True);model.cuda().eval();del checkpoint
    import inspect
    source=inspect.getsource(model.forward)
    for token in ('self.feat_in','corrected_rgb','self.kan','ql_desc','qc_desc','stats','self.freq_post'):
        if token not in source:raise RuntimeError('Model source differs from reviewed architecture: '+token)
    def offset_hook(mod,ins,outs):
        assert len(outs)==2 and outs[0].shape==outs[1].shape==ins[0].shape
        return ins[0],torch.zeros_like(outs[1])
    if method in ('A1','A3'):model.luma_subbin.register_forward_hook(offset_hook)
    if method in ('A2','A3'):model.chroma_subbin.register_forward_hook(offset_hook)
    if method in ('A4','A7'):model.freq_post.register_forward_hook(lambda m,i,v:torch.zeros_like(v))
    if method=='A5':model.kan.register_forward_hook(lambda m,i,v:torch.zeros_like(v))
    current={}; tile_rgb={}
    def remember_rgb(m,i):tile_rgb['value']=i[0]
    def aux(m,i):
        v=i[0];assert v.ndim==4 and v.shape[1]==6 and torch.equal(v[:,:3],tile_rgb['value'])
        current['calls']+=1;return (torch.cat((v[:,:3],v[:,:3]),1),)
    if method in ('A6','A7'):
        model.register_forward_pre_hook(remember_rgb);model.feat_in.register_forward_pre_hook(aux)
    fold={name:i%2 for i,name in enumerate(sorted(im['name'] for im in ims))}
    if method=='A0':
        need_maps='A10' in config_at(o)['ablation'];spatial_sum={};spatial_count={}
        if need_maps:
            for f in (0,1):spatial_sum[f]=np.zeros((128,192,192),np.float64);spatial_count[f]=np.zeros((192,192),np.int64)
        def obs_offset(plane):
            def hook(m,i,out):
                if current.get('collect_tiled',False):accumulate_offsets(current['offsets'],plane,out[1])
            return hook
        model.luma_subbin.register_forward_hook(obs_offset('Y'));model.chroma_subbin.register_forward_hook(obs_offset('C'))
        def obs_cond(m,i,v):
            assert i[0].shape==(1,138) and v.shape==(1,128)
            desc=i[0].detach().cpu().numpy()[0]; cond=v.detach().cpu().numpy()[0]
            if 'descriptor' in current and not np.allclose(current['descriptor'],desc,atol=1e-7,rtol=0):raise RuntimeError('Descriptor varies across tiles')
            current['descriptor']=desc;current['cond_sum']=current.get('cond_sum',0)+cond.astype(np.float64);current['cond_n']=current.get('cond_n',0)+1
        def obs_freq(m,i,v):
            assert v.ndim==4 and v.shape[1]==128
            current['freq_sum']=current.get('freq_sum',0)+v.detach().sum((0,2,3),dtype=torch.float64).cpu().numpy();current['freq_n']=current.get('freq_n',0)+v.shape[0]*v.shape[2]*v.shape[3]
            if need_maps:
                f=fold[current['name']];h,w=v.shape[-2:];assert v.shape[0]==1 and h<=192 and w<=192
                spatial_sum[f][:,:h,:w]+=v[0].detach().float().cpu().numpy();spatial_count[f][:h,:w]+=1
        model.kan.register_forward_hook(obs_cond);model.freq_post.register_forward_hook(obs_freq)
    if method in VARIANTS[8:]:
        same=diagnostics_for(o,ims[0]['dataset'],q);wrong=diagnostics_for(o,ims[0]['dataset'],WRONG_QF[q]);
        if method=='A8':all_q=[diagnostics_for(o,ims[0]['dataset'],qq) for qq in QFS]
        if method=='A10':
            with np.load(folder/'A0_diagnostics/mean_maps.npz',allow_pickle=False) as data:
                maps={f:(data[f'mean{f}'],data[f'count{f}']) for f in (0,1)}
        def donor(m,i):
            v=i[0];assert v.shape==(1,138) and abs(v[0,128].item()-q/100)<1e-6
            d=torch.as_tensor(wrong[current['name']]['descriptor'],device=v.device,dtype=v.dtype).view_as(v);assert abs(d[0,128].item()-WRONG_QF[q]/100)<1e-6
            x=v.clone();sl={'A9':slice(None),'A11':slice(128,129),'A12':slice(129,138),'A13':slice(0,128)}[method];x[:,sl]=d[:,sl];current['calls']+=1;return (x,)
        if method in ('A9','A11','A12','A13'):model.kan.register_forward_pre_hook(donor)
        if method=='A8':
            def mean_cond(m,i,v):
                current['calls']+=1;return torch.as_tensor(current['mean_cond'],device=v.device,dtype=v.dtype).view_as(v)
            model.kan.register_forward_hook(mean_cond)
        if method=='A10':
            def mean_freq(m,i,v):
                current['calls']+=1;mean,count=maps[1-fold[current['name']]];h,w=v.shape[-2:];assert v.shape==(1,128,h,w) and h<=192 and w<=192
                if (count[:h,:w]==0).any():raise RuntimeError('Mean frequency map lacks calibration coverage for target tile')
                return torch.as_tensor(mean[:,:h,:w],device=v.device,dtype=v.dtype).unsqueeze(0)
            model.freq_post.register_forward_hook(mean_freq)
    for im in ims:
        current.clear();current.update(name=im['name'],calls=0,offsets={},collect_tiled=True)
        if method=='A8':
            donors=[v for group in all_q for n,v in group.items() if n!=im['name']];assert len(donors)==4*(len(ims)-1)
            current['mean_cond']=np.mean([v['conditioning_mean'] for v in donors],axis=0)
        jp=folder/'input_jpeg'/(im['name']+'.jpg');rgb=cv2.cvtColor(cv2.imread(str(jp),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        x=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0).cuda()/255
        ql,qc,y,c=read_jpeg_bitstream(str(jp));y=torch.from_numpy(y).float();stats=torch.zeros(10);stats[0]=q/100;stats[1]=y[:1].abs().mean()/1000;stats[2]=y[1:].abs().mean()/50
        ts=[v.unsqueeze(0).cuda() for v in (y,torch.from_numpy(c).float(),torch.from_numpy(ql).float(),torch.from_numpy(qc).float(),stats)]
        with torch.inference_mode():pred=tiled_forward(model,x,*ts,tile_size=192,overlap=32)
        if method in VARIANTS[6:] and current['calls']==0:raise RuntimeError('Intervention hook never executed')
        if method=='A0':
            assert abs(current['descriptor'][128]-q/100)<1e-6
            assert set(current['offsets'])=={'Y','Cb','Cr'}
            current['collect_tiled']=False
            with torch.inference_mode():unique=unique_offsets(model,ts,im['height'],im['width'],im['name']==ims[0]['name'])
            diag=dict(descriptor=current['descriptor'].tolist(),conditioning_mean=(current['cond_sum']/current['cond_n']).tolist(),frequency_channel_mean=(current['freq_sum']/current['freq_n']).tolist(),offsets=pack_offsets(current['offsets']),unique_offsets=pack_offsets(unique),fold=fold[im['name']],scope='actual tiled forward occurrences include overlap and padded blocks; unique_offsets separately uses full padded coefficient context, counting only original extent blocks; partial edge blocks included')
            dump(folder/'A0_diagnostics'/(im['name']+'.json'),diag)
        save_pred(pred,im['height'],im['width'],folder/method/(im['name']+'.png'));del pred,x,ts;tile_rgb.clear();torch.cuda.empty_cache();print(method,q,im['name'],flush=True)
    if method=='A0' and need_maps:
        data={}
        for f in (0,1):
            if not spatial_count[f].any():raise RuntimeError('Empty calibration fold')
            data[f'mean{f}']=(spatial_sum[f]/np.maximum(spatial_count[f],1)[None]).astype(np.float32);data[f'count{f}']=spatial_count[f]
        target=folder/'A0_diagnostics/mean_maps.npz';tmp=target.with_suffix('.tmp')
        with tmp.open('wb') as handle:np.savez_compressed(handle,**data)
        tmp.replace(target)


def save_pred(pred,h,w,path):
    import torch,numpy as np
    from PIL import Image
    if pred.ndim!=4 or pred.shape[:2]!=(1,3) or pred.shape[-2]<h or pred.shape[-1]<w or not torch.isfinite(pred).all():raise RuntimeError('Invalid prediction')
    v=pred[0,:,:h,:w].float().clamp(0,1).permute(1,2,0).cpu().numpy();Image.fromarray(np.rint(v*255).astype(np.uint8)).save(path)

def score(args):
    import torch,numpy as np,pyiqa
    from PIL import Image
    from skimage.metrics import structural_similarity
    from pytorch_msssim import ms_ssim
    import importlib.metadata as md
    o=args.out; folder=args.folder; method=args.method; kind=args.kind
    sys.path.insert(0,str(o/'research/pro/qamr_validation_suite'))
    from validation_core import read_rgb,score_images,pixel_digest
    ims=load(folder/'manifest.json')['images'];q=load(folder/'manifest.json')['qf'];d=ims[0]['dataset']
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    models={n:pyiqa.create_metric(n,device=dev).eval() for n in ('lpips','dists','musiq')}
    # Record exact loaded metric parameters, not just the library version.
    state_hashes={}
    for n,m in models.items():
        h=hashlib.sha256()
        for k,v in sorted(m.state_dict().items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        state_hashes[n]=h.hexdigest()
    weights=o/'provenance/metric_weights';weights.mkdir(parents=True,exist_ok=True)
    for n,model in models.items():
        target=weights/(n+'.pth')
        if not target.exists():
            temp=target.with_suffix('.tmp');torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},temp);temp.replace(target)
    metricmeta=dict(pyiqa=md.version('pyiqa'),pytorch_msssim=md.version('pytorch-msssim'),torch=str(torch.__version__),skimage=md.version('scikit-image'),metric_models=state_hashes,range='RGB uint8 for classical metrics; RGB float [0,1] for neural metrics',ssim='legacy local score cross-checked against skimage Gaussian sigma 1.5, population covariance',ms_ssim='pytorch_msssim defaults, data_range=1, size_average=True',psnr_b='archived validation_core local convention; not interchangeable with literature PSNR-B')
    meta=o/'provenance/metric_protocol.json'
    if meta.exists() and load(meta)!=metricmeta:raise RuntimeError('Metric protocol changed')
    dump(meta,metricmeta)
    # Sanity checks on the exact metric objects before scoring real images.
    with torch.inference_mode():
        z=torch.linspace(0,1,192*192,device=dev).reshape(1,1,192,192).repeat(1,3,1,1)
        ident={n:float(models[n](z,z).item()) for n in ('lpips','dists')}
        ident['ms_ssim']=float(ms_ssim(z,z,data_range=1,size_average=True).item())
        if abs(ident['lpips'])>1e-4 or abs(ident['dists'])>1e-4 or abs(ident['ms_ssim']-1)>1e-5:raise RuntimeError('Metric identity test failed: '+str(ident))
        print('METRIC IDENTITY TEST',ident,flush=True)
    rows=[]
    with torch.inference_mode():
        for im in ims:
            n=im['name'];ref=read_rgb(o/im['source']);h,w=im['height'],im['width'];jp=folder/'input_jpeg'/(n+'.jpg')
            if sha(o/im['source'])!=im['source_sha256'] or pixel_digest(ref)!=im['reference_pixel_sha256'] or sha(jp)!=im['jpeg_sha256']:raise RuntimeError('Reference/input changed')
            if method=='JPEG':
                pred=read_rgb(jp)[:h,:w];path=folder/method/(n+'.png');path.parent.mkdir(exist_ok=True);Image.fromarray(pred).save(path)
            else:path=folder/method/(n+'.png');pred=read_rgb(path)
            if ref.shape!=pred.shape or ref.shape!=(h,w,3) or ref.dtype!=np.uint8 or pred.dtype!=np.uint8:raise RuntimeError('Invalid image shape/type')
            s=score_images(ref,pred);audit=independent_metrics(ref,pred)
            for key,ak in [('psnr_rgb','rgb'),('psnr_y','y'),('psnr_b_local','local_b')]:
                if abs(float(s[key])-audit[ak])>1e-4:raise RuntimeError(f'{key} independent formula mismatch: {n}: local={s[key]} independent={audit[ak]}')
            mse=np.mean((ref.astype(np.float64)-pred.astype(np.float64))**2);ind=10*math.log10(255**2/mse) if mse else float('inf')
            if (math.isfinite(ind) and abs(float(s['psnr_rgb'])-ind)>1e-4) or (not math.isfinite(ind) and float(s['psnr_rgb'])!=99.0):raise RuntimeError(f'PSNR crosscheck failed: {n}, {s}, {ind}')
            ss=structural_similarity(ref,pred,data_range=255,channel_axis=2,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,win_size=11)
            if abs(float(s['ssim_rgb'])-float(ss))>1e-4:raise RuntimeError(f'SSIM crosscheck failed: {n}, local={s["ssim_rgb"]}, skimage={ss}')
            x=torch.from_numpy(pred.transpose(2,0,1).copy()).float().unsqueeze(0).to(dev)/255;y=torch.from_numpy(ref.transpose(2,0,1).copy()).float().unsqueeze(0).to(dev)/255
            if min(h,w)<=160:raise RuntimeError('MS-SSIM default scale requires minimum side >160; no resizing allowed. Choose a prespecified alternative common protocol before scoring.')
            v={k:float(s[k]) for k in ('psnr_rgb','psnr_y','ssim_rgb','psnr_b_local')};v.update(ms_ssim=float(ms_ssim(x,y,data_range=1,size_average=True).item()),lpips=float(models['lpips'](x,y).item()),dists=float(models['dists'](x,y).item()),musiq=float(models['musiq'](x).item()))
            if not all(math.isfinite(z) for z in v.values()):raise RuntimeError('Nonfinite metric')
            if not (0<=v['ms_ssim']<=1.00001 and -1<=v['ssim_rgb']<=1.00001):raise RuntimeError('Invalid SSIM')
            actual_jpeg=folder/method/(n+'.jpg') if method=='JDEC_native_AMP' else jp
            rows.append(dict(dataset=d,qf=q,method=method,protocol=kind,image=n,width=w,height=h,input_sha256=sha(actual_jpeg),reference_sha256=im['reference_pixel_sha256'],output_sha256=sha(path),output_pixel_sha256=pixel_digest(pred),psnr_b_integer_count_audit=audit['integer_count_b'],ssim_skimage=float(ss),ssim_difference=float(v['ssim_rgb']-ss),**v))
            print('SCORE',d,q,method,n,round(v['psnr_rgb'],4),flush=True)
    rows_write(folder/(method+'_scores.csv'),rows)
    marker=dict(count=len(rows),scores_sha256=sha(folder/(method+'_scores.csv')))
    if method=='A0':
        di=folder/'A0_diagnostics';inv={i['name']+'.json':sha(di/(i['name']+'.json')) for i in ims}
        if 'A10' in config_at(o)['ablation']:inv['mean_maps.npz']=sha(di/'mean_maps.npz')
        dump(di/'inventory.json',inv);marker['diagnostic_inventory_sha256']=sha(di/'inventory.json')
    dump(folder/(method+'_complete.json'),marker)

def prune_outputs(o,folder,method,ims,rows):
    if not config_at(o).get('compact'):return
    keep=selected(ims)
    for r in rows:
        if r['image'] in keep:continue
        p=folder/method/(r['image']+'.png')
        if p.exists():
            if sha(p)!=r['output_sha256']:raise RuntimeError('Refusing to prune changed generated output')
            p.unlink()

def job(args,kind,d,q,method):
    o=args.out;folder,ims=prepare_group(o,d,q,kind); marker=folder/(method+'_complete.json');sc=folder/(method+'_scores.csv')
    if marker.exists():
        rows=rows_read(sc);m=load(marker)
        if sha(sc)!=m['scores_sha256'] or len(rows)!=len(ims) or {r['image'] for r in rows}!={i['name'] for i in ims}:raise RuntimeError('Invalid resume scores')
        for r in rows:
            p=folder/method/(r['image']+'.png')
            if p.exists():
                if sha(p)!=r['output_sha256']:raise RuntimeError('Restoration changed')
            elif not config_at(o).get('compact') or r['image'] in selected(ims):raise RuntimeError('Missing retained restoration')
            jp=folder/method/(r['image']+'.jpg') if method=='JDEC_native_AMP' else folder/'input_jpeg'/(r['image']+'.jpg')
            if sha(jp)!=r['input_sha256']:raise RuntimeError('Input changed')
        if method=='A0':
            if sha(folder/'A0_diagnostics'/ 'inventory.json')!=m['diagnostic_inventory_sha256']:raise RuntimeError('A0 diagnostics changed')
            for n,h in load(folder/'A0_diagnostics'/'inventory.json').items():
                if sha(folder/'A0_diagnostics'/n)!=h:raise RuntimeError('A0 diagnostic changed: '+n)
        prune_outputs(o,folder,method,ims,rows)
        print('VERIFIED COMPLETED JOB',kind,d,q,method,flush=True);return
    if free(o)<2*1024**3:raise RuntimeError('Less than 2 GiB free; stop safely')
    common=[sys.executable,'-u',str(o/'qamr_final_evaluation.py'),'--out',str(o),'--folder',str(folder),'--method',method,'--kind',kind]
    if method!='JPEG':run(common+['--internal','worker'],folder/(method+'_inference.log'))
    run(common+['--internal','score'],folder/(method+'_metrics.log'))
    prune_outputs(o,folder,method,ims,rows_read(sc))

def summarize(o):
    import numpy as np
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    from collections import defaultdict
    sys.path.insert(0,str(o/'research/pro/qamr_validation_suite'))
    from validation_core import read_rgb
    allrows=[]
    for p in sorted((o/'work').rglob('*_complete.json')):
        method=p.name[:-len('_complete.json')];allrows+=rows_read(p.parent/(method+'_scores.csv'))
    if not allrows:return
    rows_write(o/'results/per_image_all.csv',allrows)
    gs=defaultdict(list)
    for r in allrows:gs[(r['protocol'],r['dataset'],int(r['qf']),r['method'])].append(r)
    summary=[]
    for (kind,d,q,m),rs in sorted(gs.items()):
        v=dict(protocol=kind,dataset=d,qf=q,method=m,n_images=len(rs))
        for k in METRICS:
            vals=[float(r[k]) for r in rs];v[k]=float(np.mean(vals));v[k+'_std']=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.
        v['max_abs_ssim_crosscheck']=max(abs(float(r['ssim_difference'])) for r in rs);summary.append(v)
    rows_write(o/'results/summary_all.csv',summary)
    for kind in sorted({r['protocol'] for r in summary}):
        rows_write(o/'results'/f'{kind}_summary.csv',[r for r in summary if r['protocol']==kind])
    runtimes=[]
    for p in sorted((o/'work').rglob('*_runtime.json')):
        rel=p.relative_to(o/'work');kind,d,q=rel.parts[:3];runtimes.append(dict(protocol=kind,dataset=d,qf=int(q[2:]),method=p.name[:-len('_runtime.json')],**load(p)))
    if runtimes:rows_write(o/'results/runtime_and_memory.csv',runtimes)
    # Paired bootstrap against all primary competitors; no cross-protocol ranks.
    rng=np.random.default_rng(20261217);stats=[]
    for d in COUNTS:
        for q in QFS:
            ref=gs.get(('shared',d,q,'QAMR'),[])
            if not ref:continue
            for m in ('JPEG','FBCNN','EARN'):
                others=gs.get(('shared',d,q,m),[])
                if not others:continue
                x={r['image']:r for r in ref};y={r['image']:r for r in others};assert x.keys()==y.keys()
                for k in METRICS:
                    vals=np.array([(float(x[n][k])-float(y[n][k]))*(-1 if k in ('lpips','dists') else 1) for n in sorted(x)])
                    bs=vals[rng.integers(0,len(vals),size=(10000,len(vals)))].mean(axis=1)
                    stats.append(dict(dataset=d,qf=q,competitor=m,metric=k,n=len(vals),favourable_mean_delta=float(vals.mean()),std_delta=float(vals.std(ddof=1)),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),wins=int((vals>1e-8).sum()),ties=int((abs(vals)<=1e-8).sum()),losses=int((vals< -1e-8).sum())))
    if stats:rows_write(o/'results/paired_statistics.csv',stats)
    figdir=o/'figures';figdir.mkdir(exist_ok=True)
    for kind in sorted({r['protocol'] for r in summary}):
        for d in COUNTS:
            rr=[r for r in summary if r['protocol']==kind and r['dataset']==d]
            if not rr:continue
            methods=sorted({r['method'] for r in rr})
            for k in METRICS:
                fig,ax=plt.subplots(figsize=(6.8,4.4),layout='constrained')
                for m in methods:
                    a=sorted([r for r in rr if r['method']==m],key=lambda r:r['qf']);ax.plot([r['qf'] for r in a],[r[k] for r in a],marker='o',label=m)
                ax.set(xlabel='JPEG quality factor',ylabel=k.replace('_',' '),title=f'{d} | {kind} | {k}');ax.set_xticks(QFS);ax.grid(alpha=.2);ax.legend(fontsize=8)
                for ext in ('png','pdf'):fig.savefig(figdir/f'{kind}_{d}_{k}.{ext}',dpi=250)
                plt.close(fig)
    # Fixed example names for LIVE1; first three sorted names for other datasets.
    for d in COUNTS:
        for q in QFS:
            folder=o/'work/shared'/d/f'QF{q}'
            if not all((folder/(m+'_complete.json')).exists() for m in BASE):continue
            ims=get_group(o,d,q);names={i['name']:i for i in ims};pick=[n for n in ('buildings','caps','carnivaldolls') if n in names] if d=='LIVE1' else sorted(names)[:3]
            for n in pick:
                im=names[n];ref=read_rgb(o/im['source']);h,w=ref.shape[:2];x0,x1=int(.3*w),int(.65*w);y0,y1=int(.25*h),int(.65*h)
                labels=('Reference',*BASE);fig,ax=plt.subplots(2,len(labels),figsize=(12,5),layout='constrained')
                for j,m in enumerate(labels):
                    a=ref if m=='Reference' else np.array(Image.open(folder/m/(n+'.png')).convert('RGB'));ax[0,j].imshow(a);ax[1,j].imshow(a[y0:y1,x0:x1],interpolation='nearest')
                    from matplotlib.patches import Rectangle
                    ax[0,j].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,edgecolor='red',linewidth=1));ax[0,j].set_title(m)
                    if m!='Reference':
                        rr=next(r for r in gs[('shared',d,q,m)] if r['image']==n);ax[1,j].set_title(f"{float(rr['psnr_rgb']):.2f} dB",fontsize=9)
                    for z in ax[:,j]:z.axis('off')
                fig.suptitle(f'{d} | {n} | QF{q} | identical crop and shared JPEG'); dest=o/'visuals'/d/f'QF{q}';dest.mkdir(parents=True,exist_ok=True)
                for ext in ('png','pdf'):fig.savefig(dest/(n+'.'+ext),dpi=250)
                plt.close(fig)
    # Separate native and ablation galleries; controls split for legibility.
    for d in COUNTS:
        for q in QFS:
            var=tuple(config_at(o)['ablation']);sets=[('ablation','priority',var[:8])]
            if len(var)>8:sets.append(('ablation','controls',('A0',*var[8:])))
            if d=='LIVE1':sets.append(('native_diagnostic','native',('JDEC_native_AMP',)))
            for kind,subset,methods in sets:
                folder=o/'work'/kind/d/f'QF{q}'
                if not all((folder/(m+'_complete.json')).exists() for m in methods):continue
                ims={i['name']:i for i in get_group(o,d,q)}
                for n in sorted(selected(list(ims.values()))):
                    im=ims[n];ref=read_rgb(o/im['source']);h,w=ref.shape[:2]
                    jp=folder/'JDEC_native_AMP'/(n+'.jpg') if kind=='native_diagnostic' else folder/'input_jpeg'/(n+'.jpg')
                    jpeg=read_rgb(jp)[:h,:w];labels=('Reference','Native JPEG' if kind=='native_diagnostic' else 'Shared JPEG',*methods)
                    pictures=[ref,jpeg]+[read_rgb(folder/m/(n+'.png')) for m in methods]
                    x0,x1=int(.3*w),int(.65*w);y0,y1=int(.25*h),int(.65*h)
                    fig,axes=plt.subplots(2,len(labels),figsize=(1.8*len(labels),4.4),layout='constrained')
                    for j,(label,pic) in enumerate(zip(labels,pictures)):
                        axes[0,j].imshow(pic);axes[0,j].set_title(label,fontsize=9);axes[1,j].imshow(pic[y0:y1,x0:x1],interpolation='nearest')
                        if j>=2:
                            rr=next(r for r in gs[(kind,d,q,label)] if r['image']==n);axes[1,j].set_title(f"{float(rr['psnr_rgb']):.2f} dB",fontsize=9)
                        for ax in axes[:,j]:ax.axis('off')
                    fig.suptitle(f'{d} | {n} | QF{q} | {subset}');dest=o/'visuals'/kind/d/f'QF{q}'/subset;dest.mkdir(parents=True,exist_ok=True)
                    for ext in ('png','pdf'):fig.savefig(dest/(n+'.'+ext),dpi=200)
                    plt.close(fig)
    ab=[]; paired=[]; per=[]; off=[]; hist=[]
    for d in COUNTS:
        for q in QFS:
            a=gs.get(('ablation',d,q,'A0'),[])
            if not a:continue
            baseline={r['image']:r for r in a}
            for m in VARIANTS:
                b=gs.get(('ablation',d,q,m),[])
                if not b:continue
                other={r['image']:r for r in b};assert baseline.keys()==other.keys()
                for n in sorted(baseline):
                    assert baseline[n]['input_sha256']==other[n]['input_sha256'] and baseline[n]['reference_sha256']==other[n]['reference_sha256']
                    per.append(dict(dataset=d,qf=q,variant=m,image=n,**{k+'_delta_vs_A0':float(other[n][k])-float(baseline[n][k]) for k in METRICS}))
                ab.append(dict(dataset=d,qf=q,variant=m,description=DESCRIPTIONS[m],**{k+'_delta_vs_A0':float(np.mean([float(other[n][k])-float(baseline[n][k]) for n in baseline])) for k in METRICS}))
                for k in METRICS:
                    vals=np.array([float(other[n][k])-float(baseline[n][k]) for n in sorted(baseline)])
                    boot=vals[rng.integers(0,len(vals),(10000,len(vals)))].mean(1);fav=vals*(-1 if k in ('lpips','dists') else 1);lo,hi=np.quantile(boot,[.025,.975]);eps=1e-8
                    paired.append(dict(dataset=d,qf=q,variant=m,metric=k,n=len(vals),mean_delta=float(vals.mean()),std_delta=float(vals.std(ddof=1)),ci_low=float(lo),ci_high=float(hi),images_improved=int((fav>eps).sum()),ties=int((abs(fav)<=eps).sum()),images_worse=int((fav< -eps).sum()),ci_includes_zero=bool(lo<=0<=hi)))
            folder=o/'work/ablation'/d/f'QF{q}';offset_summary(folder)
            if (folder/'offset_frequency.csv').exists():
                off.extend(dict(dataset=d,qf=q,**r) for r in rows_read(folder/'offset_frequency.csv'))
            agg={}
            for v in diagnostics_for(o,d,q).values():
                for scope,key in [('actual_tiled_occurrences','offsets'),('unique_original_extent_blocks_full_grid','unique_offsets')]:
                    for plane,a in v[key].items():
                        z=agg.setdefault((scope,plane),dict(count=0,total=0.,above=0,hist=np.zeros(10,dtype=np.int64)))
                        z['count']+=sum(a['count']);z['total']+=sum(a['sum_abs']);z['above']+=sum(a['above']);z['hist']+=np.asarray(a['hist']).sum(0)
            for (scope,plane),z in agg.items():
                for j,n in enumerate(z['hist']):hist.append(dict(dataset=d,qf=q,plane=plane,bin_low=j*.05,bin_high=(j+1)*.05,count=int(n),fraction=float(n/z['count']),mean_abs_delta=z['total']/z['count'],fraction_above_005=z['above']/z['count'],scope=scope))
    if ab:rows_write(o/'results/ablation_deltas.csv',ab);rows_write(o/'results/ablation_paired_statistics.csv',paired);rows_write(o/'results/ablation_per_image_deltas.csv',per)
    if off:rows_write(o/'results/offset_frequency.csv',off)
    if hist:
        rows_write(o/'results/offset_distribution.csv',hist)
        for d in COUNTS:
            for q in QFS:
                rr=[r for r in off if r['dataset']==d and r['qf']==q and r['scope']=='unique_original_extent_blocks_full_grid']
                if not rr:continue
                fig,axes=plt.subplots(1,3,figsize=(10,3.7),layout='constrained');vmax=max(float(r['mean_abs_delta']) for r in rr) or 1e-6
                for ax,plane in zip(axes,('Y','Cb','Cr')):
                    m=np.zeros((8,8));
                    for r in rr:
                        if r['plane']==plane:m[int(r['frequency_u']),int(r['frequency_v'])]=float(r['mean_abs_delta'])
                    im=ax.imshow(m,vmin=0,vmax=vmax,cmap='viridis');ax.set(title=plane,xlabel='v',ylabel='u')
                fig.colorbar(im,ax=axes.tolist(),label='Mean |δ| (quantization bins)');fig.suptitle(f'{d} QF{q} | unique original-extent blocks')
                for ext in ('png','pdf'):fig.savefig(figdir/f'offset_heatmap_{d}_QF{q}.{ext}',dpi=250)
                plt.close(fig)
                fig,ax=plt.subplots(figsize=(6.8,4),layout='constrained')
                for plane in ('Y','Cb','Cr'):
                    rrh=[r for r in hist if r['dataset']==d and r['qf']==q and r['plane']==plane and r['scope']=='unique_original_extent_blocks_full_grid'];ax.plot([(r['bin_low']+r['bin_high'])/2 for r in rrh],[r['fraction'] for r in rrh],marker='o',label=plane)
                ax.set(xlabel='|δ| (quantization bins)',ylabel='Fraction of coefficients',title=f'{d} QF{q} | offset magnitude distribution');ax.legend();ax.grid(alpha=.2)
                for ext in ('png','pdf'):fig.savefig(figdir/f'offset_distribution_{d}_QF{q}.{ext}',dpi=250)
                plt.close(fig)
    for d in COUNTS:
        for q in QFS:
            rr=[r for r in paired if r['dataset']==d and r['qf']==q and r['metric']=='psnr_rgb' and r['variant']!='A0']
            if not rr:continue
            rr.sort(key=lambda r:int(r['variant'][1:]));y=np.array([r['mean_delta'] for r in rr]);lo=np.array([r['ci_low'] for r in rr]);hi=np.array([r['ci_high'] for r in rr]);fig,ax=plt.subplots(figsize=(8,5),layout='constrained');ax.errorbar(range(len(rr)),y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='o',capsize=3);ax.axhline(0,color='gray',lw=.8);ax.set(xticks=range(len(rr)),xticklabels=[r['variant'] for r in rr],ylabel='Δ RGB PSNR (dB), intervention − A0',title=f'{d} QF{q}: paired 95% bootstrap CIs');ax.grid(alpha=.2)
            for ext in ('png','pdf'):fig.savefig(figdir/f'ablation_ci_{d}_QF{q}.{ext}',dpi=250)
            plt.close(fig)
    print('RESULTS AND FIGURES UPDATED',flush=True)

def seal(o):
    hashes={str(p.relative_to(o)):sha(p) for p in sorted(o.rglob('*')) if p.is_file() and p.name!='ARCHIVE_SHA256.json' and '__pycache__' not in p.parts and not p.name.endswith('.tmp')}
    dump(o/'ARCHIVE_SHA256.json',hashes);print('Archive manifest created:',len(hashes),'files')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,default=Path.home()/'jpeg_artifact');ap.add_argument('--out',type=Path,required=True);ap.add_argument('--manifest',type=Path);ap.add_argument('--plan',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--verify-archive',action='store_true');ap.add_argument('--summarize-only',action='store_true');ap.add_argument('--compact',action='store_true',help='Retain all scores and hashes, only three fixed visual PNGs per group/method; generated non-gallery PNGs are removed after scoring.');ap.add_argument('--priority-only',action='store_true');ap.add_argument('--ablation-benches',default='LIVE1,BSDS500,Urban100');ap.add_argument('--self-test',action='store_true');ap.add_argument('--no-jdec',action='store_true');ap.add_argument('--shared-jdec',action='store_true',help='Optional separate diagnostic; may run out of GPU memory');ap.add_argument('--internal',choices=('worker','score'));ap.add_argument('--folder',type=Path);ap.add_argument('--method');ap.add_argument('--kind');args=ap.parse_args();args.root=args.root.expanduser().resolve();args.out=args.out.expanduser().resolve();o=args.out
    if args.self_test:return metric_selftest()
    if args.internal:
        if args.internal=='score':return score(args)
        import torch
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter();worker(args);torch.cuda.synchronize()
        dump(args.folder/(args.method+'_runtime.json'),dict(seconds_including_model_load_and_png_export=time.perf_counter()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2,peak_reserved_mib=torch.cuda.max_memory_reserved()/1024**2,gpu=torch.cuda.get_device_name(0),precision='AMP FP16' if args.method=='JDEC_native_AMP' else 'FP32',scope='whole group, not isolated model latency'))
        return
    if args.verify_archive:
        hs=load(o/'ARCHIVE_SHA256.json')
        if not load(o/'provenance/completion.json').get('complete'):raise RuntimeError('Incomplete evaluation archive')
        for n,h in hs.items():
            if sha(o/n)!=h:raise RuntimeError('Archive hash mismatch: '+n)
        print('ARCHIVE FILE HASHES VERIFIED:',len(hs),'files; does NOT prove all dependencies or training history are archived');return
    if args.summarize_only:return summarize(o)
    args.manifest=(args.manifest or ((o/'provenance/original_calibration.json') if args.resume and (o/'provenance/original_calibration.json').is_file() else args.root/'pro/qamr_validation_20261118_124900/calibration/manifest.json')).expanduser().resolve()
    m,groups=groups_from(args.manifest)
    abds=tuple(dict.fromkeys(args.ablation_benches.split(',')));variants=PRIORITY if args.priority_only else VARIANTS
    if not abds or any(d not in COUNTS for d in abds):ap.error('Invalid ablation datasets')
    pixels=sum(int(i['height'])*int(i['width']) for g in groups for i in g['images']);abpix=sum(int(i['height'])*int(i['width']) for g in groups if g['dataset'] in abds for i in g['images']);lp=sum(int(i['height'])*int(i['width']) for g in groups if g['dataset']=='LIVE1' for i in g['images']);maxgroup=max(sum(int(i['height'])*int(i['width']) for i in g['images']) for g in groups)
    map_budget=(len(abds)*4*2*128*192*192*4 if 'A10' in variants else 0);diagnostic_budget=256*1024**2
    if args.compact:
        gallery=sum(int(i['height'])*int(i['width']) for g in groups for i in g['images'] if i['name'] in selected(g['images'] and [dict(z,dataset=g['dataset']) for z in g['images']]))
        estimated=int(3*(maxgroup+gallery*(4+len(variants)+2))*1.15+4.5*1024**3+map_budget+diagnostic_budget)
    else:estimated=int(3*(pixels*4+abpix*len(variants)+(lp if not args.no_jdec else 0)+(pixels if args.shared_jdec else 0))*1.15+6*1024**3+map_budget+diagnostic_budget)
    ancestor=o
    while not ancestor.exists():ancestor=ancestor.parent
    print(f'Planned: 1316 shared image-QF cases; 5264 primary scored outputs; {sum(COUNTS[d] for d in abds)*4*len(variants)} ablation cases; native JDEC {0 if args.no_jdec else 116}; compact={args.compact}; estimated working space {estimated/1024**3:.2f} GiB; free {free(ancestor)/1024**3:.2f} GiB',flush=True)
    small=[(g['dataset'],g['qf'],i['name'],i['height'],i['width']) for g in groups for i in g['images'] if min(i['height'],i['width'])<=160]
    if small:print('MS-SSIM size blockers:',small[:20],flush=True)
    if args.plan:return
    if small:raise RuntimeError('Default 5-scale MS-SSIM size blocker; do not resize or silently omit cases')
    metric_selftest()
    config=dict(manifest_sha256=sha(args.manifest),protocol_id=m['protocol_id'],no_jdec=args.no_jdec,shared_jdec=args.shared_jdec,script_sha256=sha(Path(__file__)),primary=list(BASE),ablation=list(variants),ablation_datasets=list(abds),qfs=list(QFS),compact=args.compact,interventions=DESCRIPTIONS)
    if o.exists() and any(o.iterdir()):
        if not args.resume or not (o/'provenance/config.json').exists():raise RuntimeError('Use a fresh output directory or --resume for same configuration')
        if load(o/'provenance/config.json')!=config:raise RuntimeError('Resume configuration changed')
    else:
        if free(ancestor)<estimated:raise RuntimeError('Insufficient space for requested archive; choose external SSD or free backed-up space first. --compact keeps per-image scores/hashes and only fixed gallery PNGs; it does not keep all restorations.')
        o.mkdir(parents=True,exist_ok=True);dump(o/'provenance/config.json',config)
    if not (o/'provenance/source_hashes.json').exists():archive(args,m,groups)
    verify_sources(o)
    for im in load(o/'provenance/inputs.json'):
        if sha(o/im['source'])!=im['source_sha256'] or sha(o/im['jpeg_path'])!=im['jpeg_sha256']:raise RuntimeError('Archived input changed: '+im['name'])
    dump(o/'provenance/ablation_protocol.json',dict(variants=DESCRIPTIONS,wrong_qf=WRONG_QF,descriptor_indices={'tables':[0,128],'qf':[128,129],'statistics':[129,138]},offset_scope='actual tiled occurrences incl overlap/padding plus unique original-extent blocks using full padded-grid context, two-block halo independently checked',mean_controls='A8 mean across four QFs of other images in same dataset; A10 cross-fitted same-dataset/QF mean tile-relative spatial feature map, alternate image fold; no resizing or own-image leakage',bootstrap='10000 paired image resamples, percentile 95%, unadjusted; intervention minus A0',metric='local PSNR-B legacy fractional counts, integer-count audit separately'))
    for d in COUNTS:
        for q in QFS:
            for method in BASE:job(args,'shared',d,q,method)
    summarize(o)
    if not args.no_jdec:
        for q in QFS:job(args,'native_diagnostic','LIVE1',q,'JDEC_native_AMP')
    # All A0 groups first: donor descriptors from observed alternate-QF input.
    for d in abds:
        for q in QFS:
            job(args,'ablation',d,q,'A0')
            a=rows_read(o/'work/ablation'/d/f'QF{q}'/'A0_scores.csv');b=rows_read(o/'work/shared'/d/f'QF{q}'/'QAMR_scores.csv')
            x={r['image']:r['output_pixel_sha256'] for r in a};y={r['image']:r['output_pixel_sha256'] for r in b}
            if x!=y:raise RuntimeError(f'A0 differs from shared QAMR: {d} QF{q}')
    for d in abds:
        for q in QFS:
            for method in variants[1:]:job(args,'ablation',d,q,method)
    summarize(o)
    if args.shared_jdec:
        for d in COUNTS:
            for q in QFS:job(args,'shared_jdec_diagnostic',d,q,'JDEC')
    verify_sources(o);summarize(o)
    final=rows_read(o/'results/per_image_all.csv');expected=set()
    for im in load(o/'provenance/inputs.json'):
        d,q,n=im['dataset'],im['qf'],im['name']
        expected.update(('shared',d,q,m,n) for m in BASE)
        if d in abds:expected.update(('ablation',d,q,m,n) for m in variants)
        if d=='LIVE1' and not args.no_jdec:expected.add(('native_diagnostic',d,q,'JDEC_native_AMP',n))
        if args.shared_jdec:expected.add(('shared_jdec_diagnostic',d,q,'JDEC',n))
    actual={(r['protocol'],r['dataset'],int(r['qf']),r['method'],r['image']) for r in final}
    if actual!=expected or len(final)!=len(expected):raise RuntimeError('Final experiment inventory differs from plan')
    dump(o/'provenance/completion.json',dict(primary_cases=5264,ablation_cases=sum(COUNTS[d] for d in abds)*4*len(variants),retention="gallery PNG only, all scores and output hashes" if args.compact else "all PNGs",native_jdec_cases=0 if args.no_jdec else 116,shared_jdec_cases=1316 if args.shared_jdec else 0,complete=True,limitations=['New fixed-weight ablations, not retrained controls','Offset statistics distinguish actual tiled occurrences from unique full-grid original-extent blocks','A8/A10 use other-image test-set descriptive means, not training-calibrated means; A10 tile-relative spatial map','JDEC native preprocessing AMP not paired with shared inputs','Historical training dataset and optimizer provenance not fully archived; metric state dictionaries saved but offline construction not tested','No clean install or independent hardware validation performed']));seal(o);print('FINAL EVALUATION COMPLETE')

if __name__=='__main__':main()
