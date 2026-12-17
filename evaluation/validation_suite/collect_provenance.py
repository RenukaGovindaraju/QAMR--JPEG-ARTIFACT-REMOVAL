#!/usr/bin/env python3
"""Read trusted local checkpoint metadata and identify current source revisions.

No inference, training, source modification, or historical-source inference.
Use this after the first audit if original training details remain unclear.
"""
import argparse
import ast
import json
from pathlib import Path
from validation_core import atomic_json,sha256,utc_now


def script_defaults(path):
    out={}
    if not path.is_file():return out
    try:tree=ast.parse(path.read_text())
    except (SyntaxError,UnicodeError):return out
    for node in ast.walk(tree):
        if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or node.func.attr!='add_argument':continue
        names=[]
        for arg in node.args:
            try:value=ast.literal_eval(arg)
            except (ValueError,TypeError):continue
            if isinstance(value,str):names.append(value)
        for kw in node.keywords:
            if kw.arg=='default':
                try:value=ast.literal_eval(kw.value)
                except (ValueError,TypeError):value=ast.unparse(kw.value)
                for name in names:out[name]=value
    return out


def main():
    root=Path.home()/'jpeg_artifact'
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint',type=Path,default=root/'project/checkpoints/v12_etaexp_qc01_20261015_best.pth')
    ap.add_argument('--project',type=Path,default=root/'pro')
    ap.add_argument('--overlap-report',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists():raise FileExistsError('Use a new provenance output filename')
    import torch
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if not isinstance(checkpoint,dict):raise ValueError('Expected a checkpoint dictionary')
    state=checkpoint.get('model',checkpoint.get('state_dict',{}))
    metadata={k:v for k,v in checkpoint.items() if k not in ['model','state_dict','optimizer','scheduler','scaler']
              and not torch.is_tensor(v)}
    sources={}
    for name in ['train_qamr_v12.py','train_qamr_v12_finetune_etaexp.py',
                 'model_qamr_v12.py','cubic_bspline_kan.py','dataset_bitstream_libjpeg.py',
                 'losses_sota_v11.py','losses_joint_metric_etaexp.py','losses_qc_experiment.py',
                 'offset_supervision.py','offset_supervision.py.before_order_fix',
                 'benchmark_qamr_recheck.py','psnrb_ijcn.py']:
        path=args.project/name
        sources[name]={'exists':path.is_file(),'sha256':sha256(path) if path.is_file() else None}
        if name.startswith('train_'):sources[name]['script_defaults']=script_defaults(path)
    reported=checkpoint.get('source_checkpoint')
    candidates=[]
    if isinstance(reported,str):
        p=Path(reported).expanduser()
        options=[p] if p.is_absolute() else [args.project/p,args.checkpoint.parent/p,args.checkpoint.parent/p.name]
        candidates=[{'path':str(p.absolute()),'exists':p.is_file(),
                     'sha256':sha256(p) if p.is_file() else None} for p in options]
    audit=json.loads(args.overlap_report.read_text()) if args.overlap_report else None
    result={'created_utc':utc_now(),'checkpoint_path':str(args.checkpoint.absolute()),
            'checkpoint_sha256':sha256(args.checkpoint),'checkpoint_metadata':metadata,
            'state_entries':len(state),'tensor_elements_including_buffers':sum(v.numel() for v in state.values() if torch.is_tensor(v)),
            'reported_source_checkpoint':reported,'source_checkpoint_candidates':candidates,
            'current_sources':sources,'current_overlap_report':audit,
            'interpretation':'Script defaults and current file hashes do not prove the original run configuration or historical helper revision. '
                             'Dataset source names and base-stage records still require original logs or author documentation.'}
    # Metadata should normally be JSON scalars/dicts; preserve exceptional values as descriptions.
    result=json.loads(json.dumps(result,default=str))
    atomic_json(args.out,result)
    print('Saved',args.out)


if __name__=='__main__':main()
