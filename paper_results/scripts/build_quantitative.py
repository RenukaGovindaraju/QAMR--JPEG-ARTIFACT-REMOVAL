"""Generate literature comparisons and separate matched-input graphs, without inference."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict
P=Path(__file__).resolve().parent
D={'LIVE1':29,'BSDS500':200,'Urban100':100}; Q=(10,20,30,40)
M=['JPEG','QGAC','FBCNN','ARCRL','EARN','DAGN','JDEC','HQGN','QAMR']
K=['psnr_rgb','psnr_y','ssim_rgb','psnr_b_local','ms_ssim','lpips','dists','musiq']
labels=dict(zip(K,['RGB PSNR (dB)','Y-PSNR (dB)','RGB SSIM','Local PSNR-B (dB)','MS-SSIM','LPIPS','DISTS','MUSIQ']))
labels.update(psnr_b_reported='PSNR-B (reported / local)',codi_iqa='CoDI-IQA')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
def write(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def lit(file,qs,keys):
 rows=[]
 for line in (P/file).read_text().splitlines():
  t=line.split()
  if len(t)==1:d=t[0];continue
  assert len(t)==1+len(qs)*len(keys)
  for j,q in enumerate(qs):rows.append(dict(dataset=d,qf=q,method=t[0],source='HQGN paper (published)',**dict(zip(keys,map(float,t[1+j*len(keys):1+(j+1)*len(keys)])))))
 return rows

def main():
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path.home()/'QAMR_FINAL_V2');a.add_argument('--out',type=Path);a=a.parse_args();root=a.root;out=a.out or root/'paper_results/quantitative';out.mkdir(parents=True,exist_ok=True)
 local=[]; allrows=[]
 for d,n in D.items():
  for q in Q:
   hashes=None
   for m in ['JPEG','FBCNN','EARN','QAMR']:
    f=root/'work/shared'/d/f'QF{q}';p=f/f'{m}_scores.csv';mark=json.loads((f/f'{m}_complete.json').read_text());r=read(p);assert mark['count']==len(r)==n and digest(p)==mark['scores_sha256'];assert len({x['image'] for x in r})==n
    assert all(x['dataset']==d and int(x['qf'])==q and x['method']==m and x['protocol']=='shared' for x in r)
    h={x['image']:(x['input_sha256'],x['reference_sha256']) for x in r};assert hashes is None or hashes==h;hashes=h
    assert all(math.isfinite(float(x[k])) for x in r for k in K)
    local.append(dict(dataset=d,qf=q,method=m,source='Local shared input',n_images=n,**{k:statistics.mean(float(x[k]) for x in r) for k in K}));allrows.extend(r)
 assert len(allrows)==5264
 t1=lit('hqgn_table1.txt',Q,['psnr_rgb','ssim_rgb','psnr_b_reported']);t2=lit('hqgn_table2.txt',(5,10,20),['lpips','dists','musiq','codi_iqa']);assert len(t1)==96 and len(t2)==48
 ours=[dict(r,psnr_b_reported=r['psnr_b_local']) for r in local if r['method']=='QAMR'];comp=t1+ours;per=t2+[r for r in ours if r['dataset']!='BSDS500' and r['qf'] in (10,20)]
 write(out/'all_local_means.csv',local);write(out/'HQGN_Table1_plus_QAMR.csv',comp);write(out/'HQGN_Table2_plus_QAMR.csv',per)
 plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42,'font.size':10})
 colors=plt.get_cmap('tab10').colors;markers=['o','s','^','v','D','P','X','<','*']
 def plot(rows,datasets,metrics,qs,prefix,caption):
  for key in metrics:
   for d in datasets:
    fig,ax=plt.subplots(figsize=(7.4,4.9));fig.subplots_adjust(bottom=.24,top=.89,left=.14,right=.97)
    for j,m in enumerate(M):
     rr=sorted([r for r in rows if r['dataset']==d and r['method']==m and key in r],key=lambda r:r['qf'])
     if not rr:continue
     published=rr[0]['source'].startswith('HQGN paper');ax.plot([r['qf'] for r in rr],[r[key] for r in rr],label=m+(' (P)' if published else ' (L)'),ls='--' if published else '-',marker=markers[j],color=colors[j],lw=2.5 if m=='QAMR' else 1.35,ms=7 if m=='QAMR' else 4)
    ax.set(title=d+' | '+labels[key],xlabel='JPEG quality factor',ylabel=labels[key],xticks=qs);ax.grid(alpha=.2);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=5,fontsize=8,frameon=False);fig.text(.5,.018,caption,ha='center',fontsize=8)
    for ext in ('png','svg','pdf'):fig.savefig(out/f'{prefix}_{d}_{key}.{ext}',dpi=300)
    plt.close(fig)
 plot(comp,D,['psnr_rgb','ssim_rgb','psnr_b_reported'],Q,'literature','P: HQGN Table 1; L: local QAMR. Independent protocols; PSNR-B equivalence unverified.' )
 plot(per,['LIVE1','Urban100'],['lpips','dists','musiq','codi_iqa'],[5,10,20],'perceptual','P: HQGN Table 2; L: local QAMR. Missing measurements are not imputed.')
 plot(local,D,K,Q,'shared','L: identical JPEG bytes; QAMR additionally receives bitstream and QF.')
 (out/'PROTOCOL.txt').write_text('HQGN: Liu et al., JVCIR 118 (2026) 104818, DOI 10.1016/j.jvcir.2026.104818, Tables 1 and 2.\nPublished methods and local QAMR are independent evaluations. PSNR-B local convention is not established equivalent to HQGN. Local QAMR has bitstream and QF access. QAMR QF5 and CoDI-IQA not included because not verified in V2. Native JDEC is not a shared-input baseline; three visual examples are not a dataset mean.\n48 local groups and 5264 records checked against completion markers, matching reference/input hashes, and finite metrics.\n')
 print('Verified 48 primary groups / 5264 records. Quantitative outputs:',out)
if __name__=='__main__':main()
