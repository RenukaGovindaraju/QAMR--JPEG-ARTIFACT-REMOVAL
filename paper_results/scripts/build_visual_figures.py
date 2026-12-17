import argparse,csv,json,hashlib,math,zipfile,io
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from skimage.metrics import structural_similarity

def main():
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=Path(__file__).with_name('QAMR_FINAL_VISUALS.zip'));p.add_argument('--out',type=Path,default=Path(__file__).with_name('QAMR_Publication_Figures'));a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 z=zipfile.ZipFile(a.archive);base='work/shared/LIVE1/QF10/';read=z.read;sha=lambda b:hashlib.sha256(b).hexdigest();img=lambda b:Image.open(io.BytesIO(b)).convert('RGB');manifest=json.loads(read(base+'manifest.json'));rows=list(csv.DictReader(io.StringIO(read('visual_metrics.csv').decode())));methods=['JPEG','FBCNN','EARN','JDEC','QAMR'];metrics=[('psnr_rgb','RGB PSNR (dB)',4),('psnr_y','Y-PSNR (dB)',4),('ssim_rgb','SSIM',4),('ms_ssim','MS-SSIM',4),('psnr_b_local','PSNR-B* (dB)',4),('lpips','LPIPS',4),('dists','DISTS',4),('musiq','MUSIQ',2)];assert len(rows)==15; lookup={(r['image'],r['method']):r for r in rows};assert len(lookup)==15
 for m in methods:
  b=read(base+m+'_scores.csv');marker=json.loads(read(base+m+'_complete.json'));assert marker['count']==3 and sha(b)==marker['scores_sha256'];assert list(csv.DictReader(io.StringIO(b.decode())))==[r for r in rows if r['method']==m]
 # Identical coordinates for all six columns; chosen from reference only to show the same subject areas as prior manuscript.
 rois={'0003_buildings':(228,30,240,160),'0004_caps':(268,133,240,160),'0005_carnivaldolls':(165,112,240,160)}
 metadata=[]; audit=[]
 plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','pdf.fonttype':42})
 for num,im in enumerate(manifest['images'],5):
  n=im['name'];title=n.split('_',1)[1];w,h=im['width'],im['height'];refb=read(im['source']);jb=read(base+'input_jpeg/'+n+'.jpg');assert sha(refb)==im['source_sha256'] and sha(jb)==im['jpeg_sha256'];ref=img(refb);coded=img(jb).size;assert ref.size==(w,h);raw=3*w*h;bpp=8*len(jb)/(w*h);cr=raw/len(jb);x,y,rw,rh=rois[n];assert x+rw<=w and y+rh<=h
  images=[ref]; labels=[f'{w} × {h} px\nBMP: {len(refb)/1024:.3f} KiB\nRaw RGB: {raw/1024:.3f} KiB']; rr=[]
  for m in methods:
   r=lookup[n,m];b=read(base+m+'/'+n+'.png');assert sha(b)==r['output_sha256'];assert r['input_sha256']==im['jpeg_sha256'] and r['reference_sha256']==im['reference_pixel_sha256'];v=img(b);assert v.size==(w,h);ar=np.asarray(ref,dtype=float);av=np.asarray(v,dtype=float);ps=10*math.log10(255**2/np.mean((ar-av)**2));ss=structural_similarity(np.asarray(ref),np.asarray(v),data_range=255,channel_axis=2,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,win_size=11);assert abs(ps-float(r['psnr_rgb']))<1e-4 and abs(ss-float(r['ssim_rgb']))<1e-4;assert all(math.isfinite(float(r[k])) for k,_,_ in metrics);audit.append(dict(image=n,method=m,output_sha256=sha(b),rgb_psnr_recomputed=ps,ssim_recomputed=ss));images.append(v);rr.append(r)
   if m=='JPEG':labels.append(f'Scored: {w} × {h} px\nCoded: {coded[0]} × {coded[1]} px\nJPEG: {len(jb):,} B ({len(jb)/1024:.3f} KiB)\nCR: {cr:.2f}:1  |  {bpp:.5f} bpp')
   else:labels.append(f'{w} × {h} px\nPNG: {len(b)/1024:.3f} KiB\n({len(b):,} bytes)')
  metadata.append(dict(image=n,width=w,height=h,coded_width=coded[0],coded_height=coded[1],jpeg_bytes=len(jb),jpeg_KiB=len(jb)/1024,bpp_original=bpp,bpp_coded=8*len(jb)/(coded[0]*coded[1]),CR_raw_RGB=cr,roi_xywh=[x,y,rw,rh]))
  fig=plt.figure(figsize=(15,8.5),facecolor='white');fig.text(.5,.968,f'LIVE1 · {title} · QF 10',ha='center',fontsize=19,weight='bold');fig.text(.5,.925,'Single-compressed color JPEG | identical input bitstream and matched crop',ha='center',fontsize=11)
  left=.025;gap=.012;cw=(.95-5*gap)/6
  for i,(v,label,m) in enumerate(zip(images,labels,['Ground truth']+methods)):
   l=left+i*(cw+gap);fig.text(l+cw/2,.88,m+(' (ours)' if m=='QAMR' else ''),ha='center',fontsize=14,weight='bold');ax=fig.add_axes([l,.655,cw,.207]);ax.imshow(v,interpolation='nearest');ax.add_patch(Rectangle((x-.5,y-.5),rw,rh,fill=False,edgecolor='#e32424',linewidth=1.5));ax.axis('off');fig.text(l+cw/2,.644,label,ha='center',va='top',fontsize=10,linespacing=1.25)
   ax=fig.add_axes([l,.345,cw,.188]);ax.imshow(v.crop((x,y,x+rw,y+rh)),interpolation='nearest');ax.axis('off')
   if i==0:
    fig.text(l+cw/2,.327,'Matched reference crop\nReference metrics not scored',ha='center',va='top',fontsize=10,linespacing=1.4)
   else:
    r=rr[i-1]
    for j,(key,label,d) in enumerate(metrics):
     val=float(r[key]);vals=[float(t[key]) for t in rr];best=min(vals) if key in ('lpips','dists') else max(vals);fig.text(l+.006,.325-j*.032,label,fontsize=9.5,va='top');fig.text(l+cw-.006,.325-j*.032,f'{val:.{d}f}',ha='right',fontsize=10,va='top',weight='bold' if val==best else 'normal')
  fig.text(.5,.052,'All metrics use full original image extent; bold = best measured value among the five evaluated outputs. *Local PSNR-B convention.',ha='center',fontsize=10)
  fig.text(.5,.027,'CR = raw 8-bit RGB bytes / JPEG bytes; bpp uses original pixels. PNG sizes describe lossless export, not coding rate. KiB = 1024 bytes.',ha='center',fontsize=10)
  stem=a.out/f'Figure_{num}_{title}_QF10';fig.savefig(str(stem)+'.png',dpi=300);fig.savefig(str(stem)+'.svg');fig.savefig(str(stem)+'.pdf',dpi=300);plt.close(fig)
 (a.out/'metadata.json').write_text(json.dumps(metadata,indent=2));(a.out/'verification.json').write_text(json.dumps(audit,indent=2));(a.out/'visual_metrics.csv').write_bytes(read('visual_metrics.csv'));print('Verified 15 output file hashes, 3 input and reference hashes, 15 PSNR and SSIM pairs, 120 finite metric values.')
if __name__=='__main__':main()
