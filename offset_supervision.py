"""Raster-aligned approximate JPEG targets for new experiments."""
import math
import torch
import torch.nn.functional as F

def make_dct(device,dtype):
    D=torch.empty(8,8,device=device,dtype=dtype)
    for k in range(8):
        for i in range(8):
            D[k,i]=math.cos(math.pi*(2*i+1)*k/16)
    D[0]*=1/math.sqrt(2); D*=math.sqrt(2/8)
    return D

def gt_offsets(gt_rgb,y_q,c_q,ql,qc):
    B,_,H,W=gt_rgb.shape
    D=make_dct(gt_rgb.device,gt_rgb.dtype)
    x=gt_rgb*255
    R,G,Bc=x[:,0:1],x[:,1:2],x[:,2:3]
    Y=.299*R+.587*G+.114*Bc
    Cb=-.168736*R-.331264*G+.5*Bc+128
    Cr=.5*R-.418688*G-.081312*Bc+128
    CC=F.avg_pool2d(torch.cat([Cb,Cr],1),2)

    def dctq(z,q):
        b,c,h,w=z.shape
        p=(z-128).view(b,c,h//8,8,w//8,8).permute(0,1,2,4,3,5)
        co=torch.einsum("ij,bcxyjk,kl->bcxyil",D,p,D.t())
        co=co.permute(0,1,4,5,2,3).reshape(b,c*64,h//8,w//8)
        return co/(q.view(b,c*64,1,1)+1e-6)

    ql=ql.view(B,64); qc=qc.view(B,64)
    qc128=torch.cat([qc,qc],1)
    ty=dctq(Y,ql)
    tc=dctq(CC,qc128)
    ry=ty-y_q
    rc=tc-c_q
    my=(ry.abs()<0.5).float()
    mc=(rc.abs()<0.5).float()
    return ry.clamp(-.5,.5),rc.clamp(-.5,.5),my,mc,Y/255
