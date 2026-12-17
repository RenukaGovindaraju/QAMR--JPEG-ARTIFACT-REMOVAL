"""
losses_sota_v11.py — Multi-Domain Loss with Blended Pixel Loss, 8x8 Boundary Seam Step Penalty,
Sub-Bin Hinge Regularization, and Physical YCbCr Chroma Loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def rgb_to_ycbcr01(x):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    y  =  0.299000 * r + 0.587000 * g + 0.114000 * b
    cb = -0.168736 * r - 0.331264 * g + 0.500000 * b + 0.5
    cr =  0.500000 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


class MultiDomainLossV11(nn.Module):
    def __init__(self, a_ssim=0.10, a_fft=0.03, a_bnd=0.15, a_off=0.05, a_chroma=0.15, a_dct=0.0):
        super().__init__()
        self.a_ssim = a_ssim
        self.a_fft = a_fft
        self.a_bnd = a_bnd
        self.a_off = a_off
        self.a_chroma = a_chroma
        self.a_dct = a_dct

    def forward(self, pred, gt, off_y=None, tgt_off_y=None, corrected_rgb=None):
        diff = pred - gt
        # Blended 0.8 Charbonnier + 0.2 MSE directly optimizing PSNR
        l_pix = 0.8 * torch.sqrt(diff * diff + 1e-6).mean() + 0.2 * torch.mean(diff * diff)

        # 8x8 Boundary Seam Step Discontinuity Loss (Directly eliminates BEF in PSNR-B)
        nh = min(pred[:, :, 8::8, :].shape[2], pred[:, :, 7:-1:8, :].shape[2])
        nw = min(pred[:, :, :, 8::8].shape[3], pred[:, :, :, 7:-1:8].shape[3])
        pv = (pred[:, :, 8::8, :][:, :, :nh] - pred[:, :, 7:-1:8, :][:, :, :nh]).abs()
        ph = (pred[:, :, :, 8::8][:, :, :, :nw] - pred[:, :, :, 7:-1:8][:, :, :, :nw]).abs()
        gv = (gt[:, :, 8::8, :][:, :, :nh] - gt[:, :, 7:-1:8, :][:, :, :nh]).abs()
        gh = (gt[:, :, :, 8::8][:, :, :, :nw] - gt[:, :, :, 7:-1:8][:, :, :, :nw]).abs()
        l_bnd = F.l1_loss(pv, gv) + F.l1_loss(ph, gh)

        # Sub-bin Hinge Regularization preventing out-of-interval saturation
        l_off = torch.zeros_like(l_pix)
        if off_y is not None:
            violation = F.relu(torch.abs(off_y) - 0.5)
            l_off = torch.mean(violation ** 2)
            if tgt_off_y is not None:
                l_off = l_off + F.smooth_l1_loss(off_y, tgt_off_y)

        # Physical Chroma Loss in YCbCr space
        l_chroma = torch.zeros_like(l_pix)
        if self.a_chroma > 0:
            pred_ycc = rgb_to_ycbcr01(pred)
            gt_ycc = rgb_to_ycbcr01(gt)
            l_chroma = F.smooth_l1_loss(pred_ycc[:, 1:3], gt_ycc[:, 1:3])
            if corrected_rgb is not None:
                l_chroma = l_chroma + 0.5 * F.smooth_l1_loss(rgb_to_ycbcr01(corrected_rgb)[:, 1:3], gt_ycc[:, 1:3])

        total = l_pix + self.a_bnd * l_bnd + self.a_off * l_off + self.a_chroma * l_chroma
        return total, l_pix, l_bnd, l_off, l_chroma
