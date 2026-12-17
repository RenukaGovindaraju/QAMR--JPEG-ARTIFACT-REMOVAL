"""
model_qamr_v11.py — Complete QAMR-V11 Architecture with Directional Quantization-Aware
Sub-Bin Offset Guidance (QACSR) and Full Chrominance-to-RGB Differentiable Reconstruction.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from cubic_bspline_kan import TrueCubicBSplineKANLayer

_USE_CHECKPOINT = True


def _make_dct_matrix_torch():
    n = 8
    D = torch.zeros(n, n, dtype=torch.float32)
    for k in range(n):
        for i in range(n):
            D[k, i] = math.cos(math.pi * (2 * i + 1) * k / (2 * n))
    D[0] *= 1.0 / math.sqrt(2.0)
    D *= math.sqrt(2.0 / n)
    return D


class DirectionalQuantAwareOffset(nn.Module):
    """
    Quantization-aware directional inter-block sub-bin correction (QACSR).
    Inputs:
        xq : [B, C, Hb, Wb] (C=64 for luma, C=128 for chroma)
        q  : [B, C, Hb, Wb] (quantization step map)
    Output:
        corrected : xq + offset
        offset    : bounded sub-bin residual in (-0.5, +0.5)
    """
    def __init__(
        self,
        channels=64,
        coef_dim=8,
        block_dim=64,
        hidden=64,
        kan_intervals=8,
    ):
        super().__init__()
        self.channels = channels
        self.coef_dim = coef_dim
        self.block_dim = block_dim

        # QI-SBR: learnable quantization-step modulation.
        # sigmoid(-2.944439) ~= 0.05, so V12 starts very close to V11.
        self.alpha_logit = nn.Parameter(torch.tensor(-2.944439))

        # Per-coefficient descriptor encoder (8 raw features -> coef_dim)
        self.coef_encoder = nn.Sequential(
            nn.Linear(8, coef_dim),
            nn.GELU(),
            nn.Linear(coef_dim, coef_dim),
        )

        # Compress all coefficient descriptors into one block descriptor
        self.block_pool = nn.Sequential(
            nn.Linear(channels * coef_dim, block_dim),
            nn.GELU(),
        )

        # Directional inter-block context: center + (L-C) + (R-C) + (U-C) + (D-C) -> 5 * block_dim
        self.direction_proj = nn.Sequential(
            nn.Conv2d(block_dim * 5, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
        )

        # Frequency-specific learnable position embedding
        self.freq_embed = nn.Parameter(torch.zeros(1, channels, coef_dim))
        nn.init.normal_(self.freq_embed, std=0.02)

        # Cubic B-Spline KAN non-linear mapping
        self.kan1 = TrueCubicBSplineKANLayer(
            coef_dim + hidden,
            hidden,
            kan_intervals,
            (-1.0, 1.0),
        )
        self.kan2 = TrueCubicBSplineKANLayer(
            hidden,
            1,
            kan_intervals,
            (-1.0, 1.0),
        )

    def _shift(self, x, dh, dw):
        """Non-circular directional spatial block shift."""
        B, C, H, W = x.shape
        out = torch.zeros_like(x)

        h_src0 = max(0, -dh)
        h_src1 = min(H, H - dh)
        w_src0 = max(0, -dw)
        w_src1 = min(W, W - dw)

        h_dst0 = max(0, dh)
        h_dst1 = min(H, H + dh)
        w_dst0 = max(0, dw)
        w_dst1 = min(W, W + dw)

        if h_src1 > h_src0 and w_src1 > w_src0:
            out[:, :, h_dst0:h_dst1, w_dst0:w_dst1] = x[:, :, h_src0:h_src1, w_src0:w_src1]
        return out

    def forward(self, xq, q):
        B, C, H, W = xq.shape
        device = xq.device
        dtype = xq.dtype

        # 1. 2D Frequency Coordinates (u, v) in [0, 1]
        u = torch.arange(8, device=device, dtype=dtype) / 7.0
        v = torch.arange(8, device=device, dtype=dtype) / 7.0
        uu, vv = torch.meshgrid(u, v, indexing="ij")
        freq = torch.stack([uu, vv], dim=-1).reshape(64, 2)
        if C == 128:
            freq = freq.repeat(2, 1)
        freq = freq[:C]

        u_map = freq[:, 0].view(1, C, 1, 1).expand(B, C, H, W)
        v_map = freq[:, 1].view(1, C, 1, 1).expand(B, C, H, W)

        # 2. Numerically stable coefficient descriptors
        xq_scaled = torch.tanh(xq / 32.0)
        q_scaled = torch.tanh(q / 64.0)
        deq = xq * q
        deq_scaled = torch.tanh(deq / 1024.0)
        ratio = xq / (q + 1e-6)
        ratio_scaled = torch.tanh(ratio / 16.0)
        sign_xq = torch.sign(xq)
        log_mag = torch.tanh(torch.log1p(torch.abs(xq)) / 8.0)

        feat = torch.stack([
            xq_scaled,
            q_scaled,
            deq_scaled,
            ratio_scaled,
            u_map * 2.0 - 1.0,
            v_map * 2.0 - 1.0,
            sign_xq,
            log_mag,
        ], dim=-1)

        feat = feat.permute(0, 2, 3, 1, 4)
        coef = self.coef_encoder(feat)
        coef = coef + self.freq_embed[:, :C].view(1, 1, 1, C, self.coef_dim)

        # 3. Block descriptor pooling
        block = coef.reshape(B, H, W, C * self.coef_dim)
        block = self.block_pool(block)
        block = block.permute(0, 3, 1, 2)

        # 4. Explicit directional inter-block context
        left  = self._shift(block, 0, -1)
        right = self._shift(block, 0, +1)
        up    = self._shift(block, -1, 0)
        down  = self._shift(block, +1, 0)

        context = torch.cat([
            block,
            left - block,
            right - block,
            up - block,
            down - block,
        ], dim=1)
        context = self.direction_proj(context)

        # 5. Broadcast directional context to coefficients
        ctx = context.permute(0, 2, 3, 1).unsqueeze(3)
        ctx = ctx.expand(B, H, W, C, context.shape[1])

        kan_input = torch.cat([coef, ctx], dim=-1)
        flat = kan_input.reshape(-1, self.coef_dim + context.shape[1])

        h = self.kan1(flat)
        raw = self.kan2(h)
        raw = raw.view(B, H, W, C).permute(0, 3, 1, 2)

        # 6. QI-SBR: Quantization-Interval-aware bounded sub-bin correction
        #
        # V11:
        #     offset = 0.5 * tanh(raw)
        #
        # V12:
        #     q_mod = tanh(q / 16)
        #     alpha = sigmoid(alpha_logit)
        #     offset = 0.5 * tanh(raw * (1 + alpha * q_mod))
        #
        # The quantization-dependent modulation is INSIDE tanh,
        # therefore |offset| < 0.5 is always guaranteed.
        alpha = torch.sigmoid(self.alpha_logit)
        q_mod = torch.tanh(q / 16.0)

        offset = 0.5 * torch.tanh(
            raw * (1.0 + alpha * q_mod)
        )

        corrected = xq + offset

        return corrected, offset


class LayerNorm2d(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = x.var(1, keepdim=True, unbiased=False)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[None, :, None, None] + self.bias[None, :, None, None]


class MDTA(nn.Module):
    def __init__(self, dim, heads=8):
        super().__init__()
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=False)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=False)
        self.proj = nn.Conv2d(dim, dim, 1, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dw(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class GDFN(nn.Module):
    def __init__(self, dim, exp=2.66):
        super().__init__()
        h = int(dim * exp)
        self.pin = nn.Conv2d(dim, h * 2, 1, bias=False)
        self.dw = nn.Conv2d(h * 2, h * 2, 3, padding=1, groups=h * 2, bias=False)
        self.pout = nn.Conv2d(h, dim, 1, bias=False)

    def forward(self, x):
        x1, x2 = self.dw(self.pin(x)).chunk(2, dim=1)
        return self.pout(F.gelu(x1) * x2)


class RestormerBlock(nn.Module):
    def __init__(self, dim, heads=4, cond_dim=96):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, heads)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim)
        self.film = nn.Linear(cond_dim, dim * 4)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, cond):
        ga, ba, gf, bf = self.film(cond).chunk(4, dim=-1)
        ga = ga[..., None, None]
        ba = ba[..., None, None]
        gf = gf[..., None, None]
        bf = bf[..., None, None]
        x = x + self.attn(self.norm1(x) * (1 + ga) + ba)
        x = x + self.ffn(self.norm2(x) * (1 + gf) + bf)
        return x


def _run_blocks_ckpt(blocks, x, cond):
    if not _USE_CHECKPOINT:
        for blk in blocks:
            x = blk(x, cond)
        return x
    for blk in blocks:
        x = checkpoint(blk, x, cond, use_reentrant=False)
    return x


class QAMRNetBitstreamV11(nn.Module):
    """
    QAMR-V11 Bitstream Architecture.
    6-channel spatial input: rgb_in (3ch) + physically restored RGB from Y/Cb/Cr IDCT (3ch).
    """
    def __init__(self, base_dim=128, kan_intervals=8):
        super().__init__()
        self.base_dim = base_dim
        D = _make_dct_matrix_torch()
        self.register_buffer("D", D)

        # 6-channel input: [rgb_in (3ch), corrected_rgb (3ch)]
        self.feat_in = nn.Conv2d(6, base_dim, 3, padding=1)

        # Directional Quantization-Aware Sub-Bin Offset Guidance
        self.luma_subbin = DirectionalQuantAwareOffset(
            channels=64,
            coef_dim=8,
            block_dim=64,
            hidden=64,
            kan_intervals=kan_intervals,
        )
        self.chroma_subbin = DirectionalQuantAwareOffset(
            channels=128,
            coef_dim=8,
            block_dim=64,
            hidden=64,
            kan_intervals=kan_intervals,
        )

        self.luma_proj = nn.Conv2d(64, base_dim, 1)
        self.chroma_proj_combined = nn.Conv2d(256, base_dim, 1)
        self.chroma_conv = nn.Conv2d(base_dim, base_dim, 3, padding=1)

        self.freq_pre = nn.Conv2d(base_dim * 2, base_dim, 3, padding=1)
        self.freq_upsample = nn.Sequential(
            nn.Conv2d(base_dim, base_dim * 64, 1),
            nn.PixelShuffle(8),
        )
        self.freq_post = nn.Conv2d(base_dim, base_dim, 3, padding=1)

        # Q-Table conditioning via True Cubic B-Spline KAN
        self.kan = nn.Sequential(
            TrueCubicBSplineKANLayer(138, 128, kan_intervals, (0.0, 1.0)),
            TrueCubicBSplineKANLayer(128, base_dim, kan_intervals, (0.0, 1.0)),
        )

        # Multi-scale Restormer U-Net
        self.enc1 = nn.ModuleList([RestormerBlock(base_dim, 4, base_dim) for _ in range(6)])
        self.down1 = nn.Conv2d(base_dim, base_dim * 2, 2, 2)
        self.enc2 = nn.ModuleList([RestormerBlock(base_dim * 2, 4, base_dim) for _ in range(6)])
        self.down2 = nn.Conv2d(base_dim * 2, base_dim * 4, 2, 2)
        self.btn = nn.ModuleList([RestormerBlock(base_dim * 4, 4, base_dim) for _ in range(8)])

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up2_conv = nn.Conv2d(base_dim * 4, base_dim * 2, 3, padding=1)
        self.dec2 = nn.ModuleList([RestormerBlock(base_dim * 2, 4, base_dim) for _ in range(6)])

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.up1_conv = nn.Conv2d(base_dim * 2, base_dim, 3, padding=1)
        self.dec1 = nn.ModuleList([RestormerBlock(base_dim, 4, base_dim) for _ in range(6)])

        self.tail = nn.Conv2d(base_dim, 3, 3, padding=1)

    def block_idct(self, c_hat):
        B, C, H8, W8 = c_hat.shape
        blocks = c_hat.view(B, 8, 8, H8, W8).permute(0, 3, 4, 1, 2).reshape(-1, 8, 8)
        tmp = self.D.t() @ blocks
        spatial = tmp @ self.D
        spatial = spatial.view(B, H8, W8, 8, 8).permute(0, 1, 3, 2, 4).reshape(B, 1, H8 * 8, W8 * 8)
        return (spatial + 128.0) / 255.0

    def block_idct_chroma(self, c_hat_cbcr):
        B, C, H16, W16 = c_hat_cbcr.shape
        c_hat_cbcr = c_hat_cbcr.view(B, 2, 64, H16, W16)
        out_planes = []
        for ci in range(2):
            c_hat = c_hat_cbcr[:, ci]
            blocks = c_hat.view(B, 8, 8, H16, W16).permute(0, 3, 4, 1, 2).reshape(-1, 8, 8)
            tmp = self.D.t() @ blocks
            spatial = tmp @ self.D
            spatial = spatial.view(B, H16, W16, 8, 8).permute(0, 1, 3, 2, 4).reshape(B, 1, H16 * 8, W16 * 8)
            out_planes.append((spatial + 128.0) / 255.0)
        return torch.cat(out_planes, dim=1)

    def forward(self, rgb_in, y_q, norm_c, q_luma, q_chroma, stats):
        B, _, H, W = rgb_in.shape

        # 1. Luma sub-bin correction
        ql_flat = q_luma.view(B, 64, 1, 1)
        ql_map = ql_flat.expand(B, 64, y_q.shape[-2], y_q.shape[-1])
        corr_y, off_y = self.luma_subbin(y_q, ql_map)
        c_hat_y = corr_y * ql_flat
        y_hat = torch.clamp(self.block_idct(c_hat_y), 0.0, 1.0)

        # 2. Chroma sub-bin correction
        qc = q_chroma.view(B, 8, 8)
        qc64 = qc.reshape(B, 64)
        qc128 = qc64.unsqueeze(1).repeat(1, 2, 1).reshape(B, 128)
        qc_map = qc128.view(B, 128, 1, 1).expand(B, 128, norm_c.shape[-2], norm_c.shape[-1])
        corr_c, off_c = self.chroma_subbin(norm_c, qc_map)
        c_hat_c = corr_c * qc_map
        chroma_hat_half = torch.clamp(self.block_idct_chroma(c_hat_c), 0.0, 1.0)

        # Upsample chroma to full resolution
        chroma_hat_full = F.interpolate(
            chroma_hat_half,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )

        # 3. Differentiable YCbCr -> RGB conversion
        Y = y_hat
        Cb = chroma_hat_full[:, 0:1]
        Cr = chroma_hat_full[:, 1:2]

        R = Y + 1.40200 * (Cr - 0.5)
        G = Y - 0.344136 * (Cb - 0.5) - 0.714136 * (Cr - 0.5)
        Bc = Y + 1.77200 * (Cb - 0.5)

        corrected_rgb = torch.clamp(torch.cat([R, G, Bc], dim=1), 0.0, 1.0)

        # 4. Joint Frequency Feature Embedding
        corr_y_norm = corr_y / (ql_flat + 1e-6)
        fy = self.luma_proj(corr_y_norm)

        fc_input = torch.cat([norm_c, corr_c], dim=1)
        fc_proj = self.chroma_proj_combined(fc_input)
        fc = F.interpolate(fc_proj, scale_factor=2, mode="bilinear", align_corners=False)
        fc = self.chroma_conv(fc)

        joint = torch.cat([fy, fc], dim=1)
        joint = self.freq_pre(joint)
        joint = self.freq_upsample(joint)
        ff = self.freq_post(joint)

        # 5. Spatial Feature Input (6-Channel)
        f0 = self.feat_in(torch.cat([rgb_in, corrected_rgb], dim=1)) + ff

        # 6. Quantization Table FiLM Conditioning via KAN
        q_scale = 5.545177444479562  # log1p(255), exact normalization for 8-bit JPEG quantization values
        ql_desc = torch.log1p(q_luma.view(B, 64).clamp_min(0)) / q_scale
        qc_desc = torch.log1p(q_chroma.view(B, 64).clamp_min(0)) / q_scale
        desc = torch.cat([ql_desc, qc_desc, stats], dim=1)
        cond = self.kan(desc)

        # 7. Restormer Encoder-Decoder
        e1 = _run_blocks_ckpt(self.enc1, f0, cond)
        e2 = self.down1(e1)
        e2 = _run_blocks_ckpt(self.enc2, e2, cond)
        b = self.down2(e2)
        b = _run_blocks_ckpt(self.btn, b, cond)

        d2 = self.up2_conv(self.up2(b)) + e2
        d2 = _run_blocks_ckpt(self.dec2, d2, cond)
        d1 = self.up1_conv(self.up1(d2)) + e1
        d1 = _run_blocks_ckpt(self.dec1, d1, cond)

        out = rgb_in + self.tail(d1)

        return out, off_y, y_hat, off_c, corrected_rgb, c_hat_y
