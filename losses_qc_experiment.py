import torch
import torch.nn.functional as F

from losses_sota_v11 import MultiDomainLossV11
from offset_supervision import gt_offsets


def make_dct_matrix(device, dtype):
    import math

    d = torch.empty(8, 8, device=device, dtype=dtype)
    for k in range(8):
        for i in range(8):
            d[k, i] = math.cos(math.pi * (2 * i + 1) * k / 16)

    d[0] *= 1.0 / math.sqrt(2.0)
    d *= math.sqrt(2.0 / 8.0)
    return d


def block_dct(x, d):
    """Orthonormal 8x8 block DCT; output channels are in raster order."""
    b, c, h, w = x.shape

    if h % 8 or w % 8:
        raise ValueError(f"DCT dimensions must be divisible by 8: {h}x{w}")

    blocks = (
        x.reshape(b, c, h // 8, 8, w // 8, 8)
         .permute(0, 1, 2, 4, 3, 5)
    )

    coeff = torch.einsum("ij,bcxyjk,kl->bcxyil", d, blocks, d.T)

    return (
        coeff.permute(0, 1, 4, 5, 2, 3)
             .contiguous()
             .reshape(b, c * 64, h // 8, w // 8)
    )


def masked_mean(x, mask):
    mask = mask.to(dtype=x.dtype)
    return (x * mask).sum() / mask.sum().clamp_min(1.0)


def quantization_cell_loss(pred, gt, y_q, c_q, ql, qc):
    """
    Penalize predicted Y/Cb/Cr block-DCT coefficients outside the
    quantization cells supported by the observed JPEG coefficients.

    pred and gt are RGB tensors in [0,1].
    y_q and c_q are the observed quantized JPEG coefficient indices.
    """
    b, _, h, w = pred.shape

    if h % 16 or w % 16:
        raise ValueError(
            f"Expected dimensions divisible by 16 for 4:2:0 chroma; "
            f"got {h}x{w}"
        )

    d = make_dct_matrix(pred.device, pred.dtype)

    # Derive validity masks from the existing coefficient supervision.
    with torch.no_grad():
        _, _, valid_y, valid_c, _ = gt_offsets(
            gt, y_q, c_q, ql, qc
        )

    # Reproduce the colour conversion used by gt_offsets().
    rgb = pred * 255.0
    r, g, blue = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]

    y = 0.299 * r + 0.587 * g + 0.114 * blue
    cb = -0.168736 * r - 0.331264 * g + 0.5 * blue + 128.0
    cr = 0.5 * r - 0.418688 * g - 0.081312 * blue + 128.0

    # Luma: full resolution.
    y_coeff = block_dct(y - 128.0, d)

    # Chroma: 4:2:0 downsampling, matching the existing supervision.
    chroma = F.avg_pool2d(torch.cat([cb, cr], dim=1), 2)
    c_coeff = block_dct(chroma - 128.0, d)

    ql = ql.reshape(b, 64, 1, 1).to(pred.dtype)
    qc = qc.reshape(b, 64, 1, 1).to(pred.dtype)
    qc128 = torch.cat([qc, qc], dim=1)

    # Convert predicted coefficients to quantized-coefficient units.
    y_normalized = y_coeff / ql.clamp_min(1.0)
    c_normalized = c_coeff / qc128.clamp_min(1.0)

    # Quantization cell: observed integer coefficient +/- 0.5.
    # Penalize only violations, not coefficients already inside the cell.
    y_violation = F.relu(
        torch.abs(y_normalized - y_q) - 0.5
    ).square()

    c_violation = F.relu(
        torch.abs(c_normalized - c_q) - 0.5
    ).square()

    loss_y = masked_mean(y_violation, valid_y)
    loss_c = masked_mean(c_violation, valid_c)

    return 0.5 * (loss_y + loss_c), loss_y.detach(), loss_c.detach()


class QuantizationCellLossV11(MultiDomainLossV11):
    """Experimental quantization-cell regularization over the existing loss."""

    def __init__(self, qc_weight=0.01, **kwargs):
        super().__init__(**kwargs)
        self.qc_weight = float(qc_weight)

    def forward(
        self, pred, gt, y_q, c_q, ql, qc,
        off_y, off_c, corrected_rgb=None
    ):
        base_total, components = super().forward(
            pred, gt, y_q, c_q, ql, qc,
            off_y, off_c, corrected_rgb
        )

        qc_loss, qc_y, qc_c = quantization_cell_loss(
            pred, gt, y_q, c_q, ql, qc
        )

        total = base_total + self.qc_weight * qc_loss

        components = dict(components)
        components["quant_cell"] = qc_loss.detach()
        components["quant_cell_y"] = qc_y
        components["quant_cell_c"] = qc_c

        return total, components
