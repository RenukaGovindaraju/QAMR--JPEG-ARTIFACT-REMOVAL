import math
import torch
import torch.nn as nn

from losses_sota_v11 import MultiDomainLossV11


def differentiable_bef(x, block=8):
    """
    Differentiable blocking-effect factor.
    x: RGB tensor [B, C, H, W], with pixel values in [0, 1].
    Uses the same boundary-versus-nonboundary gradient principle
    as the project's PSNR-B calculation.
    """
    x = x.float()
    B, C, H, W = x.shape

    if H <= block or W <= block:
        return x.new_zeros(())

    # Squared differences between neighboring pixels.
    dh = (x[..., :-1] - x[..., 1:]).square()
    dv = (x[..., :-1, :] - x[..., 1:, :]).square()

    # Boundary positions: 7, 15, 23, ... for 8x8 blocks.
    hx = (torch.arange(W - 1, device=x.device) % block) == block - 1
    vy = (torch.arange(H - 1, device=x.device) % block) == block - 1

    # Boundary and non-boundary sums, weighted by their pixel counts.
    boundary_sum = dh[..., hx].sum() + dv[..., vy, :].sum()
    boundary_count = B * C * (H * int(hx.sum()) + W * int(vy.sum()))

    nonboundary_sum = dh[..., ~hx].sum() + dv[..., ~vy, :].sum()
    nonboundary_count = B * C * (
        H * int((~hx).sum()) + W * int((~vy).sum())
    )

    if boundary_count == 0 or nonboundary_count == 0:
        return x.new_zeros(())

    db = boundary_sum / boundary_count
    dn = nonboundary_sum / nonboundary_count

    eta = math.log2(block) / math.log2(min(H, W))
    return eta * torch.relu(db - dn)


class JointMetricLoss(nn.Module):
    """
    Retains the existing QAMR loss and adds a joint metric objective:

       log(MSE) + log(MSE + BEF(prediction))

    Minimizing this auxiliary term targets both RGB reconstruction
    error and the prediction's blocking-effect factor.
    """
    def __init__(self, metric_scale=5e-4):
        super().__init__()
        self.base_loss = MultiDomainLossV11()
        self.metric_scale = metric_scale

    def forward(self, pred, gt, y_q, c_q, ql, qc, oy, oc, crgb):
        # The active MultiDomainLossV11 accepts:
        # pred, gt, off_y, tgt_off_y, corrected_rgb.
        # Keep its current loss formula and use the predicted luma offset.
        base_total, l_pix, l_bnd, l_off, l_chroma = self.base_loss(
            pred, gt, off_y=oy, corrected_rgb=crgb
        )

        # The active loss returns five tensors, not a dictionary.
        parts = {
            "pixel": l_pix.detach(),
            "boundary": l_bnd.detach(),
            "offset": l_off.detach(),
            "chroma": l_chroma.detach(),
        }

        # Compute the joint metric in the same [0, 1] range as the model.
        p = pred.float()
        g = gt.float()
        mse = (p - g).square().mean()
        bef = differentiable_bef(p)

        eps = 1e-8
        joint_metric = torch.log(mse + bef + eps)

        total = base_total + self.metric_scale * joint_metric

        # Keep original loss logging and add the new terms.
        parts = dict(parts)
        parts["joint_mse"] = mse.detach()
        parts["joint_bef"] = bef.detach()
        parts["joint_metric"] = joint_metric.detach()
        parts["total"] = total.detach()

        return total, parts
