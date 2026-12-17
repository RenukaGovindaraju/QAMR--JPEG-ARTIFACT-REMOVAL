"""QAMR-V11: trainable uniform cubic B-spline KAN layers."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class UniformCubicBSplineBasis(nn.Module):
    """Cubic B-spline basis on [grid_min, grid_max]."""
    def __init__(self, num_intervals=8, grid_range=(0.0, 1.0)):
        super().__init__()
        self.num_intervals = int(num_intervals)
        self.grid_min = float(grid_range[0])
        self.grid_max = float(grid_range[1])
        self.h = (self.grid_max - self.grid_min) / self.num_intervals
        self.num_basis = self.num_intervals + 3

    def forward(self, x):
        # x: [..., F]
        eps = torch.finfo(x.dtype).eps
        xc = x.clamp(self.grid_min, self.grid_max - eps)
        u = (xc - self.grid_min) / self.h
        i = torch.floor(u).long().clamp(0, self.num_intervals - 1)
        t = (u - i.to(x.dtype)).unsqueeze(-1)
        t2, t3 = t*t, t*t*t
        vals = torch.cat([
            (1 - 3*t + 3*t2 - t3) / 6,
            (3*t3 - 6*t2 + 4) / 6,
            (-3*t3 + 3*t2 + 3*t + 1) / 6,
            t3 / 6
        ], dim=-1)
        Fdim = x.shape[-1]
        flat_i = i.reshape(-1, Fdim)
        flat_v = vals.reshape(-1, Fdim, 4)
        out = torch.zeros(
            flat_i.shape[0], Fdim, self.num_basis,
            device=x.device, dtype=x.dtype
        )
        offsets = torch.arange(4, device=x.device).view(1, 1, 4)
        idx = flat_i.unsqueeze(-1) + offsets
        out.scatter_add_(2, idx, flat_v)
        return out.reshape(*x.shape, self.num_basis)

class TrueCubicBSplineKANLayer(nn.Module):
    """
    KAN layer: base linear branch + learned cubic B-spline branch.
    Inputs are expected to be normalized to the declared grid range.
    """
    def __init__(self, in_features, out_features, num_intervals=8,
                 grid_range=(0.0, 1.0)):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.basis = UniformCubicBSplineBasis(num_intervals, grid_range)
        nb = self.basis.num_basis
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, nb)
        )
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        nn.init.normal_(self.spline_weight, std=1e-3)

    def forward(self, x):
        base = F.linear(x, self.base_weight)
        B = self.basis(x)
        spline = torch.einsum("...fb,ofb->...o", B, self.spline_weight)
        return base + spline
