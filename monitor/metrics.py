from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional

import torch


@dataclass
class ChannelStats:
    # Accumulators (float tensors on CPU)
    count: int
    act_abs_sum: torch.Tensor   # [C]
    act_sq_sum: torch.Tensor    # [C]
    act_zero_sum: torch.Tensor  # [C]
    grad_sq_sum: torch.Tensor   # [C]

    @staticmethod
    def create(num_channels: int) -> "ChannelStats":
        z = torch.zeros(num_channels, dtype=torch.float64)
        return ChannelStats(
            count=0,
            act_abs_sum=z.clone(),
            act_sq_sum=z.clone(),
            act_zero_sum=z.clone(),
            grad_sq_sum=z.clone(),
        )

    def update_act(self, act: torch.Tensor):
        """
        act: [N, C, H, W] (ReLU outputs recommended)
        Accumulate per-channel: sum(|a|), sum(a^2), sum(a==0)
        """
        with torch.no_grad():
            # Move to float64 on device then reduce; finally move reduced vectors to CPU.
            a = act.detach()
            if a.dim() != 4:
                return
            n, c, h, w = a.shape
            reduce_dims = (0, 2, 3)

            abs_sum = a.abs().sum(dim=reduce_dims).double().cpu()
            sq_sum = (a * a).sum(dim=reduce_dims).double().cpu()
            zero_sum = (a == 0).sum(dim=reduce_dims).double().cpu()

            self.act_abs_sum += abs_sum
            self.act_sq_sum += sq_sum
            self.act_zero_sum += zero_sum
            self.count += int(n * h * w)

    def update_grad(self, grad: torch.Tensor):
        """
        grad: gradient w.r.t activation, shape [N, C, H, W]
        Accumulate per-channel: sum(grad^2)
        """
        with torch.no_grad():
            g = grad.detach()
            if g.dim() != 4:
                return
            reduce_dims = (0, 2, 3)
            sq_sum = (g * g).sum(dim=reduce_dims).double().cpu()
            self.grad_sq_sum += sq_sum

    def summarize(self) -> Dict[str, object]:
        denom = float(max(1, self.count))
        act_abs_mean = (self.act_abs_sum / denom).float()
        act_sq_mean = (self.act_sq_sum / denom).float()
        act_zero_frac = (self.act_zero_sum / denom).float()
        grad_sq_mean = (self.grad_sq_sum / denom).float()

        return {
            "count": self.count,
            "act_abs_mean": act_abs_mean,
            "act_sq_mean": act_sq_mean,
            "act_zero_frac": act_zero_frac,
            "grad_sq_mean": grad_sq_mean,
        }


@dataclass
class BNGammaStats:
    abs_mean: float
    frac_small: float
    min_abs: float
    max_abs: float

    @staticmethod
    def from_bn(bn_weight: torch.Tensor, eps: float = 1e-3) -> "BNGammaStats":
        w = bn_weight.detach().abs().float().cpu()
        abs_mean = float(w.mean().item())
        frac_small = float((w < eps).float().mean().item())
        min_abs = float(w.min().item())
        max_abs = float(w.max().item())
        return BNGammaStats(abs_mean=abs_mean, frac_small=frac_small, min_abs=min_abs, max_abs=max_abs)

    def to_dict(self) -> Dict[str, float]:
        return {
            "abs_mean": self.abs_mean,
            "frac_small": self.frac_small,
            "min_abs": self.min_abs,
            "max_abs": self.max_abs,
        }
