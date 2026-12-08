"""DLinear baseline (Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023).

The lookback is decomposed into a trend (centred moving average, replicate-padded at both ends of
the lookback window) and a remainder; one linear map L -> H is applied to each part and the two
forecasts are summed. Weights are shared across channels (the paper's default, ``individual=False``).

Only the lookback window is used, so there is no leakage. This is the standard "is the deep model
better than a linear model?" sanity baseline of the long-term forecasting literature.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MovingAverage(nn.Module):
    """Centred moving average over time with replicate padding (output keeps the length).

    Args:
        kernel: Odd window length.
    """

    def __init__(self, kernel: int = 25) -> None:
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError(f"kernel must be a positive odd integer, got {kernel}")
        self.kernel = kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) -> (B, L, C) trend."""
        pad = (self.kernel - 1) // 2
        z = F.pad(x.transpose(1, 2), (pad, pad), mode="replicate")  # (B, C, L + 2 pad)
        return F.avg_pool1d(z, self.kernel, stride=1).transpose(1, 2)


class DLinear(nn.Module):
    """Decomposition-linear forecaster.

    Args:
        L: Lookback length.
        H: Horizon.
        kernel: Moving-average window of the trend.
        **_: Ignored (lets the shared model config be passed unchanged).
    """

    def __init__(self, L: int, H: int, kernel: int = 25, **_: object) -> None:
        super().__init__()
        self.L, self.H = L, H
        self.decomp = MovingAverage(kernel)
        self.seasonal = nn.Linear(L, H)
        self.trend = nn.Linear(L, H)
        for lin in (self.seasonal, self.trend):  # paper init: average of the lookback
            nn.init.constant_(lin.weight, 1.0 / L)
            nn.init.zeros_(lin.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, C) -> (B, H, C)."""
        trend = self.decomp(x)
        seasonal = x - trend
        out = self.seasonal(seasonal.transpose(1, 2)) + self.trend(trend.transpose(1, 2))
        return out.transpose(1, 2)
