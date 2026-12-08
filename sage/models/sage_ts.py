"""SAGE-TS: per-patch routing between a Mamba expert and a Transformer expert.

Pipeline for x (B, L, C):
    RevIN norm -> fold channels (B' = B*C, L) -> wavelet burstiness b (B', N) from the
    normalised lookback only -> patch embed + positions -> n_layers x SAGELayer -> flatten
    head -> unfold channels -> [+ linear skip] -> RevIN denorm -> (B, H, C).

Optional linear skip path (``linear_skip=True``): a DLinear forecaster (trend/remainder decomposition,
one linear map each, shared across channels) applied to the RevIN-normalised lookback and added to the
deep forecast before RevIN denorm. It gives the model an explicit linear component, which is strong on
near-random-walk data (Exchange) where DLinear beats every deep model.

SAGELayer (pre-LN):
    xn = LN(h); hm = Mamba(xn); ht = Attn(xn)
    exchange (optional, simultaneous): hm2 = hm + tanh(alpha) * XAttn(q=hm, kv=ht)
                                       ht2 = ht + tanh(beta)  * XAttn(q=ht, kv=hm)
    g = router(...) in (0, 1), shape (B', N, 1); fused = (1 - g) * hm2 + g * ht2
    h = h + drop(fused); h = h + drop(FFN(LN(h)))

Router types:
    learned      sigmoid(MLP([log1p(b), xn])), one MLP per layer (hidden width 32).
    wavelet_only sigmoid(a * (log1p(b) - c)); scalars a (init 2.0), c (init log1p(3)) shared by layers.
    length_based fixed g = 1 on the last ceil(N/3) patches (recent -> attention, local role) and
                 g = 0 on older patches (long-range -> Mamba). This only *approximates* a fixed
                 length rule; it is NOT an exact reproduction of SST.
    random       g ~ Bernoulli(0.5) per (series, patch); fresh draws in training, a fixed draw
                 (seeded by ``router_seed`` and layer index) in eval.
    wavelet_calibrated
                 as wavelet_only, but the centre c is initialised to the median log1p(b) of the
                 TRAIN split (:meth:`SAGETS.calibrate_router`), so the routing split starts near
                 50/50 on the dataset at hand instead of using the synthetic-data value log1p(3).
    wavelet_prior
                 sigmoid(a * (log1p(b) - c) + MLP_i([log1p(b), xn])): the calibrated wavelet rule
                 plus a per-layer learned correction whose output layer is zero-initialised, so
                 training starts exactly at the wavelet rule (fix for the learned router collapsing
                 or inverting the calm->Mamba / bursty->Transformer mapping).
    learned_balanced
                 the same gate as ``learned``, but trained with a Switch-Transformer load-balancing
                 loss (Fedus et al., JMLR 2022) instead of the entropy term, so that the router
                 cannot collapse onto one expert.

Training loss (``training_loss``):
    every router except learned_balanced:
        MSE + ent_weight * warmup * mean_layers(mean(H_bin(g))),
        warmup = min(1, epoch / ent_warmup_epochs) set through ``set_epoch`` (0-indexed epochs).
    learned_balanced:
        MSE + bal_weight * mean_layers(switch_balance_loss(g)), see :func:`switch_balance_loss`.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from sage.models.dlinear import DLinear
from sage.models.experts import MambaExpert, TransformerExpert
from sage.models.layers import FeedForward, FlattenHead, PatchEmbedding, fold_channels, unfold_channels
from sage.models.revin import RevIN
from sage.models.wavelet import WaveletBurstiness

ROUTER_TYPES = ("learned", "wavelet_only", "length_based", "random", "wavelet_calibrated", "wavelet_prior",
                "learned_balanced")
MLP_ROUTERS = ("learned", "wavelet_prior", "learned_balanced")  # routers with a per-layer MLP
CALIBRATED_ROUTERS = ("wavelet_calibrated", "wavelet_prior")
WAVELET_ROUTERS = ("wavelet_only",) + CALIBRATED_ROUTERS


def binary_entropy(g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Elementwise binary entropy (nats) of probabilities ``g``."""
    g = g.clamp(eps, 1 - eps)
    return -(g * torch.log(g) + (1 - g) * torch.log(1 - g))


def switch_balance_loss(g: torch.Tensor) -> torch.Tensor:
    """Switch-Transformer load-balancing loss for two experts (Fedus et al., JMLR 2022, eq. 4).

    ``2 * (f * P + (1 - f) * (1 - P))`` with f = fraction of patches routed to the Transformer
    (g > 0.5, no gradient) and P = mean gate. It equals 1 when the routing is balanced and grows to 2
    as the router collapses onto one expert; the gradient flows through P only.

    Args:
        g: Gates in [0, 1] of any shape.

    Returns:
        Scalar loss.
    """
    f = (g > 0.5).float().mean().detach()
    p = g.mean()
    return 2.0 * (f * p + (1.0 - f) * (1.0 - p))


class SAGELayer(nn.Module):
    """One SAGE-TS block: both experts, optional cross-attention exchange, gated fusion, FFN.

    Args:
        d_model: Token width.
        n_heads: Heads for self- and cross-attention.
        d_ff: FFN hidden width.
        dropout: Dropout rate.
        use_exchange: Enable the cross-attention exchange between experts.
        learned_router: Build this layer's router MLP (``router_type`` in :data:`MLP_ROUTERS`).
        router_hidden: Router MLP hidden width.
    """

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float, use_exchange: bool,
        learned_router: bool, router_hidden: int = 32,
    ) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.mamba = MambaExpert(d_model)
        self.attn = TransformerExpert(d_model, n_heads, dropout)
        self.use_exchange = use_exchange
        if use_exchange:
            self.xattn_m = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.xattn_t = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            self.alpha = nn.Parameter(torch.zeros(()))
            self.beta = nn.Parameter(torch.zeros(()))
        self.router = (
            nn.Sequential(nn.Linear(d_model + 1, router_hidden), nn.GELU(), nn.Linear(router_hidden, 1))
            if learned_router else None
        )
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, gate_fn: Callable[[torch.Tensor], torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the block.

        Args:
            h: (B', N, d) tokens.
            gate_fn: Maps the normed input ``xn`` (B', N, d) to gates (B', N, 1) in [0, 1].

        Returns:
            (new h, gates (B', N)).
        """
        xn = self.norm1(h)
        hm, ht = self.mamba(xn), self.attn(xn)
        if self.use_exchange:
            hm2 = hm + torch.tanh(self.alpha) * self.xattn_m(hm, ht, ht, need_weights=False)[0]
            ht2 = ht + torch.tanh(self.beta) * self.xattn_t(ht, hm, hm, need_weights=False)[0]
        else:
            hm2, ht2 = hm, ht
        g = gate_fn(xn)
        h = h + self.drop((1 - g) * hm2 + g * ht2)
        h = h + self.drop(self.ffn(self.norm2(h)))
        return h, g.squeeze(-1)


class SAGETS(nn.Module):
    """Wavelet-routed Mamba/Transformer mixture forecaster (see module docstring).

    Args:
        L: Lookback.
        H: Horizon.
        patch_len: Patch length.
        stride: Patch stride.
        d_model: Token width.
        n_layers: Number of SAGE layers.
        n_heads: Attention heads.
        d_ff: FFN hidden width.
        dropout: Dropout rate.
        router_type: One of :data:`ROUTER_TYPES`.
        use_exchange: Cross-attention exchange between experts.
        ent_weight: Weight of the gate-entropy penalty.
        bal_weight: Weight of the load-balancing loss (``learned_balanced`` only).
        linear_skip: Add the DLinear skip path (see module docstring).
        ent_warmup_epochs: Epochs over which the penalty ramps from 0 to full weight.
        router_seed: Seed of the fixed eval-time mask for the ``random`` router.
        wavelet_levels: Haar levels for the burstiness score.
        wavelet_floor: Scale floor for the burstiness score.
    """

    def __init__(
        self,
        L: int,
        H: int,
        patch_len: int = 16,
        stride: int = 8,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        router_type: str = "learned",
        use_exchange: bool = True,
        ent_weight: float = 0.01,
        ent_warmup_epochs: int = 2,
        router_seed: int = 0,
        wavelet_levels: int = 3,
        wavelet_floor: float = 1e-2,
        bal_weight: float = 0.01,
        linear_skip: bool = False,
    ) -> None:
        super().__init__()
        if router_type not in ROUTER_TYPES:
            raise ValueError(f"router_type must be one of {ROUTER_TYPES}, got {router_type!r}")
        self.L, self.H = L, H
        self.router_type, self.use_exchange = router_type, use_exchange
        self.ent_weight, self.ent_warmup_epochs = ent_weight, ent_warmup_epochs
        self.bal_weight = bal_weight
        self.router_seed = router_seed
        self.epoch = 0
        self.revin = RevIN(num_features=1, affine=False)
        self.burst = WaveletBurstiness(wavelet_levels, wavelet_floor, patch_len, stride)
        self.embed = PatchEmbedding(L, patch_len, stride, d_model)
        self.n_patches = self.embed.n_patches
        self.layers = nn.ModuleList(
            SAGELayer(d_model, n_heads, d_ff, dropout, use_exchange, router_type in MLP_ROUTERS)
            for _ in range(n_layers)
        )
        if router_type in WAVELET_ROUTERS:
            self.gate_a = nn.Parameter(torch.tensor(2.0))
            self.gate_c = nn.Parameter(torch.tensor(math.log1p(3.0)))  # calibrated routers overwrite this
        if router_type == "wavelet_prior":
            for layer in self.layers:  # correction starts at exactly 0 -> initial gate = wavelet rule
                nn.init.zeros_(layer.router[-1].weight)
                nn.init.zeros_(layer.router[-1].bias)
        self.head = FlattenHead(self.n_patches, d_model, H, dropout)
        self.linear = DLinear(L, H) if linear_skip else None  # no state-dict keys when off
        n_recent = math.ceil(self.n_patches / 3)
        length_gate = torch.zeros(self.n_patches)
        length_gate[self.n_patches - n_recent :] = 1.0
        self.register_buffer("length_gate", length_gate, persistent=False)

    # ------------------------------------------------------------------ routing
    def _gate(self, xn: torch.Tensor, logb: torch.Tensor, i: int) -> torch.Tensor:
        """Gate (B', N, 1) for layer ``i`` given its normed input ``xn`` and log1p(b) (B', N, 1)."""
        Bp, N, _ = xn.shape
        if self.router_type in ("learned", "learned_balanced"):
            return torch.sigmoid(self.layers[i].router(torch.cat([logb, xn], dim=-1)))
        if self.router_type in ("wavelet_only", "wavelet_calibrated"):
            return torch.sigmoid(self.gate_a * (logb - self.gate_c))
        if self.router_type == "wavelet_prior":
            prior = self.gate_a * (logb - self.gate_c)
            return torch.sigmoid(prior + self.layers[i].router(torch.cat([logb, xn], dim=-1)))
        if self.router_type == "length_based":
            return self.length_gate.view(1, N, 1).expand(Bp, N, 1)
        if self.training:  # random: fresh draws from the (seeded) global RNG
            return torch.bernoulli(torch.full((Bp, N, 1), 0.5, device=xn.device))
        gen = torch.Generator().manual_seed(self.router_seed * 1000 + i)  # random: fixed at eval
        return torch.bernoulli(torch.full((Bp, N, 1), 0.5), generator=gen).to(xn.device)

    @torch.no_grad()
    def calibrate_router(self, dataset, max_windows: int = 4096) -> float | None:
        """Set the wavelet centre c to the median log1p(patch burstiness) of training windows.

        Only for ``wavelet_calibrated`` and ``wavelet_prior`` (returns None otherwise). Call it with the
        TRAIN split before training. Windows are taken at evenly spaced indices (no RNG is consumed, so
        the training shuffle is unchanged), and only their lookback ``x`` is used.

        Args:
            dataset: A dataset whose items start with the lookback window ``x`` of shape (L, C).
            max_windows: Upper bound on the number of windows scored.

        Returns:
            The calibrated value of c, or None for other routers.
        """
        if self.router_type not in CALIBRATED_ROUTERS:
            return None
        device = self.gate_c.device
        n = len(dataset)
        idx = torch.linspace(0, n - 1, min(n, max_windows)).round().long().unique().tolist()
        vals = []
        for k in range(0, len(idx), 512):
            x = torch.stack([dataset[j][0] for j in idx[k : k + 512]]).to(device)
            z = fold_channels(RevIN(num_features=1, affine=False)(x, "norm"))
            vals.append(torch.log1p(self.burst(z)).flatten().cpu())
        c = float(torch.cat(vals).median())
        self.gate_c.fill_(c)
        return c

    # ------------------------------------------------------------------ forward
    def forward(self, x: torch.Tensor, return_aux: bool = False):
        """Forecast.

        Args:
            x: (B, L, C) lookback window.
            return_aux: Also return a dict with ``burstiness`` (B', N), ``gates`` (list of
                (B', N) per layer), ``alpha`` and ``beta`` (lists of per-layer scalars, or
                None without exchange).

        Returns:
            (B, H, C) forecast, or (forecast, aux) if ``return_aux``.
        """
        B, _, C = x.shape
        xn = self.revin(x, "norm")  # (B, L, C), lookback only
        z = fold_channels(xn)  # (B', L)
        b = self.burst(z)  # (B', N), no gradient
        logb = torch.log1p(b).unsqueeze(-1)
        h = self.embed(z)
        gates = []
        for i, layer in enumerate(self.layers):
            h, g = layer(h, lambda xn, i=i: self._gate(xn, logb, i))
            gates.append(g)
        out = unfold_channels(self.head(h), B, C)
        if self.linear is not None:
            out = out + self.linear(xn)
        y = self.revin(out, "denorm")
        if not return_aux:
            return y
        aux = {
            "burstiness": b,
            "gates": gates,
            "alpha": [l.alpha for l in self.layers] if self.use_exchange else None,
            "beta": [l.beta for l in self.layers] if self.use_exchange else None,
        }
        return y, aux

    # ------------------------------------------------------------------ loss
    def set_epoch(self, epoch: int) -> None:
        """Set the current (0-indexed) epoch for the entropy warmup."""
        self.epoch = epoch

    def warmup_factor(self) -> float:
        """min(1, epoch / ent_warmup_epochs); 1 if warmup is disabled."""
        if self.ent_warmup_epochs <= 0:
            return 1.0
        return min(1.0, self.epoch / self.ent_warmup_epochs)

    def loss_from(self, pred: torch.Tensor, y: torch.Tensor, gates: list[torch.Tensor]) -> torch.Tensor:
        """MSE + router regulariser: load balancing for ``learned_balanced``, gate entropy otherwise."""
        if self.router_type == "learned_balanced":
            bal = torch.stack([switch_balance_loss(g) for g in gates]).mean()
            return F.mse_loss(pred, y) + self.bal_weight * bal
        ent = torch.stack([binary_entropy(g).mean() for g in gates]).mean()
        return F.mse_loss(pred, y) + self.ent_weight * self.warmup_factor() * ent

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Loss used by the Trainer: forward + :meth:`loss_from`."""
        pred, aux = self(x, return_aux=True)
        return self.loss_from(pred, y, aux["gates"])
