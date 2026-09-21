"""Shared training loop used by every model (identical optimiser/schedule/early stopping).

AdamW (lr 5e-4, wd 1e-2), MSE loss, grad-clip 1.0, ReduceLROnPlateau on val MSE, early
stopping (patience 3), best+last checkpoints each epoch, resume from ``last.pt``.

A model may define ``training_loss(x, y) -> Tensor`` (e.g. SAGE-TS adds a gate-entropy term)
and ``set_epoch(epoch)``; otherwise plain MSE on ``model(x)`` is used. Validation/test metrics
are always plain MSE/MAE of ``model(x)`` against ``y`` (on the dataset's normalised scale).
"""

from __future__ import annotations

import ctypes
import json
import random
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader


def peak_memory_mb(device: torch.device) -> float:
    """Peak memory in MB: CUDA allocator peak on GPU, process peak RSS on CPU."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 2**20
    if sys.platform == "win32":

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        from ctypes import wintypes

        pmc = _PMC()
        pmc.cb = ctypes.sizeof(_PMC)
        kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / 2**20
        return float("nan")
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024


def _rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class Trainer:
    """Fit/evaluate a forecaster with the shared protocol.

    Args:
        model: Forecaster mapping (B, L, C) -> (B, H, C).
        device: Torch device.
        out_dir: Where ``best.pt``, ``last.pt`` and ``history.json`` go.
        max_epochs: Epoch cap.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        grad_clip: Max grad norm.
        patience: Early-stopping patience (epochs without val improvement).
        lr_patience: ReduceLROnPlateau patience.
        lr_factor: ReduceLROnPlateau factor.
        max_train_batches: Optional cap on batches per epoch (smoke tests).
        log: Logging function.
    """

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        out_dir: str | Path,
        max_epochs: int = 10,
        lr: float = 5e-4,
        weight_decay: float = 1e-2,
        grad_clip: float = 1.0,
        patience: int = 3,
        lr_patience: int = 1,
        lr_factor: float = 0.5,
        max_train_batches: int | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.out_dir = Path(out_dir)
        self.max_epochs, self.grad_clip, self.patience = max_epochs, grad_clip, patience
        self.max_train_batches = max_train_batches
        self.log = log
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=lr_factor, patience=lr_patience
        )
        self.epoch = 0  # next epoch to run
        self.best_val = float("inf")
        self.bad_epochs = 0
        self.history: list[dict] = []

    # ---------------------------------------------------------------- checkpoints
    def _state(self) -> dict:
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "epoch": self.epoch,
            "best_val": self.best_val,
            "bad_epochs": self.bad_epochs,
            "history": self.history,
            "rng": _rng_state(),
        }

    def save(self, name: str) -> Path:
        """Save the full training state to ``out_dir/name``."""
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / name
        torch.save(self._state(), path)
        return path

    def resume(self, path: str | Path | None = None) -> bool:
        """Restore state from ``last.pt`` (or ``path``). Returns False if nothing to resume."""
        path = Path(path) if path else self.out_dir / "last.pt"
        if not path.exists():
            self.log(f"no checkpoint at {path}; starting fresh")
            return False
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ck["model"])
        self.optimizer.load_state_dict(ck["optimizer"])
        self.scheduler.load_state_dict(ck["scheduler"])
        self.epoch, self.best_val, self.bad_epochs = ck["epoch"], ck["best_val"], ck["bad_epochs"]
        self.history = ck["history"]
        _set_rng_state(ck["rng"])
        self.log(f"resumed from {path} at epoch {self.epoch} (best val {self.best_val:.4f})")
        return True

    def load_best(self) -> None:
        """Load the best-validation weights into the model."""
        path = self.out_dir / "best.pt"
        if path.exists():
            self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=False)["model"])

    # ---------------------------------------------------------------- training
    def _loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "training_loss"):
            return self.model.training_loss(x, y)
        return F.mse_loss(self.model(x), y)

    def train_epoch(self, loader: DataLoader) -> float:
        """One pass over ``loader``; returns the mean training loss."""
        self.model.train()
        if hasattr(self.model, "set_epoch"):
            self.model.set_epoch(self.epoch)
        total, n = 0.0, 0
        for b, batch in enumerate(loader):
            if self.max_train_batches is not None and b >= self.max_train_batches:
                break
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            loss = self._loss(x, y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            total += loss.item() * len(x)
            n += len(x)
        return total / max(n, 1)

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> list[dict]:
        """Train until ``max_epochs`` or early stop; checkpoints each epoch; loads best at the end."""
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        while self.epoch < self.max_epochs and self.bad_epochs < self.patience:
            t0 = time.perf_counter()
            train_loss = self.train_epoch(train_loader)
            val = self.evaluate(val_loader)
            secs = time.perf_counter() - t0
            self.scheduler.step(val["mse"])
            improved = val["mse"] < self.best_val
            if improved:
                self.best_val, self.bad_epochs = val["mse"], 0
            else:
                self.bad_epochs += 1
            rec = {
                "epoch": self.epoch,
                "train_loss": train_loss,
                "val_mse": val["mse"],
                "val_mae": val["mae"],
                "lr": self.optimizer.param_groups[0]["lr"],
                "sec_per_epoch": secs,
                "peak_mem_mb": peak_memory_mb(self.device),
            }
            self.history.append(rec)
            self.log(
                f"epoch {self.epoch:3d} | train {train_loss:.4f} | val mse {val['mse']:.4f} mae {val['mae']:.4f}"
                f" | lr {rec['lr']:.1e} | {secs:.1f}s | peak {rec['peak_mem_mb']:.0f}MB" + (" *" if improved else "")
            )
            self.epoch += 1
            if improved:
                self.save("best.pt")
            self.save("last.pt")
        if self.bad_epochs >= self.patience:
            self.log(f"early stop after {self.epoch} epochs (patience {self.patience})")
        (self.out_dir / "history.json").write_text(json.dumps(self.history, indent=2))
        self.load_best()
        return self.history

    # ---------------------------------------------------------------- evaluation
    @torch.no_grad()
    def predict(self, loader: DataLoader) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (preds, targets) concatenated over ``loader`` on CPU."""
        self.model.eval()
        preds, ys = [], []
        for batch in loader:
            preds.append(self.model(batch[0].to(self.device)).cpu())
            ys.append(batch[1])
        return torch.cat(preds), torch.cat(ys)

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        """MSE and MAE over ``loader`` (averaged over all elements)."""
        self.model.eval()
        se = ae = 0.0
        n = 0
        for batch in loader:
            x, y = batch[0].to(self.device), batch[1].to(self.device)
            err = self.model(x) - y
            se += err.pow(2).sum().item()
            ae += err.abs().sum().item()
            n += err.numel()
        return {"mse": se / n, "mae": ae / n}
