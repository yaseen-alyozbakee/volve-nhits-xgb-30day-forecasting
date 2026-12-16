"""Compact univariate N-HiTS core and deterministic PyTorch trainer.

This is a custom implementation, not the installed NeuralForecast package.
Its pooling, MLP, backcast, interpolation and residual connections follow the
univariate identity-basis core in Nixtla's ``neuralforecast/models/nhits.py``.
See ``NHITS_IMPLEMENTATION.md`` for the supported scope and differences.
Inputs and targets must already be scaled using training-only statistics.
"""

from __future__ import annotations

import copy
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

# Required by deterministic CUDA matrix multiplication. Set before torch import
# and before this module's first CUDA operation.
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


IMPLEMENTATION = "compact-univariate-nhits-custom-trainer-v1"
SOURCE_URL = "https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nhits.py"


def seed_everything(seed: int) -> None:
    """Enable reproducibility on a fixed software/device environment."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def _device(config: Mapping[str, Any] | None = None) -> torch.device:
    requested = (config or {}).get("device", "auto")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(requested)


class _NHITSBlock(nn.Module):
    def __init__(self, length: int, horizon: int, width: int, dropout: float,
                 pool: int, down: int, pooling: str) -> None:
        super().__init__()
        self.length = length
        self.horizon = horizon
        self.knots = max(horizon // down, 1)
        pool_class = nn.MaxPool1d if pooling == "max" else nn.AvgPool1d
        self.pool = pool_class(kernel_size=pool, stride=pool, ceil_mode=True)
        # Matches official core with mlp_units=[[width,width],[width,width]].
        # In particular there is no activation after the initial projection.
        self.layers = nn.Sequential(
            nn.Linear(math.ceil(length / pool), width),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, length + self.knots),
        )
        # This fixed matrix is exactly linear interpolation of each unit basis.
        # Matrix multiplication avoids CUDA interpolate-backward atomics while
        # retaining PyTorch's align_corners=False boundary convention.
        interpolation = F.interpolate(
            torch.eye(self.knots, dtype=torch.float32).unsqueeze(1),
            size=horizon, mode="linear", align_corners=False,
        ).squeeze(1)
        self.register_buffer("interpolation", interpolation)

    def forward(self, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.pool(residual.unsqueeze(1)).squeeze(1)
        theta = self.layers(pooled)
        return theta[:, :self.length], theta[:, self.length:] @ self.interpolation


class NHITS(nn.Module):
    """Univariate N-HiTS returning an entire direct horizon in one forward pass.

    Required config: ``length``. Common config: ``width``, ``dropout``, ``pools``,
    ``downs``, ``blocks`` (integer or one integer per stack), ``horizon`` (30),
    and ``pooling`` (``max`` or ``avg``). No masks or exogenous inputs are used.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__()
        self.config = copy.deepcopy(dict(config))
        self.length = int(config["length"])
        self.horizon = int(config.get("horizon", 30))
        width = int(config.get("width", 128))
        dropout = float(config.get("dropout", 0.0))
        pools = [int(x) for x in config.get("pools", [4, 2, 1])]
        downs = [int(x) for x in config.get("downs", [4, 2, 1])]
        counts = config.get("blocks", 1)
        counts = [int(counts)] * len(pools) if isinstance(counts, (int, np.integer)) else [int(x) for x in counts]
        pooling = str(config.get("pooling", "max")).lower()
        pooling = {"maxpool1d": "max", "avgpool1d": "avg"}.get(pooling, pooling)
        if min(self.length, self.horizon, width) <= 0:
            raise ValueError("length, horizon and width must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0, 1)")
        if not pools or len(pools) != len(downs) or len(counts) != len(pools):
            raise ValueError("pools, downs and per-stack blocks must have equal nonzero lengths")
        if min(pools + downs + counts) <= 0 or pooling not in {"max", "avg"}:
            raise ValueError("positive pool/down/block sizes and pooling='max' or 'avg' required")
        self.blocks = nn.ModuleList([
            _NHITSBlock(self.length, self.horizon, width, dropout, p, d, pooling)
            for p, d, count in zip(pools, downs, counts) for _ in range(count)
        ])
        self.fit_metadata: dict[str, Any] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.length:
            raise ValueError(f"Expected [batch,{self.length}] input, got {tuple(x.shape)}")
        residual = x.flip(dims=(-1,))
        forecast = x[:, -1:].expand(-1, self.horizon)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast


def _array(value: Any, name: str, width: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape [n,{width}], got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains a non-finite value")
    return np.ascontiguousarray(array)


def _loss(prediction: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    error = prediction - target
    if kind == "mae":
        return error.abs().mean()
    if kind == "mse":
        return error.square().mean()
    if kind == "mixed":
        return (0.5 * error.abs() + 0.5 * error.square()).mean()
    if kind == "huber":
        return F.huber_loss(prediction, target, delta=0.5, reduction="mean")
    raise ValueError("loss must be one of 'mae', 'mse', 'mixed', 'huber'")


def fit_model(X: np.ndarray, Y: np.ndarray, config: Mapping[str, Any], seed: int,
              steps: int = 300, weights: np.ndarray | None = None) -> tuple[NHITS, list[dict[str, Any]]]:
    """Fit a fixed-budget model without validation, tuning or early stopping.

    ``config['steps']`` overrides the default/argument optimizer-step budget.
    Mini-batches sample rows with replacement. Optional ``weights`` gives the
    relative row-sampling probabilities (not initial model parameters). If no
    weights are given, positive ``config['recency']`` uses probabilities
    proportional to exp(recency * linspace(-1, 0, n)); rows must be chronological.
    Default batch size is 256; AdamW uses lr=1e-3 and weight_decay=1e-4.
    The returned log contains training mini-batch losses only, not validation.
    """
    seed_everything(seed)
    config = copy.deepcopy(dict(config))
    torch.set_num_threads(int(config.get("cpu_threads", 4)))
    model = NHITS(config).to(_device(config))
    x_array = _array(X, "X", model.length)
    y_array = _array(Y, "Y", model.horizon)
    n = len(x_array)
    if n == 0 or len(y_array) != n:
        raise ValueError("X and Y must contain the same positive number of rows")
    steps = int(config.get("steps", steps))
    batch_size = int(config.get("batch_size", 256))
    if steps <= 0 or batch_size <= 0:
        raise ValueError("steps and batch_size must be positive")
    probabilities = None
    if weights is None and float(config.get("recency", 0.0)) != 0:
        recency = float(config["recency"])
        if not math.isfinite(recency) or recency < 0:
            raise ValueError("recency must be nonnegative and finite")
        weights = np.exp(recency * np.linspace(-1.0, 0.0, n))
    if weights is not None:
        probabilities = np.asarray(weights, dtype=np.float64)
        if probabilities.shape != (n,) or not np.isfinite(probabilities).all():
            raise ValueError("weights must contain one finite value per training row")
        if (probabilities < 0).any() or probabilities.sum() <= 0:
            raise ValueError("weights must be nonnegative with a positive sum")
        probabilities = probabilities / probabilities.sum()
    device = next(model.parameters()).device
    x_tensor = torch.from_numpy(x_array).to(device)
    y_tensor = torch.from_numpy(y_array).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config.get("lr", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)), foreach=False,
    )
    kind = str(config.get("loss", "mae")).lower()
    if kind not in {"mae", "mse", "mixed", "huber"}:
        raise ValueError("Unsupported training loss: " + kind)
    grad_clip = float(config.get("grad_clip", 1.0))
    log_every = max(int(config.get("log_every", 25)), 1)
    rng = np.random.default_rng(int(seed))
    log: list[dict[str, Any]] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    model.train()
    for step in range(1, steps + 1):
        indices = (rng.integers(0, n, size=batch_size) if probabilities is None
                   else rng.choice(n, size=batch_size, replace=True, p=probabilities))
        index = torch.as_tensor(indices, dtype=torch.long, device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = _loss(model(x_tensor[index]), y_tensor[index], kind)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at optimizer step {step}")
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True, foreach=False)
        optimizer.step()
        if step == 1 or step % log_every == 0 or step == steps:
            log.append({"step": step, "training_loss": float(loss.detach().cpu()),
                        "loss_name": kind, "learning_rate": optimizer.param_groups[0]["lr"],
                        "elapsed_seconds": time.perf_counter() - started})
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    model.eval()
    model.fit_metadata = {
        "seed": int(seed), "steps": steps, "training_windows": n,
        "batch_size": batch_size, "loss": kind,
        "weighted_sampling": probabilities is not None,
        "training_seconds": time.perf_counter() - started,
        "device": str(device), "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "deterministic_algorithms": True, "tf32": False,
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
    }
    return model, log


@torch.inference_mode()
def predict(model: NHITS, X: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Return float32 direct-horizon predictions in original input row order."""
    array = _array(X, "X", model.length)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if len(array) == 0:
        return np.empty((0, model.horizon), dtype=np.float32)
    model.eval()
    device = next(model.parameters()).device
    outputs = [model(torch.from_numpy(array[start:start + batch_size]).to(device)).cpu().numpy()
               for start in range(0, len(array), batch_size)]
    predictions = np.concatenate(outputs, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Model produced a non-finite forecast")
    return predictions


def _plain(value: Any) -> Any:
    """Use only torch weights-only-loader-compatible metadata types."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported checkpoint metadata type: {type(value).__name__}")


def save_model(path: str | Path, model: NHITS, config: Mapping[str, Any], seed: int,
               metadata: Mapping[str, Any] | None = None) -> None:
    """Persist trained weights, architecture and user-supplied audit metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "format_version": 1, "implementation": IMPLEMENTATION,
        "source_url": SOURCE_URL,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": _plain(dict(config)), "seed": int(seed),
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "fit_metadata": _plain(model.fit_metadata),
        "metadata": _plain(dict(metadata or {})),
    }
    torch.save(checkpoint, path)


def load_model(path: str | Path, device: str | None = None) -> tuple[NHITS, dict[str, Any]]:
    """Reload checkpoint weights without retraining; default device auto-selects."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("implementation") != IMPLEMENTATION:
        raise ValueError("Unsupported N-HiTS checkpoint format")
    seed_everything(int(checkpoint["seed"]))
    model = NHITS(checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(torch.device(device) if device else _device())
    model.fit_metadata = checkpoint.get("fit_metadata", {})
    model.eval()
    return model, checkpoint
