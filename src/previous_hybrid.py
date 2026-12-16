"""Reimplementation of the user's frozen Persistence-ResidualSkip-TCN-GRU.

Architecture, 32 feature formulas, optimizer, loss and nine epochs follow
Hybrid2_Baseline/original_source/original_development_refit.py. This is an
architecture comparison retrained under the new common-origin protocol, not
an exact replication of the original experiment. Adaptations: daily calendar
reindexing, <=7-day causal input fill, train-only median imputation, and the
three new protocol seeds. See prior_audit.md for source evidence.
"""
from pathlib import Path
import hashlib
import json
import random
import time

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

from data import WELLS, fold, indices, score

SOURCE_SHA256 = "514d4e38763e09be7fbad12313429909b9799b1a6ec999bf5f36e0df1b6c9cae"
SEEDS = [11, 29, 47]
CONFIG = dict(version=1, lookback=45, horizon=30, tcn_channels=32,
              tcn_dilations=[1, 2, 4], gru_hidden=48, dropout=.15,
              huber_beta=.5, mse_weight=.35, correction_regularization=.01,
              alpha_initial=.10, alpha_cap=.35, batch_size=64,
              learning_rate=3e-4, weight_decay=1e-4, epochs=9,
              input_fill_limit=7, input_imputation="train_window_median",
              all_missing_train_feature_fill=0.)
RAW_INPUTS = ["BORE_OIL_VOL", "BORE_GAS_VOL", "BORE_WAT_VOL", "ON_STREAM_HRS",
              "AVG_DP_TUBING", "AVG_ANNULUS_PRESS", "AVG_CHOKE_SIZE_P",
              "AVG_WHP_P", "AVG_WHT_P", "DP_CHOKE_SIZE"]
FEATURES = ["ON_STREAM_HRS", "AVG_DP_TUBING", "AVG_ANNULUS_PRESS",
            "AVG_CHOKE_SIZE_P", "AVG_WHP_P", "AVG_WHT_P", "DP_CHOKE_SIZE",
            "LOG_OIL", "LOG_GAS", "LOG_WATER",
            "LOG_OIL_LAG_1", "LOG_OIL_LAG_3", "LOG_OIL_LAG_7",
            "LOG_OIL_LAG_14", "LOG_OIL_LAG_30",
            "LOG_OIL_MEAN_3", "LOG_OIL_MEAN_7", "LOG_OIL_MEAN_14", "LOG_OIL_MEAN_30",
            "LOG_OIL_STD_7", "LOG_OIL_STD_14", "LOG_OIL_STD_30",
            "LOG_OIL_DIFF_1", "LOG_OIL_DIFF_7", "LOG_OIL_DIFF_30",
            "ON_STREAM_FRAC", "SHUTIN_FLAG", "WATER_CUT", "LOG_GOR",
            "CHOKE_DIFF_1", "WHP_DIFF_1", "DAYS_SINCE_SHUTIN"]
_RAW_CACHE = {}


def engineer_features(raw):
    """Pure past-only feature generation; raw is indexed by calendar day."""
    f = raw[RAW_INPUTS].copy().apply(pd.to_numeric, errors="coerce").ffill(limit=7)
    oil = f.BORE_OIL_VOL.clip(lower=0.)
    gas = f.BORE_GAS_VOL.clip(lower=0.)
    water = f.BORE_WAT_VOL.clip(lower=0.)
    f["LOG_OIL"], f["LOG_GAS"], f["LOG_WATER"] = np.log1p(oil), np.log1p(gas), np.log1p(water)
    for lag in [1, 3, 7, 14, 30]:
        f[f"LOG_OIL_LAG_{lag}"] = f.LOG_OIL.shift(lag)
    for window in [3, 7, 14, 30]:
        f[f"LOG_OIL_MEAN_{window}"] = f.LOG_OIL.rolling(window, min_periods=window).mean()
    for window in [7, 14, 30]:
        f[f"LOG_OIL_STD_{window}"] = f.LOG_OIL.rolling(window, min_periods=window).std()
    for lag in [1, 7, 30]:
        f[f"LOG_OIL_DIFF_{lag}"] = f.LOG_OIL - f.LOG_OIL.shift(lag)
    f["ON_STREAM_FRAC"] = f.ON_STREAM_HRS / 24.
    # The original OR formula is retained. Unknown inputs remain unknown and
    # are handled by train-only imputation, rather than declaring normal flow.
    shut = (f.BORE_OIL_VOL <= 0) | (f.ON_STREAM_HRS <= 0)
    known = f.BORE_OIL_VOL.notna() & f.ON_STREAM_HRS.notna()
    f["SHUTIN_FLAG"] = shut.astype(float).where(known | shut)
    f["WATER_CUT"] = water / (oil + water + 1e-6)
    f["LOG_GOR"] = np.log1p(gas / (oil + 1.))
    f["CHOKE_DIFF_1"] = f.AVG_CHOKE_SIZE_P - f.AVG_CHOKE_SIZE_P.shift(1)
    f["WHP_DIFF_1"] = f.AVG_WHP_P - f.AVG_WHP_P.shift(1)
    dates = pd.Series(f.index, index=f.index)
    last_shut = dates.where(f.SHUTIN_FLAG.eq(1.)).ffill()
    f["DAYS_SINCE_SHUTIN"] = (dates - last_shut).dt.days.fillna(999).clip(0, 999)
    return f[FEATURES].replace([np.inf, -np.inf], np.nan)


def make_history_windows(root, well, origins):
    path = Path(root) / "data/Volve production data.xlsx"
    cache_key = str(path.resolve())
    if cache_key not in _RAW_CACHE:
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != SOURCE_SHA256:
            raise ValueError("Workbook checksum differs from audited original.")
        raw = pd.read_excel(path, sheet_name="Daily Production Data")
        _RAW_CACHE[cache_key] = raw
    raw = _RAW_CACHE[cache_key]
    selected = raw.loc[raw.WELL_BORE_CODE.eq(WELLS[well]), ["DATEPRD", *RAW_INPUTS]].copy()
    selected.DATEPRD = pd.to_datetime(selected.DATEPRD)
    if selected.DATEPRD.duplicated().any():
        raise ValueError("Duplicate dates in prior-hybrid inputs.")
    daily = selected.set_index("DATEPRD").sort_index().asfreq("D")
    features = engineer_features(daily)
    windows = []
    for origin in pd.to_datetime(origins):
        expected = pd.date_range(origin-pd.Timedelta(days=44), origin, freq="D")
        windows.append(features.reindex(expected).to_numpy(dtype=np.float32))
    x = np.asarray(windows, dtype=np.float32)
    assert x.shape == (len(origins), 45, 32)
    return x


class Chomp1d(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size

    def forward(self, x):
        return x if self.size == 0 else x[:, :, :-self.size]


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation, dropout):
        super().__init__()
        pad = 2*dilation
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, 3, padding=pad, dilation=dilation),
            Chomp1d(pad), nn.GELU(), nn.Dropout(dropout))
        self.skip = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.norm = nn.GroupNorm(1, out_channels)

    def forward(self, x):
        return self.norm(self.net(x) + self.skip(x))


class PreviousTCNGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.tcn = nn.Sequential(*[TemporalBlock(32, 32, d, .15) for d in [1, 2, 4]])
        self.gru = nn.GRU(input_size=32, hidden_size=48, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(48, 48), nn.GELU(), nn.Dropout(.15), nn.Linear(48, 30))
        frac = .1/.35
        self.alpha_logits = nn.Parameter(torch.full((30,), float(np.log(frac/(1-frac)))))

    def forward(self, x):
        encoded = self.tcn(x.transpose(1, 2)).transpose(1, 2)
        _, hidden = self.gru(encoded)
        alpha = .35*torch.sigmoid(self.alpha_logits)
        return self.head(hidden[-1])*alpha, alpha


def _set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _fingerprint(x, y, origin, meta, cutoff):
    h = hashlib.sha256()
    for a in [x, y, origin]:
        h.update(np.ascontiguousarray(a).tobytes())
    h.update(meta.to_csv(index=False).encode())
    h.update(json.dumps(dict(config=CONFIG, seeds=SEEDS, cutoff=cutoff), sort_keys=True).encode())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def _train_seed(x, y, seed, device):
    _set_seed(seed)
    model = PreviousTCNGRU().to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=64, shuffle=True, num_workers=0)
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    logs = []
    for epoch in range(1, 10):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optim.zero_grad(set_to_none=True)
            correction, _ = model(xb)
            loss = (.65*nn.functional.smooth_l1_loss(correction, yb, beta=.5)
                    + .35*nn.functional.mse_loss(correction, yb)
                    + .01*correction.square().mean())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optim.step()
            losses.append(float(loss.detach()))
        logs.append(dict(epoch=epoch, mean_batch_loss=float(np.mean(losses))))
    return model.eval(), logs


def _predict(model, x, origin, scale, device):
    pieces = []
    with torch.no_grad():
        for i in range(0, len(x), 256):
            correction, _ = model(torch.from_numpy(x[i:i+256]).to(device))
            pieces.append(correction.cpu().numpy())
    return np.maximum(0., origin[:, None] + np.concatenate(pieces)*scale[None, :])


def fit_predict_previous(ds, well, period, root):
    """Return the three-seed average on exactly the requested common origins.

    Validation uses the matching fold's expanding training data. Both 2016
    periods share a fit through 2015-12-31; later observations update inputs
    but never train weights/scalers/imputers. No old project is imported.
    """
    root = Path(root)
    d = ds[(well, 90)]
    train_ids, valid_ids, cutoff = fold(d, period)
    if period.startswith("confirmation"):
        cutoff = "2015-12-31"
        train_ids = indices(d, end=cutoff)
    assert d["meta"].iloc[train_ids].last_target.max() <= pd.Timestamp(cutoff)
    assert d["meta"].iloc[train_ids].last_target.max() <= d["meta"].iloc[valid_ids].origin_date.min()
    x = make_history_windows(root, well, d["meta"].origin_date)
    fp = _fingerprint(x[train_ids], d["y"][train_ids], d["origin"][train_ids],
                      d["meta"].iloc[train_ids], cutoff)
    prefix = f"previous30_{well}_{cutoff}"
    (root/"models").mkdir(exist_ok=True)
    (root/"logs").mkdir(exist_ok=True)
    (root/"results").mkdir(exist_ok=True)
    prep_path = root/"models"/f"{prefix}_preprocessing.joblib"
    train_flat = x[train_ids].reshape(-1, 32)
    # Explicit fallback retains feature dimensionality even if an entire
    # sensor column has no training observations in one well.
    medians = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0.
                        for c in train_flat.T], dtype=np.float32)
    filled_train = np.where(np.isfinite(train_flat), train_flat, medians)
    scaler = StandardScaler().fit(filled_train)
    residual = (d["y"][train_ids] - d["origin"][train_ids, None]).astype(np.float32)
    horizon_scale = np.maximum(np.sqrt(np.mean(residual**2, axis=0)), 1.).astype(np.float32)
    prep = dict(fingerprint=fp, median=medians, scaler=scaler, horizon_scale=horizon_scale,
                features=FEATURES, config=CONFIG, cutoff=cutoff, source_sha256=SOURCE_SHA256,
                train_origins=len(train_ids), all_missing_training_features=
                [FEATURES[i] for i in np.flatnonzero(~np.isfinite(train_flat).any(axis=0))])
    if prep_path.exists():
        saved = joblib.load(prep_path)
        if saved["fingerprint"] != fp:
            raise ValueError(f"Prior hybrid cached training fingerprint changed: {prep_path}")
        prep = saved
        medians, scaler, horizon_scale = prep["median"], prep["scaler"], prep["horizon_scale"]
    else:
        joblib.dump(prep, prep_path)
    def transform(ids):
        values = x[ids].reshape(-1, 32)
        values = np.where(np.isfinite(values), values, medians)
        return scaler.transform(values).reshape(len(ids), 45, 32).astype(np.float32)
    train_x, val_x = transform(train_ids), transform(valid_ids)
    train_y = (residual/horizon_scale[None, :]).astype(np.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions, metric_rows = [], []
    for seed in SEEDS:
        path = root/"models"/f"{prefix}_seed{seed}.pt"
        if path.exists():
            saved = torch.load(path, map_location=device, weights_only=True)
            if saved["fingerprint"] != fp:
                raise ValueError(f"Prior hybrid checkpoint fingerprint changed: {path}")
            model = PreviousTCNGRU().to(device)
            model.load_state_dict(saved["state_dict"])
            model.eval()
        else:
            started = time.monotonic()
            model, logs = _train_seed(train_x, train_y, seed, device)
            torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                            fingerprint=fp, seed=seed, cutoff=cutoff, config=CONFIG), path)
            journal = dict(seed=seed, cutoff=cutoff, well=well, fingerprint=fp,
                           train_origins=len(train_ids), config=CONFIG, history=logs,
                           source_sha256=SOURCE_SHA256, seconds=time.monotonic()-started,
                           maximum_training_target=str(d["meta"].iloc[train_ids].last_target.max().date()))
            (root/"logs"/f"{prefix}_seed{seed}.json").write_text(json.dumps(journal, indent=2), encoding="utf-8")
            print(json.dumps(dict(previous_hybrid_trained=well, cutoff=cutoff, seed=seed,
                                  seconds=round(journal["seconds"], 2))), flush=True)
        prediction = _predict(model, val_x, d["origin"][valid_ids], horizon_scale, device)
        predictions.append(prediction)
        metric_rows.append(dict(well=well, period=period, seed=seed,
                                **score(d["y"][valid_ids], prediction)))
    stack = np.stack(predictions)
    mean = stack.mean(axis=0)
    metric_rows.append(dict(well=well, period=period, seed="ensemble",
                            **score(d["y"][valid_ids], mean)))
    pd.DataFrame(metric_rows).to_csv(root/"results"/f"previous30_{well}_{period}_seed_metrics.csv", index=False)
    np.savez_compressed(root/"results"/f"previous30_{well}_{period}_predictions.npz",
                        predictions=stack, ensemble=mean, actual=d["y"][valid_ids],
                        origin_dates=d["meta"].iloc[valid_ids].origin_date.astype(str).to_numpy(dtype=str),
                        seeds=np.asarray(SEEDS), train_cutoff=np.asarray(cutoff))
    return mean
