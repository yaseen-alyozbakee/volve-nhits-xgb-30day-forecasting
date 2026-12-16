"""Calendar-day, origin-causal Volve inputs. No learned full-series transforms."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = 30
WELLS = {"F12": "NO 15/9-F-12 H", "F11": "NO 15/9-F-11 H", "F14": "NO 15/9-F-14 H"}
AUX = ["ON_STREAM_HRS", "AVG_CHOKE_SIZE_P", "AVG_WHP_P", "AVG_WHT_P", "BORE_WAT_VOL", "BORE_GAS_VOL"]
PERIODS = {
    "oof1": ["2014-06-01", "2014-09-30"],
    "oof2": ["2014-10-01", "2014-12-31"],
    "val1": ["2015-01-01", "2015-06-30"],
    "val2": ["2015-07-01", "2015-12-31"],
    "confirmation1": ["2016-01-01", "2016-04-30"],
    "confirmation2": ["2016-05-01", "2016-09-17"],
}

def load_frames(path=None):
    path = Path(path or ROOT / "data/Volve production data.xlsx")
    raw = pd.read_excel(path, sheet_name="Daily Production Data")
    frames, audits = {}, []
    for well, code in WELLS.items():
        d = raw.loc[raw.WELL_BORE_CODE.eq(code), ["DATEPRD", "BORE_OIL_VOL", *AUX]].copy()
        d.DATEPRD = pd.to_datetime(d.DATEPRD)
        d = d.sort_values("DATEPRD")
        assert len(d) and not d.DATEPRD.duplicated().any()
        assert not (d.BORE_OIL_VOL.dropna() < 0).any()
        f = d.set_index("DATEPRD").asfreq("D")
        f["OIL_INPUT"] = f.BORE_OIL_VOL.ffill(limit=7)
        frames[well] = f
        audits.append(dict(well=well, rows=len(d), calendar_days=len(f), missing_dates=len(f)-len(d),
                           missing_oil_rows=int(d.BORE_OIL_VOL.isna().sum()), observed_zeros=int(d.BORE_OIL_VOL.eq(0).sum()),
                           start=str(f.index.min().date()), end=str(f.index.max().date()),
                           source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return frames, audits

def one_input(past, length):
    """Takes only past (max 180 days). Also used by standalone inference."""
    q = past.OIL_INPUT.to_numpy(dtype=float)
    if len(q) < 180 or not np.isfinite(q).all() or pd.isna(past.BORE_OIL_VOL.iloc[-1]):
        raise ValueError("Require 180 calendar days of observed/causally filled history and observed origin")
    origin = q[-1]
    local = q[-length:]
    scale = max(local.mean(), local.std(), 50.)
    feats, names = [], []
    def add(n,v): names.append(n); feats.append(float(v))
    add("log_scale", np.log1p(scale))
    add("origin_scaled", origin/scale)
    add("missing_oil180", past.BORE_OIL_VOL.isna().mean())
    for lag in [0,1,2,3,6,7,13,14,29,30,59,89,119,179]:
        add(f"oil_lag{lag}", q[-1-lag]/scale)
    for window in [7,14,30,60,90,180]:
        z=q[-window:]
        add(f"mean{window}",z.mean()/scale)
        add(f"std{window}",z.std()/scale)
        add(f"zero{window}",np.mean(z==0))
        add(f"slope{window}",np.polyfit(np.arange(window),z,1)[0]/scale)
        add(f"median{window}",np.median(z)/scale)
    nz = np.flatnonzero(q>0)
    add("days_since_positive",len(q)-1-nz[-1] if len(nz) else len(q))
    oil_count=len(feats)
    for c in AUX:
        a=pd.to_numeric(past[c], errors="coerce").to_numpy(dtype=float)
        if c.endswith("_VOL"): a=np.log1p(np.maximum(a,0))
        add(c+"_last",a[-1])
        for n in [7,30]:
            z=a[-n:]; z=z[np.isfinite(z)]
            add(c+f"_mean{n}",z.mean() if len(z) else np.nan)
        add(c+"_missing30",np.isnan(a[-30:]).mean())
    return dict(X=((local-origin)/scale).astype("float32"),features=np.asarray(feats,dtype="float32"),
                origin=float(origin),scale=float(scale),feature_names=names,oil_count=oil_count)

def prepare(frame,length=90):
    inputs,targets,meta=[],[],[]
    for i in range(179,len(frame)-H):
        y=frame.BORE_OIL_VOL.iloc[i+1:i+H+1].to_numpy(dtype=float)
        if not np.isfinite(y).all(): continue
        try: inp=one_input(frame.iloc[i-179:i+1],length)
        except ValueError: continue
        inputs.append(inp); targets.append(y)
        meta.append(dict(origin_date=frame.index[i],first_target=frame.index[i+1],last_target=frame.index[i+H]))
    d={k:np.stack([x[k] for x in inputs]) for k in ["X","features","origin","scale"]}
    d.update(y=np.asarray(targets),meta=pd.DataFrame(meta),feature_names=inputs[0]["feature_names"],oil_count=inputs[0]["oil_count"])
    d["Y"]=((d["y"]-d["origin"][:,None])/d["scale"][:,None]).astype("float32")
    return d

def indices(d,start=None,end=None):
    m=np.ones(len(d["y"]),dtype=bool)
    if start is not None: m &= (d["meta"].first_target>=pd.Timestamp(start)).to_numpy()
    if end is not None: m &= (d["meta"].last_target<=pd.Timestamp(end)).to_numpy()
    return np.flatnonzero(m)

def fold(d,period):
    start,end=PERIODS[period]
    cut=pd.Timestamp(start)-pd.Timedelta(days=1)
    tr=indices(d,end=cut); va=indices(d,start,end)
    assert len(tr)>25 and len(va)>20
    assert d["meta"].iloc[tr].last_target.max() < d["meta"].iloc[va].first_target.min()
    return tr,va,str(cut.date())

def weights(d,idx,cut,recency):
    if not recency: return np.ones(len(idx))
    age=(pd.Timestamp(cut)-d["meta"].iloc[idx].last_target).dt.days.to_numpy()
    return np.exp(-np.maximum(age,0)/recency)

def expanded(d,idx,base=None,features="ops",residual_features="full"):
    a=d["features"][idx]
    if features=="oil": a=a[:,:d["oil_count"]]
    h=np.tile(np.arange(1,H+1)/H,len(idx))[:,None]
    xx=np.column_stack([np.repeat(a,H,axis=0),h])
    if base is not None:
        b=(base-d["origin"][idx,None])/d["scale"][idx,None]
        ex=[b.ravel()[:,None]]
        if residual_features=="full":
            ex += [np.repeat(b.mean(1),H)[:,None],np.repeat(b.std(1),H)[:,None],
                   np.repeat(b[:,-1],H)[:,None]]
        xx=np.column_stack([xx,*ex])
    return xx.astype("float32")

def physical(d,idx,p):
    return np.maximum(0,d["origin"][idx,None]+d["scale"][idx,None]*p)

def score(y,p):
    err=np.asarray(p,dtype=float)-np.asarray(y,dtype=float)
    den=np.sum((y-np.mean(y))**2)
    return dict(RMSE=float(np.sqrt(np.mean(err**2))),MAE=float(np.mean(np.abs(err))),
                R2=float(1-np.sum(err**2)/den) if den>1e-12 else float("nan"))

def objective(y,p,persist):
    a,b=score(y,p),score(y,persist)
    return .5*(a["RMSE"]/max(b["RMSE"],1e-9)+a["MAE"]/max(b["MAE"],1e-9))
