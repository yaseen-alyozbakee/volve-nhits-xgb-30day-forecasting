"""Reloaded-model prediction using strictly origin-truncated observations."""
from pathlib import Path
import sys,json,hashlib,argparse
import numpy as np
import pandas as pd
import joblib
from data import one_input,expanded,load_frames,WELLS
from neural import load_model,predict

def _digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,default=str).encode()).hexdigest()

def predict_origin(project,well,frame,origin,model='NHiTS_XGB'):
    project=Path(project);origin=pd.Timestamp(origin)
    frozen=json.loads((project/'config/frozen_selection.json').read_text(encoding='utf-8'));s=frozen['selection']
    assert _digest(s)==frozen['sha256'],'Frozen selection hash mismatch'
    if origin<pd.Timestamp('2015-12-31'):raise ValueError('Final trained models require origin >= 2015-12-31')
    # Truncate BEFORE reindexing, imputation and feature computation.
    past=frame.loc[frame.index<=origin].copy().asfreq('D')
    if len(past)==0 or past.index[-1]!=origin:raise ValueError('Origin observation unavailable')
    past['OIL_INPUT']=past.BORE_OIL_VOL.ffill(limit=7)
    c=s['neural_config']; inp=one_input(past.iloc[-180:],c['length'])
    def data_for(x):
        return {k:np.asarray([x[k]]) for k in ['features','origin','scale']}|{'oil_count':x['oil_count']}
    d=data_for(inp);level=inp['origin'];scale=inp['scale']
    if model in ['NHiTS_XGB','NHiTS','NHiTS_Persistence']:
        if model=='NHiTS':
            c=s['standalone_neural_config'];inp=one_input(past.iloc[-180:],c['length']);d=data_for(inp)
            level=inp['origin'];scale=inp['scale']
        if model=='NHiTS_Persistence':
            c=s['ablation_neural_config'];inp=one_input(past.iloc[-180:],c['length']);d=data_for(inp)
            level=inp['origin'];scale=inp['scale']
        preds=[]
        for seed in s['seeds']:
            net,ck=load_model(project/f'models/{well}_{_digest(c)[:12]}_2015-12-31_{seed}.pt')
            assert ck['metadata']['cutoff']=='2015-12-31'
            preds.append(np.maximum(0,level+scale*predict(net,inp['X'][None,:])[0]))
        p=np.mean(preds,axis=0)
        if model=='NHiTS_Persistence':
            wt=s['ablation']['persistence_weight'];p=(1-wt)*p+wt*level
        if model=='NHiTS_XGB':
            artifact=joblib.load(project/f'models/{well}_correction.joblib');cc=artifact['config']
            assert artifact['cutoff']=='2015-12-31'
            cor=artifact['model'].predict(expanded(d,np.array([0]),p[None,:],cc['features'],cc['residual_features']))*scale
            sel=s['primary'];p=(1-sel['persistence_weight'])*np.maximum(0,p+sel['strength']*cor)+sel['persistence_weight']*level
    elif model in ['Ridge_XGB','Ridge','XGBoost']:
        inp=one_input(past.iloc[-180:],90);d=data_for(inp)
        level=inp['origin'];scale=inp['scale']
        rm=joblib.load(project/f'models/{well}_Ridge.joblib')
        xm=joblib.load(project/f'models/{well}_XGBoost.joblib')
        assert rm['cutoff']==xm['cutoff']=='2015-12-31'
        rp=np.maximum(0,level+scale*rm['model'].predict(d['features'])[0])
        xp=np.maximum(0,level+scale*xm['model'].predict(expanded(d,np.array([0]),features=xm['config']['features'])))
        wt=s['alternative']['xgb_weight'];p=wt*xp+(1-wt)*rp
        if model=='Ridge':p=rp
        if model=='XGBoost':p=xp
    elif model=='Persistence':p=np.repeat(level,30)
    elif model=='Historical_mean':
        n=s['baseline_configs']['mean']['window'];p=np.repeat(past.OIL_INPUT.iloc[-n:].mean(),30)
    else:raise ValueError('Unsupported model: '+model)
    return pd.DataFrame(dict(well=well,origin=origin,target_date=pd.date_range(origin+pd.Timedelta(days=1),periods=30),
                             lead=np.arange(1,31),predicted=p,model=model))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--well',choices=list(WELLS),required=True)
    ap.add_argument('--origin',required=True);ap.add_argument('--workbook');ap.add_argument('--output',required=True)
    ap.add_argument('--model',default='NHiTS_XGB');args=ap.parse_args()
    root=Path(__file__).resolve().parents[1]
    frame=load_frames(args.workbook)[0][args.well]
    result=predict_origin(root,args.well,frame,args.origin,args.model);result.to_csv(args.output,index=False)
    print(result.to_string(index=False))
