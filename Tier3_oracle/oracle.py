"""Retrospective perfect-future-operations scenarios, NEVER an origin-only forecast."""
import sys,os,json,hashlib,time,traceback,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBRegressor
from data import H,WELLS,AUX,PERIODS,indices,fold,weights,expanded,score,objective,one_input
from neural import load_model,predict

OPS=['ON_STREAM_HRS','AVG_CHOKE_SIZE_P','AVG_WHP_P','AVG_WHT_P','AVG_DOWNHOLE_PRESSURE',
     'AVG_DOWNHOLE_TEMPERATURE','AVG_DP_TUBING','AVG_ANNULUS_PRESS','DP_CHOKE_SIZE']
DONORS=['oof1','oof2','val1','val2']; VALS=['val1','val2']; FINALS=['confirmation1','confirmation2']
FORBIDDEN=['BORE_OIL_VOL','BORE_GAS_VOL','BORE_WAT_VOL','BORE_WI_VOL']
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,default=str).encode()).hexdigest()
def dump(name,value):
    p=ROOT/name;p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(value,indent=2,default=str),encoding='utf8')
def log(event,**kwargs):
    r=dict(time_utc=pd.Timestamp.now(tz='UTC').isoformat(),event=event,**kwargs)
    with (ROOT/'logs/experiments.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(r,default=str)+'\n')
    print(json.dumps(r,default=str),flush=True)
def experiment(key,config,fn):
    path=ROOT/f'results/cache/{key}.joblib';path.parent.mkdir(exist_ok=True)
    if path.exists():return joblib.load(path)
    log('started',id=key,config=config);start=time.monotonic()
    try:
        out=fn();joblib.dump(out,path,compress=3);log('completed',id=key,seconds=time.monotonic()-start);return out
    except BaseException as e:
        log('interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',id=key,error=str(e),traceback=traceback.format_exc());raise

def setup():
    data=joblib.load(ROOT/'data/prepared.joblib');ds={w:data[w,90] for w in WELLS}
    raw=pd.read_excel(ROOT/'data/Volve production data.xlsx',sheet_name='Daily Production Data')
    raw.DATEPRD=pd.to_datetime(raw.DATEPRD)
    frames={w:raw[raw.WELL_BORE_CODE.eq(code)].set_index('DATEPRD').sort_index().asfreq('D') for w,code in WELLS.items()}
    future={};op_at_origin={};base={};audits=[]
    for w,d in ds.items():
        frame=frames[w];pos=frame.index.get_indexer(d['meta'].origin_date)
        assert np.all(pos>=0)
        vals=frame[OPS].to_numpy(dtype=float)
        future[w]=vals[pos[:,None]+np.arange(1,31)[None,:]]
        op_at_origin[w]=vals[pos]
        base[w]={p:joblib.load(ROOT/f'reference/ensemble_N04_{w}_{p}.joblib') for p in DONORS}
        for c in OPS:
            for period in [*VALS,*FINALS]:
                ids=indices(d,*PERIODS[period]);a=future[w][ids,:,OPS.index(c)]
                audits.append(dict(well=w,period=period,variable=c,missing=int(np.isnan(a).sum()),
                                   n_pairs=a.size,min=float(np.nanmin(a)),max=float(np.nanmax(a))))
    pd.DataFrame(audits).to_csv(ROOT/'results/future_covariate_audit.csv',index=False)
    exceptions=raw[raw.WELL_BORE_CODE.isin(WELLS.values())&raw.ON_STREAM_HRS.eq(0)&raw.BORE_OIL_VOL.gt(0)]
    exceptions[['WELL_BORE_CODE','DATEPRD','ON_STREAM_HRS','BORE_OIL_VOL']].to_csv(ROOT/'results/zero_hours_positive_oil.csv',index=False)
    return ds,frames,future,op_at_origin,base

def nanmean(x,axis):
    count=np.isfinite(x).sum(axis=axis);total=np.nansum(x,axis=axis)
    return np.divide(total,count,out=np.full_like(total,np.nan,dtype=float),where=count>0)

def features(d,idx,base,future,at_origin,group,standalone=False):
    """Only explicit allowlisted future operating channels. Oil targets never accessed."""
    x=expanded(d,idx,None if standalone else base,features='oil',residual_features='full')
    if group=='causal':return x
    cols=[0] if group=='hours' else list(range(len(OPS)))
    f=np.asarray(future[idx][:,:,cols],dtype=float)
    now=at_origin[idx][:,cols]
    avg=nanmean(f,1);sd=np.sqrt(nanmean((f-avg[:,None,:])**2,1))
    add=[f.reshape(-1,len(cols)),(f-now[:,None,:]).reshape(-1,len(cols)),
         np.isnan(f).astype(float).reshape(-1,len(cols)),np.repeat(avg,H,axis=0),np.repeat(sd,H,axis=0),
         np.repeat(np.isnan(f).mean(1),H,axis=0)]
    hours=future[idx,:,0]
    add.extend([np.where(np.isnan(hours),np.nan,(hours<=0).astype(float)).reshape(-1,1),
                np.repeat(np.nanmean(hours>0,axis=1),H)[:,None]])
    return np.column_stack([x,*add]).astype('float32')

def tree_configs():
    return {
       'T0':dict(depth=2,trees=300,regularization=30,recency=730),
       'T1':dict(depth=3,trees=500,regularization=20,recency=730),
       'T2':dict(depth=4,trees=500,regularization=50,recency=365),
       'T3':dict(depth=3,trees=700,regularization=50,recency=0)}

def model_fit(ds,future,at_origin,base,w,period,group,c,standalone=False,save=None):
    d=ds[w]
    if standalone:
        cut='2015-12-31' if period in FINALS else str((pd.Timestamp(PERIODS[period][0])-pd.Timedelta(days=1)).date())
        tr=indices(d,end=cut);bp=None;target=d['Y'][tr]
    else:
        donors=DONORS if period in FINALS else DONORS[:DONORS.index(period)]
        tr=np.concatenate([base[w][p]['idx'] for p in donors])
        bp=np.concatenate([base[w][p]['pred'] for p in donors])
        cut='2015-12-31' if period in FINALS else str((pd.Timestamp(PERIODS[period][0])-pd.Timedelta(days=1)).date())
        target=(d['y'][tr]-bp)/d['scale'][tr,None]
    assert d['meta'].iloc[tr].last_target.max()<=pd.Timestamp(cut)
    va=indices(d,*PERIODS[period]);assert pd.Timestamp(cut)<=d['meta'].iloc[va].origin_date.min()
    xx=features(d,tr,bp,future[w],at_origin[w],group,standalone)
    model=XGBRegressor(n_estimators=c['trees'],max_depth=c['depth'],learning_rate=.03,
            reg_lambda=c['regularization'],min_child_weight=20,subsample=.85,colsample_bytree=.9,
            objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=11)
    model.fit(xx,target.ravel(),sample_weight=np.repeat(weights(d,tr,cut,c['recency']),H))
    if save:
        joblib.dump(dict(model=model,config=c,group=group,cutoff=cut,standalone=standalone,
           allowed_future_columns=[] if group=='causal' else (OPS[:1] if group=='hours' else OPS),
           max_training_target=str(d['meta'].iloc[tr].last_target.max()),origins=len(tr),
           residual_base_definition='mean of seeds 11,29,47 N04; clip each physical forecast before mean',
           scenario='actual measured future operations; oracle only'),ROOT/f'models/{save}.joblib')
    vp=None if standalone else base[w][period]['pred']
    pred=model.predict(features(d,va,vp,future[w],at_origin[w],group,standalone)).reshape(-1,H)
    return dict(idx=va,pred=np.maximum(0,d['origin'][va,None]+d['scale'][va,None]*pred) if standalone else pred*d['scale'][va,None])

def gated(p,future,idx,gate):
    if not gate:return p
    # Observed hours==0 is imperfect in the source: its exception is retained.
    return np.where(future[idx,:,0]==0,0.,p)

def blended(d,idx,base,correction,strength,persistence_weight,future,gate):
    pred=(1-persistence_weight)*np.maximum(0,base+strength*correction)+persistence_weight*d['origin'][idx,None]
    return gated(pred,future,idx,gate)

def selection_stage(ds,future,at_origin,base):
    rows=[];solo=[];configs=tree_configs();dump('config/tree_search.json',configs)
    for group in ['causal','hours','operations']:
        for name,c in configs.items():
            for w,d in ds.items():
                for period in VALS:
                    r=experiment(f'residual_{group}_{name}_{w}_{period}',c,lambda:model_fit(ds,future,at_origin,base,w,period,group,c))
                    idx=r['idx'];bp=base[w][period]['pred'];pers=np.repeat(d['origin'][idx,None],H,axis=1)
                    for strength in [0.,.25,.5,1.]:
                        for pw in [0.,.25,.5,.75]:
                            for gate in ([False] if group=='causal' else [False,True]):
                                p=blended(d,idx,bp,r['pred'],strength,pw,future[w],gate)
                                rows.append(dict(group=group,config=name,well=w,period=period,strength=strength,
                                    persistence_weight=pw,gate=gate,objective=objective(d['y'][idx],p,pers),**score(d['y'][idx],p)))
            pd.DataFrame(rows).to_csv(ROOT/'results/validation_grid.csv',index=False)
    for group in ['hours','operations']:
        for name,c in configs.items():
            for w,d in ds.items():
                for period in VALS:
                    r=experiment(f'standalone_{group}_{name}_{w}_{period}',c,lambda:model_fit(ds,future,at_origin,base,w,period,group,c,True))
                    idx=r['idx'];pers=np.repeat(d['origin'][idx,None],H,axis=1)
                    for gate in [False,True]:
                        p=gated(r['pred'],future[w],idx,gate)
                        solo.append(dict(group=group,config=name,well=w,period=period,gate=gate,
                            objective=objective(d['y'][idx],p,pers),**score(d['y'][idx],p)))
            pd.DataFrame(solo).to_csv(ROOT/'results/standalone_validation.csv',index=False)
    table=pd.DataFrame(rows);keys=['group','config','strength','persistence_weight','gate']
    rank=table.groupby(keys).objective.mean().sort_values().reset_index();rank.to_csv(ROOT/'results/validation_ranking.csv',index=False)
    srank=pd.DataFrame(solo).groupby(['group','config','gate']).objective.mean().sort_values().reset_index()
    srank.to_csv(ROOT/'results/standalone_ranking.csv',index=False)
    best={g:rank[(rank.group==g)&(rank.strength>0)].iloc[0].to_dict() for g in ['causal','hours','operations']}
    ablations={g:rank[(rank.group==g)&rank.strength.eq(0)].iloc[0].to_dict() for g in ['causal','hours','operations']}
    standalone={g:srank[srank.group==g].iloc[0].to_dict() for g in ['hours','operations']}
    s=dict(hybrids=best,zero_correction_ablations=ablations,standalone=standalone,tree_configs=configs,
        primary_oracle_group=min(['hours','operations'],key=lambda g:best[g]['objective']),
        base_neural_config=json.loads((ROOT/'reference/frozen_selection.json').read_text())['selection']['neural_config'],
        source_sha256=hashlib.sha256((ROOT/'data/Volve production data.xlsx').read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256((ROOT/'config/protocol.json').read_bytes()).hexdigest())
    frozen=dict(frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),selection=s,sha256=digest(s),
        code_hashes={x:hashlib.sha256((ROOT/x).read_bytes()).hexdigest() for x in ['oracle.py','src/data.py','src/neural.py']})
    path=ROOT/'config/frozen_selection.json'
    if path.exists():assert json.loads(path.read_text())['selection']==s
    else:dump('config/frozen_selection.json',frozen)
    log('FROZEN_ORACLE_SELECTION',sha256=frozen['sha256'],best=best)

def neural_base(w,d,idx):
    preds=[]
    for seed in [11,29,47]:
        net,ck=load_model(ROOT/f'models/{w}_4f914c54fa4e_2015-12-31_{seed}.pt')
        assert ck['metadata']['cutoff']=='2015-12-31'
        preds.append(np.maximum(0,d['origin'][idx,None]+d['scale'][idx,None]*predict(net,d['X'][idx])))
    return np.mean(preds,0)

def forecast_frame(w,period,model,d,idx,p,knowledge):
    origins=d['meta'].iloc[idx].origin_date.to_numpy()
    return pd.DataFrame(dict(well=w,period=period,model=model,origin=np.repeat(origins,H),
        target_date=np.repeat(origins,H)+np.tile(np.arange(1,H+1).astype('timedelta64[D]'),len(idx)),
        lead=np.tile(np.arange(1,H+1),len(idx)),observed=d['y'][idx].ravel(),predicted=p.ravel(),
        scenario=knowledge))

def evaluate(ds,frames,future,at_origin,base):
    frozen=json.loads((ROOT/'config/frozen_selection.json').read_text());s=frozen['selection']
    assert digest(s)==frozen['sha256']
    old=pd.read_csv(ROOT/'reference/forecasts.csv.gz',parse_dates=['origin','target_date'])
    keep=['Persistence','NHiTS','NHiTS_XGB','XGBoost','Ridge_XGB']
    out=[old[old.model.isin(keep)].drop(columns='condition').assign(scenario='origin-only original')]
    checks=[];audit_features=[]
    for w,d in ds.items():
        for period in FINALS:
            idx=indices(d,*PERIODS[period]);bp=neural_base(w,d,idx);base[w][period]=dict(idx=idx,pred=bp)
            old_h=old[old.well.eq(w)&old.period.eq(period)&old.model.eq('NHiTS_XGB')].sort_values(['origin','lead']).predicted.to_numpy().reshape(-1,H)
            assert len(old_h)==len(idx)
            p=gated(old_h,future[w],idx,True)
            out.append(forecast_frame(w,period,'Original_hybrid_hours_gate',d,idx,p,'actual future ON_STREAM_HRS; no retraining'))
            for group in ['causal','hours','operations']:
                c=s['hybrids'][group];tree=s['tree_configs'][c['config']]
                r=experiment(f'final_residual_{group}_{w}_{period}',c,lambda:model_fit(ds,future,at_origin,base,w,period,group,tree,save=f'{w}_{group}_hybrid'))
                p=blended(d,idx,bp,r['pred'],c['strength'],c['persistence_weight'],future[w],c['gate'])
                label={'causal':'Causal_retuned_hybrid','hours':'Oracle_hours_hybrid','operations':'Oracle_operations_hybrid'}[group]
                knowledge='origin-only retuned control' if group=='causal' else 'oracle actual future '+group
                out.append(forecast_frame(w,period,label,d,idx,p,knowledge))
                if group!='causal':
                    origin=d['meta'].iloc[idx[0]].origin_date
                    f=frames[w];scenario=f.loc[origin+pd.Timedelta(days=1):origin+pd.Timedelta(days=30),OPS]
                    reloaded=predict_scenario(w,f,origin,scenario,group)
                    maxdiff=float(np.abs(reloaded-p[0]).max());assert maxdiff<.005,(w,group,maxdiff)
                    mutated=f.copy();mutated.loc[mutated.index>origin,FORBIDDEN]=np.nan
                    no_targets=predict_scenario(w,mutated,origin,scenario,group)
                    assert np.array_equal(reloaded,no_targets)
                    zero=scenario.copy();zero.ON_STREAM_HRS=0
                    zp=predict_scenario(w,mutated,origin,zero,group)
                    checks.append(dict(well=w,period=period,group=group,max_reload_error=maxdiff,
                        future_oil_gas_water_mutation_error=float(np.abs(reloaded-no_targets).max()),
                        zero_hours_scenario_effect=float(np.abs(zp-reloaded).max())))
            for group in ['hours','operations']:
                c=s['standalone'][group];tree=s['tree_configs'][c['config']]
                r=experiment(f'final_standalone_{group}_{w}_{period}',c,lambda:model_fit(ds,future,at_origin,base,w,period,group,tree,True,save=f'{w}_{group}_standalone'))
                p=gated(r['pred'],future[w],idx,c['gate'])
                out.append(forecast_frame(w,period,f'Oracle_{group}_XGBoost',d,idx,p,'oracle actual future '+group))
            for k,i in enumerate(idx):
                z=pd.DataFrame(future[w][i],columns=OPS)
                z.insert(0,'target_date',pd.date_range(d['meta'].iloc[i].origin_date+pd.Timedelta(days=1),periods=H))
                z.insert(0,'origin',d['meta'].iloc[i].origin_date);z.insert(0,'period',period);z.insert(0,'well',w)
                audit_features.append(z)
    pd.concat(out,ignore_index=True).to_csv(ROOT/'results/forecasts.csv.gz',index=False,float_format='%.12g')
    pd.concat(audit_features,ignore_index=True).to_csv(ROOT/'results/actual_future_operating_inputs.csv.gz',index=False,float_format='%.12g')
    dump('results/inference_checks.json',checks)
    log('ORACLE_CONFIRMATION_COMPLETE',rows=sum(len(x) for x in out),frozen_hash=frozen['sha256'])

def predict_scenario(w,history_frame,origin,future_operations,group='operations'):
    """Conditional forecast requires explicit30-row future ops, never reads future oil."""
    origin=pd.Timestamp(origin);frozen=json.loads((ROOT/'config/frozen_selection.json').read_text());s=frozen['selection']
    assert digest(s)==frozen['sha256']
    assert origin>=pd.Timestamp('2015-12-31')
    past=history_frame.loc[:origin].copy().asfreq('D')
    assert past.index[-1]==origin
    past['OIL_INPUT']=past.BORE_OIL_VOL.ffill(limit=7)
    inp=one_input(past.iloc[-180:],90)
    d={k:np.asarray([inp[k]]) for k in ['X','origin','scale','features']};d['oil_count']=inp['oil_count']
    expected=pd.date_range(origin+pd.Timedelta(days=1),periods=H)
    assert future_operations.index.equals(expected),'Provide30 calendar dates following the origin'
    cols=OPS[:1] if group=='hours' else OPS
    if not set(cols).issubset(future_operations):raise ValueError('Missing scenario columns: '+str(cols))
    # Missing unused future channels in hours-only mode are filled as NaN, not looked up.
    scenario=future_operations.reindex(columns=OPS).to_numpy(float)[None,:,:]
    now=past[OPS].iloc[-1].to_numpy(float)[None,:]
    artifact=joblib.load(ROOT/f'models/{w}_{group}_hybrid.joblib');assert artifact['cutoff']=='2015-12-31'
    bp=neural_base(w,d,np.array([0]))
    correction=artifact['model'].predict(features(d,np.array([0]),bp,scenario,now,group)).reshape(1,H)*d['scale'][:,None]
    c=s['hybrids'][group]
    return blended(d,np.array([0]),bp,correction,c['strength'],c['persistence_weight'],scenario,c['gate'])[0]

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['prepare','select','evaluate','all']);args=ap.parse_args()
    log('invocation',stage=args.stage)
    ds,frames,future,at_origin,base=setup()
    if args.stage in ['select','all']:selection_stage(ds,future,at_origin,base)
    if args.stage in ['evaluate','all']:evaluate(ds,frames,future,at_origin,base)
