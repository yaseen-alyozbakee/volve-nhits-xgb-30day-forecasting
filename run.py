"""Reproducible staged search: prepare, screen, refine, freeze, evaluate."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys,json,time,hashlib,traceback,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from data import *
from neural import fit_model,predict,save_model,load_model

SEEDS=[11,29,47]
VALS=['val1','val2']
DONORS=['oof1','oof2','val1','val2']
CPS=['confirmation1','confirmation2']
def dump(path,obj):
    path=ROOT/path; path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()
def event(event_type,**kw):
    r=dict(time_utc=pd.Timestamp.now(tz='UTC').isoformat(),event=event_type,**kw)
    with (ROOT/'logs/experiments.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,default=str)+'\n')
    print(json.dumps(r,default=str),flush=True)
def experiment(key,config,fun):
    p=ROOT/'results/cache'/f'{key}.joblib'; p.parent.mkdir(exist_ok=True)
    if p.exists(): return joblib.load(p)
    event('started',id=key,config=config); t=time.monotonic()
    try:
        result=fun(); joblib.dump(result,p,compress=3)
        event('completed',id=key,seconds=round(time.monotonic()-t,2)); return result
    except BaseException as e:
        event('interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',id=key,error=str(e),traceback=traceback.format_exc());raise

def configs():
    base=dict(length=90,width=64,dropout=.1,pools=[4,2,1],downs=[8,4,1],blocks=1,horizon=30,
              lr=.001,weight_decay=.001,loss='mixed',steps=350,batch_size=128,recency=730)
    variants=[{},dict(length=60),dict(length=120),dict(length=180),dict(width=32),dict(width=128),
              dict(dropout=0.),dict(dropout=.25),dict(loss='mae'),dict(loss='huber'),dict(loss='mse'),
              dict(recency=365),dict(recency=0),dict(steps=700,lr=.0005),dict(steps=200),
              dict(pools=[8,4,1],downs=[15,5,1]),dict(blocks=2,width=32),dict(weight_decay=.01,length=120)]
    return {f'N{i:02d}':dict(base,**v) for i,v in enumerate(variants)}

def datasets():
    file=ROOT/'data/prepared.joblib'
    fingerprint=ROOT/'data/prepared_source.sha256'
    sourcehash=hashlib.sha256((ROOT/'data/Volve production data.xlsx').read_bytes()).hexdigest()
    if file.exists():
        if fingerprint.exists():assert fingerprint.read_text().strip()==sourcehash,'Workbook changed: use a fresh output project/cache.'
        else:fingerprint.write_text(sourcehash,encoding='ascii')
        return joblib.load(file)
    frames,audit=load_frames(); ds={}
    for w,f in frames.items():
        for length in [60,90,120,180]: ds[w,length]=prepare(f,length)
    pd.DataFrame(audit).to_csv(ROOT/'results/data_quality.csv',index=False)
    manifest=[]
    for (w,l),d in ds.items():
        for p in PERIODS:
            tr,va,cut=fold(d,p)
            if p in CPS:tr=indices(d,end='2015-12-31');cut='2015-12-31'
            manifest.append(dict(well=w,length=l,period=p,train_cutoff=cut,training_origins=len(tr),
                eligible_origins=len(va),first_origin=str(d['meta'].iloc[va[0]].origin_date.date()),
                last_origin=str(d['meta'].iloc[va[-1]].origin_date.date()),target_start=PERIODS[p][0],target_end=PERIODS[p][1]))
    pd.DataFrame(manifest).to_csv(ROOT/'results/split_manifest.csv',index=False)
    for w in WELLS:
        d=ds[w,90]; d['meta'].assign(well=w).to_csv(ROOT/f'data/{w}_window_manifest.csv',index=False)
        frames[w].to_csv(ROOT/f'data/{w}_daily.csv',index_label='date')
    joblib.dump(ds,file,compress=3)
    fingerprint.write_text(sourcehash,encoding='ascii')
    return ds

def neural_predictions(ds,w,c,period,seeds,tag):
    d=ds[w,c['length']]; tr,va,cut=fold(d,period)
    if period in CPS:tr=indices(d,end='2015-12-31'); cut='2015-12-31'
    allp=[]
    for seed in seeds:
        key=f"{w}_{digest(c)[:12]}_{cut}_{seed}"
        path=ROOT/'models'/f'{key}.pt'
        if path.exists():
            model,ck=load_model(path)
            assert ck['config']==c and ck['seed']==seed and ck['metadata']['cutoff']==cut
            assert ck['metadata']['data_sha256']==SOURCE_HASH
        else:
            event('started',id=key,kind='neural_fit',config=c,seed=seed,cutoff=cut,n=len(tr))
            try:
                model,logs=fit_model(d['X'][tr],d['Y'][tr],c,seed,steps=c['steps'],weights=weights(d,tr,cut,c['recency']))
                save_model(path,model,c,seed,dict(cutoff=cut,n_train=len(tr),max_training_target=str(d['meta'].iloc[tr].last_target.max()),data_sha256=SOURCE_HASH))
                dump(Path('logs')/(key+'.json'),logs)
                event('completed',id=key,kind='neural_fit',seed=seed)
            except BaseException as e:
                event('interrupted' if isinstance(e,KeyboardInterrupt) else 'failed',id=key,error=str(e));raise
        allp.append(physical(d,va,predict(model,d['X'][va])))
    return dict(idx=va,pred=np.mean(allp,axis=0),seeds=np.stack(allp))

def screen(ds):
    cfg=configs(); dump('config/neural_search.json',cfg)
    rows=[]
    for name,c in cfg.items():
        for period in VALS:
            r=experiment(f'screen_{name}_{period}',c,lambda:neural_predictions(ds,'F12',c,period,[11],name))
            d=ds['F12',c['length']];idx=r['idx']; p=np.repeat(d['origin'][idx,None],H,axis=1)
            rows.append(dict(config=name,well='F12',period=period,seed=11,objective=objective(d['y'][idx],r['pred'],p),**score(d['y'][idx],r['pred'])))
        rank=pd.DataFrame(rows).groupby('config').objective.mean().sort_values()
        pd.DataFrame(rows).to_csv(ROOT/'results/neural_screen.csv',index=False)
        event('screen_score',config=name,objective=float(rank[name]))
    chosen=rank.index[:2].tolist(); dump('config/shortlist.json',chosen)
    return chosen

def train_xgb(d,tr,cut,c,base=None,y=None):
    x=expanded(d,tr,base,c.get('features','ops'),c.get('residual_features','full'))
    target=d['Y'][tr].ravel() if y is None else y.ravel()
    model=XGBRegressor(n_estimators=c['trees'],max_depth=c['depth'],learning_rate=c.get('lr',.03),
          reg_lambda=c.get('reg_lambda',20),min_child_weight=c.get('min_child',20),subsample=.85,colsample_bytree=.9,
          objective='reg:squarederror',tree_method='hist',n_jobs=4,random_state=11)
    model.fit(x,target,sample_weight=np.repeat(weights(d,tr,cut,c.get('recency',730)),H))
    return model

def baseline_configs():
    out={f'mean{n}':dict(kind='mean',window=n) for n in [7,30,90,180]}
    out.update({f'ridge{a}':dict(kind='ridge',alpha=a) for a in [1.,100.,1000.,10000.]})
    for i,(depth,features,recency,trees) in enumerate([(2,'oil',730,300),(3,'ops',730,300),(2,'ops',365,300),
                                                    (4,'ops',730,400),(2,'ops',0,300),(2,'oil',365,600)]):
        out[f'X{i}']=dict(kind='xgb',depth=depth,features=features,recency=recency,trees=trees)
    return out

def baseline(ds,w,c,period,tag,save=False):
    d=ds[w,90];tr,va,cut=fold(d,period)
    if period in CPS:tr=indices(d,end='2015-12-31');cut='2015-12-31'
    model=None
    if c['kind']=='mean':
        col=d['feature_names'].index('mean'+str(c['window']))
        p=np.repeat((d['features'][va,col]*d['scale'][va])[:,None],H,axis=1)
    elif c['kind']=='ridge':
        model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=c['alpha']))
        model.fit(d['features'][tr],d['Y'][tr]);p=physical(d,va,model.predict(d['features'][va]))
    else:
        model=train_xgb(d,tr,cut,c); p=physical(d,va,model.predict(expanded(d,va,features=c['features'])).reshape(-1,H))
    if save and model is not None:joblib.dump(dict(model=model,config=c,cutoff=cut),ROOT/f'models/{w}_{tag}.joblib')
    return dict(idx=va,pred=p)

def tune_baselines(ds):
    rows=[]; preds={}; cs=baseline_configs();dump('config/baseline_search.json',cs)
    for name,c in cs.items():
        for w in WELLS:
            for period in VALS:
                r=experiment(f'baseline_{name}_{w}_{period}',c,lambda:baseline(ds,w,c,period,name))
                preds[name,w,period]=r
                d=ds[w,90];idx=r['idx'];pers=np.repeat(d['origin'][idx,None],H,axis=1)
                rows.append(dict(config=name,kind=c['kind'],well=w,period=period,objective=objective(d['y'][idx],r['pred'],pers),**score(d['y'][idx],r['pred'])))
        pd.DataFrame(rows).to_csv(ROOT/'results/baseline_validation.csv',index=False)
    r=pd.DataFrame(rows).groupby(['kind','config']).objective.mean().reset_index()
    selected={kind:g.sort_values('objective').iloc[0]['config'] for kind,g in r.groupby('kind')}
    return selected,preds

def corr_configs():
    return {f'C{i}':dict(depth=dep,trees=nt,recency=rec,features=feat,residual_features=rf,reg_lambda=reg)
        for i,(dep,nt,rec,feat,rf,reg) in enumerate([(1,200,730,'oil','full',50),(2,250,730,'ops','full',30),
          (3,300,730,'ops','full',30),(2,200,365,'ops','full',50),(2,250,0,'oil','full',30),(2,250,730,'ops','point',30)])}

def residual(ds,w,c,cc,period,npreds,save=False):
    d=ds[w,c['length']]
    donors=DONORS[:DONORS.index(period)] if period in DONORS else DONORS
    ids=np.concatenate([npreds[p]['idx'] for p in donors])
    bp=np.concatenate([npreds[p]['pred'] for p in donors])
    target=(d['y'][ids]-bp)/d['scale'][ids,None]
    cut=str((pd.Timestamp(PERIODS[period][0])-pd.Timedelta(days=1)).date()) if period in DONORS else '2015-12-31'
    assert (d['meta'].iloc[ids].last_target<=pd.Timestamp(cut)).all()
    model=train_xgb(d,ids,cut,cc,base=bp,y=target)
    va=npreds[period]['idx'];base=npreds[period]['pred']
    cor=model.predict(expanded(d,va,base,cc['features'],cc['residual_features'])).reshape(-1,H)*d['scale'][va,None]
    if save:joblib.dump(dict(model=model,config=cc,cutoff=cut,donors=donors),ROOT/f'models/{w}_correction.joblib')
    return cor

def refine(ds,shortlist):
    cs=configs(); nps={}; rows=[]
    for name in shortlist:
        c=cs[name]
        for w in WELLS:
            nps[name,w]={}
            for period in DONORS:
                r=experiment(f'ensemble_{name}_{w}_{period}',c,lambda:neural_predictions(ds,w,c,period,SEEDS,name))
                nps[name,w][period]=r
                if period in VALS:
                    d=ds[w,c['length']];idx=r['idx'];pers=np.repeat(d['origin'][idx,None],H,axis=1)
                    for i,seed in enumerate([*SEEDS,'ensemble']):
                        pp=r['seeds'][i] if i<3 else r['pred']
                        rows.append(dict(config=name,well=w,period=period,seed=seed,objective=objective(d['y'][idx],pp,pers),**score(d['y'][idx],pp)))
        pd.DataFrame(rows).to_csv(ROOT/'results/neural_shortlist.csv',index=False)
    baselines,bps=tune_baselines(ds)
    ccfg=corr_configs();dump('config/correction_search.json',ccfg)
    grid=[]; allcorr={}
    for name in shortlist:
        c=cs[name]
        for cname,cc in ccfg.items():
            for w in WELLS:
                for period in VALS:
                    cor=experiment(f'correction_{name}_{cname}_{w}_{period}',cc,lambda:residual(ds,w,c,cc,period,nps[name,w]))
                    allcorr[name,cname,w,period]=cor
                    d=ds[w,c['length']];r=nps[name,w][period];idx=r['idx'];pers=np.repeat(d['origin'][idx,None],H,axis=1)
                    for strength in [0.,.25,.5,1.]:
                        corrected=np.maximum(0,r['pred']+strength*cor)
                        for blend in [0.,.25,.5,.75]:
                            pp=(1-blend)*corrected+blend*pers
                            grid.append(dict(config=name,correction=cname,strength=strength,persistence_weight=blend,
                                well=w,period=period,objective=objective(d['y'][idx],pp,pers),**score(d['y'][idx],pp)))
            pd.DataFrame(grid).to_csv(ROOT/'results/hybrid_validation_grid.csv',index=False)
    g=pd.DataFrame(grid); keys=['config','correction','strength','persistence_weight']
    rank=g.groupby(keys).objective.mean().sort_values().reset_index();rank.to_csv(ROOT/'results/hybrid_validation_ranking.csv',index=False)
    best=rank[rank.strength>0].iloc[0].to_dict()
    ablation=rank[rank.strength.eq(0)].iloc[0].to_dict()
    standalone=pd.DataFrame(rows); standalone=standalone[standalone.seed.eq('ensemble')]
    bestn=standalone.groupby('config').objective.mean().idxmin()
    # Predeclared alternative triggered by failing demanding cellwise validation criteria.
    selected_cells=g[(g.config==best['config'])&(g.correction==best['correction'])&
        (g.strength==best['strength'])&(g.persistence_weight==best['persistence_weight'])]
    cell_accept=[]
    for _,row in selected_cells.iterrows():
        dd=ds[row.well,cs[best['config']]['length']];ii=nps[best['config'],row.well][row.period]['idx']
        ref=score(dd['y'][ii],np.repeat(dd['origin'][ii,None],H,axis=1))
        cell_accept.append(row.RMSE<=.9*ref['RMSE'] and row.MAE<=.95*ref['MAE'])
    event('alternative_hypothesis',reason='Linear and nonlinear errors may complement one another when NHiTS hybrid lacks consistent validation gains',
          primary_passes_RMSE_MAE_cells=int(sum(cell_accept)),validation_cells=len(cell_accept))
    # One alternative: convex Ridge + XGB. Weights selected on validation only.
    alt=[]
    for w in WELLS:
        for p in VALS:
            d=ds[w,90];idx=bps[baselines['xgb'],w,p]['idx'];pers=np.repeat(d['origin'][idx,None],H,axis=1)
            xp=bps[baselines['xgb'],w,p]['pred'];rp=bps[baselines['ridge'],w,p]['pred']
            for wt in [.25,.5,.75]:
                pp=wt*xp+(1-wt)*rp
                alt.append(dict(well=w,period=p,xgb_weight=wt,objective=objective(d['y'][idx],pp,pers),**score(d['y'][idx],pp)))
    ad=pd.DataFrame(alt);ad.to_csv(ROOT/'results/alternative_validation.csv',index=False)
    ar=ad.groupby('xgb_weight').objective.mean().sort_values()
    # Selection of deliverable may choose alternative, but primary NHiTS hybrid stays reported.
    brank=pd.read_csv(ROOT/'results/baseline_validation.csv').groupby('config').objective.mean()
    component_scores={'NHiTS':float(standalone.groupby('config').objective.mean()[bestn]),'XGBoost':float(brank[baselines['xgb']])}
    candidates={'NHiTS_XGB':best['objective'],'NHiTS_Persistence':ablation['objective'],
        'Ridge_XGB':float(ar.iloc[0]),'Persistence':1.,**component_scores,
        'Ridge':float(brank[baselines['ridge']]),'Historical_mean':float(brank[baselines['mean']])}
    selection=dict(primary=best,neural_config=cs[best['config']],correction_config=ccfg[best['correction']],
       standalone_neural=bestn,standalone_neural_config=cs[bestn],baseline_names=baselines,
       baseline_configs={k:baseline_configs()[v] for k,v in baselines.items()},
       alternative=dict(xgb_weight=float(ar.index[0]),objective=float(ar.iloc[0])),seeds=SEEDS,
       selected_family=min(candidates,key=candidates.get),candidate_validation_objectives=candidates,
       ablation=ablation,ablation_neural_config=cs[ablation['config']],
       correction_adds_validation_value=bool(best['objective']<ablation['objective']),
       strongest_primary_component=min(component_scores,key=component_scores.get),component_validation_objectives=component_scores,
       protocol_sha256=hashlib.sha256((ROOT/'config/protocol.json').read_bytes()).hexdigest(),source_sha256=SOURCE_HASH)
    dump('config/selection_candidate.json',selection)
    return selection

def freeze(selection):
    path=ROOT/'config/frozen_selection.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['selection']==selection,'Frozen selection differs; use a separate research project'
        return old
    record=dict(frozen_at_utc=pd.Timestamp.now(tz='UTC').isoformat(),selection=selection,sha256=digest(selection),
                source_code_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'run.py',ROOT/'src/data.py',ROOT/'src/neural.py',ROOT/'src/inference.py',ROOT/'src/previous_hybrid.py'] if p.exists()})
    dump('config/frozen_selection.json',record);event('FROZEN_BEFORE_CONFIRMATION',sha256=record['sha256'])
    return record

def conditions(d,idx):
    yy=d['y'][idx];o=d['origin'][idx];out=[]
    for z,a in zip(yy,o):
        if np.all(z==0):c='shutdown'
        elif a==0 and np.any(z>0):c='restart'
        elif np.any(np.diff(np.r_[a,z]>0)!=0) or abs(z.mean()-a)/max(a,50)>.5:c='transition'
        else:c='normal'
        out.append(c)
    return out

def forecast_rows(w,period,model,d,idx,pp):
    origin=d['meta'].iloc[idx].origin_date.to_numpy()
    return pd.DataFrame(dict(well=w,period=period,model=model,origin=np.repeat(origin,H),
        target_date=np.repeat(origin,H)+np.tile(np.arange(1,H+1).astype('timedelta64[D]'),len(idx)),
        lead=np.tile(np.arange(1,H+1),len(idx)),observed=d['y'][idx].ravel(),predicted=pp.ravel(),
        condition=np.repeat(conditions(d,idx),H)))

def evaluate(ds,frozen):
    s=frozen['selection'];c=s['neural_config'];nc=s['standalone_neural_config'];p=s['primary']
    results=[]; seedrows=[];reloadchecks=[];training_manifest=[];oofrows=[]
    for w in WELLS:
        npreds={q:experiment(f'ensemble_{p["config"]}_{w}_{q}',c,lambda q=q:neural_predictions(ds,w,c,q,SEEDS,p['config'])) for q in DONORS}
        for q,rq in npreds.items():
            oofrows.append(forecast_rows(w,q,'NHiTS_OOF_ensemble',ds[w,c['length']],rq['idx'],rq['pred']))
        for period in CPS:
            d=ds[w,c['length']];r=neural_predictions(ds,w,c,period,SEEDS,p['config']);npreds[period]=r;idx=r['idx']
            persist=np.repeat(d['origin'][idx,None],H,axis=1)
            cor=experiment(f'final_correction_{w}_{period}',s['correction_config'],lambda:residual(ds,w,c,s['correction_config'],period,npreds,save=True))
            out={'Persistence':persist,'NHiTS_primary_base':r['pred'],
                'NHiTS_XGB_full':np.maximum(0,r['pred']+cor),
                'NHiTS_XGB_no_persistence_blend':np.maximum(0,r['pred']+p['strength']*cor),
                'NHiTS_no_correction_matched_blend':(1-p['persistence_weight'])*r['pred']+p['persistence_weight']*persist}
            out['NHiTS_XGB']=(1-p['persistence_weight'])*out['NHiTS_XGB_no_persistence_blend']+p['persistence_weight']*persist
            nr=neural_predictions(ds,w,nc,period,SEEDS,s['standalone_neural']) if nc!=c else r
            out['NHiTS']=nr['pred']
            ac=s['ablation_neural_config'];ab=s['ablation']
            ar=neural_predictions(ds,w,ac,period,SEEDS,ab['config']) if ac!=c else r
            out['NHiTS_Persistence']=(1-ab['persistence_weight'])*ar['pred']+ab['persistence_weight']*persist
            for kind,title in [('mean','Historical_mean'),('ridge','Ridge'),('xgb','XGBoost')]:
                br=experiment(f'final_{title}_{w}_{period}',s['baseline_configs'][kind],lambda kind=kind,title=title:baseline(ds,w,s['baseline_configs'][kind],period,title,save=True))
                assert np.array_equal(br['idx'],idx)
                out[title]=br['pred']
            wt=s['alternative']['xgb_weight'];out['Ridge_XGB']=wt*out['XGBoost']+(1-wt)*out['Ridge']
            # Historical architecture re-trained under this protocol, when supplied.
            try:
                from previous_hybrid import fit_predict_previous
            except ImportError:fit_predict_previous=None
            if fit_predict_previous is not None:
                prev=experiment(f'previous30_{w}_{period}',dict(architecture='TCN_GRU',seeds=SEEDS,epochs=9,cutoff='2015-12-31'),lambda:fit_predict_previous(ds,w,period,ROOT))
                out['Previous30_retrained']=prev
            for name,pp in out.items(): results.append(forecast_rows(w,period,name,d,idx,pp))
            for config_name,rr in [(p['config'],r)]+([] if nc==c else [(s['standalone_neural'],nr)]):
                for si,seed in enumerate(SEEDS):
                    pp=rr['seeds'][si]
                    for scope,z in [('full',np.arange(H)),('day30',np.array([29]))]:
                        seedrows.append(dict(well=w,period=period,config=config_name,seed=seed,scope=scope,**score(d['y'][idx][:,z],pp[:,z])))
            # Reload selected model through independent inference entry point and perturb unseen future.
            from inference import predict_origin
            frame=load_frames()[0][w];origin=d['meta'].iloc[idx[0]].origin_date
            after=frame.copy();after.loc[after.index>origin,:]=987654321.
            for deployed in ['NHiTS_XGB','NHiTS','NHiTS_Persistence','Ridge_XGB',s['selected_family']]:
                one=predict_origin(ROOT,w,frame,origin,model=deployed)
                altered=predict_origin(ROOT,w,after,origin,model=deployed)
                expected=out[deployed][0]
                err=float(np.max(np.abs(one['predicted'].to_numpy()-expected)))
                future_err=float(np.max(np.abs(one['predicted'].to_numpy()-altered['predicted'].to_numpy())))
                assert err<.02 and future_err==0.,(w,period,deployed,err,future_err)
                reloadchecks.append(dict(well=w,period=period,model=deployed,origin=str(origin),max_reload_abs_error=err,max_future_mutation_error=future_err))
            for model in out:training_manifest.append(dict(well=w,model=model,fit_cutoff='2015-12-31',role='final',period=period))
    allf=pd.concat(results,ignore_index=True);allf.to_csv(ROOT/'results/forecasts.csv.gz',index=False,float_format='%.12g')
    pd.DataFrame(seedrows).to_csv(ROOT/'results/seed_variability.csv',index=False)
    dump('results/reload_causality_checks.json',reloadchecks)
    pd.DataFrame(training_manifest).to_csv(ROOT/'results/model_training_manifest.csv',index=False)
    pd.concat(oofrows).to_csv(ROOT/'results/residual_oof_forecasts.csv.gz',index=False,float_format='%.12g')
    event('confirmation_complete',rows=len(allf),frozen_hash=frozen['sha256'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','screen','refine','freeze','evaluate','all']);a=parser.parse_args()
    SOURCE_HASH=hashlib.sha256((ROOT/'data/Volve production data.xlsx').read_bytes()).hexdigest()
    event('invocation',stage=a.stage,source_sha256=SOURCE_HASH)
    ds=datasets()
    if a.stage in ['screen','all']:short=screen(ds)
    if a.stage in ['refine','all']:
        short=json.loads((ROOT/'config/shortlist.json').read_text());selection=refine(ds,short)
    if a.stage in ['freeze','all']:
        selection=json.loads((ROOT/'config/selection_candidate.json').read_text());f=freeze(selection)
    if a.stage in ['evaluate','all']:
        f=json.loads((ROOT/'config/frozen_selection.json').read_text());assert digest(f['selection'])==f['sha256']
        evaluate(ds,f)
