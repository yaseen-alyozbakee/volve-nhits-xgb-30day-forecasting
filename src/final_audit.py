"""Additional OOF provenance, all-seed results and package audit; no tuning."""
from pathlib import Path
import json,hashlib,sys,platform
import importlib.metadata as metadata
import numpy as np
import pandas as pd
import joblib
from data import ROOT,PERIODS,score,physical
from neural import load_model,predict

def digest(c):return hashlib.sha256(json.dumps(c,sort_keys=True,default=str).encode()).hexdigest()

def main():
    frozen=json.loads((ROOT/'config/frozen_selection.json').read_text());sel=frozen['selection']
    ds=joblib.load(ROOT/'data/prepared.joblib');configs=json.loads((ROOT/'config/neural_search.json').read_text())
    short=json.loads((ROOT/'config/shortlist.json').read_text());rows=[];provenance=[]
    for name in short:
        c=configs[name]
        for w in ['F12','F11','F14']:
            d=ds[w,c['length']]
            for period in ['oof1','oof2','val1','val2']:
                r=joblib.load(ROOT/f'results/cache/ensemble_{name}_{w}_{period}.joblib')
                idx=r['idx'];assert np.allclose(r['pred'],r['seeds'].mean(0),atol=0,rtol=0)
                cut=str((pd.Timestamp(PERIODS[period][0])-pd.Timedelta(days=1)).date())
                assert (d['meta'].iloc[idx].first_target>=pd.Timestamp(PERIODS[period][0])).all()
                assert (d['meta'].iloc[idx].last_target<=pd.Timestamp(PERIODS[period][1])).all()
                for si,seed in enumerate([11,29,47]):
                    path=ROOT/f'models/{w}_{digest(c)[:12]}_{cut}_{seed}.pt'
                    net,checkpoint=load_model(path);cm=checkpoint['metadata']
                    assert cm['cutoff']==cut and pd.Timestamp(cm['max_training_target'])<=pd.Timestamp(cut)
                    assert pd.Timestamp(cut)<=d['meta'].iloc[idx].origin_date.min()
                    recomputed=physical(d,idx,predict(net,d['X'][idx]))
                    difference=float(np.max(np.abs(recomputed-r['seeds'][si])))
                    assert difference<.002,(name,w,period,seed,difference)
                    provenance.append(dict(config=name,well=w,period=period,seed=seed,fit_cutoff=cut,
                        max_training_target=cm['max_training_target'],training_origins=cm['n_train'],
                        heldout_origins=len(idx),max_reloaded_difference=difference))
                    pp=r['seeds'][si]
                    for scope in ['full','day1','day7','day15','day30','cumulative30']:
                        y=d['y'][idx];p=pp
                        if scope.startswith('day'):j=int(scope[3:])-1;y=y[:,j];p=p[:,j]
                        if scope=='cumulative30':y=y.sum(1);p=p.sum(1)
                        rows.append(dict(config=name,well=w,period=period,seed=seed,scope=scope,**score(y,p)))
    pd.DataFrame(provenance).to_csv(ROOT/'results/oof_training_provenance.csv',index=False)
    allseeds=pd.concat([pd.DataFrame(rows),pd.read_csv(ROOT/'results/seed_variability.csv')],ignore_index=True)
    allseeds.to_csv(ROOT/'results/all_shortlist_seed_metrics.csv',index=False)
    stats=allseeds.groupby(['config','well','period','scope'])[['RMSE','MAE','R2']].agg(['mean','std','min','max'])
    stats.columns=['_'.join(col) for col in stats.columns];stats.reset_index().to_csv(ROOT/'results/seed_variability_summary.csv',index=False)
    events=[json.loads(x) for x in (ROOT/'logs/experiments.jsonl').read_text().splitlines()]
    starts={e['id'] for e in events if e['event']=='started'}
    completed={e['id'] for e in events if e['event']=='completed'}
    failed=[e for e in events if e['event'] in ['failed','interrupted']]
    checks=json.loads((ROOT/'results/reload_causality_checks.json').read_text())
    quality=pd.read_csv(ROOT/'results/data_quality.csv')
    assert not (starts-completed),f'Unfinished experiments: {starts-completed}'
    original=Path('C:/Users/PC/Desktop/volve data/Volve production data.xlsx')
    copied=ROOT/'data/Volve production data.xlsx'
    if original.exists():assert hashlib.sha256(original.read_bytes()).hexdigest()==hashlib.sha256(copied.read_bytes()).hexdigest()
    report=dict(status='passed',freeze_hash=frozen['sha256'],oof_seed_checkpoints=len(provenance),
        max_oof_prediction_reload_error=max(x['max_reloaded_difference'] for x in provenance),
        final_reload_checks=len(checks),max_final_reload_error=max(x['max_reload_abs_error'] for x in checks),
        max_future_mutation_error=max(x['max_future_mutation_error'] for x in checks),
        completed_experiment_units=len(completed),failed_or_interrupted=failed,unfinished=[],
        source_sha256=hashlib.sha256(copied.read_bytes()).hexdigest(),
        neural_fit_count=sum(e['event']=='completed' and e.get('kind')=='neural_fit' for e in events),
        initial_configurations=38,neural_initial=18,shortlisted=2,seeds=[11,29,47],
        explanation='38 initial settings =18 neural,6 XGB,4 ridge,4 means,6 correction-tree settings. Blending/strength grid and3 alternative weights are separately recorded calibration choices;359 completed experiment units include nested fits/evaluations and must not be called359 independent configurations.',
        python=platform.python_version(),packages={x:metadata.version(x) for x in ['torch','numpy','pandas','scikit-learn','xgboost','openpyxl','joblib','matplotlib']})
    (ROOT/'results/final_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
