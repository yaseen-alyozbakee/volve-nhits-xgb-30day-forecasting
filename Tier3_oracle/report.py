"""Audit and report actual-future-information oracle results without tuning."""
from pathlib import Path
import json,hashlib,math
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score

ROOT=Path(__file__).resolve().parent
SCOPES=['full','day1','day7','day15','day30','cumulative30']
LABELS={'Persistence':'الاستمرار','NHiTS':'N-HiTS منفرد','NHiTS_XGB':'الهايبرد الأصلي','Causal_retuned_hybrid':'تصحيح جديد بلا مستقبل',
  'Original_hybrid_hours_gate':'الأصلي + معرفة التوقف فقط','Oracle_hours_hybrid':'الهايبرد + ساعات المستقبل',
  'Oracle_operations_hybrid':'الهايبرد + جميع معلومات التشغيل','Oracle_hours_XGBoost':'XGBoost + ساعات المستقبل',
  'Oracle_operations_XGBoost':'XGBoost + جميع معلومات التشغيل','Oracle_hours_no_correction':'بلا تصحيح + ساعات المستقبل',
  'Oracle_operations_no_correction':'بلا تصحيح + جميع معلومات التشغيل'}

def tables(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |']+
                     ['| '+' | '.join(str(a) for a in row)+' |' for row in rows])
def calc(y,p):
    y=np.asarray(y,float).ravel();p=np.asarray(p,float).ravel();den=((y-y.mean())**2).sum()
    a=dict(RMSE=float(np.sqrt(mean_squared_error(y,p))),MAE=float(mean_absolute_error(y,p)),
      R2=float(r2_score(y,p,force_finite=False)) if den>1e-12 else np.nan)
    e=p-y;b=dict(RMSE=float(np.sqrt(np.sum(e*e)/len(e))),MAE=float(np.sum(np.abs(e))/len(e)),
                R2=float(1-np.sum(e*e)/den) if den>1e-12 else np.nan)
    assert all(np.isclose(a[k],b[k],equal_nan=True,rtol=1e-10,atol=1e-9) for k in a)
    return a,b
def matrix(g):
    g=g.sort_values(['origin','lead'])
    y=g.pivot(index='origin',columns='lead',values='observed').sort_index()
    p=g.pivot(index='origin',columns='lead',values='predicted').reindex(index=y.index,columns=y.columns)
    assert y.shape[1]==30 and not y.isna().any().any() and not p.isna().any().any()
    return y.to_numpy(),p.to_numpy(),y.index

def bootstrap(frame):
    rng=np.random.default_rng(20261009);rows=[]
    for (w,period),f in frame.groupby(['well','period']):
        matrices={name:matrix(g) for name,g in f.groupby('model')}
        for length in [60,30,90]:
            dates=matrices['Persistence'][2];n=len(dates);assert np.all(np.diff(dates.values).astype('timedelta64[D]').astype(int)==1)
            chosen=rng.integers(0,n-length+1,size=(2000,math.ceil(n/length)))
            idx=(chosen[:,:,None]+np.arange(length)).reshape(2000,-1)[:,:n]
            for model,solo in [('Oracle_hours_hybrid','Oracle_hours_XGBoost'),('Oracle_operations_hybrid','Oracle_operations_XGBoost')]:
                y,p,_=matrices[model]
                for comparator in ['Persistence','NHiTS_XGB','Causal_retuned_hybrid',solo]:
                    yc,c,_=matrices[comparator];assert np.array_equal(y,yc)
                    for metric in ['RMSE','MAE']:
                        es=np.mean((p-y)**2,1) if metric=='RMSE' else np.mean(abs(p-y),1)
                        cs=np.mean((c-y)**2,1) if metric=='RMSE' else np.mean(abs(c-y),1)
                        pm=es[idx].mean(1);cm=cs[idx].mean(1)
                        if metric=='RMSE':pm=np.sqrt(pm);cm=np.sqrt(cm)
                        gains=100*(1-pm[cm>0]/cm[cm>0])
                        lower,upper=np.quantile(gains,[.025,.975])
                        pm0=np.sqrt(es.mean()) if metric=='RMSE' else es.mean()
                        cm0=np.sqrt(cs.mean()) if metric=='RMSE' else cs.mean()
                        rows.append(dict(well=w,period=period,model=model,comparator=comparator,metric=metric,
                          block_days=length,repetitions=2000,gain_pct=100*(1-pm0/cm0),lower95=lower,upper95=upper,
                          nominal_blocks=n/length,caveat='Conditional descriptive CI; short nonstationary retrospective oracle sample'))
    pd.DataFrame(rows).to_csv(ROOT/'results/paired_uncertainty.csv',index=False)

def acceptance_table(metrics):
    rows=[]
    for (w,period),g in metrics.groupby(['well','period']):
        full=g[g.scope.eq('full')].set_index('model');far=g[g.scope.eq('day30')].set_index('model')
        for group in ['hours','operations']:
            model=f'Oracle_{group}_hybrid';solo=f'Oracle_{group}_XGBoost';a=full.loc[model];p=full.loc['Persistence']
            rm=100*(1-a.RMSE/p.RMSE);ma=100*(1-a.MAE/p.MAE)
            # Strongest component is checked separately for each error measure.
            beat_rm=a.RMSE<min(full.loc[solo,'RMSE'],full.loc['NHiTS','RMSE'])
            beat_ma=a.MAE<min(full.loc[solo,'MAE'],full.loc['NHiTS','MAE'])
            r2=far.loc[model,'R2']
            rows.append(dict(well=w,period=period,model=model,RMSE_reduction_vs_persistence_pct=rm,
                MAE_reduction_vs_persistence_pct=ma,RMSE_target_met=bool(rm>=10),MAE_target_met=bool(ma>=5),
                beats_components_RMSE=bool(beat_rm),beats_components_MAE=bool(beat_ma),
                day30_R2=r2,positive_day30_R2=bool(r2>0),
                all_cell_criteria_met=bool(rm>=10 and ma>=5 and beat_rm and beat_ma and r2>0),
                interpretation='Oracle conditions only; does not meet original origin-only requirement'))
    result=pd.DataFrame(rows);result.to_csv(ROOT/'results/acceptance.csv',index=False)
    return result

def condition_table(f):
    old=pd.read_csv(ROOT/'reference/forecasts.csv.gz',parse_dates=['origin','target_date'])
    keys=['well','period','origin','lead'];labels=old[old.model.eq('NHiTS_XGB')][keys+['condition']]
    q=f.merge(labels,on=keys,validate='many_to_one');assert q.condition.notna().all()
    rows=[]
    for (w,model),g in q.groupby(['well','model']):
        for period,z in list(g.groupby('period'))+[('ALL',g)]:
            for condition in ['normal','shutdown','restart','transition']:
                a=z[z.condition.eq(condition)]
                for scope in SCOPES:
                    if len(a):
                        y,p,_=matrix(a)
                        yy,pp=(y,p) if scope=='full' else ((y.sum(1),p.sum(1)) if scope=='cumulative30' else (y[:,int(scope[3:])-1],p[:,int(scope[3:])-1]))
                        values,_=calc(yy,pp)
                    else:values=dict(RMSE=np.nan,MAE=np.nan,R2=np.nan)
                    rows.append(dict(well=w,model=model,period=period,condition=condition,scope=scope,n_origins=a.origin.nunique(),**values))
    pd.DataFrame(rows).to_csv(ROOT/'results/condition_metrics.csv',index=False)

def main():
    frozen=json.loads((ROOT/'config/frozen_selection.json').read_text());s=frozen['selection']
    assert hashlib.sha256(json.dumps(s,sort_keys=True,default=str).encode()).hexdigest()==frozen['sha256']
    for p,h in frozen['code_hashes'].items():assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    assert hashlib.sha256((ROOT/'config/protocol.json').read_bytes()).hexdigest()==s['protocol_sha256']
    workbook=ROOT/'data/Volve production data.xlsx'
    assert hashlib.sha256(workbook.read_bytes()).hexdigest()==s['source_sha256']
    raw=pd.read_excel(workbook,sheet_name='Daily Production Data');raw.DATEPRD=pd.to_datetime(raw.DATEPRD)
    frames={w:raw[raw.WELL_BORE_CODE.eq('NO 15/9-F-'+{'F12':'12','F11':'11','F14':'14'}[w]+' H')].set_index('DATEPRD') for w in ['F12','F11','F14']}
    f=pd.read_csv(ROOT/'results/forecasts.csv.gz',parse_dates=['origin','target_date'])
    future=pd.read_csv(ROOT/'results/actual_future_operating_inputs.csv.gz',parse_dates=['origin','target_date'])
    assert not any(c in future for c in ['BORE_OIL_VOL','BORE_GAS_VOL','BORE_WAT_VOL','BORE_WI_VOL'])
    base=f[f.model.eq('NHiTS')].copy();extras=[]
    for group in ['hours','operations']:
        c=s['zero_correction_ablations'][group];z=base.merge(future[['well','period','origin','target_date','ON_STREAM_HRS']],on=['well','period','origin','target_date'],validate='one_to_one')
        pers=f[f.model.eq('Persistence')][['well','period','origin','target_date','predicted']].rename(columns={'predicted':'persistence'})
        z=z.merge(pers,on=['well','period','origin','target_date'],validate='one_to_one')
        z.predicted=(1-c['persistence_weight'])*z.predicted+c['persistence_weight']*z.persistence
        if c['gate']:z.loc[z.ON_STREAM_HRS.eq(0),'predicted']=0.
        z.model=f'Oracle_{group}_no_correction';z.scenario='oracle validation-selected zero-correction ablation'
        extras.append(z[f.columns])
    f=pd.concat([f,*extras],ignore_index=True)
    f.to_csv(ROOT/'results/comparison_forecasts.csv.gz',index=False,float_format='%.12g')
    coverage=[]
    for (w,period),g in f.groupby(['well','period']):
        expected=92 if period=='confirmation1' else 111;ref=None
        start,end=('2016-01-01','2016-04-30') if period=='confirmation1' else ('2016-05-01','2016-09-17')
        for model,z in g.groupby('model'):
            z=z.sort_values(['origin','lead']);assert len(z)==expected*30 and z.origin.nunique()==expected
            assert (z.target_date==z.origin+pd.to_timedelta(z.lead,unit='D')).all()
            assert z.target_date.between(start,end).all() and np.isfinite(z.predicted).all() and z.predicted.ge(0).all()
            truth=frames[w].BORE_OIL_VOL.reindex(z.target_date).to_numpy()
            assert np.allclose(truth,z.observed.to_numpy(),atol=1e-8,rtol=0)
            cols=z[['origin','lead','observed']].reset_index(drop=True)
            if ref is None:ref=cols
            else:assert ref.equals(cols)
            coverage.append(dict(well=w,period=period,model=model,origins=expected))
    rows=[];independent=[]
    for (w,model),g in f.groupby(['well','model']):
        for period,z in list(g.groupby('period'))+[('ALL',g)]:
            y,p,_=matrix(z)
            for scope in SCOPES:
                a,b=(y,p) if scope=='full' else ((y.sum(1),p.sum(1)) if scope=='cumulative30' else (y[:,int(scope[3:])-1],p[:,int(scope[3:])-1]))
                m,ind=calc(a,b);key=dict(well=w,period=period,model=model,scope=scope,n_origins=len(y))
                rows.append(dict(**key,**m));independent.append(dict(**key,**ind))
    metrics=pd.DataFrame(rows);metrics.to_csv(ROOT/'results/metrics.csv',index=False)
    pd.DataFrame(independent).to_csv(ROOT/'results/metrics_independent.csv',index=False)
    macro=metrics.groupby(['period','model','scope'])[['RMSE','MAE','R2']].mean().reset_index();macro.to_csv(ROOT/'results/macro_metrics.csv',index=False)
    gains=[]
    for (w,period,scope),g in metrics.groupby(['well','period','scope']):
        lookup=g.set_index('model')
        for model in ['Oracle_hours_hybrid','Oracle_operations_hybrid']:
            for ref in ['NHiTS_XGB','Persistence','Causal_retuned_hybrid']:
                gains.append(dict(well=w,period=period,scope=scope,model=model,reference=ref,
                  RMSE_reduction_pct=100*(1-lookup.loc[model,'RMSE']/lookup.loc[ref,'RMSE']),
                  MAE_reduction_pct=100*(1-lookup.loc[model,'MAE']/lookup.loc[ref,'MAE'])))
    pd.DataFrame(gains).to_csv(ROOT/'results/improvements.csv',index=False)
    acceptance=acceptance_table(metrics)
    condition_table(f)
    bootstrap(f)
    events=[json.loads(x) for x in (ROOT/'logs/experiments.jsonl').read_text().splitlines()]
    starts={x['id'] for x in events if x['event']=='started'};done={x['id'] for x in events if x['event']=='completed'}
    assert starts==done
    checks=json.loads((ROOT/'results/inference_checks.json').read_text())
    assert all(x['future_oil_gas_water_mutation_error']==0 for x in checks)
    audit=dict(status='passed',metric_groups=len(metrics),forecast_rows=len(f),well_period_model_groups=len(coverage),
        completed_experiments=len(done),failed=[x for x in events if x['event'] in ['failed','interrupted']],
        original_truth_matches=True,common_origins=True,nonnegative=True,independent_numpy_metrics_match=True,
        max_reload_error=max(x['max_reload_error'] for x in checks),max_future_oil_mutation_effect=0.,
        actual_future_operating_information_used=True,usable_as_origin_only_forecast=False,
        frozen_sha256=frozen['sha256'],code_hashes_pass=True,source_sha256=s['source_sha256'])
    (ROOT/'results/verification.json').write_text(json.dumps(audit,indent=2),encoding='utf8')
    write_report(metrics,macro,pd.DataFrame(gains),s,frozen,acceptance)
    figures(metrics,f)
    print(json.dumps(audit,indent=2))

def write_report(metrics,macro,gains,s,frozen,acceptance):
    models=['Persistence','NHiTS','NHiTS_XGB','Causal_retuned_hybrid','Original_hybrid_hours_gate','Oracle_hours_no_correction',
            'Oracle_hours_hybrid','Oracle_operations_hybrid','Oracle_hours_XGBoost','Oracle_operations_XGBoost']
    def cell(w,model,scope='full',period='ALL'):
        return metrics[(metrics.well==w)&(metrics.model==model)&(metrics.scope==scope)&(metrics.period==period)].iloc[0]
    summary=[];far=[];improve=[];periodrows=[];totals=[]
    for model in models:
        vals=[cell(w,model) for w in ['F12','F11','F14']]
        summary.append([LABELS[model],*[f'{v.RMSE:.2f} / {v.MAE:.2f}' for v in vals]])
    for w in ['F12','F11','F14']:
        for model in ['NHiTS_XGB','Oracle_hours_hybrid','Oracle_operations_hybrid']:
            v=cell(w,model,'day30');far.append([w,LABELS[model],f'{v.RMSE:.2f}',f'{v.MAE:.2f}',f'{v.R2:.3f}'])
            v=cell(w,model,'cumulative30');totals.append([w,LABELS[model],f'{v.RMSE:.2f}',f'{v.MAE:.2f}',f'{v.R2:.3f}'])
        for model in ['Oracle_hours_hybrid','Oracle_operations_hybrid']:
            r=gains[(gains.well==w)&(gains.period=='ALL')&(gains.scope=='full')&(gains.model==model)&(gains.reference=='NHiTS_XGB')].iloc[0]
            improve.append([w,LABELS[model],f'{r.RMSE_reduction_pct:+.1f}%',f'{r.MAE_reduction_pct:+.1f}%'])
            for period in ['confirmation1','confirmation2']:
                c=cell(w,model,period=period);b=cell(w,'NHiTS_XGB',period=period);d=cell(w,model,'day30',period)
                periodrows.append([w,period,LABELS[model],f'{c.RMSE:.2f}',f'{c.MAE:.2f}',f'{100*(1-c.RMSE/b.RMSE):+.1f}%',f'{d.R2:.3f}'])
    configs=[]
    for group,c in s['hybrids'].items():
        t=s['tree_configs'][c['config']]
        configs.append([group,t['depth'],t['trees'],c['strength'],c['persistence_weight'],c['gate'],f"{c['objective']:.4f}"])
    macro_rows=[]
    for model in ['Persistence','NHiTS_XGB','Oracle_hours_hybrid','Oracle_operations_hybrid','Oracle_operations_XGBoost']:
        v=macro[(macro.period=='ALL')&(macro.scope=='full')&(macro.model==model)].iloc[0]
        macro_rows.append([LABELS[model],f'{v.RMSE:.2f}',f'{v.MAE:.2f}',f'{v.R2:.3f}'])
    decision_rows=[]
    for w in ['F12','F11','F14']:
        a=acceptance[(acceptance.well==w)&acceptance.period.eq('ALL')&acceptance.model.eq('Oracle_operations_hybrid')].iloc[0]
        decision_rows.append([w,f'{a.RMSE_reduction_vs_persistence_pct:+.1f}%',f'{a.MAE_reduction_vs_persistence_pct:+.1f}%',
            'نعم' if a.beats_components_RMSE and a.beats_components_MAE else 'لا','نعم' if a.positive_day30_R2 else 'لا',
            'تحققت مجمعة' if a.all_cell_criteria_met else 'لم تتحقق'])
    txt=f'''# نتيجة إعطاء الهايبرد معلومات التشغيل المستقبلية الفعلية

هذه تجربة **Oracle مشروطة بمعرفة التشغيل المستقبلي الفعلي**، بناءً على طلب المستخدم. لا تدخل أحجام النفط أو الغاز أو الماء المستقبلية كمدخلات. استُخدمت قيم ساعات التشغيل والخانق والضغوط ودرجات الحرارة في تواريخ الأهداف نفسها؛ هذه القيم ليست متاحة تلقائيًا عند أصل تنبؤ حقيقي. لذلك لا يجوز تحويل درجة هذه التجربة إلى ادعاء بدقة تنبؤ سببي قبل30 يومًا، أو اعتبارها أداءً بخطط تشغيل تقديرية غير مختبرة.

## ماذا تعلّم النموذج؟

أُبقيت شبكة N-HiTS السابقة N04 ومتوسط بذورها11 و29 و47. أُعيد تدريب **XGBoost المصحّح للبواقي** بعد إضافة معلومات التشغيل لكل يوم مستقبلي وملخصات السيناريو، مع رقم يوم التنبؤ وخصائص التاريخ وتوقع الشبكة. بذلك يحصل الهايبرد على المعلومات الجديدة عبر جزء التصحيح؛ لم تُعدّل الشبكة العصبية لتستقبل exogenous مستقبلية مباشرة.

المجموعتان: ساعات ON_STREAM_HRS فقط، أو الساعات مع AVG_CHOKE_SIZE_P وAVG_WHP_P وAVG_WHT_P وAVG_DOWNHOLE_PRESSURE وAVG_DOWNHOLE_TEMPERATURE وAVG_DP_TUBING وAVG_ANNULUS_PRESS وDP_CHOKE_SIZE. حُفظت القيم المفقودة مع أعلامها، واستخدم XGBoost التعامل الأصلي معها. لم تُحذف حالات التوقف أو القيم المخالفة؛ المصدر يحوي حالة F11 بتاريخ2015-01-17 بساعات صفر ونفط1026.57، وتوجد قيم ساعات25 احتُفظ بها كما وردت.

أُضيفت قاعدة اختيارية: إذا كانت ساعات اليوم المستقبلية صفرًا، يُصفّر التوقع لذلك اليوم. اختيرت القاعدة مع بقية الإعدادات على2015 فقط. هناك مقارنة للأصلي مع هذه القاعدة وحدها، ومقارنة بلا تصحيح متعلم، لمعرفة مقدار التحسن الذي يعود لمجرد معرفة التوقف.

## المقارنة الفعلية: الأفق اليومي الكامل

كل خانة RMSE / MAE بوحدةSm³، فترتا2016 مجتمعتان، والأقل أفضل. نفس203 أصول لكل بئر ونفس الأهداف في كل الصفوف.

{tables(['النموذج/المعلومات','F12','F11','F14'],summary)}

التحسن النسبي عن الهايبرد الأصلي، والموجب أفضل:

{tables(['البئر','المعلومات المضافة','تحسن RMSE','تحسن MAE'],improve)}

أقوى مجموعة معلومات للهايبرد حسب التحقق قبل تقييم السيناريو كانت **{s['primary_oracle_group']}**. لا يُغيَّر هذا الاختيار وفق نتائج2016. يجب أيضًا مقارنة كل هايبرد مع XGBoost مستقل يحصل على **المعلومات المستقبلية نفسها**؛ فالفائدة من المعلومات لا تثبت وحدها فائدة بنية الدمج.

المتوسط الحسابي لمقاييس الآبار الثلاثة، بأوزان متساوية (ليس دمجًا لكل الأيام):

{tables(['النموذج','متوسط RMSE','متوسط MAE','متوسط R²'],macro_rows)}

## قرار معايير القبول

للنموذج الأساسي المختار بجميع معلومات التشغيل، مع تجميع الفترتين داخل كل بئر:

{tables(['البئر','خفض RMSE عن الاستمرار','خفض MAE عن الاستمرار','أفضل من المكونات في الخطأين','R²30 موجب','معايير الخلية'],decision_rows)}

انخفض الخطآن عن الهايبرد الأصلي في الآبار الثلاثة عند تجميع الفترتين، لكن **معايير النجاح المتسق لم تتحقق**. في F11 تدهور RMSE خلال الفترة الثانية بنسبة42.8% عن الأصلي، وكان R² لليوم30 سالبًا (-2.642). وفي F14 تدهور RMSE في الفترة الأولى بنسبة13.3% وكان R²30=-0.599. تفوق XGBoost المستقل مع المعلومات نفسها على هايبرد التشغيل الكامل في F14 عند تجميع الفترتين. ساعات التشغيل وحدها كانت أفضل من جميع المتغيرات في F14، لكنها رفعت MAE المجمع في F11 بنسبة12.2% عن الأصلي. هذه مقارنات تشخيصية؛ لم نغيّر الاختيار أو نصنع توليفة لكل بئر بعد الاطلاع عليها.

معرفة التوقف وحدها تخفض قدرًا كبيرًا من الخطأ، كما يظهر من صف «الأصلي + معرفة التوقف فقط». التصحيح المتعلم لا يضيف تحسنًا منتظمًا على هذا الصف في كل بئر. تحقق أرقام أفضل مشروطة بالمستقبل لا يحقق شرط الطلب الأصلي بأن تكون المعلومات متاحة عند إصدار التنبؤ.

## اليوم30 وحده

{tables(['البئر','النموذج','RMSE30','MAE30','R²30'],far)}

## الفترتان منفصلتان

confirmation1: أهداف2016-01-01..2016-04-30،92 أصلًا. confirmation2: أهداف2016-05-01..2016-09-17،111 أصلًا. عمود التحسن مقابل الأصلي في الفترة نفسها.

{tables(['البئر','الفترة','النموذج','RMSE','MAE','تحسن RMSE','R²30'],periodrows)}

## مجموع إنتاج30 يومًا: هدف منفصل

{tables(['البئر','النموذج','RMSE المجموع','MAE المجموع','R² المجموع'],totals)}

## الضبط والتحقق وحدود الاستنتاج

استُخدمت إعدادات الأشجار الأربع لكل من3 مجموعات تصحيح، ولمجموعتي XGBoost مستقل. اختيرت قوة التصحيح والمزج وقاعدة الساعات الصفرية عبر فترتي تحقق2015، بمعيار متساوي الآبار والفترات يجمع RMSE وMAE مقسومين على أخطاء الاستمرار. يوجد ضابط سببي أُعيد ضبطه على شبكة الإعدادات نفسها دون معلومات مستقبلية.

{tables(['المجموعة','العمق','الأشجار','قوة التصحيح','وزن الاستمرار','تصفير ساعات0','معيار التحقق'],configs)}

تُدرَّب البواقي على OOF زمني بمتوسط البذور الثلاث، لا على تنبؤات تدريب الشبكة. جميع النماذج النهائية تتوقف عن التدريب في2015-12-31. لم يُدرَّب المصحّح على نفط2016 ولم يُضبط على درجاته. جُمّد اختيار السيناريو في `{frozen['frozen_at_utc']}` ببصمة `{frozen['sha256']}`. لكن نتائج2016 سبق فحصها في البحث السابق؛ هذه **تجربة تطويرية لاحقة** وليست اختبارًا لم يُمسّ.

تغيير أحجام النفط والغاز والماء بعد الأصل إلى قيم مفقودة لا يغير استدلال السيناريو؛ تغيير ساعات السيناريو يؤثر في التوقع كما هو متوقع. فُحصت إعادة التحميل، وتطابق المقاييس بحساب NumPy منفصل عن sklearn، والحقيقة من Excel، وتطابق الأصول. توجد فواصل مقارنة مزدوجة بكتل60 أصلًا مع حساسية30/90 و2000 تكرار؛ قصر الفترات وعدم الاستقرار يجعلانها وصفية ومشروطة بالنماذج المدربة.

ملف `condition_metrics.csv` يحتفظ بتعريف الحالات السابق: توقف إذا كانت أهداف النافذة كلها صفرًا؛ إعادة تشغيل إذا كان إنتاج الأصل صفرًا وأحد الأهداف موجبًا؛ انتقال إذا تغيرت حالة الإنتاج الموجب أو ابتعد متوسط الأهداف عن الأصل بأكثر من50% مع مقام لا يقل عن50؛ والباقي طبيعي. التصنيفات وصفية مستخرجة من الحقيقة لتفسير الأخطاء وليست مدخلات للنموذج. يحتفظ الملف بالحالات غير الموجودة بمقاييس غير معرّفة وعدد أصول صفر.

الاستنتاج الصحيح هو مقدار انخفاض/ارتفاع الخطأ **عند تزويد النموذج بتشغيل المستقبل الفعلي**. لم يُختبر توفر تلك القيم مسبقًا ولا أخطاء خطط التشغيل. القياسات المستقبلية للضغط والحرارة قد تحمل معلومات عن حالة البئر وحجم إنتاجه في اليوم نفسه؛ لهذا تبقى درجاتها Oracle مهما صغرت الأخطاء. لا ادعاء أفق60 يومًا.

[المقاييس المستقلة](../results/metrics_independent.csv) · [التنبؤات والمقارنات](../results/comparison_forecasts.csv.gz) · [مدخلات التشغيل الفعلية المستخدمة](../results/actual_future_operating_inputs.csv.gz) · [سجل التحقق](../results/verification.json) · [تعليمات التنفيذ](../README.md)
'''
    import re
    txt=re.sub(r'(?<=[\u0600-\u06ff])(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])(?=[\u0600-\u06ff])',' ',txt)
    (ROOT/'reports/RESULTS_AR.md').write_text(txt,encoding='utf8')

def figures(metrics,f):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models=['NHiTS_XGB','Original_hybrid_hours_gate','Oracle_hours_hybrid','Oracle_operations_hybrid','Oracle_operations_XGBoost']
    labels=['Original hybrid','Original + future stop gate','Hybrid + future hours','Hybrid + future operations','XGB + future operations']
    colors=['#777777','#c99b36','#208d77','#2269ac','#a64e76']
    fig,axes=plt.subplots(1,3,figsize=(13,4.6))
    for ax,w in zip(axes,['F12','F11','F14']):
        q=metrics[(metrics.well==w)&(metrics.period=='ALL')&(metrics.scope=='full')].set_index('model')
        for i,m in enumerate(models):ax.bar(i,q.loc[m,'RMSE'],color=colors[i])
        ax.set_title(w);ax.set_xticks([]);ax.set_ylim(bottom=0);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Daily-volume RMSE (Sm³)')
    from matplotlib.patches import Patch
    fig.legend([Patch(color=x) for x in colors],labels,loc='upper center',bbox_to_anchor=(.5,.87),ncol=3,frameon=False,fontsize=9)
    fig.suptitle('Oracle experiment: actual future operations are supplied',fontsize=15)
    fig.text(.02,.02,'Not an origin-only forecast. Identical 609 origins across 3 wells; full 30-day daily horizon. Each panel has its own vertical scale.',fontsize=8)
    fig.subplots_adjust(top=.68,bottom=.13,wspace=.25)
    for ext in ['png','pdf']:fig.savefig(ROOT/f'figures/oracle_comparison.{ext}',dpi=170,bbox_inches='tight')
    plt.close(fig)
    # Same preselected first/middle/last origins as prior work, no accuracy-based choice.
    for w in ['F12','F11','F14']:
        fig,axes=plt.subplots(2,3,figsize=(13,6),sharex=True)
        for ri,period in enumerate(['confirmation1','confirmation2']):
            q=f[f.well.eq(w)&f.period.eq(period)];dates=sorted(q.origin.unique())
            for ci,i in enumerate([0,len(dates)//2,len(dates)-1]):
                ax=axes[ri,ci];date=dates[i];a=q[q.origin.eq(date)]
                truth=a[a.model.eq('NHiTS_XGB')].sort_values('lead');ax.plot(truth.lead,truth.observed,'k-',lw=1.8,label='Observed')
                for model,col,label in zip([models[0],models[2],models[3]],[colors[0],colors[2],colors[3]],[labels[0],labels[2],labels[3]]):
                    z=a[a.model.eq(model)].sort_values('lead');ax.plot(z.lead,z.predicted,color=col,label=label)
                ax.set_title(str(pd.Timestamp(date).date()),fontsize=10);ax.set_ylim(bottom=0);ax.grid(alpha=.2)
                if ri==1:ax.set_xlabel('Forecast lead (days)')
                if ci==0:ax.set_ylabel('Daily oil (Sm³)')
        handles,legend=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,legend,loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False,fontsize=9)
        fig.suptitle(w+' | original versus actual-future-operations oracle',fontsize=14)
        fig.subplots_adjust(top=.80,hspace=.4,wspace=.25)
        fig.savefig(ROOT/f'figures/oracle_paths_{w}.png',dpi=160,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main()
