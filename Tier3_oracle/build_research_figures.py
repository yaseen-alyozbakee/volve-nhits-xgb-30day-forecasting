"""Publication figures from saved predictions; never trains or selects a model."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.dates as mdates

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'figures/publication';TAB=ROOT/'results/visual_tables'
OUT.mkdir(parents=True,exist_ok=True);TAB.mkdir(parents=True,exist_ok=True)
WELLS=['F12','F11','F14'];BASE='NHiTS_XGB';ORACLE='Oracle_operations_hybrid'
MODELS=[BASE,ORACLE];COLOR={BASE:'#255f91',ORACLE:'#be6928'}
LABEL={BASE:'Without future operations',ORACLE:'With actual future operations'}
PERIODS=['confirmation1','confirmation2']
P_LABEL={'confirmation1':'Jan-Apr 2016','confirmation2':'May-Sep 2016','ALL':'Both periods'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.titlesize':12,
 'axes.labelsize':11,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#a4abb1','grid.color':'#d9dee2','grid.alpha':.65,
 'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,
 'svg.fonttype':'none','axes.axisbelow':True,'legend.frameon':False})
FILES=['results/comparison_forecasts.csv.gz','results/metrics_independent.csv',
 'results/paired_uncertainty.csv','results/condition_metrics.csv','config/frozen_selection.json',
 'reference/frozen_selection.json']
source_hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in FILES}
f=pd.read_csv(ROOT/FILES[0],parse_dates=['origin','target_date'])
m=pd.read_csv(ROOT/FILES[1]);ci=pd.read_csv(ROOT/FILES[2]);cond=pd.read_csv(ROOT/FILES[3])
primary=f[f.model.isin(MODELS)].copy();registry=[]

def score(g):
    y=g.observed.to_numpy(float);p=g.predicted.to_numpy(float);e=p-y;den=np.sum((y-y.mean())**2)
    return dict(RMSE=np.sqrt(np.mean(e**2)),MAE=np.mean(abs(e)),R2=1-np.sum(e**2)/den if den>1e-12 else np.nan,
                Bias=np.mean(e),n=len(g))

def metric(w,model,scope='full',period='ALL'):
    return m[(m.well==w)&(m.model==model)&(m.scope==scope)&(m.period==period)].iloc[0]

def save(fig,name,title_ar,caption_ar,source,note=''):
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.16)
    plt.close(fig)
    registry.append(dict(id=name,title_ar=title_ar,caption_ar=caption_ar,source=source,note=note,
                         png=f'figures/publication/{name}.png',pdf=f'figures/publication/{name}.pdf',svg=f'figures/publication/{name}.svg'))

def finish(fig,title,note,top=.82,bottom=.15,legend=True):
    fig.suptitle(title,x=.035,y=.985,ha='left',fontsize=17,fontweight='bold')
    if legend:
        fig.legend([Line2D([],[],color=COLOR[x],lw=3,ls='-' if x==BASE else '--') for x in MODELS],
                   [LABEL[x] for x in MODELS],loc='upper left',bbox_to_anchor=(.027,.935),ncol=2,fontsize=11)
    fig.text(.035,.02,note,ha='left',va='bottom',fontsize=9,color='#56616c')
    fig.subplots_adjust(top=top,bottom=bottom,left=.09,right=.98,wspace=.28,hspace=.33)

# Every primary comparison has identical origins and target values.
for (w,p),g in primary.groupby(['well','period']):
    a=g[g.model==BASE].sort_values(['origin','lead']).reset_index(drop=True)
    b=g[g.model==ORACLE].sort_values(['origin','lead']).reset_index(drop=True)
    assert a[['origin','target_date','lead','observed']].equals(b[['origin','target_date','lead','observed']])
    assert a.origin.nunique()==(92 if p=='confirmation1' else 111)
    assert len(a)==a.origin.nunique()*30
    for model in MODELS:
        for scope in ['full','day30']:
            z=g[g.model==model];z=z if scope=='full' else z[z.lead==30]
            v=score(z);r=metric(w,model,scope,p)
            for key in ['RMSE','MAE','R2']:assert np.isclose(v[key],r[key],atol=1e-9,rtol=1e-9)

summary=[];period_rows=[];cum=[]
for w in WELLS:
    for model in MODELS:
        a=metric(w,model);d=metric(w,model,'day30');p=metric(w,'Persistence')
        summary.append(dict(well=w,model=model,scenario=LABEL[model],RMSE=a.RMSE,MAE=a.MAE,R2_full=a.R2,
             R2_day30=d.R2,RMSE_day30=d.RMSE,MAE_day30=d.MAE,n_origins=203,
             RMSE_gain_vs_persistence_pct=100*(1-a.RMSE/p.RMSE),MAE_gain_vs_persistence_pct=100*(1-a.MAE/p.MAE)))
        c=metric(w,model,'cumulative30');cum.append(dict(well=w,model=model,**{k:c[k] for k in ['RMSE','MAE','R2']}))
        for period in PERIODS:
            a=metric(w,model,period=period);d=metric(w,model,'day30',period)
            period_rows.append(dict(well=w,period=period,model=model,RMSE=a.RMSE,MAE=a.MAE,R2_full=a.R2,R2_day30=d.R2,n_origins=a.n_origins))
summary=pd.DataFrame(summary);period_table=pd.DataFrame(period_rows);cumulative=pd.DataFrame(cum)
summary.to_csv(TAB/'01_primary_comparison.csv',index=False)
period_table.to_csv(TAB/'02_period_comparison.csv',index=False)
cumulative.to_csv(TAB/'03_cumulative_volume.csv',index=False)
lead=[]
for (w,model,lead_day),g in primary.groupby(['well','model','lead']):lead.append(dict(well=w,model=model,lead=lead_day,**score(g)))
lead=pd.DataFrame(lead);lead.to_csv(TAB/'04_metrics_by_lead.csv',index=False)
for key in ['RMSE','MAE','R2']:
    for _,r in lead[lead.lead.isin([1,7,15,30])].iterrows():assert np.isclose(r[key],metric(r.well,r.model,f'day{r.lead}')[key],rtol=1e-9,atol=1e-9)
macro=m[m.model.isin(MODELS)&m.period.eq('ALL')].groupby(['model','scope'])[['RMSE','MAE','R2']].mean().reset_index()
macro.to_csv(TAB/'05_equal_well_macro.csv',index=False)
gains=[]
for w in WELLS:
    a=metric(w,BASE);b=metric(w,ORACLE)
    gains.append(dict(well=w,RMSE_reduction_pct=100*(1-b.RMSE/a.RMSE),MAE_reduction_pct=100*(1-b.MAE/a.MAE)))
pd.DataFrame(gains).to_csv(TAB/'06_relative_improvement.csv',index=False)

# 01: Architecture explains the actual two saved formulas, not a hypothetical model.
fig,ax=plt.subplots(figsize=(12.8,7.0));ax.set(xlim=(0,13),ylim=(0,8));ax.axis('off')
def box(x,y,w,h,text,color='#f0f3f6',edge='#8b969e',size=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12,rounding_size=0.10',facecolor=color,edgecolor=edge,lw=1.2))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,linespacing=1.5)
def arrow(a,b,color='#77828c'):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=1.5,color=color))
box(.3,5.5,2.4,1.1,'Observed oil history\n90-day neural input')
box(3.3,5.5,2.2,1.1,'N-HiTS base\nMean of 3 seeds')
box(6.1,5.5,2.6,1.1,'30 base predictions\nDays 1 through 30')
arrow((2.85,6.05),(3.15,6.05));arrow((5.65,6.05),(5.95,6.05))
box(.3,3.7,5.2,1.0,'Past-only features + lead + base forecast\nTemporal out-of-fold errors train XGBoost',size=10.5)
arrow((4.4,5.35),(4.4,4.85));arrow((7.4,5.35),(7.4,4.5))
box(6.1,3.7,2.6,1.0,'XGBoost residual\ncorrection')
arrow((5.65,4.2),(5.95,4.2))
box(9.3,5.15,3.1,1.8,'ORACLE INPUTS ONLY\nActual future hours, choke,\npressure and temperature\nNo future oil volume','#fff0df',COLOR[ORACLE],10)
arrow((9.2,5.3),(8.7,4.65),COLOR[ORACLE])
box(.3,1.35,5.55,1.75,'WITHOUT FUTURE OPERATIONS\n25% × clip(base + 0.25 × correction)\n+ 75% × last observed oil\nNo future-hours rule','#eaf1f7',COLOR[BASE],10.5)
box(6.45,1.35,5.95,1.75,'WITH ACTUAL FUTURE OPERATIONS\n75% × clip(base + 1.00 × correction)\n+ 25% × last observed oil\nForce zero when supplied future hours = 0','#fff0df',COLOR[ORACLE],10.5)
arrow((6.3,3.6),(3.1,3.2),COLOR[BASE]);arrow((8.4,3.6),(9.4,3.2),COLOR[ORACLE])
ax.text(6.5,.6,'One output vector: 30 separate daily oil volumes (Sm³). clip(x) = max(0, x).',ha='center',fontsize=11)
fig.suptitle('Hybrid architecture and the two evaluated information sets',x=.03,ha='left',fontsize=17,fontweight='bold')
save(fig,'01_model_architecture','كيف يعمل الهايبرد','المخطط يوضح النسختين المقارنتين وصيغة المزج الفعلية لكل منهما. المعلومات المستقبلية تدخل جزء التصحيح في نسخة التشغيل الفعلي فقط. المخرج ثلاثون قيمة يومية منفصلة.','config/frozen_selection.json; reference/frozen_selection.json')

# 02: Common-scale grouped bars, not averaged percentages or aggregate R-squared.
fig,axes=plt.subplots(1,2,figsize=(12.8,5.3))
for ax,key in zip(axes,['RMSE','MAE']):
    for j,model in enumerate(MODELS):
        values=[metric(w,model)[key] for w in WELLS];pos=np.arange(3)+(j-.5)*.32
        bars=ax.bar(pos,values,.30,color=COLOR[model],edgecolor='white',hatch=None if j==0 else '//',linewidth=.7)
        ax.bar_label(bars,fmt='%.2f',padding=5,fontsize=11)
    ax.set_xticks(range(3),WELLS);ax.set_ylabel(key+' (Sm³)');ax.set_ylim(0,ax.get_ylim()[1]*1.18);ax.grid(axis='y')
finish(fig,'Daily forecast errors across all 30 leads','203 origins per well; both 2016 periods. Lower is better. The orange model receives actual future operations.',top=.77,bottom=.18)
save(fig,'02_primary_error_comparison','المقارنة الأساسية للأخطاء اليومية','تنخفض الأخطاء المجمعة عند توفير التشغيل المستقبلي. تمثل كل قيمة جميع الأيام الثلاثين عبر الأصول المشتركة، ولا تمثل مجموع إنتاج الشهر.','results/visual_tables/01_primary_comparison.csv')

# 03: Every lead is recomputed directly from saved forecasts.
fig,axes=plt.subplots(3,3,figsize=(12.8,8.8),sharex=True,sharey='row')
for row,key in enumerate(['RMSE','MAE','R2']):
    for col,w in enumerate(WELLS):
        ax=axes[row,col]
        for model in MODELS:
            a=lead[(lead.well==w)&(lead.model==model)].sort_values('lead')
            ax.plot(a.lead,a[key],color=COLOR[model],ls='-' if model==BASE else '--',lw=2.2)
        if row==0:ax.set_title(w,fontweight='bold')
        if col==0:ax.set_ylabel(key+(' (Sm³)' if key!='R2' else ''))
        if row==2:ax.axhline(0,color='#68737c',lw=1);ax.set_xlabel('Forecast lead (days)')
        else:ax.set_ylim(bottom=0)
        ax.set_xlim(1,30);ax.set_xticks([1,7,15,21,30]);ax.grid()
    # Explicit row-wide limits after every well is plotted prevent shared-axis clipping.
    low,high=(0,float(lead[key].max())*1.08) if key!='R2' else (min(0,float(lead[key].min()))-.025,1.025)
    axes[row,0].set_ylim(low,high)
    assert lead[key].min()>=low and lead[key].max()<=high
finish(fig,'How accuracy changes from day 1 to day 30','203 origins per well, both periods combined. R² can be negative; zero is shown. Same vertical scale within each metric row.',top=.86,bottom=.11)
save(fig,'03_error_by_forecast_lead','الخطأ حسب يوم التنبؤ','تُحسب المقاييس لكل يوم من الأفق على حدة. تكشف المنحنيات ما إذا كانت جودة الأيام القريبة تستمر حتى اليوم الثلاثين. المحاور مشتركة بين الآبار داخل صف المقياس.','results/visual_tables/04_metrics_by_lead.csv')

# 04: Separate periods to expose weaknesses hidden by combined R².
fig,axes=plt.subplots(1,3,figsize=(12.8,6.8));order=[(w,p) for w in WELLS for p in PERIODS]
for ax,key in zip(axes,['RMSE','MAE','R2_day30']):
    a=np.array([[period_table[(period_table.well==w)&(period_table.period==p)&(period_table.model==model)].iloc[0][key] for model in MODELS] for w,p in order])
    if key.startswith('R2'):
        from matplotlib.colors import TwoSlopeNorm
        im=ax.imshow(a,cmap='RdBu',norm=TwoSlopeNorm(vmin=min(-.01,float(a.min())),vcenter=0,vmax=max(.01,float(a.max()))),aspect='auto')
    else:im=ax.imshow(a,cmap='Blues',vmin=0,aspect='auto')
    for i in range(6):
        for j in range(2):
            rgb=im.cmap(im.norm(a[i,j]));lum=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
            ax.text(j,i,f'{a[i,j]:.3f}' if key.startswith('R2') else f'{a[i,j]:.2f}',ha='center',va='center',color='white' if lum<.5 else '#18232b',fontsize=12)
    ax.set_xticks([0,1],['Without','With actual\nfuture ops']);ax.set_yticks(range(6),[w+' | '+('P1' if p==PERIODS[0] else 'P2') for w,p in order] if ax==axes[0] else ['']*6)
    ax.set_title('Day-30 R²' if key.startswith('R2') else key+' (Sm³)',pad=13)
    fig.colorbar(im,ax=ax,shrink=.78,pad=.04)
finish(fig,'Performance within each evaluation period','P1: Jan-Apr 2016, 92 origins/well. P2: May-Sep 2016, 111 origins/well.\nNegative R² means performance below the mean-target reference within that cell; it is not a percentage accuracy.',top=.79,bottom=.19,legend=False)
save(fig,'04_period_specific_performance','نتائج كل فترة على حدة','تبيّن الخلايا أن التحسن ليس ثابتًا. في بئر F11 خلال الفترة الثانية يصبح معامل اليوم الثلاثين سالبًا في النسختين، وفي بئر F14 خلال الفترة الأولى لا تتفوق نسخة التشغيل المستقبلي.','results/visual_tables/02_period_comparison.csv')

# 05: One fixed lead per target date. Do not average forecasts made at different origins.
day30=primary[primary.lead==30].copy();day30.to_csv(TAB/'07_day30_forecasts.csv',index=False)
fig,axes=plt.subplots(3,1,figsize=(12.8,9.2),sharex=True)
for ax,w in zip(axes,WELLS):
    for period in PERIODS:
        q=day30[(day30.well==w)&(day30.period==period)]
        truth=q[q.model==BASE].sort_values('target_date');ax.plot(truth.target_date,truth.observed,color='#22282d',lw=2.0,label='Observed')
        for model in MODELS:
            a=q[q.model==model].sort_values('target_date');ax.plot(a.target_date,a.predicted,color=COLOR[model],ls='-' if model==BASE else '--',lw=1.6)
    ax.set_title(w,loc='left',fontweight='bold');ax.set_ylabel('Daily oil (Sm³)');ax.set_ylim(bottom=0);ax.grid()
    ax.axvspan(pd.Timestamp('2016-05-01'),pd.Timestamp('2016-05-29'),facecolor='#e4e7e9',alpha=.55)
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=1));axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b'))
axes[-1].set_xlabel('Target date in 2016 (each prediction issued 30 days earlier)')
finish(fig,'Day-30 predictions versus observed production','All 203 eligible origins/well. Lines are broken between evaluation periods; shaded dates have no eligible day-30 target.\nBlack = observed. Independent well scales show within-well behavior; uncertainty bands are not available.',top=.85,bottom=.15)
save(fig,'05_day30_chronological_forecasts','توقع اليوم الثلاثين مقابل الإنتاج الحقيقي','يعرض الرسم كل نقاط اليوم الثلاثين المتاحة، دون اختيار الأيام الأفضل. كل توقع صدر قبل تاريخ الهدف بثلاثين يومًا. الفراغ بين الفترتين ناتج عن منع عبور نافذة الأهداف لحدود التقسيم.','results/visual_tables/07_day30_forecasts.csv')

# 06: Fixed-lead parity avoids presenting all overlapping target copies as independent points.
fig,axes=plt.subplots(2,3,figsize=(12.8,8.8))
for col,w in enumerate(WELLS):
    q=day30[day30.well==w];limit=max(q.observed.max(),q.predicted.max())*1.07
    for row,model in enumerate(MODELS):
        a=q[q.model==model];ax=axes[row,col]
        ax.scatter(a.observed,a.predicted,s=18,alpha=.52,c=COLOR[model],edgecolors='none',rasterized=True)
        ax.plot([0,limit],[0,limit],color='#4a555e',ls=':',lw=1.3)
        ax.set(xlim=(0,limit),ylim=(0,limit),aspect='equal');ax.grid()
        r=metric(w,model,'day30');ax.text(.04,.96,f'R² = {r.R2:.3f}\nRMSE = {r.RMSE:.2f}',transform=ax.transAxes,va='top',fontsize=11)
        if row==0:ax.set_title(w,fontweight='bold')
        if row==1:ax.set_xlabel('Observed daily oil (Sm³)')
        if col==0:ax.set_ylabel(('Without future ops' if row==0 else 'With actual future ops')+'\nPredicted daily oil (Sm³)')
finish(fig,'Day-30 agreement with observations','203 points per panel. Dotted line: predicted = observed. Equal x/y scales; matched scales between scenario rows for each well.\nOverlapping forecast windows remain temporally dependent. R² is not percentage accuracy.',top=.85,bottom=.15,legend=False)
save(fig,'06_day30_observed_predicted','مدى تطابق التوقع مع الحقيقة في اليوم الثلاثين','كل نقطة تمثل أصل تنبؤ واحدًا عند اليوم الثلاثين. قرب النقاط من الخط القطري يعني تطابقًا أكبر. تم تثبيت المحاور بين النسختين داخل البئر نفسه.','results/visual_tables/07_day30_forecasts.csv')

# 07: All comparisons use the same cohort; clearly distinguish the information sets.
ablations=[('Persistence','Persistence | past only'),('NHiTS','N-HiTS | past only'),
 ('XGBoost','XGBoost | past only'),(BASE,'Original hybrid | past only'),
 ('Original_hybrid_hours_gate','Original + future zero-hours rule'),
 ('Oracle_hours_no_correction','No correction + future zero-hours rule'),
 ('Oracle_hours_hybrid','Hybrid + actual future hours'),(ORACLE,'Hybrid + all actual future operations'),
 ('Oracle_operations_XGBoost','XGBoost + all actual future operations')]
ab=m[m.period.eq('ALL')&m.scope.eq('full')&m.model.isin([x[0] for x in ablations])].copy();ab.to_csv(TAB/'08_ablation_and_baselines.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(14.2,7.3),sharey=True)
past_only={'Persistence','NHiTS','XGBoost',BASE}
for ax,w in zip(axes,WELLS):
    for i,(model,label) in enumerate(ablations):
        value=metric(w,model).RMSE;color=COLOR[BASE] if model in past_only else (COLOR[ORACLE] if model==ORACLE else '#848e96')
        ax.hlines(i,0,value,color=color,alpha=.32,lw=3);ax.scatter(value,i,s=70,color=color,marker='o' if model in past_only else 'D')
        ax.text(value+5.5,i,f'{value:.2f}',va='center',fontsize=10)
    ax.set_title(w,fontweight='bold');ax.set_xlim(0,160);ax.set_xticks([0,50,100,150]);ax.grid(axis='x');ax.set_xlabel('Daily RMSE (Sm³)')
axes[0].set_yticks(range(len(ablations)),[x[1] for x in ablations]);axes[0].invert_yaxis()
fig.suptitle('What comes from operating information and what comes from the hybrid?',x=.03,ha='left',fontsize=16,fontweight='bold')
fig.subplots_adjust(left=.36,right=.98,top=.84,bottom=.20,wspace=.22)
fig.text(.035,.035,'Same 203 origins/well; both periods. Circles use past-only information; diamonds use actual future operating information.\nThe zero-correction blend is selected on validation. These are not prospective operating-plan results.',fontsize=9,color='#56616c')
save(fig,'07_information_and_component_ablation','مقارنة المكونات ومصدر التحسن','تُظهر المقارنة مقدار التحسن الناتج عن معرفة التوقف وحدها، وعن التصحيح المتعلم، وعن XGBoost المنفرد. النسخة المستقلة التي تستعمل نفس التشغيل المستقبلي تتفوق على هايبرد جميع المتغيرات في F14.','results/visual_tables/08_ablation_and_baselines.csv')

# 08: Show the exact saved bounds, including intervals not containing the point estimate.
u=ci[ci.model.eq(ORACLE)&ci.comparator.eq(BASE)].copy();u.to_csv(TAB/'09_paired_uncertainty_all_block_lengths.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(12.8,6.3),sharey=True)
lo=min(u[u.block_days==60].lower95.min(),u[u.block_days==60].gain_pct.min())
hi=max(u[u.block_days==60].upper95.max(),u[u.block_days==60].gain_pct.max());pad=.08*(hi-lo)
for ax,key in zip(axes,['RMSE','MAE']):
    for i,(w,p) in enumerate(order):
        r=u[(u.well==w)&u.period.eq(p)&u.metric.eq(key)&u.block_days.eq(60)].iloc[0]
        ax.hlines(i,r.lower95,r.upper95,color='#758895',lw=3);ax.scatter(r.gain_pct,i,c=COLOR[ORACLE],s=58,zorder=4)
        ax.plot([r.lower95,r.lower95],[i-.10,i+.10],color='#758895');ax.plot([r.upper95,r.upper95],[i-.10,i+.10],color='#758895')
    ax.axvline(0,color='#3b444b',ls=':',lw=1.4);ax.set_xlim(lo-pad,hi+pad);ax.set_title(key+' reduction versus original (%)');ax.grid(axis='x')
axes[0].set_yticks(range(6),[w+' | '+('P1' if p==PERIODS[0] else 'P2') for w,p in order]);axes[0].invert_yaxis()
finish(fig,'Paired temporal uncertainty in the error reduction','Dots: observed reductions. Lines: descriptive 95% percentile intervals, 2,000 moving-block resamples, 60-origin blocks.\nPositive favors future operations. Only 92/111 origins per period; fewer than two nominal blocks. No significance claim.',top=.79,bottom=.19,legend=False)
save(fig,'08_paired_temporal_uncertainty','عدم اليقين في مقدار التحسن','الدوائر هي التحسن الفعلي والخطوط فواصل وصفية من إعادة سحب كتل زمنية مشتركة. قصر الفترات وعدم الاستقرار يحدان من تفسيرها؛ قد لا يقع تقدير العينة داخل فاصل السحب. توجد حساسية بطولي ثلاثين وتسعين أصلًا في الجدول المرفق.','results/visual_tables/09_paired_uncertainty_all_block_lengths.csv','These intervals are descriptive, conditional on fitted models; they are not forecast prediction bands.')

# 09: Cumulative target is explicitly separate from daily accuracy.
fig,axes=plt.subplots(1,2,figsize=(12.8,5.4))
for ax,key in zip(axes,['RMSE','MAE']):
    for j,model in enumerate(MODELS):
        values=[metric(w,model,'cumulative30')[key] for w in WELLS]
        b=ax.bar(np.arange(3)+(j-.5)*.32,values,.30,color=COLOR[model],hatch=None if j==0 else '//',edgecolor='white')
        ax.bar_label(b,fmt='%.1f',padding=4,fontsize=10)
    ax.set_xticks(range(3),WELLS);ax.set_ylabel(key+' of 30-day total (Sm³)');ax.grid(axis='y');ax.set_ylim(0,ax.get_ylim()[1]*1.18)
finish(fig,'Error in the cumulative volume over 30 days','Separate target: sum the 30 daily predictions within each origin, then compare with the true 30-day total.\nGood cumulative accuracy does not establish good daily or day-30 accuracy.',top=.77,bottom=.19)
save(fig,'09_cumulative_volume_errors','خطأ مجموع إنتاج الثلاثين يومًا','هذه نتيجة هدف منفصل هو مجموع الإنتاج خلال ثلاثين يومًا لكل أصل. لا يجوز استخدام جودة المجموع بديلًا عن دقة كل يوم أو دقة اليوم الثلاثين.','results/visual_tables/03_cumulative_volume.csv')

# 10: Descriptive condition labels, never features. Retain absent cells explicitly.
conditions=['normal','transition','shutdown','restart']
ct=cond[cond.model.isin(MODELS)&cond.period.eq('ALL')&cond.scope.eq('full')].copy();ct.to_csv(TAB/'10_condition_errors.csv',index=False)
fig,axes=plt.subplots(1,3,figsize=(12.8,5.9),sharey=True)
maxv=float(ct.MAE.max())*1.20
for ax,w in zip(axes,WELLS):
    for j,model in enumerate(MODELS):
        a=ct[(ct.well==w)&ct.model.eq(model)].set_index('condition').reindex(conditions)
        ax.bar(np.arange(4)+(j-.5)*.32,a.MAE,.30,color=COLOR[model],hatch=None if j==0 else '//',edgecolor='white')
    counts=ct[(ct.well==w)&ct.model.eq(BASE)].set_index('condition').reindex(conditions).n_origins.astype(int)
    ax.set_xticks(range(4),[c+'\n(n='+str(n)+')' for c,n in zip(conditions,counts)],rotation=25,ha='right')
    for i,n in enumerate(counts):
        if n==0:ax.text(i,maxv*.06,'No data',rotation=90,ha='center',fontsize=9,color='#65727d')
    ax.set_title(w,fontweight='bold');ax.set_ylim(0,maxv);ax.grid(axis='y')
axes[0].set_ylabel('Daily MAE (Sm³)')
finish(fig,'Errors by descriptive operating condition','n = forecast origins, not independent days. Labels use the true 30-day trajectory for analysis only; never model inputs.\nNo eligible restart cases: no restart-performance claim. The same vertical scale is used for all wells.',top=.77,bottom=.29)
save(fig,'10_operating_condition_errors','الأخطاء حسب حالة التشغيل','تقسيم وصفي إلى إنتاج طبيعي وانتقال وتوقف وإعادة تشغيل وفق التعريف السابق. تعرض الأعداد عدد أصول التنبؤ؛ الحالات غير الموجودة تبقى ظاهرة ولا تُعامل كأن خطأها صفر.','results/visual_tables/10_condition_errors.csv')

# Source catalog, numerical checks, and exact reproducible values.
primary[primary.lead.isin([1,7,15,30])].groupby(['well','model','lead']).size().rename('n_pairs').reset_index().to_csv(TAB/'11_cohort_counts.csv',index=False)
tables={p.name:dict(rows=len(pd.read_csv(p)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(TAB.glob('*.csv'))}
audit=dict(status='passed',source_hashes=source_hashes,primary_forecast_rows=len(primary),origins_per_well=203,
 common_cohort=True,metrics_recomputed_from_predictions=True,lead_metrics_match_saved=True,
 no_new_training=True,no_model_selection_changes=True,figures=len(registry),tables=tables,
 figure_registry=registry,model_labels=LABEL,unit='Sm3 per daily observation; cumulative table is a separate 30-day sum',
 interpretation='Retrospective confirmation. Oracle requires actual future operations. Overlapping windows are dependent.')
(ROOT/'results/visual_pack_verification.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False),encoding='utf8')
(OUT/'figure_catalog.json').write_text(json.dumps(registry,indent=2,ensure_ascii=False),encoding='utf8')
print(json.dumps(dict(status='passed',figures=len(registry),tables=len(tables),primary_rows=len(primary))))
