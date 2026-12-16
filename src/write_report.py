"""Produce source-linked Arabic research report from executed, verified outputs."""
from pathlib import Path
import json,re
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
LABEL={'Persistence':'الاستمرار','NHiTS':'N-HiTS','XGBoost':'XGBoost','Ridge':'Ridge',
       'NHiTS_XGB':'N-HiTS + XGBoost','Ridge_XGB':'Ridge + XGBoost',
       'Previous30_retrained':'الهايبرد السابق بعد إعادة التدريب','Historical_mean':'المتوسط التاريخي 7 أيام'}

def md(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(v) for v in row)+' |' for row in rows])

def main():
    met=pd.read_csv(ROOT/'results/metrics_independent.csv');mac=pd.read_csv(ROOT/'results/macro_metrics.csv')
    acc=pd.read_csv(ROOT/'results/acceptance.csv');unc=pd.read_csv(ROOT/'results/paired_uncertainty.csv')
    frozen=json.loads((ROOT/'config/frozen_selection.json').read_text());s=frozen['selection']
    audit=json.loads((ROOT/'results/final_audit.json').read_text());verify=json.loads((ROOT/'results/independent_verification.json').read_text())
    assert verify['status']=='passed' and audit['status']=='passed'
    def row(w,m,scope='full',period='ALL'):
        z=met[(met.well==w)&(met.model==m)&(met.scope==scope)&(met.period==period)]
        assert len(z)==1
        return z.iloc[0]
    models=['Persistence','Historical_mean','Ridge','XGBoost','NHiTS','NHiTS_XGB','Ridge_XGB','Previous30_retrained']
    daily=[];far=[];cumulative=[]
    for m in models:
        vals=[]
        for w in ['F12','F11','F14']:
            r=row(w,m);vals.append(f'{r.RMSE:.2f} / {r.MAE:.2f}')
        daily.append([LABEL[m],*vals])
    for w in ['F12','F11','F14']:
        for m in ['Persistence','NHiTS','XGBoost','NHiTS_XGB','Ridge','Ridge_XGB']:
            r=row(w,m,'day30');far.append([w,LABEL[m],f'{r.RMSE:.2f}',f'{r.MAE:.2f}',f'{r.R2:.3f}'])
        for m in ['Persistence','NHiTS_XGB','Ridge_XGB']:
            r=row(w,m,'cumulative30');cumulative.append([w,LABEL[m],f'{r.RMSE:.2f}',f'{r.MAE:.2f}',f'{r.R2:.3f}'])
    period=[]
    for w in ['F12','F11','F14']:
        for p in ['confirmation1','confirmation2']:
            for m in ['NHiTS_XGB','Ridge_XGB']:
                a=acc[(acc.well==w)&(acc.period==p)&(acc.model==m)].iloc[0]
                period.append([w,'يناير–أبريل' if p=='confirmation1' else 'مايو–سبتمبر',LABEL[m],
                               f'{a.RMSE_gain_pct:+.1f}%',f'{a.MAE_gain_pct:+.1f}%',f'{a.day30_R2:.3f}',
                               'نعم' if a.allpass else 'لا'])
    criteria=[];strictrows=[]
    for model,components in [('NHiTS_XGB',['NHiTS','XGBoost']),('Ridge_XGB',['Ridge','XGBoost'])]:
        a=acc[(acc.model==model)&(acc.well!='MACRO')&(acc.period!='ALL')]
        fields=['RMSE_gain_at_least_10pct','MAE_gain_at_least_5pct','RMSE_better_than_component','MAE_better_than_component','day30_R2_positive','allpass']
        criteria.append([LABEL[model],*[f'{int(a[x].sum())}/6' for x in fields]])
        for w in ['F12','F11','F14']:
            for p in ['confirmation1','confirmation2','ALL']:
                h=row(w,model,period=p);co=[row(w,c,period=p) for c in components]
                strictrows.append(dict(well=w,period=p,model=model,
                    RMSE_better_than_each_component=all(h.RMSE<r.RMSE for r in co),
                    MAE_better_than_each_component=all(h.MAE<r.MAE for r in co),
                    both_better_than_each_component=all(h.RMSE<r.RMSE and h.MAE<r.MAE for r in co)))
    pd.DataFrame(strictrows).to_csv(ROOT/'results/strict_component_comparisons.csv',index=False)
    concise=f'''# خلاصة البحث: الهايبرد السادس لتوقع نفط Volve

**القرار: لم تتحقق شروط هايبرد سادس قوي ومتسق خلال 30 يومًا، ولم يُمدد الأفق إلى 60 يومًا.**

اختار التحقق قبل التقييم البديل **75% Ridge + 25% XGBoost**. أما المرشح الأساسي فكان N-HiTS بتاريخ90 يومًا وعرض32 ومتوسط البذور11 و29 و47، يليه تصحيح XGBoost بعمق2 و250 شجرة. قوة التصحيح0.25، والنتيجة ممزوجة75% مع الاستمرار. لم يُنتقَ أي إعداد أو بذرة من نتائج2016.

أُنجزت38 إعدادًا أوليًا، منها18 إعدادًا عصبيًا، مع ضبط مستقل للخطوط المرجعية وتصحيح زمني خارج التدريب. استخدمنا ثلاثة آبار بنماذج منفصلة، ونفس203 أصول تأكيدية لكل بئر. الأهداف هي الأحجام اليومية BORE_OIL_VOL بوحدةSm³؛ مجموع30 يومًا محسوب منفصلًا. حُفظت الأصفار، واستُبعدت الأهداف المفقودة، وجميع المدخلات متاحة عند الأصل. التدريب النهائي ينتهي2015-12-31، والتقييم يغطي فترتين داخل2016 دون إعادة تدريب.

**الأداء الفعلي عبر الأفق اليومي الكامل: RMSE / MAE، والأقل أفضل.**

{md(['النموذج','F12','F11','F14'],[x for x in daily if x[0] in [LABEL[k] for k in ['Persistence','Ridge','XGBoost','NHiTS','NHiTS_XGB','Ridge_XGB']]])}

الهايبرد الأساسي خفّض RMSE علىF12 بنسبة6.0% وعلىF11 بنسبة9.7%، دون عتبة10%. تحسنMAE فيهما5.9% و8.7%، لكنه ازداد15.6% علىF14. تحسن المتوسط المتساوي عبر الآبار7.3% فيRMSE و4.5% فيMAE، دون العتبتين المطلوبتين.

البديل المختار من التحقق حسّنF11 إجمالًا، لكنه زادRMSE علىF12 بنسبة5.1% وعلىF14 بنسبة51.7%. كانت الفترة التأكيدية الأولى أفضل بكثير من الثانية؛ لذلك لا تدعم النتيجة الاتساق المطلوب.

R² لليوم30 عند جمع الفترتين للهايبرد الأساسي: F12=0.563، F11=0.400، F14=0.440. لكن هذا الجمع يخفي ضعفًا: داخل الفترة الثانية أصبحR² علىF11=-1.476 وعلىF14=-0.111، وداخل الفترة الأولى كان سالبًا علىF12 وF14. لم يتحقق أداء موجب ومتسق عند اليوم30 عبر جميع الآبار والفترات.

حسب المقارنة مع أقوى مكون اختير مسبقًا من التحقق، اجتاز الهايبرد الأساسي جميع الشروط في1 من6 خلايا بئر–فترة، والبديل في3 من6. عند اشتراط التفوق على كل مكون مستقل أيضًا يصبح العدد1 من6 و2 من6. **الاتساق العام غير متحقق في الحالتين.**

تُفسّر التوقفات جزءًا مهمًا من الفشل. في37 نافذة توقف كامل لـF14 كانتMAE ‏18.99 للهايبرد الأساسي و87.00 للبديل، مقابل1.85 للاستمرار. لا توجد حالات إعادة تشغيل مؤهلة في التأكيد، فلا نستنتج أداءً لها. أظهرablation أن المزج مع الاستمرار يفسر معظم التحسن، وأن التصحيح الكامل أسوأ من التصحيح المخفف.

نجح التحقق المستقل من702 مجموعة مقاييس، وإعادة تحميل72 نموذج بذرة زمني، و30 فحصًا للاستدلال وإعادة التحميل. أقصى أثر لتغيير كل البيانات بعد الأصل كان صفرًا. حُفظت الإعدادات وبصمتها قبل التقييم، وكل الشيفرة والبيانات المنسوخة والنماذج والسجلات والتنبؤات متاحة.

القيود الأساسية: هذه فترات تأكيدية بأثر رجعي سبق فحصها، وليست اختبارًا لم يُمسّ؛ سجلF11 قصير؛ نوافذ التنبؤ متداخلة. استُخدمت فواصل paired bootstrap بطول60 يومًا وحساسية30/90 يومًا، لكنها وصفية لأن الفترات تحتوي أقل من كتلتين بطول60. لم تُعدَّل المشاريع القديمة أو الملف الخام.

النسخة المسلّمة تصلح كبحث قابل للفحص وإعادة التنفيذ، **ولا يُوصى بتقديمها بوصفها هايبردًا شهريًا قويًا**. لا إعادة ضبط على2016 ولا انتقاء لاحق لأفضل نتيجة تأكيدية.

[التقرير التفصيلي والجداول والمصادر](REPORT_AR.md) · [تعليمات التنفيذ](../README.md) · [الإعداد المثبّت](../config/frozen_selection.json) · [المقاييس المستقلة](../results/metrics_independent.csv)
'''
    concise=re.sub(r'(?<=[\u0600-\u06ff])(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])(?=[\u0600-\u06ff])',' ',concise)
    (ROOT/'reports/SUMMARY_AR.md').write_text(concise,encoding='utf8')
    cirows=[]
    for w in ['F12','F11','F14']:
        for p in ['confirmation1','confirmation2']:
            z=unc[(unc.well==w)&(unc.period==p)&(unc.model=='NHiTS_XGB')&(unc.comparator=='Persistence')&
                  (unc.scope=='full')&(unc.metric=='RMSE')&(unc.block_days==60)].iloc[0]
            cirows.append([w,'1' if p=='confirmation1' else '2',f'{z.gain_pct:+.1f}%',f'[{z.gain_ci95_lower:+.1f}%, {z.gain_ci95_upper:+.1f}%]'])
    valrows=[[LABEL.get(k,k),f'{v:.4f}'] for k,v in sorted(s['candidate_validation_objectives'].items(),key=lambda x:x[1])]
    macro=mac[(mac.period=='ALL')&(mac.scope=='full')].set_index('model')
    primary_gain=[100*(1-macro.loc['NHiTS_XGB',metric]/macro.loc['Persistence',metric]) for metric in ['RMSE','MAE']]
    seed=pd.read_csv(ROOT/'results/seed_variability_summary.csv')
    sr=seed[(seed.config=='N04')&(seed.scope=='full')&seed.period.str.startswith('confirmation')]
    seedrows=[[r.well,r.period,f'{r.RMSE_mean:.2f} ± {r.RMSE_std:.2f}',f'{r.MAE_mean:.2f} ± {r.MAE_std:.2f}'] for r in sr.itertuples()]
    txt=f'''# نتائج البحث النهائي للهايبرد السادس — Volve

تاريخ التقرير: 9 أكتوبر 2026. **لم تتحقق شروط اعتماد هايبرد سادس قوي ومتسق لتوقع المسار اليومي خلال 30 يومًا.** أُنجز البحث المخطط وسُلّمت النماذج والنتائج الصالحة، ولم يُمدَّد الأفق إلى 60 يومًا.

أفضل مرشح اختاره التحقق قبل التقييم هو **75% Ridge + 25% XGBoost**. حقق نتائج جيدة في الفترة التأكيدية الأولى لكنه أخفق في الثانية، خصوصًا F14. بقي المرشح الأساسي **N-HiTS + XGBoost** أكثر ثباتًا منه في بعض نتائج التأكيد، لكن لا يجوز استبدال الاختيار المثبّت باختيار جديد اعتمادًا على تلك النتائج. هما مرشحان بحثيان، ولا تبرر النتائج وصف أي منهما بتنبؤ شهري قوي.

## الهدف، البيانات، والتقسيم

الهدف هو BORE_OIL_VOL: **حجم النفط خلال كل يوم بوحدة Sm³**، وليس معدل الإنتاج أثناء ساعات التشغيل. تنبؤ واحد يصدر متجهًا مباشرًا من 30 قيمة للأيام التقويمية التالية. مجموعها هدف تراكمي منفصل. تطابقت المجاميع اليومية مع جميع 247 حالة بئر–شهر في الورقة الشهرية التي تحدد وحدة Sm³؛ لم تُحوَّل الوحدات.

F12 وF14: 3056 صفًا لكل بئر و85 تاريخًا مفقودًا. F11: 1165 صفًا و3 تواريخ مفقودة. الأصفار المرصودة: 220 و333 و42 على الترتيب F12 وF14 وF11. لا توجد تواريخ مكررة أو أحجام نفط سالبة في الآبار الثلاثة. حُفظت الأصفار، ومُلئت فجوات المدخل النفطي من الماضي بحد أقصى سبعة أيام. يشترط كل أصل 180 يومًا صالحًا من التاريخ وقيمة مرصودة عند الأصل؛ لا تُملأ الأهداف المفقودة وتُستبعد نافذتها من التدريب والتقييم.

| المرحلة | فترة الأهداف | أصول التنبؤ لكل بئر |
| --- | --- | --- |
| OOF1 | 2014-06-01 إلى 2014-09-30 | 93 |
| OOF2 | 2014-10-01 إلى 2014-12-31 | 63 |
| التحقق 1 | 2015-01-01 إلى 2015-06-30 | 152 |
| التحقق 2 | 2015-07-01 إلى 2015-12-31 | 155 |
| التأكيد 1 | 2016-01-01 إلى 2016-04-30 | 92 |
| التأكيد 2 | 2016-05-01 إلى 2016-09-17 | 111 |

كل نافذة هدف تقع بالكامل داخل فترتها. الأصول يومية ومتداخلة، ولا تمثل 609 أصول عبر الآبار تجارب مستقلة. النماذج منفصلة لكل بئر، ولا تشترك في بيانات التدريب؛ تُختار الإعدادات العامة بموازنة الآبار والفترات بالتساوي. أوزان جميع النماذج النهائية ثابتة من تدريب ينتهي في 2015-12-31، حتى في الفترة الثانية. تتحدث المدخلات بما أصبح متاحًا عند كل أصل لاحق. يفترض الإصدار توفر قياسات يوم الأصل بعد انتهائه؛ زمن نشر القياسات الفعلي غير موثق في الملف.

هذه **فترات تأكيدية بأثر رجعي وليست اختبارًا untouched**. أظهر تدقيق المشاريع السابقة أن فترات F12 السابقة استُخدمت للاختيار والتطوير، وأن بيانات 2015–2016 سبق فحصها. لا تقارن درجات النماذج الخمسة القديمة مباشرة لاختلاف الآفاق والفترات والإعدادات. أعيد تدريب الهايبرد السابق ذي أفق 30 يومًا فقط على البروتوكول الحالي مع الإفصاح عن تكييف معالجة المفقودات والبذور.

## البنية والاختيار

N-HiTS هنا تنفيذ مدمج مخصص التدريب، يحافظ على pooling متعدد المقاييس، backcast، جمع مخرجات الكتل، والاستيفاء الخطي لعقد التنبؤ في [تنفيذ Nixtla](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/nhits.py). ليس حزمة NeuralForecast الرسمية. يستخدم التطبيع تاريخ النافذة فقط. المرشح N04: طول 90، عرض 32، ثلاث كتل، pooling ‏4/2/1، downsampling ‏8/4/1، dropout ‏0.10، AdamW بخطوة 0.001، عدد 350 خطوة، batch ‏128، وخسارة نصف MAE ونصف MSE في المقياس المطبع. تستخدم العينات ترجيحًا زمنيًا بمقياس 730 يومًا.

لكل fit عصبي ثلاث بذور للمرشحين النهائيين: 11 و29 و47. تصحيح XGBoost يُدرَّب على بواقي متوسط **البذور الثلاث نفسها** من OOF زمني؛ لا يستخدم بواقي تدريب الشبكة. التصحيح النهائي يستخدم فترات OOF1 وOOF2 والتحقق 1 و2 كتنبؤات خارجة عن تدريب الشبكة. لا تدخل قيم تشغيل مستقبلية. اختير C4: 250 شجرة بعمق 2، خصائص نفطية تاريخية ورقم اليوم وتنبؤات الشبكة، دون ترجيح زمني. الصيغة المختارة:

`ŷ = 0.75 × Persistence + 0.25 × max(0, N-HiTS + 0.25 × residual_correction)`

Ridge يستخدم alpha=10000 مع median imputation وStandardScaler من التدريب فقط؛ XGBoost المستقل 300 شجرة بعمق 2، خصائص نفطية فقط وترجيح 730 يومًا. البديل الوحيد يمزج مخرجيهما 75% و25%. المتوسط التاريخي اختير بطول 7 أيام.

أُنجزت **38 إعدادًا أوليًا**: 18 عصبيًا، 6 لـXGBoost المستقل، 4 لـRidge، 4 متوسطات تاريخية، 6 أشجار لتصحيح البواقي. شُذّب المرشحان N04 وN07 بثلاث بذور عبر الآبار؛ اختُبرت 192 تركيبة تصحيح/مزج، ومنها قوة تصحيح صفر كـablation، وثلاثة أوزان للبديل. هذه خيارات معايرة وليست 192 تجربة عصبية مستقلة. سجل التنفيذ يحوي {audit['completed_experiment_units']} وحدة مكتملة متداخلة، منها {audit['neural_fit_count']} fits لـN-HiTS، مع 9 fits إضافية للـTCN–GRU السابق. لا توجد تجربة بيانات فاشلة أو معلّقة في السجل. توقف المساعد أثناء إعداد الشيفرة بسبب حد الاستخدام ثم استُكمل العمل؛ لم تُخف نتائج تدريب غير ناجحة.

معيار الاختيار هو المتوسط المتساوي عبر الآبار وفترتي التحقق لـ`0.5×(RMSE/RMSE_persistence + MAE/MAE_persistence)`، والأقل أفضل:

{md(['المرشح','معيار التحقق'],valrows)}

تم تثبيت الاختيار قبل تشغيل تقييم 2016، في `{frozen['frozen_at_utc']}`، ببصمة:

`{frozen['sha256']}`

## التوقعات اليومية: النتيجة الفعلية

الأرقام التالية **RMSE / MAE** عبر جميع الأيام الثلاثين وأصول فترتي التأكيد مجتمعة، لكل بئر منفصل. كل نموذج يستخدم الأصول والأهداف ذاتها. R² الكامل متاح في جدول المقاييس.

{md(['النموذج','F12','F11','F14'],daily)}

N-HiTS + XGBoost خفّض RMSE/MAE في F12 بنسبة 6.0%/5.9%، وفي F11 بنسبة 9.7%/8.7%؛ في F14 خفّض RMSE بنسبة 0.5% وزاد MAE بنسبة 15.6%. المتوسط المتساوي لمقاييس الآبار: RMSE={macro.loc['NHiTS_XGB','RMSE']:.2f} وMAE={macro.loc['NHiTS_XGB','MAE']:.2f} مقابل {macro.loc['Persistence','RMSE']:.2f}/{macro.loc['Persistence','MAE']:.2f} للاستمرار؛ التحسن {primary_gain[0]:.1f}%/{primary_gain[1]:.1f}%، وكلاهما أقل من العتبة المطلوبة. هذا المتوسط ليس RMSE محسوبًا بعد خلط أحجام الآبار.

الأوزان المختارة من التحقق لا تجعل N-HiTS + XGBoost أفضل من XGBoost المستقل على F12. كذلك لا يتفوق البديل على Ridge في MAE الإجمالي على F11. سوء نتائج الهايبرد السابق بعد إعادة التدريب يخص هذا البروتوكول والتكييف، ولا يثبت حكمًا عامًا على جميع نتائجه القديمة.

### الاختلاف بين الفترتين وقرارات القبول

الزيادة الموجبة أدناه تعني تحسنًا مقابل الاستمرار. «جميع الشروط» تشمل عتبتي RMSE وMAE، والتفوق على المكون الأقوى المختار من التحقق في المقياسين، وR² موجبًا عند اليوم 30. الاتساق المطلوب يعني تحقق الشروط في خلايا الآبار والفترات كلها.

{md(['البئر','الفترة 2016','النموذج','تحسن RMSE','تحسن MAE','R² اليوم 30','جميع الشروط'],period)}

{md(['النموذج','RMSE ≥10%','MAE ≥5%','RMSE أفضل من المكون','MAE أفضل من المكون','R²30 موجب','جميعها'],criteria)}

إذن **شرط الاتساق بين الفترات والآبار غير متحقق**. توجد أيضًا مقارنة أشد في `strict_component_comparisons.csv` تشترط التفوق على كل مكون مستقل على حدة؛ وهي وصف إضافي ولم تغير اختيار الإعدادات. لا يُستبدل فشل إحدى الفترات بدرجة مجمّعة جيدة.

### اليوم 30 وحده

هذه الأخطاء تستخدم قيمة اليوم الثلاثين فقط لكل أصل. جمع الفترتين قد يعطي R² موجبًا رغم سلبية R² داخل فترة معينة، بسبب اختلاف مستويات الإنتاج؛ لذلك جدول الفترات أعلاه أساسي للحكم.

{md(['البئر','النموذج','RMSE30','MAE30','R²30'],far)}

الدرجات المنفصلة للأيام 1 و7 و15 و30، ولكل فترة، محفوظة في `results/metrics_independent.csv`؛ لا تعادل درجة الأفق الكامل درجة اليوم 30.

## مجموع إنتاج 30 يومًا

لكل أصل جُمعت القيم اليومية الثلاثون، ثم حُسب الخطأ بين المجموع المرصود والمتوقع. الوحدة Sm³ خلال 30 يومًا. لا تُستخدم هذه النتيجة بدل التنبؤ اليومي لإعلان النجاح.

{md(['البئر','النموذج','RMSE المجموع','MAE المجموع','R² المجموع'],cumulative)}

## البواقي، حالات التشغيل، والبذور

يسجل ablation المتوسط المتساوي لـRMSE: الشبكة وحدها {macro.loc['NHiTS','RMSE']:.2f}، التصحيح الكامل دون مزج {macro.loc['NHiTS_XGB_full','RMSE']:.2f}، التصحيح المختار دون مزج {macro.loc['NHiTS_XGB_no_persistence_blend','RMSE']:.2f}، نفس مزج الاستمرار دون تصحيح {macro.loc['NHiTS_no_correction_matched_blend','RMSE']:.2f}، والهايبرد المختار {macro.loc['NHiTS_XGB','RMSE']:.2f}. إذن المزج مع الاستمرار يفسر جزءًا كبيرًا من التحسن؛ يضيف التصحيح فائدة محدودة عند تخفيفه، ولا تدعم النتائج استعماله الكامل.

تعريف الحالات حُدد مسبقًا: shutdown إذا كانت كل الأهداف الثلاثين صفرًا؛ restart إذا كان الأصل صفرًا وأحد الأهداف موجبًا؛ transition لبقية تغيرات صفر/موجب أو تغير متوسط الأهداف عن الأصل بأكثر من 50% مع مقام أدناه 50؛ normal للباقي. هذه تسميات وصفية تستخدم الحقيقة المستقبلية **بعد التقييم فقط**، ولم تدخل المدخلات أو اختيار الإعدادات.

F14 يحتوي 37 نافذة shutdown: MAE للهايبرد الأساسي 18.99، وللبديل 87.00، وللاستمرار 1.85. وفي 136 نافذة normal كانت MAE ‏9.50 و8.35 و10.22 على الترتيب. هذا يوضح أن التوقفات تكشف قصورًا يخفيه أداء التشغيل الطبيعي. F12 يحتوي 7 نوافذ shutdown و31 transition، وF11 يحتوي 14 transition. **لا توجد نافذة restart مؤهلة في فترتي التأكيد**؛ لذلك لا توجد بينة مستقلة كافية على أداء إعادة التشغيل، وتُترك خلاياها صفر العدد/غير معرفة.

تباين البذور الثلاث للشبكة المختارة N04، متوسط ± الانحراف المعياري العيني، من دون انتقاء بذرة بنتائج التأكيد:

{md(['البئر','الفترة','RMSE للشبكة','MAE للشبكة'],seedrows)}

هذه درجات الشبكات المفردة وليست درجات الهايبرد بعد تصحيح مدرب على المتوسط. جميع نتائج البذور المكتملة للمرشحين، بما فيها OOF والتحقق، محفوظة في `all_shortlist_seed_metrics.csv` و`seed_variability_summary.csv`؛ نتائج المقارن السابق لكل بذرة محفوظة منفصلة.

## عدم اليقين والتحقق

استُخدم bootstrap مزدوج للمقارنة، 2000 تكرار بكتل متجاورة من 60 أصلًا يوميًا، مع حساسية 30 و90 يومًا. تحتفظ الكتلة بالأفق كاملًا وتستخدم الأصول نفسها للنموذج والمرجع. الفترتان تحتويان فقط 92 و111 أصلًا، أي أقل من كتلتين اسميتين بطول 60؛ الفواصل وصفية وضعيفة المعلومات الزمنية، ولا تشمل عدم يقين إعادة التدريب. في سلاسل التوقف غير المستقرة قد لا يحتوي فاصل percentile حتى التقدير الأصلي بسبب إعادة وزن أطراف الفترة؛ لا تُفسَّر هذه الفواصل الضيقة كضمان أو كدليل سببي.

فاصل 95% لتحسن RMSE للهايبرد الأساسي مقابل الاستمرار:

{md(['البئر','الفترة','التحسن الفعلي','الفاصل بالكتل 60'],cirows)}

نجح حساب مستقل باستخدام NumPy دون دالة مقاييس التدريب، وطابق {verify['metric_comparison']['matched_rows']} مجموعة مع حساب sklearn. أقصى فرق RMSE هو {verify['metric_comparison']['max_absolute_difference']['RMSE']:.2e}. فُحصت القيم المرصودة مقابل Excel، تطابق الأصول بين النماذج، الأصفار، تواريخ الأهداف، التسميات، حدود التدريب، وبصمات الاختيار والشيفرة.

أُعيد تحميل {audit['oof_seed_checkpoints']} نموذج بذرة لـOOF والتحقق وثبت تعريف التجميع ذاته. نُفذ {audit['final_reload_checks']} فحص إعادة تحميل/تغيير للمستقبل للواجهات المنشورة، بأقصى فرق عددي {audit['max_final_reload_error']:.6f} Sm³، وأقصى تغير عند تبديل كل البيانات بعد الأصل **{audit['max_future_mutation_error']:.1f}**. الفروق العددية الصغيرة ناتجة عن الاستدلال بحجم دفعة مختلف. النموذج السابق اجتاز أيضًا فحص تطابق بنية CPU مع الشيفرة المستردة.

بقيت القيود: عدم وجود اختبار لم يُمسّ، قصر سجل F11 (83 نافذة فقط قبل OOF الأول بسبب شرط التاريخ المشترك)، قلة الكتل المستقلة، غياب حالات restart في التأكيد، وعدم وجود معلومات معروفة مسبقًا عن خطط الإيقاف. لا يُفترض توفر تلك الخطط أو قيم تشغيل مستقبلية. أي دراسة لاحقة لتوقع احتمالات التوقف يجب أن تستخدم بروتوكولًا جديدًا وبيانات مستقبلية لم تدخل هذا الاختيار؛ لم تُنفذ إعادة ضبط على 2016.

## الملفات الأساسية

- [تعليمات التنفيذ والاستدلال](../README.md).
- [الإعداد المثبّت وبصمته](../config/frozen_selection.json).
- [التنبؤات اليومية الكاملة](../results/forecasts.csv.gz).
- [المقاييس المحسوبة مستقلًا](../results/metrics_independent.csv).
- [قرارات القبول](../results/acceptance.csv)، [الفواصل الزمنية](../results/paired_uncertainty.csv)، [نتائج الحالات](../results/condition_metrics.csv).
- [تدقيق الدراسات السابقة](prior_audit.md)، [توثيق الوحدة](units_audit.md)، [التحقق المستقل](../results/independent_verification.json).
- [منحنيات الخطأ حسب اليوم](../figures/lead_rmse_components_ALL.png)، [نماذج مسارات F12](../figures/representative_forecasts_F12.png)، [F11](../figures/representative_forecasts_F11.png)، [F14](../figures/representative_forecasts_F14.png).

**القرار البحثي:** لا اعتماد للمرشح كهايبرد سادس قوي وفق الشروط المحددة، ولا انتقال إلى 60 يومًا. تُسلَّم أفضل نتيجة مختارة بصورة سليمة مع المرشح الأساسي، وكلاهما له حدود موثقة. لم يبدأ بحث جديد عن الأوراق ولم تُعدَّل البيانات أو المشاريع الأصلية.
'''
    txt=txt.replace('شُذّب المرشحان','أُعيد تقييم المرشحين')
    (ROOT/'reports/REPORT_AR.md').write_text(txt,encoding='utf8')
    # Companion view omits the unusually poor historical comparator to preserve
    # resolution for the actual components; the full-range original is retained.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lead=pd.read_csv(ROOT/'results/lead_metrics.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,4.4),sharex=True)
    styles={'Persistence':('#777777',':'),'NHiTS':('#d89015','--'),'XGBoost':('#b34d74','-.'),
            'Ridge':('#718c35','--'),'NHiTS_XGB':('#1667a5','-'),'Ridge_XGB':('#694b96','-')}
    for ax,w in zip(axes,['F12','F11','F14']):
        for name,(color,style) in styles.items():
            q=lead[(lead.well==w)&(lead.period=='ALL')&(lead.model==name)].sort_values('lead')
            ax.plot(q.lead,q.RMSE,color=color,linestyle=style,label=name.replace('_',' + '))
        ax.set_title(w);ax.set_xlabel('Forecast lead (calendar days)');ax.grid(alpha=.2)
        ax.set_xticks([1,7,15,21,30]);ax.set_xlim(1,30);ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Daily-volume RMSE (Sm³)')
    fig.suptitle('Daily forecasting components: both confirmation periods',y=.99,fontsize=15)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=6,frameon=False,fontsize=9)
    fig.text(.01,.02,'Equal forecast origins. Each well has its own vertical scale. See lead_rmse_ALL for the historical comparator and other baselines.',fontsize=8)
    fig.subplots_adjust(top=.77,bottom=.19,wspace=.25)
    for ext in ['png','pdf']:fig.savefig(ROOT/f'figures/lead_rmse_components_ALL.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    print('Arabic report and supplementary component figure written.')

if __name__=='__main__':main()
