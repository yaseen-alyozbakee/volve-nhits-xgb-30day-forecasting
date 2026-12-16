"""Arabic PDF and Markdown figure companion; render after generation for QA."""
from pathlib import Path
import sys,json,csv,hashlib,io
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'report_support'))
import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A3,landscape
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from PIL import Image

pdfmetrics.registerFont(TTFont('Arial','C:/Windows/Fonts/arial.ttf'))
pdfmetrics.registerFont(TTFont('ArialBold','C:/Windows/Fonts/arialbd.ttf'))
OUT=ROOT/'reports';OUT.mkdir(exist_ok=True)
TABLE=ROOT/'results/visual_tables'
def read(name):
    with (TABLE/name).open(encoding='utf8',newline='') as h:return list(csv.DictReader(h))
summary=read('01_primary_comparison.csv');periods=read('02_period_comparison.csv')
cumulative=read('03_cumulative_volume.csv');macro=read('05_equal_well_macro.csv')
gains=read('06_relative_improvement.csv');uncertainty=read('09_paired_uncertainty_all_block_lengths.csv')
catalog=json.loads((ROOT/'figures/publication/figure_catalog.json').read_text(encoding='utf8'))
audit=json.loads((ROOT/'results/visual_pack_verification.json').read_text(encoding='utf8'))
W,H=landscape(A3);M=48
PDF=OUT/'HYBRID6_VISUAL_REPORT_AR.pdf'
c=canvas.Canvas(str(PDF),pagesize=(W,H),pageCompression=1)
c.setTitle('Hybrid 6 results with and without actual future operations')
c.setAuthor('Volve Hybrid 6 research')
page=0;page_manifest=[]

def ar(text):return get_display(arabic_reshaper.reshape(str(text)))
def rtl(text,y,size=15,bold=False,x=None):
    c.setFillColorRGB(.10,.13,.16);c.setFont('ArialBold' if bold else 'Arial',size)
    c.drawRightString(W-M if x is None else x,y,ar(text))
def en(text,x,y,size=11,color='#52616e',bold=False):
    c.setFillColor(color);c.setFont('ArialBold' if bold else 'Arial',size);c.drawString(x,y,str(text))
def paragraph(text,y,size=15,width=None,leading=None):
    width=width or W-2*M;leading=leading or size*1.62
    words=text.split();lines=[];line=''
    for word in words:
        trial=(line+' '+word).strip()
        if pdfmetrics.stringWidth(ar(trial),'Arial',size)>width and line:lines.append(line);line=word
        else:line=trial
    if line:lines.append(line)
    for line in lines:rtl(line,y,size);y-=leading
    return y-6
def start(title,tag):
    global page
    if page:c.showPage()
    page+=1;c.setPageSize((W,H))
    en('HYBRID 6  /  VOLVE  /  30-DAY FORECAST',M,H-33,11,bold=True)
    rtl(title,H-77,25,True)
    en(f'{page:02d}',M,24,10)
    rtl('تقييم رجعي على فترتين من 2016 | الأزرق دون تشغيل مستقبلي | البرتقالي مع تشغيل مستقبلي فعلي',24,10)
    page_manifest.append(dict(page=page,title=title,tag=tag))
    return H-116
def table(headers,rows,y,widths=None,font=13,row_height=31):
    # Numeric columns deliberately LTR; Arabic contents are shaped independently.
    widths=widths or [(W-2*M)/len(headers)]*len(headers)
    x=M
    for head,width in zip(headers,widths):
        c.setFillColor('#244b6b');c.rect(x,y-row_height,width,row_height,fill=1,stroke=0)
        c.setFont('ArialBold',font);c.setFillColor('white')
        txt=ar(head) if any('\u0600'<=ch<='\u06ff' for ch in str(head)) else str(head)
        c.drawCentredString(x+width/2,y-row_height/2-font*.34,txt);x+=width
    y-=row_height
    for i,row in enumerate(rows):
        x=M
        for value,width in zip(row,widths):
            c.setFillColor('#f0f4f7' if i%2 else 'white');c.setStrokeColor('#D9D9D9');c.setLineWidth(.6)
            c.rect(x,y-row_height,width,row_height,fill=1,stroke=1)
            c.setFont('Arial',font);c.setFillColor('#17232c')
            txt=ar(value) if any('\u0600'<=ch<='\u06ff' for ch in str(value)) else str(value)
            if pdfmetrics.stringWidth(txt,'Arial',font)>width-10:raise ValueError(('Table overflow',txt,width))
            c.drawCentredString(x+width/2,y-row_height/2-font*.34,txt);x+=width
        y-=row_height
    return y-23
def fmt(value,n=2):return f'{float(value):.{n}f}'
def scenario(model):return 'بدون تشغيل مستقبلي' if model=='NHiTS_XGB' else 'مع تشغيل مستقبلي فعلي'
def primary_rows():
    return [[r['well'],scenario(r['model']),fmt(r['RMSE']),fmt(r['MAE']),fmt(r['R2_full'],3),fmt(r['R2_day30'],3)] for r in summary]

y=start('رسومات وجداول الهايبرد السادس لتوقع إنتاج النفط','summary')
y=paragraph('المقارنة بين N-HiTS مع تصحيح XGBoost باستخدام التاريخ المتاح فقط، ونسخة تضيف التشغيل المستقبلي الفعلي. مخرج كل نسخة هو ثلاثون قيمة منفصلة لإنتاج الأيام الثلاثين القادمة.',y,17)
y=paragraph('تنخفض الأخطاء المجمعة مع معرفة التشغيل المستقبلي، لكن التحسن غير ثابت في كل بئر وفترة. هذه المعرفة شرط لنتائج النسخة الثانية، ولا تدخل أحجام النفط المستقبلية كمدخلات في أي نسخة.',y,17)
y-=12
y=table(['البئر','المعلومات المستخدمة','RMSE','MAE','R² كامل الأفق','R² اليوم 30'],primary_rows(),y,
 widths=[80,300,160,160,195,W-2*M-895],font=15,row_height=38)
y=paragraph('أخطاء RMSE وMAE بوحدة المتر المكعب القياسي للحجم اليومي Sm³، والأقل أفضل. R² معامل تحديد وليس نسبة دقة. النتائج تجمع فترتي 2016 على نفس 203 أصول لكل بئر، مع تداخل النوافذ زمنيًا.',y,15)
y=paragraph('الانخفاض النسبي في RMSE عن الهايبرد الأصلي هو 60.0% في F12 و22.3% في F11 و50.6% في F14. معايير الأداء القوي والمتسق عبر جميع الفترات والآبار لم تتحقق.',y,16)
y=paragraph('إعدادات النسخ ثُبّتت قبل تقييمها، والتدريب النهائي ينتهي في 31 ديسمبر 2015. الفترات سبق فحصها في تجارب سابقة؛ لذلك لا توصف بأنها اختبار مستقل لم يمس.',y,15)

for item in catalog:
    y=start(item['title_ar'],item['id'])
    # Larger landscape pages keep complex scientific plots readable at natural scale.
    im=Image.open(ROOT/item['png']);iw,ih=im.size
    maxw=W-2*M;maxh=H-255
    scale=min(maxw/iw,maxh/ih);dw,dh=iw*scale,ih*scale
    x=(W-dw)/2;bottom=y-dh
    c.drawImage(ImageReader(im),x,bottom,width=dw,height=dh,mask='auto')
    y=bottom-25
    y=paragraph(item['caption_ar'],y,15)
    en('Figure '+item['id'].split('_')[0]+'  |  Source: '+item['source'],M,57,9)

y=start('نتائج الفترتين منفصلتين','period_table')
y=paragraph('الفترة الأولى P1 من يناير إلى أبريل 2016 وتضم 92 أصلًا لكل بئر. الفترة الثانية P2 من مايو إلى 17 سبتمبر 2016 وتضم 111 أصلًا لكل بئر. نافذة كل توقع تبقى داخل الفترة نفسها.',y,16)
rows=[]
for r in periods:
    rows.append([r['well'],'P1' if r['period']=='confirmation1' else 'P2',scenario(r['model']),fmt(r['RMSE']),fmt(r['MAE']),fmt(r['R2_full'],3),fmt(r['R2_day30'],3)])
y=table(['البئر','الفترة','المعلومات المستخدمة','RMSE','MAE','R² كامل الأفق','R² اليوم 30'],rows,y,
 widths=[65,65,300,145,145,185,W-2*M-905],font=13,row_height=31)
y=paragraph('تظهر هذه المقارنة سبب عدم الاكتفاء بالنتائج المجمعة. في F11 خلال P2 تكون أخطاء نسخة التشغيل المستقبلي أكبر من الأصل، وفي F14 خلال P1 يحدث تراجع أيضًا. لا نختار أفضل نسخة لكل بئر بعد الاطلاع على هذه النتائج.',y,15)

y=start('الجداول المكملة للأخطاء والتحسن','supplementary_tables')
y=paragraph('الجدول التالي يعرض الانخفاض النسبي للخطأ عند إضافة جميع معلومات التشغيل المستقبلية مقارنة بالهايبرد الأصلي. القيم الموجبة تعني تحسنًا.',y,16)
y=table(['البئر','خفض RMSE','خفض MAE'],[[r['well'],fmt(r['RMSE_reduction_pct'],1)+'%',fmt(r['MAE_reduction_pct'],1)+'%'] for r in gains],y,font=15,row_height=35)
y=paragraph('مجموع إنتاج الثلاثين يومًا هدف منفصل عن الإنتاج اليومي. المقاييس التالية تقارن مجموع التوقعات بمجموع الحقيقة لكل أصل، ثم تقيس الخطأ عبر الأصول.',y,16)
y=table(['البئر','المعلومات المستخدمة','RMSE للمجموع','MAE للمجموع','R² للمجموع'],[[r['well'],scenario(r['model']),fmt(r['RMSE']),fmt(r['MAE']),fmt(r['R2'],3)] for r in cumulative],y,
 widths=[80,300,230,230,W-2*M-840],font=14,row_height=33)
y=paragraph('كل جدول في هذا التقرير له نسخة CSV مستقلة داخل results/visual_tables. المحاور في الرسومات تميز دائمًا بين الخطأ اليومي وخطأ مجموع الإنتاج.',y,15)

y=start('الضبط والتحقق وحدود التفسير','methods')
methods=[
 'يعتمد N-HiTS على تاريخ إنتاج مدته 90 يومًا، بمتوسط ثلاثة نماذج ببذور 11 و29 و47. يتعلم XGBoost أخطاء توقعات زمنية خارج تدريب الشبكة، مع التاريخ ورقم يوم الأفق وتوقع الشبكة.',
 'النسخة الأصلية تستخدم تصحيحًا بقوة 0.25 ثم تمزج 25% من التوقع المصحح مع 75% من آخر إنتاج. نسخة التشغيل الفعلي تستخدم تصحيحًا بقوة 1 ثم تمزج 75% من التوقع المصحح مع 25% من آخر إنتاج، وتصفّر التوقع عند ساعات مستقبلية صفر.',
 'نسخة التشغيل الفعلي استقبلت ساعات التشغيل والخانق وضغوط وحرارة رأس البئر وقاعه وفروق الضغط وضغط الحلقة. القياسات المستقبلية قد تكشف حالة الإنتاج في اليوم نفسه؛ لذلك هذه تجربة Oracle مشروطة بمعرفتها.',
 'قيم النفط المستقبلية تستعمل كحقيقة لتقييم التوقعات، ولا تستعمل كميزات إدخال. التدريب النهائي لا يدخل أهداف 2016، والنماذج ثابتة أثناء التقييم؛ يتحدث التاريخ المتاح مع مرور كل أصل جديد.',
 'لكل بئر 203 أصول، ولكل أصل 30 يومًا، أي 6090 زوج أصل وهدف لكل نسخة. هذه ليست 6090 مشاهدة مستقلة؛ النوافذ متداخلة. نحسب المتوسط بين الآبار بأوزان متساوية ولا نجمع R² بطريقة تخفي اختلافاتها.',
 'فواصل المقارنة مبنية على سحب كتل من الأصول المتتابعة بطول 60 مع حساسية 30 و90 و2000 تكرار. كل فترة قصيرة وتحتوي أقل من كتلتين بطول 60؛ الفواصل وصفية ولا تشمل عدم يقين تدريب النموذج أو أخطاء خطط التشغيل.',
 'نتائج حالات التشغيل وصفية: توقف إذا كانت الأهداف كلها صفرًا؛ إعادة تشغيل إذا كان إنتاج الأصل صفرًا وأحد الأهداف موجبًا؛ انتقال إذا تغيرت حالة الإنتاج الموجب أو تغير متوسط الأهداف بأكثر من 50% نسبة إلى الأصل مع مقام لا يقل عن 50؛ وما عدا ذلك طبيعي. لا توجد حالات إعادة تشغيل مؤهلة في التقييم.',
 'نختار الرسومات حسب السؤال العلمي، لا حسب النتيجة الأفضل. التوقعات الزمنية في الرسم تشمل جميع الأصول المتاحة لليوم الثلاثين، والخطأ حسب الأفق يشمل الأيام الثلاثين كاملة.',
 'أعيد حساب المقاييس من التنبؤات المحفوظة وتحققت مطابقتها للمقاييس المستقلة. جرى تثبيت نتائج النماذج والبيانات دون تدريب جديد أو تغيير اختيار النموذج عند إعداد هذا الملحق.'
]
for text in methods:y=paragraph(text,y,14,leading=21)
if y<50:raise ValueError(('Methods page overflow',y))

y=start('دليل الرسومات والملفات','index')
y=paragraph('تضم الحزمة عشر رسومات أساسية بصيغ PNG بدقة 300 نقطة في البوصة وPDF متجهي وSVG، بالإضافة إلى أحد عشر جدولًا رقميًا. الرسومات ذات الأرقام نفسها تستخدم تعريفات وألوانًا ثابتة.',y,16)
for item in catalog:
    y=paragraph(item['id'].split('_')[0]+'  '+item['title_ar'],y,16,leading=22)
    en(item['png'],M,y+8,10);y-=20
y=paragraph('يمكن إدراج الرسومات المفردة في البحث أو العرض، والاعتماد على ملف المقاييس المستقلة عند نقل الأرقام. ترتيب الرسومات في التقرير يبدأ بالمنهج ثم الأداء الكلي ثم التشخيص والتحقق.',y,14)
if y<50:raise ValueError(('Index page overflow',y))
c.save()
(ROOT/'results/visual_report_pages.json').write_text(json.dumps(page_manifest,ensure_ascii=False,indent=2),encoding='utf8')

# Add figures to the existing Arabic report without replacing its prior text or metrics.
def mdtable(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','| '+' | '.join(['---']*len(head))+' |']+['| '+' | '.join(str(v) for v in row)+' |' for row in rows])
lines=['# الملحق المصور لنتائج الهايبرد السادس','',
 'المقارنة الأساسية تستخدم الهايبرد الأصلي دون تشغيل مستقبلي ونسخة جميع معلومات التشغيل المستقبلية الفعلية. المخرج 30 قيمة يومية، والآبار والفترات والأصول متطابقة. لم تُغيّر النماذج أو نتائجها عند إعداد هذا الملحق.','',
 mdtable(['البئر','المعلومات','RMSE','MAE','R² كامل الأفق','R² اليوم 30'],primary_rows()),'',
 'الأخطاء بوحدة Sm³ للحجم اليومي. تنخفض الأخطاء المجمعة مع التشغيل الفعلي، لكن التحسن غير متسق عند فصل الفترات. هذه نتائج رجعية، وفترات 2016 سبق فحصها؛ لا ادعاء اختبار مستقل لم يمس.','',
 '[تحميل التقرير المصور بصيغة PDF](HYBRID6_VISUAL_REPORT_AR.pdf)','']
for item in catalog:
    lines.extend(['## '+item['id'].split('_')[0]+' '+item['title_ar'],'',
       '!['+item['title_ar']+'](../'+item['png']+')','',item['caption_ar'],'',
       '[نسخة PDF متجهية](../'+item['pdf']+') · [نسخة SVG](../'+item['svg']+')',''])
lines.extend(['## الجداول القابلة لإعادة الاستخدام',''])
for name in sorted(audit['tables']):lines.append('- ['+name+'](../results/visual_tables/'+name+')')
lines.extend(['','[سجل التحقق العددي ومصادر الرسومات](../results/visual_pack_verification.json)',''])
text='\n'.join(lines)
(OUT/'VISUAL_APPENDIX_AR.md').write_text(text,encoding='utf8')
report=OUT/'RESULTS_AR.md';old=report.read_text(encoding='utf8');marker='<!-- VISUAL_APPENDIX_START -->'
if marker in old:old=old.split(marker)[0].rstrip()+'\n'
report.write_text(old+'\n'+marker+'\n\n'+text+'\n<!-- VISUAL_APPENDIX_END -->\n',encoding='utf8')
readme=ROOT/'README.md';old=readme.read_text(encoding='utf8');marker='<!-- RESEARCH_FIGURES_START -->'
if marker in old:old=old.split(marker)[0].rstrip()+'\n'
addition='''
## Research figures and comparison tables

Read `reports/HYBRID6_VISUAL_REPORT_AR.pdf` or `reports/VISUAL_APPENDIX_AR.md`. The existing Arabic report also embeds all ten new figure families. Figures are exported to `figures/publication/` as 300-dpi PNG, vector PDF and SVG. Exact chart tables are in `results/visual_tables/`. This package compares the original frozen `NHiTS_XGB` with `Oracle_operations_hybrid`; the later retuned causal control is not silently substituted for the original.

`build_research_figures.py` uses the research Python environment and recomputes metrics from saved predictions, checking the independent metrics. `build_visual_report.py` uses the bundled Codex Python environment with ReportLab and local Arabic text dependencies in `report_support/`. Re-running these scripts changes report artifacts only and never trains or selects models. Optional report-only dependencies are listed in `requirements-report.txt`; they do not change the trained-model environment. Fonts use Windows Arial. The PDF uses large landscape pages for readable scientific plates.

The figure catalog identifies source tables. `results/visual_pack_verification.json` stores hashes, cohort checks and numerical validation; `results/visual_report_pages.json` identifies PDF pages. Descriptive intervals are not prediction bands or evidence of significance. The final source/model hashes are preserved.
'''
readme.write_text(old+'\n'+marker+'\n'+addition+'\n',encoding='utf8')
(ROOT/'requirements-report.txt').write_text('reportlab==4.4.9\narabic-reshaper==3.0.0\npython-bidi==0.6.6\nPillow\n',encoding='utf8')
print(json.dumps(dict(pdf=str(PDF),pages=page,figures=len(catalog),tables=len(audit['tables'])),ensure_ascii=False))
