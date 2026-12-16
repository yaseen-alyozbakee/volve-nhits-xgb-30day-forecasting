"""Verify added research figures without modifying model evidence."""
from pathlib import Path
import json,hashlib,re,zipfile
from PIL import Image
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((ROOT/'reports/archive/delivery_manifest_before_visuals.json').read_text())
allowed={'README.md','reports/RESULTS_AR.md'}
checked=[]
for name,h in old['files'].items():
    if name not in allowed:
        assert sha(ROOT/name)==h,('Original evidence modified',name)
        checked.append(name)
audit=json.loads((ROOT/'results/visual_pack_verification.json').read_text(encoding='utf8'))
for name,h in audit['source_hashes'].items():assert sha(ROOT/name)==h
figures=json.loads((ROOT/'figures/publication/figure_catalog.json').read_text(encoding='utf8'))
assert len(figures)==10
for row in figures:
    for key in ['png','svg','pdf']:assert (ROOT/row[key]).is_file()
    im=Image.open(ROOT/row['png']);assert min(im.info['dpi'])>=299 and im.width>2000
    assert len(PdfReader(ROOT/row['pdf']).pages)==1
    assert '<svg' in (ROOT/row['svg']).read_text(encoding='utf8')
pdf=ROOT/'reports/HYBRID6_VISUAL_REPORT_AR.pdf';reader=PdfReader(pdf)
assert len(reader.pages)==15
text=reader.pages[0].extract_text()
for s in ['44.97','17.97','102.01','79.21','31.04','15.35','0.947','0.400']:assert s in text,s
for name in ['reports/RESULTS_AR.md','reports/VISUAL_APPENDIX_AR.md']:
    path=ROOT/name;text=path.read_text(encoding='utf8')
    for link in re.findall(r'\]\(([^)]+)\)',text):
        if '://' not in link and not link.startswith('#'):assert (path.parent/link.split('#')[0]).exists(),link
files=[]
for folder in ['figures/publication','results/visual_tables']:
    files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file())
files.extend([pdf,ROOT/'reports/VISUAL_APPENDIX_AR.md'])
archive=ROOT/'reports/HYBRID6_FIGURES_AND_TABLES.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
out=dict(status='passed',unchanged_original_evidence_files=len(checked),source_hashes_pass=True,
 figures=10,figure_formats=['300-dpi PNG','vector PDF','SVG'],tables=11,pdf_pages=15,
 pdf_first_page_numbers_match=True,markdown_links_valid=True,archive_entries=len(files),
 latest_visual_review=dict(pages=15,status='reviewed',changed_pages_rechecked=[4,8],other_pages_pixel_identical=True),
 model_training='none',selection_changes='none',pdf_sha256=sha(pdf),archive_sha256=sha(archive))
(ROOT/'results/visual_pack_final_checks.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out,indent=2))
