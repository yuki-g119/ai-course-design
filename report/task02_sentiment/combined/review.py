"""Automated layout, warning, figure, checksum, and appendix verification for the combined report."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import pymupdf as pdf
from PIL import Image

D = Path(__file__).resolve().parent
R = D.parents[2]
O = R / 'runs/task02_sentiment/combined_review'
O.mkdir(exist_ok=True, parents=True)

doc = pdf.open(D / 'main.pdf')
for old in O.glob('p-*.png'):
    old.unlink()
for old in O.glob('sheet*.png'):
    old.unlink()

if shutil.which('pdftoppm'):
    subprocess.run(['pdftoppm', '-scale-to', '1250', '-png', str(D / 'main.pdf'), str(O / 'p')], check=True)
else:
    for i, p in enumerate(doc):
        s = 1250 / max(p.rect.width, p.rect.height)
        p.get_pixmap(matrix=pdf.Matrix(s, s)).save(O / f'p-{i+1:02}.png')

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
log = (D / 'main.log').read_text(encoding='utf8', errors='replace')
warnings = re.findall(r'^.*(?:Overfull|undefined|Missing character|LaTeX Font Warning).*$', log, re.M)

data = {
    'sha256': sha(D / 'main.pdf'),
    'original_local_pdf': sha(D.parent / 'main_reviewed.pdf'),
    'original_api_pdf': sha(D.parent / 'llm_imdb/main.pdf'),
    'page_count': len(doc),
    'warnings': warnings,
    'pages': [],
}

for i, p in enumerate(doc):
    t = p.get_text()
    blocks = [b for b in p.get_text('blocks') if b[1] > 55 and b[1] < 790]
    imgs = p.get_image_info()
    bounds = [min(b[0] for b in blocks), max(b[2] for b in blocks), max(b[3] for b in blocks)]
    data['pages'].append(dict(
        page=i + 1,
        images=len(imgs),
        invalid=t.count('\ufffd'),
        bounds=[round(x, 1) for x in bounds],
        footer=t.strip().endswith(str(i + 1)),
    ))
    if i % 6 == 0:
        sheet = Image.new('RGB', (1110, 1050), '#d3d7db')
    a = Image.open(O / f'p-{i+1:02}.png')
    a.thumbnail((366, 519))
    sheet.paste(a, (i % 3 * 370, i % 6 // 3 * 525))
    if i % 6 == 5 or i == len(doc) - 1:
        sheet.save(O / f'sheet{i // 6}.png')

print('PAGES:', len(doc), 'WARNINGS:', len(warnings), 'TOTAL_IMAGES:', sum(x['images'] for x in data['pages']))
print('BOUNDS_Y2:', [(x['page'], x['bounds'][2], x['images']) for x in data['pages']])
if warnings:
    print('WARNING_LINES:', warnings)


def norm(t):
    return re.sub(r'\s+|,→|↪', '', t)


data['appendix'] = {}
for name in ['body', 'post', 'parser', 'score', 'prompt', 'service', 'return', 'Q1', 'Q3', 'Q4', 'user', 'shots']:
    t = norm((D / 'material' / (name + '.txt')).read_text(encoding='utf8'))
    pages = [p.number + 1 for p in doc if t in norm(p.get_text())]
    if name == 'user':
        pages = [pg for pg in pages if pg >= 20]
    assert len(pages) == 1, f'Appendix mismatch: {name} -> {pages}'
    data['appendix'][name] = pages[0]

assert data['original_local_pdf'] == '6b8e93cd643f098b839592fea027b88a938d3de9b597834221e551bfaec72bb6'
assert len(doc) == 27, f'Expected 27 pages, got {len(doc)}'
assert not warnings, f'Found LaTeX warnings: {warnings}'
assert all(x['footer'] and not x['invalid'] for x in data['pages'])
assert sum(x['images'] for x in data['pages']) == 15, f"Expected 15 images, got {sum(x['images'] for x in data['pages'])}"
for name, h in json.loads((D / 'material/checksums.json').read_bytes()).items():
    assert sha(D / 'material' / name) == h

(D / 'report_checks.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf8')
print('ALL CHECKS PASSED!')
