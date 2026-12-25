from pathlib import Path
import re
import sys
import unicodedata

import pymupdf
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
pdf = pymupdf.open(root / "main.pdf")
pages = []
raw_pages = []
images = 0
for page in pdf:
    text = page.get_text()
    assert text.strip(), f"Empty page {page.number + 1}"
    assert not any(s in text for s in ("<details>", "</details>", r"top\_p", "[待填入", "\ufffd")), page.number + 1
    blocks = page.get_text("dict")["blocks"]
    lines = text.strip().splitlines()
    for b in blocks:
        if b["type"] == 1:
            images += 1
        x0,y0,x1,y1 = b["bbox"]
        assert x0 >= 56 and x1 <= page.rect.width - 53, (page.number+1, b["bbox"])
        assert y0 >= 20 and y1 <= page.rect.height - 18, (page.number+1, b["bbox"])
    body = [s for s in lines if s not in ("人工智能课程设计", "提示词工程与智能体开发", str(page.number+1))]
    pages.append(f"{page.number+1:02d} | {body[0]} | {body[-1]}")
    raw_pages.append("\n".join(body))
evidence = (root / "environment_screenshot.tex").read_text(encoding="utf-8")
evidence += (root / "screenshots.tex").read_text(encoding="utf-8")
expected_screenshots = evidence.count(".png}")
assert images == 4 + expected_screenshots, images
for page in pdf:
    text = page.get_text()
    if "截图 2" in text or "截图\u30002" in text:
        assert "(a) TP-1.0" in text and "(b) TP-1.1" in text
        assert len(page.get_images()) >= 2
    if "千问网页版实测界面" in text:
        assert page.number + 1 < next(p for _,label,p in pdf.get_toc() if label.startswith("实践二"))
log = (root / "main.log").read_text(encoding="utf-8",errors="replace")
for problem in ("Overfull \\hbox", "Overfull \\vbox", "Missing character:", "undefined references"):
    if problem in log:
        print("\n".join(x for x in log.splitlines() if problem in x))
        sys.exit(1)

def normalize(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", value).replace("\ufe0f", "").replace("\u2219", "\u00b7"))

fulltext = normalize("\n".join(raw_pages))
for name in ("1310", "1230", "1590", "2430", "2392", "3012", "top_p"):
    assert name in fulltext, name
cursor = fulltext.index("原始实测环境与模型输出存档", fulltext.index("本地网页截图"))
for f in sorted(root.glob("archive/record_*.txt")):
    expected = normalize(f.read_text(encoding="utf-8"))
    index = fulltext.find(expected, cursor)
    if index < 0:
        start = fulltext.find(expected[:20],cursor)
        if start < 0:
            raise RuntimeError(f"{f.name}: missing start {expected[:20]!r}")
        sample = fulltext[start:start+len(expected)]
        k = next((i for i,(a,b) in enumerate(zip(expected,sample)) if a != b),len(sample))
        raise RuntimeError(f"{f.name}: char {k}, expected {expected[max(k-8,0):k+30]!r}, got {sample[max(k-8,0):k+30]!r}")
    cursor = index + len(expected)

archives = sorted(root.glob("archive/record_*.txt"))
assert len(archives) == 15
if pdf.embfile_count() == 0:
    for item in archives:
        pdf.embfile_add(item.name, item.read_bytes(), filename=item.name)
    pdf.saveIncr()
for item in archives:
    assert pdf.embfile_get(item.name) == item.read_bytes()

preview = root.parent.parent / "tmp" / "prompt_pdf_review"
preview.mkdir(parents=True,exist_ok=True)
for start in range(0,len(pdf),12):
    pages_on_sheet = min(12,len(pdf)-start)
    sheet=Image.new("RGB",(1050,((pages_on_sheet+3)//4)*375),"#dce5eb")
    draw=ImageDraw.Draw(sheet)
    for index in range(pages_on_sheet):
        p=pdf[start+index]
        pix=p.get_pixmap(matrix=pymupdf.Matrix(.40,.40),alpha=False)
        thumb=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
        x,y=15+260*(index%4),13+375*(index//4)
        sheet.paste(thumb,(x,y))
        draw.text((x,y+342),f"Page {start+index+1}",fill="#243948")
    sheet.save(preview/f"pages_{start+1:02d}.png")

(root/"PAGE_REVIEW.md").write_text(
    "# 逐页自检\n\n" + f"共 {len(pdf)} 页。所有页面均执行文字边界核验，核对 {images} 张图及截图、15 段全文存档。"
    "无过宽或过高盒子、缺字警告、残留 HTML 折叠标签或占位。\n\n"
    "| 页 | 起始内容 | 结束内容 |\n| --- | --- | --- |\n"
    + "\n".join("| "+s.replace("\\",r"&#92;")+" |" for s in pages) + "\n",
    encoding="utf-8")
print(f"{len(pdf)} pages; {images} images; 15 verbatim archives verified.")
