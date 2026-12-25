"""Render every page with local Poppler; make review pairs and record hashes."""
import hashlib
import json
import subprocess
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"report/task03_detection"
POPPLER=Path("C:/Users/lenovo/.codex/cache/task05-poppler/Library/bin/pdftoppm.exe")

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    out=REPORT/"rendered"
    out.mkdir(parents=True,exist_ok=True)
    pdf=REPORT/"main.pdf"
    doc=pymupdf.open(pdf)
    if POPPLER.exists():
        subprocess.run([str(POPPLER),"-r","100","-png",str(pdf),str(out/"page")],check=True)
        engine="Poppler pdftoppm, 100 dpi"
    else:
        for i,page in enumerate(doc,1):
            page.get_pixmap(matrix=pymupdf.Matrix(100/72,100/72),alpha=False).save(out/f"page-{i:02d}.png")
        engine="PyMuPDF, 100 dpi"
    font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",18)
    for i in range(1,len(doc)+1,2):
        paths=[out/f"page-{j:02d}.png" for j in range(i,min(i+2,len(doc)+1))]
        images=[Image.open(p).convert("RGB") for p in paths]
        canvas=Image.new("RGB",(sum(im.width for im in images)+20*(len(images)+1),max(im.height for im in images)+50),"#dce0e4")
        draw=ImageDraw.Draw(canvas)
        x=20
        for j,im in enumerate(images):
            draw.text((x,8),f"PAGE {i+j}",fill="black",font=font)
            canvas.paste(im,(x,35));x+=im.width+20
        canvas.save(out/f"review_{i:02d}.png")
    doc[0].get_pixmap(matrix=pymupdf.Matrix(1.3,1.3),alpha=False).save(out/"title_mupdf.png")
    manifest=dict(pdf_sha256=sha(pdf),pages=len(doc),engine=engine,
                  page_png_sha256={f"rendered/page-{i:02d}.png":sha(out/f"page-{i:02d}.png") for i in range(1,len(doc)+1)})
    (REPORT/"render_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"Rendered {len(doc)} pages; review pairs and source PDF hash saved.")

if __name__=="__main__":
    main()

