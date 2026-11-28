#!/bin/zsh
# Render report.html to PDF, then page PNGs + a contact sheet for review.
# Usage: report/build.sh [version] [html] [outdir]   -> <outdir>/xhs-audit-<version>.pdf, pages in <outdir>/pages/ (defaults: report.html, report/)
H=${2:+${2:a}}; O=${3:+${3:a}}  # absolute before cd
cd "$(dirname "$0")"; R=$PWD
v=${1:-v0.1}
html=${H:-$PWD/report.html}; out=${O:-$PWD}; mkdir -p "$out"; cd "$out"
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
  --allow-file-access-from-files --virtual-time-budget=5000 --generate-pdf-document-outline --print-to-pdf="xhs-audit-$v.pdf" "file://$html" 2>/dev/null
"$R/../.venv/bin/python" -I - "xhs-audit-$v.pdf" <<'EOF'
import sys, math, os, pymupdf
from PIL import Image
d = pymupdf.open(sys.argv[1]); os.makedirs("pages", exist_ok=True)
import re
toc, ch, seen = [], 0, False  # tidy Chrome's heading outline: drop the cover title, number chapters, space after section numbers
for lv, title, pg in d.get_toc():
    title = title.strip().rstrip(".")
    if lv == 1 and pg == 1: continue
    if lv == 1:
        seen, ch = True, ch + 1
        title = ("附加章" if title.startswith("起号指南") else f"{ch:02d}") + "　" + title
    elif not seen: lv = 1  # 摘要 and 核心发现 sit before the first chapter
    else: title = re.sub(r"^(\d+\.\d+|附 ?\d+|[A-Z](?:\.\d+)?)(?=\S)", r"\1 ", title)
    toc.append([lv, title, pg])
d.set_toc(toc); d.saveIncr()
for f in os.listdir("pages"): os.remove(f"pages/{f}")
ims = []
for i, p in enumerate(d):
    p.get_pixmap(dpi=110).save(f"pages/p{i+1:02d}.png"); ims.append(Image.open(f"pages/p{i+1:02d}.png"))
w, h = ims[0].size; cols = 6; s = 0.4
sheet = Image.new("RGB", (int(w*s)*cols, int(h*s)*math.ceil(len(ims)/cols)), "#888")
for i, im in enumerate(ims): sheet.paste(im.resize((int(w*s), int(h*s))), ((i % cols)*int(w*s), (i//cols)*int(h*s)))
sheet.save("pages/sheet.png"); print(sys.argv[1], d.page_count, "pages")
EOF
