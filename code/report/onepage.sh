#!/bin/zsh
# Build the one-page explainer: src/onepage.tpl.html -> onepage.html -> xhs-audit-onepage.pdf + .png.
# Numbers are filled by assemble.fill() (imported, not copied). Fails if the PDF is not exactly one page or any text is under 7pt.
# Usage: report/onepage.sh [dpi]   (PNG resolution, default 220)
set -e
cd "$(dirname "$0")"; R=$PWD
PY="$R/../.venv/bin/python"
"$PY" -I - "$R" <<'EOF'
import importlib.util, re, sys
R = sys.argv[1]
spec = importlib.util.spec_from_file_location("assemble", f"{R}/assemble.py")
a = importlib.util.module_from_spec(spec); spec.loader.exec_module(a)
t = open(f"{R}/src/onepage.tpl.html").read()
shell_css = re.search(r"<style>.*?</style>", open(f"{R}/src/shell.html").read(), re.S).group(0)  # same tokens and chips as the long report
t = t.replace("<!--SHELL_CSS-->", shell_css).replace("<!--V2_CSS-->", open(f"{R}/src/v2_styles.tpl.html").read())
out = a.fill(t)
open(f"{R}/onepage.html", "w").write(out)
print(f"wrote {R}/onepage.html ({len(re.findall('data-n=', out))} registry numbers)")
EOF
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless --disable-gpu --no-pdf-header-footer \
  --allow-file-access-from-files --virtual-time-budget=5000 --print-to-pdf="$R/xhs-audit-onepage.pdf" "file://$R/onepage.html" 2>/dev/null
"$PY" -I - "$R/xhs-audit-onepage.pdf" "$R/xhs-audit-onepage.png" "${1:-220}" <<'EOF'
import sys, pymupdf
d = pymupdf.open(sys.argv[1])
sizes = [s["size"] for b in d[0].get_text("dict")["blocks"] for l in b.get("lines", []) for s in l["spans"] if s["text"].strip()]
d[0].get_pixmap(dpi=int(sys.argv[3])).save(sys.argv[2])
print(f"{sys.argv[1]}: {d.page_count} page(s), smallest text {min(sizes):.2f}pt; png {sys.argv[2]}")
if d.page_count != 1: sys.exit("FAIL: not exactly one page")
if min(sizes) < 6.95: sys.exit("FAIL: text smaller than 7pt")
EOF
