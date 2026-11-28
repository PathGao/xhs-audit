"""Build report/report.html from the templates in report/src/, filling every number from report/numbers.py (STORED).

Usage (from the project root):
  .venv/bin/python -I report/numbers.py          # confirm STORED still equals the data (after the data changes: --freeze)
  .venv/bin/python -I report/assemble.py         # write report/report.html
  .venv/bin/python -I report/check_text.py       # confirm every tagged number in report.html equals the registry
  report/build.sh v0.6                           # PDF + page PNGs

Templates: src/shell.html (CSS, <!--BODY--> slot), src/body.tpl.html, src/conclusions.tpl.html, src/p45_verbatim.html
(section 4.5, copied word for word from v0.5; never edited). Tokens:
  ⟦id⟧ ⟦id:kn⟧ ⟦id:ci⟧ ⟦id:th⟧ ⟦id:n⟧   a registry value as <span data-n=...>  (see check_text.py for the forms)
  ⟦id|big⟧                            the value with the % sign or unit set smaller, for big-number cards
  ⟦BARS:prefix:g1,g2,...:max⟧         CSS bar chart of prefix.<g> shares with 95% CI, axis 0..max %
  ⟦BANDS⟧                             stacked 0–1 / 2–3 / 4–5 score bands per group
  ⟦CONCLUSIONS⟧ ⟦P45⟧                 the two included files
"""
import importlib.util, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = f"{ROOT}/report/src"
spec = importlib.util.spec_from_file_location("registry", f"{ROOT}/report/numbers.py")
reg = importlib.util.module_from_spec(spec); spec.loader.exec_module(reg)
UNIT = {i: u for i, u, *_ in reg.R}
ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富",
      "consume": "消费", "control": "对照", "01": "0–1 分", "23": "2–3 分", "45": "4–5 分"}


def val(key):
    id_, _, form = key.partition(":")
    r, u = reg.STORED[id_], UNIT[id_]
    if form == "kn": return f"{r['k']}/{r['n']}"
    if form == "ci": return f"{reg.fmt(u, r['lo'])}–{reg.fmt(u, r['hi'])}"
    if form == "th": return f"{int(round(r['v'])):,}"
    if form == "n": return str(r["n"])
    if form == "raw": return f"{r['v']:.6g}"  # bare number for widths/positions in hand-built charts; not wrapped in a span
    return reg.fmt(u, r["v"])


def span(key, text=None):
    return f'<span class="n" data-n="{key}">{val(key) if text is None else text}</span>'


def big(id_):
    s = val(id_)
    m = re.match(r"^([\d.,]+)\s*(.*)$", s)
    return f'<span data-n="{id_}">{m.group(1)}<small>{m.group(2)}</small></span>' if m and m.group(2) else span(id_)


def bars(prefix, groups, vmax):
    rows = []
    for g in groups:
        id_ = f"{prefix}.{g}"; r = reg.STORED[id_]
        w = lambda x: f"{min(x * 100 / vmax, 1) * 100:.2f}%"
        ctl = " ctl" if g == "control" else ""
        rows.append(f'<div class="lab">{ZH[g]}</div><div class="track{ctl}"><div class="fill{ctl}" style="width:{w(r["v"])}"></div>'
                    f'<div class="ci" style="left:{w(r["lo"])};width:calc({w(r["hi"])} - {w(r["lo"])})"></div></div>'
                    f'<div class="val">{span(id_)}<small>{span(id_ + ":kn")}</small></div>')
    return '<div class="bars">' + "".join(rows) + "</div>"


def bands():
    order = ["dating", "threshold", "conflict", "buddy", "relation", "wealth", "control"]
    rows = []
    for g in order:
        segs = ""
        for b in ("01", "23", "45"):
            id_ = f"band.{b}.{g}"; v = reg.STORED[id_]["v"]
            segs += f'<div class="seg s{b}" style="width:{v * 100:.2f}%">{span(id_) if v >= .06 else ""}</div>'
        rows.append(f'<div class="lab">{ZH[g]}</div><div class="stack{" ctl" if g == "control" else ""}">{segs}</div>'
                    f'<div class="val">4–5 分 {span(f"band.45.{g}")}</div>')
    return '<div class="bands">' + "".join(rows) + "</div>"


def fill(t):
    t = t.replace("⟦CONCLUSIONS⟧", open(f"{SRC}/conclusions.tpl.html").read()).replace("⟦P45⟧", open(f"{SRC}/p45_verbatim.html").read().strip())
    t = t.replace("⟦BANDS⟧", bands())
    t = re.sub(r"⟦BARS:([^:]+):([^:]+):([\d.]+)⟧", lambda m: bars(m.group(1), m.group(2).split(","), float(m.group(3))), t)
    t = re.sub(r"⟦([^⟧|:]+):raw⟧", lambda m: val(m.group(1) + ":raw"), t)
    t = re.sub(r"⟦([^⟧|]+)\|big⟧", lambda m: big(m.group(1)), t)
    t = re.sub(r"⟦([^⟧]+)⟧", lambda m: span(m.group(1)), t)
    assert "⟦" not in t
    # anchors for the cover table of contents: the opener number names the chapter (附 -> appx)
    t = re.sub(r'<div class="opener"><div class="big">(\w+)</div>',
               lambda m: f'<div class="opener" id="part-{"appx" if m.group(1) == "附" else m.group(1)}"><div class="big">{m.group(1)}</div>', t)
    return t


if __name__ == "__main__":
    import sys
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else None  # preview one chapter file only
    dest = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else f"{ROOT}/report/report.html"
    raw = f"⟦INCLUDE {part}⟧" if part else open(f"{SRC}/body.tpl.html").read()
    raw = re.sub(r"⟦INCLUDE ([\w.]+)⟧", lambda m: open(f"{SRC}/{m.group(1)}").read(), raw)  # per-chapter files so several editors never share one file
    body = fill(raw)
    out = open(f"{SRC}/shell.html").read().replace("<!--BODY-->", body)
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    open(dest, "w").write(out.replace('src="../', f'src="{ROOT}/') if part or "--out" in sys.argv else out)
    print(f"wrote {dest} ({len(re.findall('data-n=', out))} registry numbers)")
