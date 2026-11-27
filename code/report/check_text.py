"""Check that every registry number shown in report.html matches report/numbers.py.

Usage (from the project root):  .venv/bin/python -I report/check_text.py
Run `.venv/bin/python -I report/numbers.py` first: it confirms STORED still equals the data. This script then confirms the
report text equals STORED.

In report.html a registry number is written as <span data-n="ID">text</span> (any tag works). Forms:
  data-n="band.45.dating"       text must equal fmt(unit, v), e.g. "17.2%"; for unit "days" the " 天" may be omitted
  data-n="band.45.dating:kn"    text must equal "k/n", e.g. "235/1366"
  data-n="band.45.dating:ci"    text must equal "lo–hi", e.g. "15.3%–19.3%"
  data-n="n.notes:th"           integer printed with thousands separator, e.g. "10,423"
  data-n="del14.band.45:n"      the denominator n, e.g. "185"
Also lists digits in the visible text that are not inside a data-n span, so a reviewer can check them by eye
(dates, section numbers, external X/G numbers are expected there).
"""
import os, re, sys
from html.parser import HTMLParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import importlib.util
spec = importlib.util.spec_from_file_location("registry", f"{ROOT}/report/numbers.py")
reg = importlib.util.module_from_spec(spec); spec.loader.exec_module(reg)  # module level only builds R and STORED
UNIT = {id_: unit for id_, unit, *_ in reg.R}


def expect(key):
    id_, _, form = key.partition(":")
    if id_ not in reg.STORED: return None, f"unknown id {id_}"
    r, u = reg.STORED[id_], UNIT[id_]
    if form == "kn": return [f"{r['k']}/{r['n']}"], None
    if form == "ci": return [f"{reg.fmt(u, r['lo'])}–{reg.fmt(u, r['hi'])}"], None
    if form == "th": return [f"{int(round(r['v'])):,}"], None
    if form == "n": return [str(r["n"])], None
    s = reg.fmt(u, r["v"])
    return ([s, s.replace(" 天", "")] if u == "days" else [s, s.replace(" 元", "")] if u == "yuan" else [s]), None


class P(HTMLParser):
    def __init__(self):
        super().__init__(); self.stack, self.found, self.free, self.skip = [], [], [], 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag in ("style", "script"): self.skip += 1
        self.stack.append((tag, a.get("data-n"), []))

    def handle_endtag(self, tag):
        if tag in ("style", "script"): self.skip -= 1
        while self.stack:
            t, n, buf = self.stack.pop()
            if n: self.found.append((n, "".join(buf).strip()))
            if self.stack: self.stack[-1][2].extend(buf)
            if t == tag: break

    def handle_data(self, d):
        if self.skip: return
        if self.stack: self.stack[-1][2].append(d)
        if not any(n for _, n, _ in self.stack) and re.search(r"\d", d): self.free.append(d.strip())


if __name__ == "__main__":
    p = P(); p.feed(open(f"{ROOT}/report/report.html").read())
    bad = 0
    for key, text in p.found:
        ok, err = expect(key)
        if err or text not in ok:
            bad += 1; print(f"MISMATCH {key}: report says {text!r}, registry {err or ok[0]!r}")
    print(f"{len(p.found)} tagged numbers checked, {bad} mismatch(es); {len({k.partition(':')[0] for k, _ in p.found})} registry ids used")
    if "-v" in sys.argv:
        print("\nUntagged text with digits (check by eye):")
        for t in p.free: print("  ", t[:120])
    sys.exit(1 if bad else 0)
