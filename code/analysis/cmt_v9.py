"""v9 comment-section checks, rules on existing labels only (no model calls).

E6 "doubt": posts whose author states a high own condition (income above the city private-unit average wage, master's
or above, owns a home, height clearly above the same-sex adult mean) vs posts that do not; share of first-screen
comments labelled 质疑真假 (labels_v3_comments act). Women and men authors separately. Population = gap_compare own
scope (本人择偶 / 代他人征婚) inside gap_extract.in_scope, author gender known.

E9 "likew": first-screen top-level comments by stance (站作者 / 站对方 / 不站队, 各打五十 folded into 不站队), the stance's
share of the likes vs its share of the comments, per note then averaged over notes. Population = on-topic notes, author
gender known. The first screen is already sorted by heat, so these are shares among the comments that made it there.

Comments cluster in notes: every rate is a note-level mean and every interval a note-cluster bootstrap.
"""
import re
from functools import cache

import numpy as np

import gap_compare as C
import gap_extract as GX
import topics_v3 as K3
import topics_v4 as K

B, SEED = 2000, 20261128
GEN = {"f": "女", "m": "男"}
SOLICIT = ("应征楼主", "借楼广播自荐", "引流")
FAKE = "质疑真假"
H_MARGIN = 5.0  # cm above the same-sex 18-44 national mean counts as "clearly taller"
BASE_H = {"男": C.ext("18-44岁男性平均身高") or 169.7, "女": C.ext("18-44岁女性平均身高") or 158.0}
FIELDS = ("inc", "edu", "house", "height")
STANCE = {"站作者": "sa", "站对方": "so", "不站队": "ns", "各打五十": "ns"}

_H = {}


def init(H):
    _H.update(H)
    K3.init(H)


def parse_likes(v):
    """'123' -> 123, '1.4万' -> 14000, anything else -> 0."""
    s = str(v or "0").strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(万?)", s)
    if not m: return 0
    return int(round(float(m.group(1)) * (1e4 if m.group(2) else 1)))


@cache
def likes():
    """commentId -> (likes, is_top_level), from the first error-free notes.jsonl rows the labels were made from."""
    out = {}
    for r in _H["notes_first"]().values():
        for c in r.get("comments") or []:
            out[c["id"]] = (parse_likes(c.get("likes")), True)
            for z in c.get("subs") or []: out[z["id"]] = (parse_likes(z.get("likes")), False)
    return out


# ---------------------------------------------------------------- bootstrap helpers
def _bm(v, rng):
    return v[rng.integers(0, len(v), (B, len(v)))].mean(1)


def ci(pt, bs, n):
    return dict(v=float(pt), n=int(n), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))


def rate(v, rng):
    v = np.asarray(v, float)
    if len(v) == 0: return dict(v=float("nan"), n=0)
    return ci(v.mean(), _bm(v, rng), len(v))


def diff(a, b, rng):
    """mean(a) - mean(b), independent note sets."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0: return dict(v=float("nan"), n=len(a) + len(b))
    return ci(a.mean() - b.mean(), _bm(a, rng) - _bm(b, rng), len(a) + len(b))


def strat(a, ga, b, gb, rng, wref=None):
    """mean(a) - mean(b) inside each category, averaged with weights = the category's share of wref (default: a)."""
    ga, gb = np.asarray(ga), np.asarray(gb)
    a, b = np.asarray(a, float), np.asarray(b, float)
    wref = ga if wref is None else np.asarray(wref)
    gs = [g for g in sorted(set(ga)) if (gb == g).any()]
    if not gs: return dict(v=float("nan"), n=0)
    w = np.array([(wref == g).sum() for g in gs], float); w /= w.sum()
    pt = sum(wi * (a[ga == g].mean() - b[gb == g].mean()) for wi, g in zip(w, gs))
    bs = sum(wi * (_bm(a[ga == g], rng) - _bm(b[gb == g], rng)) for wi, g in zip(w, gs))
    return ci(pt, bs, sum((ga == g).sum() + (gb == g).sum() for g in gs))


# ---------------------------------------------------------------- E6: stated high conditions vs doubt comments
def flags(x, r):
    """field -> True (high) / False (written, not high); absent when the author did not write it."""
    s, out = r["self"], {}
    if "income" in s:
        b = C.place_bench(r["place"]) if r["place"] else None
        line = b["priv"] if b and "priv" in b else C.ext(C.M_PRIV)
        out["inc"] = s["income"] * 1e4 > line
    if "edu" in s: out["edu"] = s["edu"] >= 4
    if "house" in s: out["house"] = s["house"] == 1
    if "height" in s: out["height"] = s["height"] >= BASE_H[x["gender"]] + H_MARGIN
    return out


def inc_line_src(r):
    b = C.place_bench(r["place"]) if r["place"] else None
    return "city" if b and "priv" in b else "national"


@cache
def doubt_pop():
    """[(v4 row, gap row, flags, labelled comments)] for own-scope posts with known author gender and >=1 labelled comment."""
    t, g, cm = K.table(), C.rows(), K3.comments()
    out = []
    for n, r in g.items():
        x = t.get(n)
        if not x or not GX.in_scope(x) or not r["own"] or x["gender"] not in ("女", "男"): continue
        cs = cm.get(n, [])
        if cs: out.append((x, r, flags(x, r), cs))
    return out


def doubt_val(cs, solicit=True):
    cs = cs if solicit else [c for c in cs if c["act"] not in SOLICIT]
    if not cs: return None
    return sum(c["act"] == FAKE for c in cs) / len(cs)


def split(gk, key):
    """(high, compare) lists of pop rows for one author gender. key: any / any2 / one of FIELDS.
    any: any field high vs no field high (incl. nothing written). any2: compare = wrote >=1 field, none high.
    field: that field high vs everyone else in the population."""
    xs = [p for p in doubt_pop() if p[0]["gender"] == GEN[gk]]
    if key in ("any", "any2"):
        hi = [p for p in xs if any(p[2].values())]
        lo = [p for p in xs if not any(p[2].values()) and (key == "any" or p[2])]
    else:
        hi = [p for p in xs if p[2].get(key)]
        lo = [p for p in xs if not p[2].get(key)]
    return hi, lo


def _vals(ps, solicit=True, drop_agency=False):
    v, gr = [], []
    for x, r, f, cs in ps:
        if drop_agency and x["tier"] in ("强", "中"): continue
        a = doubt_val(cs, solicit)
        if a is None: continue
        v.append(a); gr.append(x["group"])
    return np.array(v, float), np.array(gr)


@cache
def doubt(key):
    rng = np.random.default_rng(SEED)
    res = {}
    d = {}
    for gk in ("f", "m"):
        hi, lo = split(gk, key)
        res[f"nhi.{gk}"], res[f"nlo.{gk}"] = len(hi), len(lo)
        vh, gh = _vals(hi); vl, gl = _vals(lo)
        res[f"hi.{gk}"], res[f"lo.{gk}"] = rate(vh, rng), rate(vl, rng)
        res[f"d.{gk}"] = diff(vh, vl, rng)
        res[f"ds.{gk}"] = strat(vh, gh, vl, gl, rng)
        xh = _vals(hi, solicit=False)[0]; xl = _vals(lo, solicit=False)[0]
        res[f"xhi.{gk}"], res[f"xlo.{gk}"] = rate(xh, rng), rate(xl, rng)
        res[f"dx.{gk}"] = diff(xh, xl, rng)
        res[f"da.{gk}"] = diff(_vals(hi, drop_agency=True)[0], _vals(lo, drop_agency=True)[0], rng)
        d[gk] = (vh, vl)
    (fh, fl), (mh, ml) = d["f"], d["m"]
    if min(map(len, (fh, fl, mh, ml))) == 0:
        res["did"] = dict(v=float("nan"), n=0)
    else:
        bs = (_bm(mh, rng) - _bm(ml, rng)) - (_bm(fh, rng) - _bm(fl, rng))
        res["did"] = ci((mh.mean() - ml.mean()) - (fh.mean() - fl.mean()), bs, sum(map(len, (fh, fl, mh, ml))))
    return res


@cache
def doubt_all():
    """baseline over the whole population: doubt rate by author gender, M - F raw and category-stratified."""
    rng = np.random.default_rng(SEED)
    vf, gf = _vals([p for p in doubt_pop() if p[0]["gender"] == "女"])
    vm, gm = _vals([p for p in doubt_pop() if p[0]["gender"] == "男"])
    xf = _vals([p for p in doubt_pop() if p[0]["gender"] == "女"], solicit=False)[0]
    xm = _vals([p for p in doubt_pop() if p[0]["gender"] == "男"], solicit=False)[0]
    return {"f": rate(vf, rng), "m": rate(vm, rng), "d": diff(vm, vf, rng), "ds": strat(vm, gm, vf, gf, rng),
            "xf": rate(xf, rng), "xm": rate(xm, rng), "c.f": sum(len(p[3]) for p in doubt_pop() if p[0]["gender"] == "女"),
            "c.m": sum(len(p[3]) for p in doubt_pop() if p[0]["gender"] == "男")}


# ---------------------------------------------------------------- E9: whose comments the likes go to
@cache
def like_notes(solicit=True):
    """[(v4 row, {stance key: (likes, count)}, total likes, total count)] for on-topic notes with known author gender,
    >=2 labelled top-level comments and >=1 like among them."""
    lk, cm = likes(), K3.comments()
    out = []
    for x in K.notes():
        if not x["on4"] or x["gender"] not in ("女", "男"): continue
        cs = [c for c in cm.get(x["nid"], []) if lk.get(c["commentId"], (0, False))[1]]
        if not solicit: cs = [c for c in cs if c["act"] not in SOLICIT]
        if len(cs) < 2: continue
        agg = {"sa": [0, 0], "so": [0, 0], "ns": [0, 0]}
        for c in cs:
            a = agg[STANCE[c["stance"]]]
            a[0] += lk[c["commentId"]][0]; a[1] += 1
        tl = sum(a[0] for a in agg.values())
        if tl == 0: continue
        out.append((x, {k: tuple(v) for k, v in agg.items()}, tl, len(cs)))
    return out


@cache
def likew(group, solicit=True):
    """group: 'all' or a keyword category. Per stance and author gender: note-mean like share, count share, gap
    (paired per note), pooled shares; gender gap differences M - F, raw and category-stratified (all only)."""
    rng = np.random.default_rng(SEED)
    ns = [p for p in like_notes(solicit) if group == "all" or p[0]["group"] == group]
    res = {}
    for gk in ("f", "m"):
        xs = [p for p in ns if p[0]["gender"] == GEN[gk]]
        res[f"n.{gk}"] = len(xs)
        res[f"c.{gk}"] = sum(p[3] for p in xs)
        res[f"l.{gk}"] = sum(p[2] for p in xs)
        for s in ("sa", "so", "ns"):
            ls = np.array([p[1][s][0] / p[2] for p in xs], float)
            cs = np.array([p[1][s][1] / p[3] for p in xs], float)
            res[f"{s}.like.{gk}"], res[f"{s}.cnt.{gk}"] = rate(ls, rng), rate(cs, rng)
            res[f"{s}.gap.{gk}"] = rate(ls - cs, rng)
            res[f"_{s}.{gk}"] = (ls - cs, np.array([p[0]["group"] for p in xs]))
            if xs:
                L = np.array([p[1][s][0] for p in xs], float); Lt = np.array([p[2] for p in xs], float)
                Cn = np.array([p[1][s][1] for p in xs], float); Ct = np.array([p[3] for p in xs], float)
                idx = rng.integers(0, len(xs), (B, len(xs)))
                res[f"{s}.pool.like.{gk}"] = ci(L.sum() / Lt.sum(), L[idx].sum(1) / Lt[idx].sum(1), len(xs))
                res[f"{s}.pool.cnt.{gk}"] = ci(Cn.sum() / Ct.sum(), Cn[idx].sum(1) / Ct[idx].sum(1), len(xs))
            else:
                for k in ("pool.like", "pool.cnt"): res[f"{s}.{k}.{gk}"] = dict(v=float("nan"), n=0)
    for s in ("sa", "so", "ns"):
        (gf, grf), (gm, grm) = res.pop(f"_{s}.f"), res.pop(f"_{s}.m")
        res[f"{s}.gap.d"] = diff(gm, gf, rng)
        if group == "all": res[f"{s}.gap.ds"] = strat(gm, grm, gf, grf, rng)
    return res
