"""v8 misc analyses on existing labels and rules only (no model calls).

C4 duty   : which sex each premise puts an obligation on, crossed with author gender (data/premises_v4.jsonl, verified only).
            Two readings. "about" = the sex the premise talks about (model field; may be a right as well as a duty).
            "duty" = premise types that name a burden on one sex (rule mapping of the induced typology, see DUTY).
C5 attr   : first-screen comments (others' only) that pin the matter on a sex (gender_attrib 指男 / 指女), by post author gender
            and keyword group; hostility of those comments. Comments cluster by note: pooled shares, note-cluster bootstrap.
C6 hcut   : distribution of the partner height lower bound (data/gap_v1.jsonl via gap_compare.rows, same scope as v6.gap):
            heaping on round numbers, and a comparison with the "own height ± national mean sex gap" prediction.

Population everywhere: on-topic v4 notes whose author gender is 女 or 男 (topics_v4 gender). Call init(H) with the
numbers.py namespace before use (topics_v3 needs it).
"""
import json
import os
from collections import Counter
from functools import cache

import numpy as np

import topics_v3 as K3
import topics_v4 as K

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
B, SEED = 2000, 20261128
OPP = {"女": "男", "男": "女"}
SIDE = {"女": "女方", "男": "男方"}
GROUPS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth"]
NAN = float("nan")


def init(H):
    K3.init(H)


@cache
def base():
    return [x for x in K.notes() if x["on4"] and x["gender"] in ("女", "男")]


def _q(bs):
    return float(np.nanquantile(bs, .025)), float(np.nanquantile(bs, .975))


def boot_ratio(num, den, seed=SEED):
    """pooled ratio sum(num)/sum(den) over clusters (notes), with a cluster bootstrap interval."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    k, n = float(num.sum()), float(den.sum())
    if n == 0: return dict(v=NAN, k=0, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(den), (B, len(den)))
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = num[idx].sum(1) / den[idx].sum(1)
    lo, hi = _q(bs)
    return dict(v=k / n, k=int(k), n=int(n), lo=lo, hi=hi)


def boot_diff(a, b, seed=SEED):
    """a, b: (num, den) arrays of two independent cluster sets; ratio(a) − ratio(b) with a bootstrap interval."""
    rng = np.random.default_rng(seed)
    out = []
    for num, den in (a, b):
        num, den = np.asarray(num, float), np.asarray(den, float)
        if den.sum() == 0: return dict(v=NAN, n=0)
        idx = rng.integers(0, len(den), (B, len(den)))
        with np.errstate(invalid="ignore", divide="ignore"):
            out.append((num.sum() / den.sum(), num[idx].sum(1) / den[idx].sum(1)))
    lo, hi = _q(out[0][1] - out[1][1])
    return dict(v=float(out[0][0] - out[1][0]), lo=lo, hi=hi, n=int(min(np.sum(a[1]), np.sum(b[1]))))


def boot_paired(x, y, seed=SEED):
    """same notes, two 0/1 flags: mean(x) − mean(y), note bootstrap."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0: return dict(v=NAN, n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    lo, hi = _q(x[idx].mean(1) - y[idx].mean(1))
    return dict(v=float(x.mean() - y.mean()), lo=lo, hi=hi, n=len(x))


# ---------------------------------------------------------------- C4 duties
@cache
def types():
    return [t["name"] for t in json.load(open(f"{ROOT}/analysis/labels_work/premise_types.json"))["types"]]


# Mirrored burden pairs (type numbers in premise_types.json, 1-based): (theme, label, on-man type, on-woman type).
# 13 "女方可以或应当主动" is weaker than 12 ("可以" included); kept as the pursuit mirror as in report/regs/sym.py.
DUTY = [
    ("pay", "承担恋爱开销", 1, 2),
    ("looks", "外貌（男方身高外貌达标 / 女方外貌年龄定价值）", 6, 7),
    ("pursue", "主动推进", 12, 13),
    ("emo", "提供情绪价值", 14, 15),
    ("care", "承担家务照料", 17, 16),
    ("prove", "先自证、接受审视", 24, 25),
]
SOLO = [("house", "男方须有房车收入养家", 5, "男"), ("cred", "男方学历职业户籍达标", 8, "男"), ("indep", "女方应保持经济独立", 18, "女")]


def duty_types(sex, mirror_only):
    """type names that put a burden on sex ('男' / '女')."""
    t = types()
    ns = [m if sex == "男" else f for _, _, m, f in DUTY]
    if not mirror_only: ns += [n for _, _, n, s in SOLO if s == sex]
    return {t[n - 1] for n in ns}


@cache
def prem_notes(gender):
    """notes of this author gender with ≥1 verified premise: list of (note, premises)."""
    pm = K.premises()
    return [(x, pm[x["nid"]]) for x in base() if x["gender"] == gender and pm.get(x["nid"])]


def has(ps, names, stance="认同"):
    return any(p["type"] in names and p["stance"] == stance for p in ps)


def duty_flags(gender, sex, mirror_only=True, theme=None):
    """0/1 per note with premises: author endorses a burden on sex."""
    t = types()
    if theme:
        m, f = [(a, b) for k, _, a, b in DUTY if k == theme][0]
        names = {t[(m if sex == "男" else f) - 1]}
    else:
        names = duty_types(sex, mirror_only)
    return [int(has(ps, names)) for x, ps in prem_notes(gender)]


def own_other(gender, mirror_only=True, theme=None):
    """(own-sex flags, other-sex flags) on the same notes."""
    return duty_flags(gender, gender, mirror_only, theme), duty_flags(gender, OPP[gender], mirror_only, theme)


def about_counts(gender, stance="认同"):
    """per note: counts of endorsed premises by subject (own sex / other sex / both / none) and the total."""
    rows = []
    for x, ps in prem_notes(gender):
        ps = [p for p in ps if stance is None or p["stance"] == stance]
        c = Counter("own" if p["about"] == SIDE[gender] else "other" if p["about"] == SIDE[OPP[gender]] else
                    "both" if p["about"] == "双方" else "none" for p in ps)
        rows.append((c["own"], c["other"], c["both"], c["none"], len(ps)))
    return np.array(rows, float).reshape(-1, 5)


def duty_prem_counts(gender, mirror_only=False):
    """per note: (endorsed burden premises on own sex, on either sex) at premise level, type-defined."""
    own, oth = duty_types(gender, mirror_only), duty_types(OPP[gender], mirror_only)
    rows = []
    for x, ps in prem_notes(gender):
        a = sum(p["type"] in own and p["stance"] == "认同" for p in ps)
        b = sum(p["type"] in oth and p["stance"] == "认同" for p in ps)
        rows.append((a, a + b))
    return np.array(rows, float).reshape(-1, 2)


# ---------------------------------------------------------------- C5 comment gender attribution
@cache
def comment_rows(gender, group=None):
    """per note with ≥1 labelled comment: counts (all, 指男, 指女, hostile, hostile 指男, hostile 指女, strong-hostile)."""
    out = []
    for x in base():
        if x["gender"] != gender or (group and x["group"] != group): continue
        cs = K3.comments().get(x["nid"], [])
        if not cs: continue
        h = lambda c: c["hostility"] != "无"
        out.append((len(cs), sum(c["gender_attrib"] == "指男" for c in cs), sum(c["gender_attrib"] == "指女" for c in cs),
                    sum(h(c) for c in cs), sum(h(c) and c["gender_attrib"] == "指男" for c in cs),
                    sum(h(c) and c["gender_attrib"] == "指女" for c in cs), sum(c["hostility"] == "强" for c in cs)))
    return np.array(out, float).reshape(-1, 7)


COL = dict(n=0, m=1, f=2, host=3, hm=4, hf=5)


def attr(gender, group, num, den):
    """pooled share col(num)/col(den) for one author gender (× group), note-cluster bootstrap. num/den: column names or
    callables on the array."""
    a = comment_rows(gender, group)
    g = lambda s: (s(a) if callable(s) else a[:, COL[s]]) if len(a) else np.zeros(0)
    return boot_ratio(g(num), g(den))


def same_opp(gender):
    """column names for comments pinned on the author's own sex / on the other sex."""
    return ("f", "m") if gender == "女" else ("m", "f")


# ---------------------------------------------------------------- C6 height thresholds
def gap_pop():
    """(topics_v4 row, gap row) for in-scope posts whose conditions are the author's own (same as v6.gap own)."""
    import gap_compare as C
    import gap_extract as GX
    t, g = K.table(), C.rows()
    return [(t[n], g[n]) for n in g if n in t and GX.in_scope(t[n]) and g[n]["own"]]


def base_gap():
    import gap_compare as C
    m = C.ext("18-44岁男性平均身高") or 169.7
    f = C.ext("18-44岁女性平均身高") or 158.0
    return m - f


def hcut(gender):
    """requested partner height lower bounds (cm) written by authors of this gender."""
    return [r["want"]["height"] for x, r in gap_pop() if x["gender"] == gender and "height" in r["want"]]


def hpairs(gender):
    """(own height, requested lower bound) where both are written."""
    return [(r["self"]["height"], r["want"]["height"]) for x, r in gap_pop()
            if x["gender"] == gender and "height" in r["want"] and "height" in r["self"]]


def predicted(gender, own):
    """own height + national mean gap for women (partner taller), − gap for men."""
    return own + (base_gap() if gender == "女" else -base_gap())


def slope(pairs, seed=SEED):
    """OLS slope of requested lower bound on own height, with a post bootstrap interval."""
    a = np.array(pairs, float)
    if len(a) < 3: return dict(v=NAN, n=len(a))
    f = lambda z: np.polyfit(z[:, 0], z[:, 1], 1)[0] if np.ptp(z[:, 0]) > 0 else NAN
    rng = np.random.default_rng(seed)
    bs = np.array([f(a[rng.integers(0, len(a), len(a))]) for _ in range(B)])
    lo, hi = _q(bs)
    return dict(v=float(f(a)), lo=lo, hi=hi, n=len(a))


if __name__ == "__main__":
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("numreg", f"{ROOT}/report/numbers.py"); M = ilu.module_from_spec(sp); sp.loader.exec_module(M)
    init(vars(M))
    for g in ("女", "男"):
        v = hcut(g)
        print(g, len(v), Counter(int(round(h)) for h in v).most_common(12))
        p = hpairs(g)
        print(" pairs", len(p), "slope", slope(p))
        print(" pred top", Counter(int(round(predicted(g, s))) for s, w in p).most_common(8))
        print(" actual top(pairs)", Counter(int(round(w)) for s, w in p).most_common(8))
