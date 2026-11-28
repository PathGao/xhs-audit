"""v9 misc analyses on existing labels and rules only (no model calls).

E8  cohort : relationship script (same-direction defaults) and author claims by the author's own birth cohort.
             Birth year from data/gap_v1.jsonl (self.age; quote must be verbatim, same check as gap_compare). Only scope
             本人择偶 (the conditions are the author's own; 代他人征婚 describes someone else). birth_year as written
             (2-digit fixed as in gap_compare), else extraction year − age. Cohorts: <1995, 1995–1999, >=2000.
             Same-direction and claim indicators follow report/regs/sym.py exactly (claim from data/claim_v8.jsonl).
E11 repost : authors whose sampled on-topic post is a 找对象 post (v3 purpose). From the profile note list (up to ~60 newest
             notes, titles only) count the author's dating-title notes: the sampled post itself counts as one; any other
             note counts when its title matches trajectory.DATING (strict variant: SEEK_STRICT). Time from the note id.
             Intervals: days between consecutive dating notes by id time. Robustness: drop authors with any post at agency
             tier 强 or 中.
E12 v14    : the author's earliest visible note (profile list fully visible: < FULL = 30 notes) is a show-partner / ask-if-we-match /
             gap note. Earliest note = smallest id time among the profile list and the author's sampled posts. Flag = title
             rule SHOWT, or (the earliest note is a sampled post) v3 show_partner or purpose 求评判般配. Compared with other
             fully visible authors on lure signals measured on their sampled posts.

Population for E11/E12: on-topic v4 notes (six groups) whose author gender is 女 or 男 (topics_v4 gender), one row per author.
Call init(H) with the numbers.py namespace before use (topics_v3 needs it). Read-only on data/.
"""
import json
import os
import re
import statistics as S
from collections import defaultdict
from functools import cache

import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import topics_v3 as K3
import topics_v4 as K
import trajectory as TJ
from analyze import ts

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
OPP = {"女": "男", "男": "女"}
NAN = float("nan")
B, SEED = 2000, 20261128
_H = {}


def init(H):
    K3.init(H)
    _H.update(H)


@cache
def claims():
    p = f"{ROOT}/data/claim_v8.jsonl"
    if not os.path.exists(p): return {}
    with open(p) as f: return {r["noteId"]: r["roles"] for r in (json.loads(l) for l in f if l.strip())}


# ---------------------------------------------------------------- indicators (same as report/regs/sym.py)
SAME = {"pay": ("s_pay", "男"), "prove": ("s_prove", "男"), "judge": ("s_judge", "女"), "pursue": ("s_pursue", "男")}
ASK = {"pay": ("s_pay", "other"), "prove": ("s_prove", "other"), "pursue": ("s_pursue", "other"), "judge": ("s_judge", "self")}


def same(x, item):
    slot, val = SAME[item]
    if x["script"][slot] == "未涉及": return None
    return x["script"][slot] == val


def ask(x, item):
    slot, who = ASK[item]
    if x["script"][slot] == "未涉及": return None
    c = claims().get(x["nid"], {}).get(slot)
    if c is None or c["stance"] == "丢弃": return None
    want = OPP[x["gender"]] if who == "other" else x["gender"]
    return c["who"] == want and c["stance"] == "主张"


# ---------------------------------------------------------------- E8 cohorts
COH = [("pre95", "95 前", None, 1994), ("95", "95–99", 1995, 1999), ("00", "00 后", 2000, None)]


def _fix(y):
    return None if y is None else (y + (2000 if y <= 30 else 1900) if y < 100 else y)


@cache
def birth_years():
    """noteId -> (birth year, source) for 本人择偶 rows whose self.age quote is verbatim and age is plausible."""
    import gap_compare as C
    out = {}
    with open(C.PATH) as fh:
        for line in fh:
            r = json.loads(line)
            if r["scope"] != "本人择偶": continue
            raw = r["self"]["age"]
            if not C.quote_ok(raw.get("quote"), C.norm(r["text"])): continue
            o = C.clean(raw)
            by = _fix(o["birth_year"])
            if by is not None: src = "出生年"
            elif o["age"] is not None: by, src = r["year"] - o["age"], "年龄"
            else: continue
            if 16 <= r["year"] - by <= 70: out[r["noteId"]] = (int(by), src)
    return out


def cohort_of(by):
    for k, z, lo, hi in COH:
        if (lo is None or by >= lo) and (hi is None or by <= hi): return k
    return None


@cache
def gap_base():
    """on-topic v4 notes of 女/男 authors that went through gap extraction with scope 本人择偶."""
    import gap_compare as C
    g, t = C.rows(), K.table()
    return [t[n] for n, r in g.items() if n in t and t[n]["on4"] and t[n]["gender"] in ("女", "男") and r["scope"] == "本人择偶"]


def cohort_notes(gender, coh=None, aged=True):
    """coh: cohort key or None (all aged). aged=False: 本人择偶 notes with no usable age."""
    by = birth_years()
    xs = [x for x in gap_base() if x["gender"] == gender]
    if not aged: return [x for x in xs if x["nid"] not in by]
    xs = [x for x in xs if x["nid"] in by]
    return xs if coh is None else [x for x in xs if cohort_of(by[x["nid"]][0]) == coh]


def rate(xs, ind, item):
    v = [ind(x, item) for x in xs]
    v = [a for a in v if a is not None]
    return int(sum(v)), len(v)


# ---------------------------------------------------------------- E11 / E12 author table
SEEK_STRICT = re.compile(r"相亲|征婚|找对象|脱单|找男|找女|交友|处对象|奔现|择偶|npy|找个(男|女)?(朋友|对象)|求(男|女)友|介绍对象")
SHOWT = re.compile(r"我(的)?(男朋友|男友|女朋友|女友|对象|老公|老婆|未婚夫|未婚妻)|(男朋友|男友|女朋友|女友|对象|老公|老婆)(送|的家境|的收入|比我)"
                   r"|般配|配不配|配得上|配不上|门当户对|差距|高攀|评价一下|大家觉得我们|我们俩|我俩")
NOT_SHOW = re.compile(r"在哪|分配|找|征|相亲|脱单|择偶|交友")  # seeking a partner, not showing one
FULL = 30  # profile lists come in pages of ~30 (spikes at 30–32 and 60–62 notes): < 30 notes = the whole list is visible


def norm_title(s):
    return re.sub(r"[^\w一-鿿]", "", s or "").lower()


@cache
def authors():
    """uid -> dict(gender, posts, prof notes, ...). One row per author of on-topic v4 notes with gender 女/男."""
    t3 = K3.table()
    prof = _H["profiles_last"]()
    nf = _H["notes_first"]()
    by = defaultdict(list)
    for x in K.table().values():
        if x["on4"] and x["gender"] in ("女", "男"): by[t3[x["nid"]]["uid"]].append(x)
    out = {}
    for uid, xs in by.items():
        p = prof.get(uid) or {}
        ns = [n for n in p.get("notes") or [] if n.get("id")]
        v3 = [t3[x["nid"]] for x in xs]
        title = {x["nid"]: (nf[x["nid"]]["note"].get("title") or "") for x in xs if x["nid"] in nf}
        out[uid] = dict(uid=uid, gender=xs[0]["gender"], posts=xs, v3=v3, notes=ns, has_prof=bool(p), titles=title,
                        ag=any(x["tier"] in ("强", "中") for x in xs))
    return out


def seek_authors():
    return [a for a in authors().values() if a["has_prof"] and any(x["purpose"] == "找对象" for x in a["posts"])]


def seek_notes(a, rx=TJ.DATING):
    """time-sorted unique note ids counted as dating posts: the sampled 找对象 posts plus profile titles matching rx."""
    ids = {x["nid"] for x in a["posts"] if x["purpose"] == "找对象"}
    ids |= {n["id"] for n in a["notes"] if rx.search(n.get("title") or "")}
    return sorted(ids, key=ts)


def same_title(a):
    """another profile note shares the sampled 找对象 post's normalised title (>= 4 chars)."""
    own = {x["nid"] for x in a["posts"] if x["purpose"] == "找对象"}
    keys = {norm_title(a["titles"].get(n)) for n in own}
    keys = {k for k in keys if len(k) >= 4}
    return any(norm_title(n.get("title")) in keys for n in a["notes"] if n["id"] not in own)


def gaps_days(ids):
    return [(ts(b) - ts(a)) / 86400 for a, b in zip(ids, ids[1:])]


def repost_rows(rx=TJ.DATING, drop_ag=False):
    """per author: (gender, k dating notes, median gap days or None, span days, same-title)"""
    out = []
    for a in seek_authors():
        if drop_ag and a["ag"]: continue
        ids = seek_notes(a, rx)
        g = gaps_days(ids)
        out.append(dict(gender=a["gender"], k=len(ids), gap=S.median(g) if g else None, span=(ts(ids[-1]) - ts(ids[0])) / 86400 if len(ids) > 1 else None,
                        same=same_title(a), nvis=len(a["notes"]), cut=len(a["notes"]) >= FULL))
    return out


def boot_median(v, seed=SEED):
    v = np.asarray([a for a in v if a is not None], float)
    if len(v) == 0: return dict(v=NAN, n=0)
    rng = np.random.default_rng(seed)
    bs = np.median(v[rng.integers(0, len(v), (B, len(v)))], 1)
    return dict(v=float(np.median(v)), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=len(v))


# ---------------------------------------------------------------- E12
def first_note(a):
    """(note id, title, sampled v3 row or None) of the earliest visible note."""
    cand = {n["id"]: n.get("title") or "" for n in a["notes"]}
    for x in a["posts"]: cand.setdefault(x["nid"], a["titles"].get(x["nid"], ""))
    nid = min(cand, key=ts)
    v3 = next((r for r in a["v3"] if r["nid"] == nid), None)
    return nid, cand[nid], v3


def first_show(a):
    nid, title, v3 = first_note(a)
    if SHOWT.search(title) and not NOT_SHOW.search(title): return True
    return bool(v3 and (v3["show_partner"] or v3["purpose"] == "求评判般配"))


def v14_rows(max_notes=None):
    """fully visible authors (< FULL profile notes); max_notes limits to accounts with at most that many visible notes."""
    out = []
    for a in authors().values():
        if not a["has_prof"] or len(a["notes"]) >= FULL: continue
        if max_notes is not None and len(a["notes"]) > max_notes: continue
        v = a["v3"]
        has_c = [r for r in v if r["lead"] is not None]
        out.append(dict(gender=a["gender"], group=a["posts"][0]["group"], show=first_show(a), nvis=len(a["notes"]),
                        lead=any(r["lead"] for r in has_c) if has_c else None,
                        own_lead=any(r["own_lead"] for r in has_c) if has_c else None,
                        copied=any(r["copied"] > 0 for r in v),
                        tier=any(K3.agency_tier(r) in ("强", "中") for r in v),
                        strong=any(K3.agency_tier(r) == "强" for r in v),
                        nc=any(K3.explicit(r) or (K3.hidden(r) and K3.template(r)) for r in v),
                        hidden=any(K3.hidden(r) for r in v), has_shell=any(K3.has_shell(r) for r in v)))
    return out


def std_other(rows, key, seed=SEED):
    """rate of `key` among non-show authors re-weighted to the show authors' group mix, with a within-group bootstrap."""
    sh = [r for r in rows if r["show"] and r[key] is not None]
    ot = defaultdict(list)
    for r in rows:
        if not r["show"] and r[key] is not None: ot[r["group"]].append(int(bool(r[key])))
    w = defaultdict(float)
    for r in sh: w[r["group"]] += 1 / len(sh)
    cov = [g for g in w if ot.get(g)]
    W = sum(w[g] for g in cov)
    est = sum(w[g] * np.mean(ot[g]) for g in cov) / W
    rng = np.random.default_rng(seed)
    bs = np.zeros(B)
    for g in cov:
        a = np.array(ot[g]); bs += w[g] * a[rng.integers(0, len(a), (B, len(a)))].mean(1)
    bs /= W
    return dict(v=float(est), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)), n=sum(len(ot[g]) for g in cov))


if __name__ == "__main__":
    import importlib.util as ilu
    from collections import Counter
    sp = ilu.spec_from_file_location("numreg", f"{ROOT}/report/numbers.py"); M = ilu.module_from_spec(sp); sp.loader.exec_module(M)
    init(vars(M))
    by = birth_years()
    print("aged", len(by), Counter(s for b, s in by.values()))
    for g in ("女", "男"):
        print(g, {k: len(cohort_notes(g, k)) for k, *_ in COH}, "noage", len(cohort_notes(g, aged=False)),
              Counter(x["group"] for x in cohort_notes(g)))
        for k, *_ in COH:
            xs = cohort_notes(g, k)
            print(" ", k, {i: rate(xs, same, i) for i in SAME}, {i: rate(xs, ask, i) for i in ASK})
    for drop in (False, True):
        rr = repost_rows(drop_ag=drop)
        for g in ("女", "男"):
            r = [a for a in rr if a["gender"] == g]
            print(drop, g, len(r), sum(a["k"] >= 2 for a in r), S.median([a["k"] for a in r if a["k"] >= 2] or [0]),
                  boot_median([a["gap"] for a in r]), sum(a["same"] for a in r))
    for mx in (None, 3):
        v = v14_rows(mx)
        for s in (True, False):
            r = [a for a in v if a["show"] == s]
            print(mx, s, len(r), Counter(a["gender"] for a in r), {k: (sum(bool(a[k]) for a in r if a[k] is not None), sum(a[k] is not None for a in r))
                                                                for k in ("lead", "own_lead", "copied", "tier", "strong", "nc", "hidden")})
        print("  std", {k: round(std_other(v, k)["v"], 4) for k in ("lead", "copied", "tier", "strong", "nc", "hidden")})
