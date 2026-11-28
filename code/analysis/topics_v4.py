"""v4 analysis: attitude dimensions D1–D9, relationship-script slots and implied-premise types, by group and author gender.

Author gender = profile gender (1 女, 0 男); when the profile hides it, the gender the author states in the text (v4
author_gender); else 不清楚. Inputs: data/labels_v4_notes.jsonl, data/premises_v4.jsonl, topics_v3.table() for v3 fields
(purpose, on_topic, agency tier). Read-only on data/.
"""
import json
from collections import Counter, defaultdict
from functools import cache

import label_haiku as L
import label_v4 as V4
import topics_v3 as K3
import subtypes as ST

DATA = L.DATA
DIMS = list(V4.DIMS)
BIPOLAR = [k for k, (n, s, d) in V4.DIMS.items() if s is V4.BI]
SLOTS = list(V4.SLOTS)


def rows(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


@cache
def table():
    t3 = K3.table()
    out = {}
    for r in rows(f"{DATA}/labels_v4_notes.jsonl"):
        nid = r["noteId"]
        b = t3.get(nid)
        if b is None: continue
        g = b["gender"] if b["gender"] in ("女", "男") else (r["author_gender"] if r["author_gender"] in ("女", "男") else "不清楚")
        x = dict(nid=nid, group=r["group"], kws=b["kws"], gender=g, on4=r["on_topic"] == "是", on3=b["on_topic"],
                 purpose=b["purpose"], tier=K3.agency_tier(b), hidden=K3.hidden(b), poster=b["poster_type"],
                 dims={k: (None if r[k]["score"] == "NA" else int(r[k]["score"])) for k in DIMS},
                 script={k: r["script"][k] for k in SLOTS}, sub=ST.subtype(b))
        out[nid] = x
    return out


@cache
def premises():
    by = defaultdict(list)
    for p in rows(f"{DATA}/premises_v4.jsonl"): by[p["noteId"]].append(p)
    return by


def notes(group=None, gender=None, cond=None, drop_agency=False):
    xs = table().values()
    if group: xs = [x for x in xs if x["group"] == group]
    if gender: xs = [x for x in xs if x["gender"] == gender]
    if drop_agency: xs = [x for x in xs if x["tier"] != "强"]
    if cond: xs = [x for x in xs if cond(x)]
    return list(xs)


on = lambda x: x["on4"]


def dim_stats(xs, k):
    """(rated n, mean, share >0, share <0, share >=2) over notes where the dimension is not NA."""
    v = [x["dims"][k] for x in xs if x["dims"][k] is not None]
    if not v: return dict(n=0)
    return dict(n=len(v), mean=sum(v) / len(v), pos=sum(a > 0 for a in v), neg=sum(a < 0 for a in v), hi=sum(a >= 2 for a in v))


def slot_share(xs, slot, val):
    """(k, n): among notes where the slot is not 未涉及, how many have val."""
    b = [x for x in xs if x["script"][slot] != "未涉及"]
    return sum(x["script"][slot] == val for x in b), len(b)


def script_pattern(xs, slots=("s_pursue", "s_pay", "s_prove", "s_judge")):
    """Counter of full slot patterns over notes with at least two slots filled."""
    c = Counter()
    for x in xs:
        v = tuple(x["script"][s] for s in slots)
        if sum(a != "未涉及" for a in v) >= 2: c[v] += 1
    return c


def premise_share(xs, ptype, stance="认同"):
    """(k, n): notes with at least one verified premise of this type held with this stance, over notes with any verified premise."""
    pm = premises()
    b = [x for x in xs if pm.get(x["nid"])]
    return sum(any(p["type"] == ptype and (stance is None or p["stance"] == stance) for p in pm[x["nid"]]) for x in b), len(b)


def comment_share(xs, cond):
    cs = [c for x in xs for c in K3.comments().get(x["nid"], [])]
    return sum(bool(cond(c)) for c in cs), len(cs)
