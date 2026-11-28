"""v3 analysis (report/drafts/metrics_overview.md): one table row per note in the six gender-relationship groups, with
account signals, rule signals, v3 model labels and its comments' labels; share helpers used by report/regs/v3.py.

Inputs: data/labels_v3_notes.jsonl, data/labels_v3_comments.jsonl (analysis/label_v3.py), numbers.py helpers (gate, cm_notes),
data/profiles.jsonl (trajectory), data/cards.jsonl (which keyword found a note). Read-only on data/.
A note counts under every keyword whose search returned it; group = the group of the first keyword that found it.
"""
import json, os, re
from collections import defaultdict
from functools import cache

import label_haiku as L
import label_v3 as V
import rules_v3 as R
import trajectory as TJ

DATA = L.DATA
EXPLICIT = ["L1 群聊口令", "L3 拆字变形（丝 安排分配✔️象）", "L4 群名/进群邀约（无口令）"]
CLAIM = re.compile(r"本人|非中介|不是中介|小号|真诚|真人")
_H = {}


def init(H): _H.update(H)


def rows(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


@cache
def kw_of():
    out = defaultdict(set)
    for c in rows(f"{DATA}/cards.jsonl"): out[c.get("noteId") or c.get("id")].add(c.get("kw") or c.get("keyword"))
    return out


@cache
def comments():
    out = defaultdict(list)
    for r in rows(f"{DATA}/labels_v3_comments.jsonl"): out[r["noteId"]].append(r)
    return out


@cache
def table():
    df = _H["gate"]()[0].set_index("noteId")
    ns, CM = _H["cm_notes"]()
    cm = {n["nid"]: n for n in ns}
    prof = V.profiles()
    copied, _ = R.copied_comments()
    service = R.service_pattern()
    nf = L.notes_first()
    out = {}
    for lab in rows(f"{DATA}/labels_v3_notes.jsonl"):
        nid = lab["noteId"]
        if nid not in df.index: continue
        c = cm.get(nid)
        uid = df.at[nid, "userId"]
        r = nf.get(nid)
        x = dict(nid=nid, uid=uid, group=lab["group"], kws=kw_of().get(nid, set()),
                 gender={1.0: "女", 0.0: "男"}.get(df.at[nid, "gender"], "未公开"),
                 shell=None if c is None else c["shell"],
                 lead=None if c is None else bool(c["lure"] & set(EXPLICIT)),
                 own_lead=None if c is None else any(k["layer"] != "other" and set(CM.lure_hits(k.get("text"))) & set(EXPLICIT) for k in c["cs"]),
                 traj=TJ.classify(prof.get(uid)),
                 copied=copied.get(nid, 0), service=nid in service,
                 boast=bool(r and R.boast_template(r)),
                 claim=bool(r and CLAIM.search(R.text_of(r))),
                 **{k: v for k, v in lab.items() if k not in ("noteId", "group", "model", "codebook")})
        out[nid] = x
    return out


def notes(group=None, kw=None, cond=None):
    xs = table().values()
    if group: xs = [x for x in xs if x["group"] == group]
    if kw: xs = [x for x in xs if kw in x["kws"]]
    if cond: xs = [x for x in xs if cond(x)]
    return list(xs)


def share(xs, cond, base=None):
    b = [x for x in xs if base is None or base(x)]
    return sum(bool(cond(x)) for x in b), len(b)


def comment_share(xs, cond):
    cs = [c for x in xs for c in comments().get(x["nid"], [])]
    return sum(bool(cond(c)) for c in cs), len(cs)


# ---------------------------------------------------------------- reusable predicates
on = lambda x: x["on_topic"]
seeking = lambda x: x["purpose"] in ("找对象", "找朋友或搭子")
hidden = lambda x: x["shell"] is not None and x["shell"] >= 4
has_shell = lambda x: x["shell"] is not None
template = lambda x: x.get("real_person") == "像模板号或中介"
explicit = lambda x: x["purpose"] in ("引流或广告", "中介代发") or x["poster_type"] in ("推广带货", "中介或红娘") or bool(x["own_lead"])
showy = lambda x: x["show_partner"] or x["gap_story"]


def agency_tier(x):
    """强：显性信号（帖文明推、自称或像中介推广号、作者自己挂群）；中：没有显性信号，小号评分 4–5 且（文字像模板 或 晒对象/比差距）；弱：只中一样。"""
    if explicit(x): return "强"
    soft = template(x) or showy(x)
    if hidden(x) and soft: return "中"
    if hidden(x) or soft: return "弱"
    return "无"


def endorse(view=None):
    return lambda x: any(u["stance"] == "认同这种看法" and (view is None or u["view"] == view) for u in x["unequal"])


def oppose(view=None):
    return lambda x: any(u["stance"] == "反对这种看法" and (view is None or u["view"] == view) for u in x["unequal"])
