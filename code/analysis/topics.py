"""Per-keyword deep analysis (report v1.0 restructure): who posts, hidden/surface agencies, leads, bait, unequal gender
defaults, tone toward suitors, and how commenters judge the posts.

Usage: imported by report/regs/topics.py with the numbers.py helpers (gate, cm_notes). Read-only on data/.
Inputs: data/labels_topic_notes.jsonl, data/labels_topic_comments.jsonl (analysis/label_topics.py, codebook t7),
data/labels_haiku_notes.jsonl (post_type, hard_req; codebook v2), data/cards.jsonl (which keyword found a note).
A note counts under every analysis keyword whose search returned it.
"""
import json, os
from collections import defaultdict
from functools import cache

import label_topics as T

DATA = T.DATA
SLUG = {"相亲": "xq", "征婚": "zh", "找对象": "zdx", "找男朋友": "znpy", "小号相亲": "xhxq", "扩列": "kl", "找搭子": "zdz",
        "身高175": "sg175", "情绪价值": "qxjz", "被很多人追": "bhdrz", "彩礼": "cl", "男朋友 不给花钱": "bghq"}
TYPE_OF = {k: t for t, ks in T.KW.items() for k in ks}
SEEKING = {"找对象", "找朋友或搭子"}
EXPLICIT = ["L1 群聊口令", "L3 拆字变形（丝 安排分配✔️象）", "L4 群名/进群邀约（无口令）"]


def rows(p):
    with open(p) as f: return [json.loads(l) for l in f if l.strip()]


_H = {}


def init(H):
    """H = numbers.py globals (gate, cm_notes); call once before anything else."""
    _H.update(H)


@cache
def table():
    """noteId -> dict of everything one note needs."""
    H = _H
    df = H["gate"]()[0].set_index("noteId")
    ns, CM = H["cm_notes"]()
    cm = {n["nid"]: n for n in ns}
    old = {r["noteId"]: r for r in rows(f"{DATA}/labels_haiku_notes.jsonl")}
    new = {r["noteId"]: r for r in rows(f"{DATA}/labels_topic_notes.jsonl")}
    kws = defaultdict(list)
    for k in TYPE_OF:
        for nid in T.kw_notes()[k]: kws[nid].append(k)
    out = {}
    for nid in T.topic_ids():
        if nid not in new or nid not in df.index: continue
        g = df.at[nid, "gender"]
        c = cm.get(nid)
        o = old.get(nid, {})
        out[nid] = dict(nid=nid, group=df.at[nid, "group"], kws=kws.get(nid, []),
                        gender={1.0: "女", 0.0: "男"}.get(g, "未公开"),
                        shell=None if c is None else c["shell"],
                        lead=None if c is None else bool(c["lure"] & set(EXPLICIT)),
                        own_lead=None if c is None else any(c2["layer"] != "other" and set(CM.lure_hits(c2.get("text"))) & set(EXPLICIT) for c2 in c["cs"]),
                        post_type=o.get("post_type"), hard_req=o.get("hard_req"), req_items=o.get("req_items") or [],
                        **{k: new[nid][k] for k in ("purpose", "seek", "tone", "ask_photo", "ask_pursue", "unequal", "demand_spend", "real_person", "demand_level", "self_praise", "self_gap", "hostility")})
    return out


@cache
def comments():
    """noteId -> list of (view, hostility)."""
    out = defaultdict(list)
    for r in rows(f"{DATA}/labels_topic_comments.jsonl"): out[r["noteId"]].append((r["view"], r["hostility"]))
    return out


def notes_of(kw=None, group=None):
    t = table()
    if kw: return [x for x in t.values() if kw in x["kws"]]
    if group: return [x for x in t.values() if x["group"] == group]
    return list(t.values())


def share(xs, cond, base=lambda x: True):
    """(k, n) over xs where base holds; n = how many pass base."""
    b = [x for x in xs if base(x)]
    return sum(bool(cond(x)) for x in b), len(b)


seeking = lambda x: x["purpose"] in SEEKING
has_shell = lambda x: x["shell"] is not None
has_lead = lambda x: x["lead"] is not None
# agency / lead account, combined judgement (user, 2026-11-28): explicit signals + the researcher's account model + text
explicit = lambda x: x["post_type"] in ("中介或红娘", "引流或广告") or bool(x["own_lead"])   # 显性：帖文明着推，或作者自己在评论区置顶/回复里挂群
hidden = lambda x: x["shell"] is not None and x["shell"] >= 4                               # 隐性：小号评分 4–5（研究者经验模型）
templ = lambda x: x["real_person"] == "像模板号或中介"                                       # 文字像模板号
def agency_tier(x):
    """强：有显性信号；中：没有显性信号，但隐性模型和文字两样都中；弱：只中一样；无。"""
    if explicit(x): return "强"
    k = hidden(x) + templ(x)
    return {2: "中", 1: "弱", 0: "无"}[k]


endorse = lambda view: (lambda x: any(u["stance"] == "认同这种看法" and (view is None or u["view"] == view) for u in x["unequal"]))


def comment_share(xs, views=None, host=False):
    cs = comments()
    allc = [c for x in xs for c in cs.get(x["nid"], [])]
    k = sum((c[1] in ("轻", "强")) if host else (c[0] in views) for c in allc)
    return k, len(allc)
