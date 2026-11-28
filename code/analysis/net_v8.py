"""v8 C7: account groups. Link accounts by rules, take connected components, compare authors inside and outside groups.
Tests researcher views V1 (new empty accounts are agencies / farmed accounts), V2, V3, V5 at the batch level: the
single-account behaviour check (score_check.py, report 2.2) did not confirm V1, so here we ask whether high scorers
run in batches. No model calls. Read-only on data/. Output is counts only: no nicknames, ids, links or images.

Usage: imported by report/regs/net8.py (numbers.py calls topics_v3.init first). The __main__ summary needs the same:
       load report/numbers.py with importlib, then run this file (see scratchpad net8/run.py).

Edges (each a rule fixed before looking at the score split; caps drop generic material that links strangers):
  img   two accounts own near-identical photo-like images: avatar or note image, phash <= 6 bits, platform default
        avatars and text cards dropped, an image near >= 20 accounts is generic (same cut-offs as score_check.py)
  body  two accounts' note bodies share >= 2 clauses of >= 8 characters (score_check.shared_text); a clause held by
        >= 20 accounts is a stock phrase and does not count
  cmt   the same copied comment (rules_v3.copied_comments: >= 10 characters after normalising, under >= 3 notes)
        posted by >= 2 accounts; a text posted by >= 20 accounts is a stock phrase
  entry the same group code (L1 口令) or the same contact id (L2 WeChat id / phone) written by >= 2 accounts in a
        body or a comment; >= 20 accounts = generic
Nodes are all accounts we see (authors and commenters). A group = connected component with >= 2 accounts.
Author unit: one row per author of a v4 note, the author's first on-topic note by fetch time.
"""
import json, os, re, sys
from collections import Counter, defaultdict
from functools import cache

import numpy as np

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
import label_haiku as L
import rules_v3 as R
import score_check as SC

DATA = L.DATA
HUB = 20            # an item shared by >= HUB accounts is generic, not a link between a few accounts (sensitivity: 10, 50)
CLAUSE_LEN = 8      # = score_check.TPL_LEN
CLAUSE_SHARED = 2   # = score_check.TPL_SHARED
TYPES = ("img", "body", "cmt", "entry")
CODE = re.compile(r"[A-Z]{2}\s?\d{4}")  # L1 group code body
WX = re.compile(r"(?i)(?:(?<![a-z])(?:v|vx|wx|v信|微信号?|威信|薇信)\s*[:：]\s*([a-z0-9_-]{5,}))|(?:(?:加|➕|\+)\s*v\s*([a-z0-9_-]{5,}))|(?:微信号\s*[:：]?\s*(\d{6,}))|(1[3-9]\d{9})")


def owner(r): return (r["note"].get("user") or {}).get("userId")


# ---------------------------------------------------------------- edges: type -> {frozenset(a, b)}
@cache
def _images():
    H = [json.loads(l) for l in open(f"{DATA}/img_hashes.jsonl") if l.strip()]
    H = [h for h in H if h.get("userId")]
    exact = defaultdict(set)
    for h in H:
        if h["kind"] == "avatar": exact[h["phash"]].add(h["userId"])
    default = {p for p, u in exact.items() if len(u) >= SC.IMG_DEFAULT_MIN}
    H = [h for h in H if not (h["kind"] == "avatar" and h["phash"] in default)]
    v = np.array([int(h["phash"], 16) for h in H], dtype=np.uint64)
    users = np.array([h["userId"] for h in H])
    out = []  # (owner, other accounts near this image) for photo-like images that have any
    for i, h in enumerate(H):
        near = np.nonzero(np.bitwise_count(v[i] ^ v) <= SC.IMG_MAX_DIST)[0]
        others = set(users[near]) - {h["userId"]}
        if not others: continue
        f = SC._flat(h["kind"], h["id"])
        if f is None or f >= SC.IMG_FLAT_MAX: continue  # text card or missing file
        out.append((h["userId"], frozenset(others)))
    return out


@cache
def img_edges(hub=HUB):
    return {frozenset((u, o)) for u, others in _images() if len(others) + 1 < hub for o in others}


@cache
def _clauses():
    import templates
    holders = defaultdict(set)
    for nid, r in L.notes_first().items():
        uid = owner(r)
        if not uid: continue
        for s in templates.sentences((r["note"].get("title") or "") + "\n" + (r["note"].get("desc") or "")):
            if len(s) >= CLAUSE_LEN: holders[s].add(uid)
    return holders


@cache
def body_edges(hub=HUB):
    pair = Counter()
    for us in _clauses().values():
        if not 2 <= len(us) < hub: continue
        us = sorted(us)
        for i in range(len(us)):
            for j in range(i + 1, len(us)): pair[(us[i], us[j])] += 1
    return {frozenset(p) for p, k in pair.items() if k >= CLAUSE_SHARED}


def _star(holders, hub):
    """item -> accounts: link every pair of accounts on an item held by 2..hub-1 accounts."""
    out = set()
    for us in holders.values():
        if not 2 <= len(us) < hub: continue
        us = sorted(us)
        for i in range(len(us)):
            for j in range(i + 1, len(us)): out.add(frozenset((us[i], us[j])))
    return out


@cache
def comment_holders():
    """copied comment text (rules_v3: >= 10 chars, under >= 3 notes) -> accounts that posted it, any layer."""
    where, who = defaultdict(set), defaultdict(set)
    for nid, r in L.notes_first().items():
        for cid, u, t, a, p in L.flat_comments(r):
            s = R.norm(t)
            if len(s) >= 10 and u:
                where[s].add(nid); who[s].add(u)
    return {s: who[s] for s, ns in where.items() if len(ns) >= 3}


@cache
def comment_notes():
    """copied comment text -> notes it appears under (for describing comment-side groups)."""
    where = defaultdict(set)
    for nid, r in L.notes_first().items():
        for cid, u, t, a, p in L.flat_comments(r):
            s = R.norm(t)
            if len(s) >= 10: where[s].add(nid)
    return where


@cache
def cmt_edges(hub=HUB): return _star(comment_holders(), hub)


def entries(text):
    """group codes (L1 body, only when the :/# tail is there) and contact ids (L2), normalised."""
    t = text or ""
    out = set()
    if ":/#" in t: out |= {"code:" + m.replace(" ", "") for m in CODE.findall(t)}
    for m in WX.finditer(t): out.add("id:" + next(g for g in m.groups() if g).lower())
    return out


@cache
def entry_holders():
    who = defaultdict(set)
    for nid, r in L.notes_first().items():
        for e in entries((r["note"].get("title") or "") + "\n" + (r["note"].get("desc") or "")): who[e].add(owner(r))
        for cid, u, t, isa, p in L.flat_comments(r):
            for e in entries(t): who[e].add(u)
    return {e: us - {None} for e, us in who.items()}


@cache
def entry_edges(hub=HUB): return _star(entry_holders(), hub)


def edges(t, hub=HUB): return {"img": img_edges, "body": body_edges, "cmt": cmt_edges, "entry": entry_edges}[t](hub)


# ---------------------------------------------------------------- components
@cache
def components(types=TYPES, hub=HUB):
    """(account -> component index, [member sets]) for components of >= 2 accounts, largest first."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for t in types:
        for e in edges(t, hub):
            a, b = tuple(e)
            ra, rb = find(a), find(b)
            if ra != rb: parent[ra] = rb
    comp = defaultdict(set)
    for x in parent: comp[find(x)].add(x)
    comps = sorted(comp.values(), key=lambda m: (-len(m), min(m)))
    return {x: i for i, m in enumerate(comps) for x in m}, comps


def link_types(members, hub=HUB):
    """edge type -> number of edges inside this set of accounts."""
    return {t: sum(1 for e in edges(t, hub) if e <= members) for t in TYPES}


# ---------------------------------------------------------------- authors
@cache
def authors(hub=HUB):
    """One row per author of a v4 note (six groups, on-topic or not): the author's first note by fetch time, with v3/v4
    fields, the account's component and the edge types that touch the account."""
    import topics_v3 as K3
    import topics_v4 as K
    t3, nf = K3.table(), L.notes_first()
    first = {}
    for x in sorted(K.notes(), key=lambda x: (nf[x["nid"]]["fetchedAt"], x["nid"])):
        first.setdefault(t3[x["nid"]]["uid"], x)
    by, comps = components(hub=hub)
    touch = defaultdict(set)
    for t in TYPES:
        for e in edges(t, hub):
            for u in e: touch[u].add(t)
    out = []
    for u, x in first.items():
        b, c = t3[x["nid"]], by.get(u)
        out.append(dict(x, uid=u, comp=c, size=len(comps[c]) if c is not None else 1, types=frozenset(touch[u]),
                        traj=b["traj"], own_lead=b["own_lead"], lead=b["lead"], templ=K3.template(b),
                        boast=b["boast"], shell=b["shell"]))
    na = Counter(r["comp"] for r in out if r["comp"] is not None)
    for r in out: r["authors_in"] = na[r["comp"]] if r["comp"] is not None else 1
    return out


def grouped(r, kind="any"):
    """any: the account is in a group; own: linked by its own material (img or body); img / body: by that type."""
    if kind == "any": return r["comp"] is not None
    if kind == "own": return bool(r["types"] & {"img", "body"})
    return kind in r["types"]


hidden = lambda r: r["shell"] is not None and r["shell"] >= 4
agency = lambda r: r["tier"] in ("强", "中")


def split(xs, f, kind="any"):
    """(k_in, n_in, k_out, n_out) of f among authors inside / outside groups."""
    i = [r for r in xs if grouped(r, kind)]
    o = [r for r in xs if not grouped(r, kind)]
    return sum(bool(f(r)) for r in i), len(i), sum(bool(f(r)) for r in o), len(o)


def mh_rr(xs, f, strata=lambda r: r["group"], kind="any"):
    """Mantel-Haenszel risk ratio in-group vs out-group across strata (default: the six keyword groups), with the
    Greenland-Robins 95% interval. Removes the part of the gap that only comes from groups sitting in high-score topics."""
    S = defaultdict(list)
    for r in xs: S[strata(r)].append(r)
    num = den = P = 0.0
    for rs in S.values():
        a, n1, c, n0 = split(rs, f, kind)
        N = n1 + n0
        if not n1 or not n0: continue
        num += a * n0 / N; den += c * n1 / N
        P += (n1 * n0 * (a + c) - a * c * N) / N ** 2
    if not num or not den: return dict(v=float("nan"), n=len(xs))
    rr = num / den
    se = np.sqrt(P / (num * den))
    return dict(v=rr, lo=rr * np.exp(-1.96 * se), hi=rr * np.exp(1.96 * se), n=len(xs))


def author_groups(min_authors=2, hub=HUB):
    """components holding >= min_authors sampled authors: [(component index, member set, author rows)], largest first."""
    by, comps = components(hub=hub)
    rows = defaultdict(list)
    for r in authors(hub):
        if r["comp"] is not None: rows[r["comp"]].append(r)
    return [(c, comps[c], rows[c]) for c in sorted(rows) if len(rows[c]) >= min_authors]


def comment_groups(hub=HUB):
    """components with no sampled author: [(member set, notes their copied comments sit under)], largest first."""
    by, comps = components(hub=hub)
    au = {r["uid"] for r in authors(hub)}
    ch, cn = comment_holders(), comment_notes()
    out = []
    for m in comps:
        if m & au: continue
        ns = set().union(*[cn[s] for s, us in ch.items() if len(us & m) >= 2]) if any(len(us & m) >= 2 for us in ch.values()) else set()
        out.append((m, ns))
    return out


def pair_test(f=None, draws=2000, seed=0, hub=HUB):
    """Do high scorers sit together? Observed number of author groups holding >= 2 authors with f (default: score 4-5),
    against shuffling f among grouped authors within each keyword group. Returns (observed, mean of shuffles,
    share of shuffles >= observed)."""
    import random
    f = f or hidden
    rows = [r for c, m, rs in author_groups(2, hub) for r in rs]
    def k2(lab):
        c = Counter(r["comp"] for r, h in zip(rows, lab) if h)
        return sum(v >= 2 for v in c.values())
    obs = k2([bool(f(r)) for r in rows])
    rng, byg = random.Random(seed), defaultdict(list)
    for i, r in enumerate(rows): byg[r["group"]].append(i)
    sims = []
    for _ in range(draws):
        lab = [False] * len(rows)
        for ix in byg.values():
            hs = [bool(f(rows[i])) for i in ix]; rng.shuffle(hs)
            for i, h in zip(ix, hs): lab[i] = h
        sims.append(k2(lab))
    return obs, sum(sims) / draws, sum(x >= obs for x in sims) / draws


def top_groups(k=6, hub=HUB):
    """author groups with the most sampled authors, ties by component order."""
    return sorted(author_groups(2, hub), key=lambda g: (-len(g[2]), g[0]))[:k]


if __name__ == "__main__":
    for t in TYPES:
        E = edges(t)
        print(t, "pairs", len(E), "accounts", len({x for e in E for x in e}))
    by, comps = components()
    print("components", len(comps), "sizes", sorted(Counter(len(m) for m in comps).items()))
    A = authors()
    print("authors", len(A), "in group", sum(grouped(r) for r in A))
    for name, f in (("hidden", hidden), ("agency", agency)):
        print(name, split(A, f), "MH", mh_rr(A, f))
