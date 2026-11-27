"""Model labels (Claude Haiku, analysis/label_haiku.py): reliability, lexicon check, and what the labels say.
Usage: .venv/bin/python -I analysis/labels.py
Reads data/labels_haiku_notes.jsonl, data/labels_haiku_comments.jsonl, data/features.jsonl, data/notes.jsonl, data/profiles.jsonl
and analysis/labels_work/ (reliability passes, hand checks, token use). Writes analysis/out/labels.md and fig_lb_*.{svg,png}.
Never writes to data/. Output is counts and shares only: no text, nicknames or ids.
The functions here are also what report/regs/labels.py registers, so the report and labels.md use one definition.
"""
import json, os, re, sys
from collections import Counter, defaultdict
from functools import cache

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
import numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.contingency_tables import StratifiedTable
from scipy.stats import fisher_exact

import label_haiku as LH
import shell

OUT = f"{ROOT}/analysis/out"
WORK = LH.WORK
G = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "consume", "control"]
ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富", "consume": "消费", "control": "对照"}
LEAD = {"中介或红娘", "引流或广告"}
HOSTILE = {"轻", "强"}


def P(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (float("nan"),) * 2
    return dict(v=k / n if n else float("nan"), k=int(k), n=int(n), lo=float(lo), hi=float(hi))


def pf(d): return f"{d['k']}/{d['n']} = {d['v']:.1%} [{d['lo']:.1%}, {d['hi']:.1%}]"


def kappa(a, b):
    """Cohen's kappa for two label lists of any hashable values."""
    a, b = list(a), list(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po, n


# ---------------------------------------------------------------- data
@cache
def notes():
    """One row per note (features.jsonl) with model labels and lexicon flags."""
    import content as CT, gatekeep as GK
    lab = {r["noteId"]: r for r in LH.rows(f"{LH.DATA}/labels_haiku_notes.jsonl")}
    nf = LH.notes_first()
    prof = {p["userId"]: p for p in LH.rows(f"{LH.DATA}/profiles.jsonl")}
    R = []
    for x in LH.feats():
        n = nf[x["noteId"]]["note"]
        text = CT.clean(n.get("title")) + "\n" + CT.clean(n.get("desc"))
        l = lab.get(x["noteId"])
        sig = shell.signals(x, prof.get(x["userId"]))
        R.append(dict(noteId=x["noteId"], userId=x["userId"], group=x["group"], kw=x["kw"], gender=x["gender"], fans=x["fans"],
                      fetched=nf[x["noteId"]]["fetchedAt"], score=None if sig is None else sum(sig),
                      labelled=l is not None,
                      m_type=l and l["post_type"], m_gen=l and l["generalize"], m_host=l and l["hostility"], m_money=l and l["money"],
                      m_req=l and l["hard_req"], m_items=tuple(l["req_items"]) if l else (),
                      x_host=bool(GK.hostile(text)), x_gen=bool(CT.LEX_RE["V5 异性群体指代"].search(text)),
                      x_money=bool(CT.LEX_RE["V6 金钱化叙事"].search(text)) or bool(CT.amounts(text)),
                      x_height=bool(GK.m_g1(text)), x_looks=bool(GK.m_g2(text)), x_income=bool(GK.m_g3(text))))
    return pd.DataFrame(R)


@cache
def comments():
    """One row per labelled comment (stratified sample + review notes), with lexicon flag."""
    import gatekeep as GK
    nf = LH.notes_first()
    text = {}
    for r in nf.values():
        for cid, u, t, a, p in LH.flat_comments(r): text[cid] = t
    R = []
    for r in LH.rows(f"{LH.DATA}/labels_haiku_comments.jsonl"):
        t = text.get(r["commentId"]) or ""
        R.append(dict(r, x_host=bool(GK.hostile(t))))
    df = pd.DataFrame(R)
    g = {x["noteId"]: x["gender"] for x in LH.feats()}
    df["gender"] = df.noteId.map(g)
    return df


# ---------------------------------------------------------------- reliability
NOTE_LABELS = [("post_type", "帖子类型（9 类）"), ("genuine", "类型：真诚个人征婚（是/否）"), ("lead", "类型：中介或引流（是/否）"), ("bait", "类型：对立引战（是/否）"), ("generalize", "一概而论"), ("hostility", "性别敌意（3 级）"), ("host_any", "性别敌意（有/无）"),
               ("money", "提到钱"), ("hard_req", "硬门槛"), *[(f"req_{k}", f"门槛：{k}") for k in LH.REQ_ITEMS]]
COMMENT_LABELS = [("stance", "立场（6 类）"), ("hostility", "敌意（3 级）"), ("host_any", "敌意（有/无）"), ("self_pitch", "自荐")]


def note_val(l, key):
    if key == "genuine": return l["post_type"] == "真诚个人征婚"
    if key == "lead": return l["post_type"] in LEAD
    if key == "bait": return l["post_type"] == "对立引战"
    if key == "host_any": return l["hostility"] in HOSTILE
    if key.startswith("req_"): return key[4:] in l["req_items"]
    return l[key]


def com_val(it, key):
    return it["hostility"] in HOSTILE if key == "host_any" else it[key]


@cache
def reliability(version=LH.CODEBOOK_VERSION):
    """Pass A (codebook) vs pass B (paraphrased codebook, shuffled options), realtime calls, same inputs."""
    out = {}
    for kind, keys, val in [("notes", NOTE_LABELS, note_val), ("comments", COMMENT_LABELS, com_val)]:
        a = LH.latest(f"{WORK}/rel_{kind}_A_{version}.jsonl")
        b = LH.latest(f"{WORK}/rel_{kind}_B_{version}.jsonl")
        ids = sorted(set(a) & set(b))
        res = {}
        for key, name in keys:
            if kind == "notes":
                xa = [val(a[i]["label"], key) for i in ids]; xb = [val(b[i]["label"], key) for i in ids]
            else:
                xa = [val(it, key) for i in ids for it in a[i]["label"]["items"]]
                xb = [val(it, key) for i in ids for it in b[i]["label"]["items"]]
            k, po, n = kappa(xa, xb)
            res[key] = dict(name=name, kappa=k, agree=po, n=n, pos=sum(map(bool, xa)) if isinstance(xa[0], bool) else None)
        out[kind] = dict(res=res, units=len(ids))
    return out


@cache
def hand(version=None):
    """Model vs the analysis agent's blind hand labels: 60 notes, 80 comments. version=None: the bulk labels in data/ (final);
    'v1': the realtime pass A under codebook v1 (same prompt as the v1 bulk run), to show what the revision changed."""
    sys.path.insert(0, WORK)
    import hand_notes, hand_comments
    smp = LH.rel_sample("notes", 400)[:60]
    if version is None:
        lab = {r["noteId"]: r for r in LH.rows(f"{LH.DATA}/labels_haiku_notes.jsonl")}
    else:
        ra = LH.latest(f"{WORK}/rel_notes_A_{version}.jsonl")
        lab = {x["noteId"]: ra[cid]["label"] for cid, x, r in LH.rel_sample("notes", 400) if cid in ra}
    hk = ["post_type", "generalize", "hostility", "money", "hard_req", "req_items"]
    pairs = defaultdict(list)
    for (cid, x, r), h in zip(smp, hand_notes.H):
        m = lab[x["noteId"]]
        hd = dict(zip(hk, h)); hd = {k: (bool(v) if isinstance(v, int) else v) for k, v in hd.items()}
        for key, _ in NOTE_LABELS:
            pairs[key].append((note_val(hd, key), note_val(m, key)))
    note_res = {k: dict(acc=P(sum(a == b for a, b in v), len(v)), kappa=kappa([a for a, _ in v], [b for _, b in v])[0],
                        hand_pos=sum(bool(a) for a, _ in v) if isinstance(v[0][0], bool) else None) for k, v in pairs.items()}
    # type confusion (hand -> model), counts only
    conf = Counter((a, b) for a, b in pairs["post_type"] if a != b)
    # comments
    import random
    s = LH.rel_sample("comments", 80)
    if version is None:
        clab = {(r["noteId"], r["commentId"]): r for r in LH.rows(f"{LH.DATA}/labels_haiku_comments.jsonl")}
    else:
        ra = LH.latest(f"{WORK}/rel_comments_A_{version}.jsonl"); clab = {}
        for cid, x, r in s:
            if cid in ra:
                for (j, cmid), it in zip(LH.comment_targets(r), ra[cid]["label"]["items"]): clab[(x["noteId"], cmid)] = it
    pool = [(cid, x, r, i) for cid, x, r in s for i in range(len(LH.comment_targets(r)))]
    pick = random.Random(5).sample(pool, 80)
    cp = defaultdict(list)
    for (cid, x, r, i), h in zip(pick, hand_comments.K):
        m = clab[(x["noteId"], LH.comment_targets(r)[i][1])]
        hd = dict(stance=h[0], hostility=h[1], self_pitch=bool(h[2]))
        for key, _ in COMMENT_LABELS:
            cp[key].append((com_val(hd, key), com_val(m, key)))
    com_res = {k: dict(acc=P(sum(a == b for a, b in v), len(v)), kappa=kappa([a for a, _ in v], [b for _, b in v])[0],
                       hand_pos=sum(bool(a) for a, _ in v) if isinstance(v[0][0], bool) else None) for k, v in cp.items()}
    sconf = Counter((a, b) for a, b in cp["stance"] if a != b)
    return dict(notes=note_res, comments=com_res, type_conf=conf, stance_conf=sconf)


@cache
def review_check():
    """The 118 comments hand-reviewed for hostility in gender_topics.py (verdict A/B = hostile, X = not): model vs human, lexicon vs human.
    H = 40 random lexicon hits, N = 40 random non-hits, S = 40 hits of a stricter list. Population estimates weight H and N by
    the number of hits / non-hits they were drawn from (S left out of the weighting)."""
    import gender_topics as GT
    lex = GT.lexicon()
    smp = lex["smp"]
    clab = {r["commentId"]: r for r in LH.rows(f"{LH.DATA}/labels_haiku_comments.jsonl")}
    out = {}
    for part in ("H", "N", "S"):
        rows = []
        for x in smp[part]:
            m = clab.get(x.get("id"))
            if m is None: continue
            rows.append((GT.REVIEW[x["id"][:8]] in "AB", m["hostility"] in HOSTILE, m["hostility"]))
        out[part] = rows
    def cell(rows):
        c = Counter((h, m) for h, m, _ in rows)
        return dict(tp=c[(True, True)], fp=c[(False, True)], fn=c[(True, False)], tn=c[(False, False)], n=len(rows))
    cH, cN, cS = cell(out["H"]), cell(out["N"]), cell(out["S"])
    wH, wN = smp["n_hit"] / max(cH["n"], 1), smp["n_non"] / max(cN["n"], 1)
    tp = wH * cH["tp"] + wN * cN["tp"]; fp = wH * cH["fp"] + wN * cN["fp"]; fn = wH * cH["fn"] + wN * cN["fn"]
    # within the reviewed comments, unweighted: model as a judge of the human verdict
    allr = out["H"] + out["N"] + out["S"]
    seen = set(); uniq = []
    for part in ("H", "N", "S"):
        for x, row in zip([x for x in smp[part] if clab.get(x.get("id"))], out[part]):
            if x["id"] not in seen: seen.add(x["id"]); uniq.append(row)
    cu = cell(uniq)
    return dict(H=cH, N=cN, S=cS, uniq=cu, w_prec=tp / (tp + fp) if tp + fp else float("nan"), w_rec=tp / (tp + fn) if tp + fn else float("nan"),
                n_hit=smp["n_hit"], n_non=smp["n_non"], lex=lex)


# ---------------------------------------------------------------- lexicon vs model
@cache
def lex_vs_model():
    """Precision = share of lexicon hits the model also labels yes; recall = share of model-yes the lexicon hits.
    The model is the reference here, so these are 'agreement with the model', not true precision/recall."""
    df = notes(); d = df[df.labelled]
    pairs = [("性别敌意（帖子正文）", d.x_host, d.m_host.isin(HOSTILE)),
             ("一概而论（V5 异性群体指代）", d.x_gen, d.m_gen.astype(bool)),
             ("提到钱（V6 金钱词或金额）", d.x_money, d.m_money.astype(bool)),
             ("卡身高（G1）", d.x_height, d.m_items.map(lambda t: "身高" in t)),
             ("卡颜（G2）", d.x_looks, d.m_items.map(lambda t: "外貌" in t)),
             ("卡钱（G3）", d.x_income, d.m_items.map(lambda t: "收入" in t))]
    c = comments()
    pairs.append(("评论敌意（HOSTILE_RX）", c.x_host, c.hostility.isin(HOSTILE)))
    out = []
    for name, x, m in pairs:
        x, m = x.astype(bool).values, m.astype(bool).values
        out.append(dict(name=name, n=len(x), lex=int(x.sum()), model=int(m.sum()), both=int((x & m).sum()),
                        prec=P(int((x & m).sum()), int(x.sum())), rec=P(int((x & m).sum()), int(m.sum()))))
    return out


# ---------------------------------------------------------------- findings
@cache
def type_mix():
    d = notes(); d = d[d.labelled]
    t = pd.crosstab(d.group, d.m_type).reindex(index=G, columns=LH.POST_TYPES, fill_value=0)
    return t


def type_share(g, types):
    t = type_mix()
    types = [types] if isinstance(types, str) else types
    return P(int(t.loc[g, types].sum()), int(t.loc[g].sum()))


def host_share(g, sex=None):
    d = notes(); d = d[d.labelled & (d.group == g)]
    if sex is not None: d = d[d.gender == sex]
    return P(int(d.m_host.isin(HOSTILE).sum()), len(d))


def host_any_group():
    d = notes(); d = d[d.labelled]
    return P(int(d.m_host.isin(HOSTILE).sum()), len(d))


@cache
def host_mh():
    """Within keyword: female- vs male-authored notes, model note hostility (any), Mantel-Haenszel pooled OR."""
    d = notes(); d = d[d.labelled & d.gender.isin([0, 1])].copy()
    d["h"] = d.m_host.isin(HOSTILE)
    tabs = []
    for _, s in d.groupby("kw"):
        f, m = s[s.gender == 1].h, s[s.gender == 0].h
        if len(f) and len(m) and (f.sum() + m.sum()) > 0:
            tabs.append(np.array([[f.sum(), len(f) - f.sum()], [m.sum(), len(m) - m.sum()]], float))
    st = StratifiedTable(tabs); lo, hi = st.oddsratio_pooled_confint()
    return dict(v=float(st.oddsratio_pooled), lo=float(lo), hi=float(hi), p=float(st.test_null_odds().pvalue), strata=len(tabs), n=int(sum(t.sum() for t in tabs)))


@cache
def recv_mh():
    """Within keyword: comments on female- vs male-authored notes (stratified sample), share hostile. Note-level: >=1 hostile comment."""
    c = comments(); c = c[c.in_sample & c.gender.isin([0, 1])]
    n = c.groupby("noteId").agg(h=("hostility", lambda s: s.isin(HOSTILE).any()), gender=("gender", "first"))
    kw = {x["noteId"]: x["kw"] for x in LH.feats()}
    n["kw"] = n.index.map(kw)
    tabs = []
    for _, s in n.groupby("kw"):
        f, m = s[s.gender == 1].h, s[s.gender == 0].h
        if len(f) and len(m) and (f.sum() + m.sum()) > 0:
            tabs.append(np.array([[f.sum(), len(f) - f.sum()], [m.sum(), len(m) - m.sum()]], float))
    st = StratifiedTable(tabs); lo, hi = st.oddsratio_pooled_confint()
    return dict(v=float(st.oddsratio_pooled), lo=float(lo), hi=float(hi), p=float(st.test_null_odds().pvalue), strata=len(tabs), n=int(sum(t.sum() for t in tabs)))


def com_share(g, col, vals):
    c = comments(); c = c[c.in_sample & (c.group == g)]
    return P(int(c[col].isin(vals).sum()), len(c))


def com_note_any(g, vals=HOSTILE):
    c = comments(); c = c[c.in_sample & (c.group == g)]
    a = c.groupby("noteId").hostility.agg(lambda s: s.isin(vals).any())
    return P(int(a.sum()), len(a))


@cache
def stance_mix():
    c = comments(); c = c[c.in_sample]
    return pd.crosstab(c.group, c.stance).reindex(index=G, columns=LH.STANCE, fill_value=0)


@cache
def authors():
    """One row per author: first note seen by fetchedAt (same rule as report/numbers.py authors()); lead = any of the author's
    notes labelled 中介或红娘/引流或广告."""
    d = notes(); d = d[d.labelled].sort_values("fetched")
    lead = d.groupby("userId").m_type.agg(lambda s: bool(set(s) & LEAD))
    first = d.drop_duplicates("userId").set_index("userId")
    first["lead_any"] = lead
    first["band"] = first.score.map(shell.band)
    return first.reset_index()


def band_lead(band, group="dating"):
    a = authors(); a = a[a.band.notna()]
    if group: a = a[a.group == group]
    s = a[a.band == band]
    return P(int(s.lead_any.sum()), len(s))


def band_test(group="dating"):
    a = authors(); a = a[a.band.notna()]
    if group: a = a[a.group == group]
    hi, lo = a[a.band == "4–5"], a[a.band != "4–5"]
    t = [[int(hi.lead_any.sum()), len(hi) - int(hi.lead_any.sum())], [int(lo.lead_any.sum()), len(lo) - int(lo.lead_any.sum())]]
    o, p = fisher_exact(t)
    return dict(v=float(o), p=float(p), t=t)


@cache
def v1_shift():
    """Bulk run under codebook v1 (all notes finished before the revision): how much the headline shares move."""
    v1 = LH.latest(f"{WORK}/raw_notes_v1.jsonl")
    idx = {f"n{i:05d}": x for i, x in enumerate(LH.feats())}
    rows = [(idx[c]["group"], r["label"]) for c, r in v1.items()]
    out = {}
    for g, types in [("dating", ["真诚个人征婚"]), ("dating", sorted(LEAD)), ("conflict", ["对立引战"])]:
        s = [l for gg, l in rows if gg == g]
        out[(g, "+".join(types))] = P(sum(l["post_type"] in types for l in s), len(s))
    s = [l for _, l in rows]
    out[("all", "host")] = P(sum(l["hostility"] in HOSTILE for l in s), len(s))
    return out


def fans_median(lead):
    """Median fan count of the author, over labelled notes with (lead=True) / without the 中介/引流 label."""
    d = notes(); d = d[d.labelled & d.fans.notna()]
    return float(d[d.m_type.isin(LEAD) == lead].fans.median())


def agency_in_dating():
    t = type_mix()
    return P(int(t.loc["dating", "中介或红娘"]), int(t["中介或红娘"].sum()))


def cost():
    u = LH.usage()
    tot = dict(tin=sum(v["tin"] for v in u.values()), tout=sum(v["tout"] for v in u.values()), usd=sum(v["usd"] for v in u.values()),
               calls=sum(v["calls"] for v in u.values()))
    return u, tot


# ---------------------------------------------------------------- figures
def figs():
    from style import plt, RED, RED_D, RED_M, RED_L, MID, DARK, INK, LINE, GC, MM
    import style

    def save(fig, path):
        for a in fig.axes: a.set_axisbelow(True)  # grid behind the bars
        style.save(fig, path)
    # 1 dating post-type mix
    t = type_mix()
    row = t.loc["dating"]; n = row.sum()
    order = row.sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(80 * MM, 62 * MM), layout="constrained")
    for i, k in enumerate(order):
        p = P(int(row[k]), int(n))
        c = RED_D if k in LEAD else RED if k == "真诚个人征婚" else RED_L
        ax.barh(i, p["v"] * 100, color=c, height=.66)
        ax.errorbar(p["v"] * 100, i, xerr=[[p["v"] * 100 - p["lo"] * 100], [p["hi"] * 100 - p["v"] * 100]], color=DARK, lw=.6, capsize=0)
        ax.text(p["hi"] * 100 + 1, i, f"{p['v']:.0%}", va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(order)), order); ax.set_xlabel("相亲组笔记中的占比（%，Wilson 95% CI）")
    ax.set_xlim(0, max(P(int(row[k]), int(n))["hi"] for k in order) * 100 + 12)
    ax.set_title(f"相亲组 {n} 篇：模型判的帖子类型", loc="left", fontsize=8)
    save(fig, f"{OUT}/fig_lb_dating_types")

    # 2 key types by group (control grey)
    panels = [("中介或红娘 + 引流或广告", sorted(LEAD)), ("对立引战", ["对立引战"]), ("真诚个人征婚", ["真诚个人征婚"])]
    fig, axs = plt.subplots(1, 3, figsize=(166 * MM, 62 * MM), layout="constrained", sharey=True)
    for ax, (title, types) in zip(axs, panels):
        for i, g in enumerate(G[::-1]):
            p = type_share(g, types)
            ax.barh(i, p["v"] * 100, color=GC[g], height=.66)
            ax.errorbar(p["v"] * 100, i, xerr=[[(p["v"] - p["lo"]) * 100], [(p["hi"] - p["v"]) * 100]], color=DARK, lw=.6)
            ax.text(p["hi"] * 100 + .8, i, f"{p['v']:.0%}", va="center", fontsize=7)
        ax.set_title(title, loc="left", fontsize=8); ax.set_xlabel("组内占比（%）")
        ax.set_xlim(0, max(type_share(g, types)["hi"] for g in G) * 100 + 10)
    axs[0].set_yticks(range(len(G)), [ZH[g] for g in G[::-1]])
    save(fig, f"{OUT}/fig_lb_types_group")

    # 3 hostility: notes (model) and comments (model) by group
    fig, axs = plt.subplots(1, 2, figsize=(166 * MM, 62 * MM), layout="constrained", sharey=True)
    for ax, (title, fn) in zip(axs, [("帖子本身有性别敌意（轻+强）", lambda g: host_share(g)),
                                     ("首屏他人评论里有敌意的条数占比", lambda g: com_share(g, "hostility", HOSTILE))]):
        for i, g in enumerate(G[::-1]):
            p = fn(g)
            ax.barh(i, p["v"] * 100, color=GC[g], height=.66)
            ax.errorbar(p["v"] * 100, i, xerr=[[(p["v"] - p["lo"]) * 100], [(p["hi"] - p["v"]) * 100]], color=DARK, lw=.6)
            ax.text(p["hi"] * 100 + .4, i, f"{p['v']:.1%}", va="center", fontsize=7)
        ax.set_title(title, loc="left", fontsize=8); ax.set_xlabel("%")
        ax.set_xlim(0, max(fn(g)["hi"] for g in G) * 100 + 6)
    axs[0].set_yticks(range(len(G)), [ZH[g] for g in G[::-1]])
    save(fig, f"{OUT}/fig_lb_hostility")

    # 4 lexicon precision / recall against the model
    L = lex_vs_model()
    fig, ax = plt.subplots(figsize=(166 * MM, 64 * MM), layout="constrained")
    for i, r in enumerate(L[::-1]):
        for dy, key, c, lab in [(.18, "prec", RED, "精确率：词表命中里模型也判“是”"), (-.18, "rec", MID, "召回率：模型判“是”里词表命中")]:
            p = r[key]
            ax.barh(i + dy, p["v"] * 100, height=.34, color=c, label=lab if i == 0 else None)
            ax.text(p["v"] * 100 + 1, i + dy, f"{p['v']:.0%}", va="center", fontsize=6.5)
    ax.set_yticks(range(len(L)), [r["name"] for r in L[::-1]]); ax.set_xlim(0, 112); ax.set_xlabel("%（以模型标签为参照）")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, f"{OUT}/fig_lb_lexicon")

    # 5 stance mix by group (stacked, shares)
    s = stance_mix(); sh = s.div(s.sum(axis=1), axis=0)
    cols = {"支持": RED_L, "提问": "#EDE7E4", "无关": "#D9D3D0", "嘲讽": RED_M, "攻击": RED_D, "导流站外": INK}
    fig, ax = plt.subplots(figsize=(166 * MM, 66 * MM), layout="constrained")
    for i, g in enumerate(G[::-1]):
        left = 0
        for k in ["攻击", "嘲讽", "导流站外", "支持", "提问", "无关"]:
            v = sh.loc[g, k] * 100
            ax.barh(i, v, left=left, color=cols[k], height=.66, label=k if i == 0 else None)
            if v >= 6: ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5, color="white" if k in ("攻击", "导流站外") else INK)
            left += v
    ax.set_yticks(range(len(G)), [f"{ZH[g]}（{int(s.loc[g].sum())} 条）" for g in G[::-1]]); ax.set_xlim(0, 100); ax.set_xlabel("首屏他人评论的立场占比（%）")
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(.5, -.22), fontsize=7)
    save(fig, f"{OUT}/fig_lb_stance")

    # 6 score band vs model lead label (dating authors)
    fig, ax = plt.subplots(figsize=(80 * MM, 56 * MM), layout="constrained")
    top = 0
    for i, b in enumerate(["0–1", "2–3", "4–5"]):
        p = band_lead(b)
        ax.bar(i, p["v"] * 100, color=RED if b == "4–5" else RED_L, width=.6)
        ax.errorbar(i, p["v"] * 100, yerr=[[(p["v"] - p["lo"]) * 100], [(p["hi"] - p["v"]) * 100]], color=DARK, lw=.6)
        ax.text(i, p["hi"] * 100 + .8, f"{p['k']}/{p['n']}", ha="center", fontsize=7)
        top = max(top, p["hi"] * 100)
    ax.set_ylim(0, top * 1.22 + 1)  # headroom so the k/n labels sit below the title
    ax.set_xticks(range(3), ["0–1 分", "2–3 分", "4–5 分"]); ax.set_ylabel("被模型判为中介/引流的作者（%）", fontsize=6.5)
    ax.grid(axis="x", visible=False); ax.grid(axis="y", color="#F0ECEA", lw=.6)
    ax.set_title("相亲组作者：小号评分 vs 模型的中介/引流标签", loc="left", fontsize=8)
    save(fig, f"{OUT}/fig_lb_score")


# ---------------------------------------------------------------- report
def main():
    figs()
    L = []; w = L.append
    rel, hd, rv, lx = reliability(), hand(), review_check(), lex_vs_model()
    df = notes(); d = df[df.labelled]; c = comments(); cs = c[c.in_sample]
    u, tot = cost()
    w("# 模型打标（Claude Haiku）\n")
    w("由 `analysis/labels.py` 生成，打标由 `analysis/label_haiku.py` 完成。只输出计数和比例，不含原文、昵称或 ID。"
      "模型标签是**有测量误差的判断**，不是真值；误差见第 2 节。\n")
    w(f"覆盖：笔记 {len(d)}/{len(df)} 篇有标签；评论 {len(cs)} 条（分层样本，{cs.noteId.nunique()} 篇帖的全部首屏他人评论），"
      f"另有 {len(c) - len(cs)} 条来自人工复核过敌意的帖（只用于第 3 节的对照）。\n")

    w("## 1. 方法\n")
    w(f"- 模型：`{LH.MODEL}`，经本机 `ant` CLI 调用。批量用 Message Batches（半价），信度检验用单次调用。关闭 thinking，effort=low，"
      "输出用 JSON schema 约束（枚举值写死在 schema 里）。")
    w("- 发出去的内容：笔记标题、正文、作者本人在首屏评论区的发言（最多 5 条）；评论任务另发帖子标题和正文前 300 字、首屏他人评论。"
      "不发分组、搜索词、作者特征、小号评分、图片或头像。")
    w("- 发出前脱敏：去掉链接、@提及、24 位 ID、默认昵称；微信/QQ/手机号/“搜：xxx”等联系方式换成 [联系方式]；8 位以上数字换成 [联系方式]；"
      "全库昵称里在文本中出现且罕见（≤5 篇）的换成 [昵称]。请求用本地序号（n00012 = features.jsonl 第 12 行）做 custom_id，结果在本地映射回去。")
    w("- 评论样本：每组最多 300 篇有他人首屏评论的帖（固定种子随机），每篇的全部首屏他人评论一次打完。作者本人的评论只作上下文，不打标。\n")
    w("### 编码手册（v1）\n")
    w("笔记层：\n")
    for head, opts in LH.CODEBOOK_NOTE:
        w(f"**{head}**\n"); [w(f"- {k}：{dd} 例：{e}") for k, dd, e in opts]; w("")
    w(LH.RULES_NOTE + "\n")
    w("评论层：\n")
    for head, opts in LH.CODEBOOK_COMMENT:
        w(f"**{head}**\n"); [w(f"- {k}：{dd} 例：{e}") for k, dd, e in opts]; w("")
    w(LH.RULES_COMMENT + "\n")
    w("例句都是编的，不来自样本。\n")

    w("## 2. 信度\n")
    w(f"### 2.1 两遍独立打标（同一批输入，A = 手册原文，B = 改写的手册 + 选项顺序打乱）\n")
    w(f"笔记 {rel['notes']['units']} 篇（全样本随机抽），评论 {rel['comments']['res']['stance']['n']} 条（{rel['comments']['units']} 篇帖）。"
      "κ = Cohen's kappa：扣掉碰巧一致之后的一致程度，1 是完全一致，0 是和瞎猜一样。经验上 >0.8 很好，0.6–0.8 可用，<0.6 要小心。\n")
    r1 = reliability("v1")
    w("v1 是第一版手册，κ 偏低后按分歧改成 v2（加了找搭子帖、软文和引流、择偶条件不算敌意、dd/滴滴、自荐、玩笑这几条判类规则），再用同样的输入重跑两遍。批量标签用 v2。\n")
    w("| 标签 | v1 一致率 | v1 κ | v2 一致率 | v2 κ | v2 正例数（A 遍） |"); w("|---|---|---|---|---|---|")
    for kind in ("notes", "comments"):
        for key, r in rel[kind]["res"].items():
            o = r1[kind]["res"][key]
            w(f"| {'笔记' if kind == 'notes' else '评论'}：{r['name']} | {o['agree']:.1%} | {o['kappa']:.2f} | {r['agree']:.1%} | {r['kappa']:.2f} | {r['pos'] if r['pos'] is not None else '-'} |")
    w("")
    w("### 2.2 人工核对（打标员先盲标，再和模型的批量标签比）\n")
    w("人工判断按同一本手册，由做分析的 agent 完成，只有一个人，没有第二位人工核对者。\n")
    h1 = hand("v1")
    w("人工标签是按 v1 手册盲标的；v2 新加的判类规则有几条（找搭子帖判“其他”、回答作者问题判“支持”）和人工标注时的做法一致，所以 v2 的准确率有一部分来自“把人工的约定写进了手册”。\n")
    w("| 标签 | v1 准确率 | v2 准确率（批量标签） | v2 κ | 人工判“是”的条数 |"); w("|---|---|---|---|---|")
    for kind, keys in (("notes", NOTE_LABELS), ("comments", COMMENT_LABELS)):
        for key, name in keys:
            r, o = hd[kind][key], h1[kind][key]
            w(f"| {'笔记' if kind == 'notes' else '评论'}：{name} | {o['acc']['v']:.0%} | {pf(r['acc'])} | {r['kappa']:.2f} | {r['hand_pos'] if r['hand_pos'] is not None else '-'} |")
    w("\n帖子类型的分歧（人工 → 模型，次数）：" + "；".join(f"{a}→{b} {k}" for (a, b), k in hd["type_conf"].most_common()) + "\n")
    w("评论立场的分歧（人工 → 模型，次数）：" + "；".join(f"{a}→{b} {k}" for (a, b), k in hd["stance_conf"].most_common()) + "\n")

    w("## 3. 敌意：模型 vs 人工复核过的 118 条评论\n")
    w("gender_topics.py 人工读过三份评论样本（H：词表命中 40 条；N：未命中 40 条；S：更严词表命中 40 条），判 A（攻击发帖人或评论者）、"
      "B（贬低第三方或群体）、X（不是敌意）。A、B 算敌意。这里把这些评论所在的帖交给模型，看模型和人工判断差多少。\n")
    w("| 样本 | 人工敌意且模型敌意 | 人工非敌意但模型敌意 | 人工敌意但模型没判 | 都判非敌意 | 条数 |"); w("|---|---|---|---|---|---|")
    for part, name in (("H", "H 词表命中"), ("N", "N 未命中"), ("S", "S 更严词表命中"), ("uniq", "合计（去重）")):
        x = rv[part]; w(f"| {name} | {x['tp']} | {x['fp']} | {x['fn']} | {x['tn']} | {x['n']} |")
    u_ = rv["uniq"]
    w(f"\n在已复核的评论里（不加权）：模型精确率 {pf(P(u_['tp'], u_['tp'] + u_['fp']))}，召回率 {pf(P(u_['tp'], u_['tp'] + u_['fn']))}。"
      f"按 H、N 抽样比例加权到全部他人评论（命中 {rv['n_hit']} 条、未命中 {rv['n_non']} 条）：模型精确率约 {rv['w_prec']:.0%}，召回率约 {rv['w_rec']:.0%}。"
      f"作为对照，词表精确率 {pf(rv['lex']['prec'])}，召回率约 {rv['lex']['recall']['v']:.0%}。N 样本里人工判敌意的只有个位数，加权召回率很不稳。\n")

    w("## 4. 词表 vs 模型\n")
    w("以模型标签为参照。“精确率”= 词表命中的帖里模型也判“是”的比例；“召回率”= 模型判“是”的帖里词表命中的比例。"
      "模型本身有误差（第 2、3 节），所以这是“两把尺子的一致程度”，不是真正的精确率和召回率。\n")
    w("| 标签 | 条数 | 词表命中 | 模型判是 | 两者都是 | 精确率 | 召回率 |"); w("|---|---|---|---|---|---|---|")
    for r in lx:
        w(f"| {r['name']} | {r['n']} | {r['lex']} | {r['model']} | {r['both']} | {pf(r['prec'])} | {pf(r['rec'])} |")
    w("\n图：fig_lb_lexicon.svg/png。\n")

    w("## 5. 帖子类型\n")
    t = type_mix()
    w("| 组 | 篇数 | " + " | ".join(LH.POST_TYPES) + " |"); w("|---|---|" + "---|" * len(LH.POST_TYPES))
    for g in G:
        n = int(t.loc[g].sum())
        w(f"| {ZH[g]} | {n} | " + " | ".join(f"{t.loc[g, k] / n:.0%}" for k in LH.POST_TYPES) + " |")
    w(f"\n相亲组：真诚个人征婚 {pf(type_share('dating', '真诚个人征婚'))}；中介或红娘 {pf(type_share('dating', '中介或红娘'))}；"
      f"引流或广告 {pf(type_share('dating', '引流或广告'))}；两者合计 {pf(type_share('dating', sorted(LEAD)))}。\n")
    w("图：fig_lb_dating_types、fig_lb_types_group。\n")
    vs = v1_shift()
    w("手册版本的影响（v1 批量标签，全部笔记在改手册前已跑完）：" + "；".join(
        f"{ {'all': '全部', **ZH}[g]}组 {k.replace('host', '帖子本身有性别敌意')} {d['v']:.1%}" for (g, k), d in vs.items()) + "。v2 对应数字见上表和第 6 节。\n")
    ag = agency_in_dating()
    w(f"“中介或红娘”集中在相亲组：全部 {ag['n']} 篇里 {ag['k']} 篇在相亲组。其他组的“引流或广告”从抽查看多是种草带货和推 App。"
      f"被判中介/引流的帖，作者粉丝数中位数 {fans_median(True):.0f}，其余帖 {fans_median(False):.0f}。\n")

    w("## 6. 敌意（模型判）\n")
    w("| 组 | 帖子本身有性别敌意 | 女作者的帖 | 男作者的帖 | 他人评论里敌意的条数 | 首屏有 ≥1 条敌意评论的帖 |"); w("|---|---|---|---|---|---|")
    for g in G:
        w(f"| {ZH[g]} | {pf(host_share(g))} | {pf(host_share(g, 1))} | {pf(host_share(g, 0))} | {pf(com_share(g, 'hostility', HOSTILE))} | {pf(com_note_any(g))} |")
    m1, m2 = host_mh(), recv_mh()
    w(f"\n同一搜索词内女作者 vs 男作者（Mantel–Haenszel 合并优势比，>1 = 女作者更多）：帖子本身有性别敌意 {m1['v']:.2f} [{m1['lo']:.2f}, {m1['hi']:.2f}]，p={m1['p']:.3g}，"
      f"{m1['strata']} 个搜索词、{m1['n']} 篇；首屏收到 ≥1 条敌意评论 {m2['v']:.2f} [{m2['lo']:.2f}, {m2['hi']:.2f}]，p={m2['p']:.3g}，{m2['strata']} 个搜索词、{m2['n']} 篇。\n")
    w("图：fig_lb_hostility。\n")

    w("## 7. 评论立场\n")
    s = stance_mix()
    w("| 组 | 条数 | " + " | ".join(LH.STANCE) + " | 自荐 |"); w("|---|---|" + "---|" * (len(LH.STANCE) + 1))
    for g in G:
        n = int(s.loc[g].sum()); sp = com_share(g, "self_pitch", [True])
        w(f"| {ZH[g]} | {n} | " + " | ".join(f"{s.loc[g, k] / n:.1%}" for k in LH.STANCE) + f" | {sp['v']:.1%} |")
    w("\n图：fig_lb_stance。\n")

    w("## 8. 小号评分 vs 模型的中介/引流标签\n")
    w("按作者（第一次见到的帖定评分，与 report/numbers.py 相同）；作者任何一篇帖被模型判为中介或红娘/引流或广告就算。\n")
    w("| 范围 | 0–1 分 | 2–3 分 | 4–5 分 | 4–5 vs 其余 Fisher 优势比 | p |"); w("|---|---|---|---|---|---|")
    for grp, name in (("dating", "相亲组"), (None, "全部组")):
        bt = band_test(grp)
        w(f"| {name} | {pf(band_lead('0–1', grp))} | {pf(band_lead('2–3', grp))} | {pf(band_lead('4–5', grp))} | {bt['v']:.2f} | {bt['p']:.3g} |")
    w("\n图：fig_lb_score。\n")

    w("## 9. 用量和费用\n")
    w(f"Haiku 5.5 价格 ${LH.PRICE[0]}/M 输入、${LH.PRICE[1]}/M 输出，批量半价。\n")
    w("| 文件 | 调用 | 输入 token | 输出 token | 费用（美元） |"); w("|---|---|---|---|---|")
    for k, v in u.items(): w(f"| {k} | {v['calls']} | {v['tin']:,} | {v['tout']:,} | {v['usd']:.2f} |")
    w(f"| 合计 | {tot['calls']} | {tot['tin']:,} | {tot['tout']:,} | {tot['usd']:.2f} |\n")
    w("费用按返回的 usage 和标价算，是估计值，以账单为准。重试和失败的调用也计入。\n")
    open(f"{OUT}/labels.md", "w").write("\n".join(L) + "\n")
    print("wrote", f"{OUT}/labels.md")


if __name__ == "__main__":
    main()
