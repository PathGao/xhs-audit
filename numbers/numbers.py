"""Number registry for report v0.6: every number a reader sees, recomputed from data/.

Usage (from the project root):
  .venv/bin/python -I report/numbers.py            recompute, print the table, exit 1 if any value differs from STORED
  .venv/bin/python -I report/numbers.py --freeze   recompute and rewrite the STORED block below (after a deliberate data change)
  .venv/bin/python -I report/numbers.py --md       check, then write report/drafts/numbers.md from the registry

Each entry: id, definition (one line, with denominator and aggregation), unit, compute function -> dict(v, n, k, lo, hi).
Computation reuses the analysis scripts' own definitions (analyze.py, analysis/shell.py, content.py, comments.py,
gatekeep.py, deletion.py) so the registry and the analysis outputs cannot drift apart. accounts.py runs at import, so its
author table and engagement regressions are rebuilt here with the same code path (marked "= accounts.py").
Deletion numbers use deletion.RECHECK_CUTOFF; rechecks stopped for good at 2026-11-27 17:30 (last recheck 17:23), so coverage is final (partial).
Never writes to data/.
"""
import json, math, os, re, sys
from collections import Counter, defaultdict
from functools import cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
os.environ.setdefault("XHS_DATA", f"{ROOT}/data")

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

import analyze
import shell

G = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "consume", "control"]
FOCUS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth"]
TESTED = FOCUS + ["control"]  # consume (246 notes) is counted, never compared
ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富",
      "consume": "消费", "control": "对照"}
NEW_KW = {"上嫁", "下嫁", "慕强", "女生 慕强", "扶贫式恋爱"}
BANDS = {"01": "0–1", "23": "2–3", "45": "4–5"}


def wilson(k, n):
    return proportion_confint(k, n, method="wilson") if n else (float("nan"),) * 2


def P(k, n):
    lo, hi = wilson(k, n)
    return dict(v=k / n if n else float("nan"), k=k, n=n, lo=lo, hi=hi)


# ---------------------------------------------------------------- sources (cached)
@cache
def feats():
    return analyze.rows("features.jsonl")


@cache
def notes_first():
    """noteId -> first error-free notes.jsonl row (= accounts.py)."""
    out = {}
    for r in analyze.rows("notes.jsonl"):
        if r.get("note") and not r.get("error"): out.setdefault(r["noteId"], r)
    return out


@cache
def profiles_last():
    """userId -> last profile row (= accounts.py, comments.py)."""
    return {p["userId"]: p for p in analyze.rows("profiles.jsonl")}


@cache
def authors():
    """One row per author: first note seen by fetchedAt (= accounts.py A), with v0.3 signals."""
    nf, pr = notes_first(), profiles_last()
    first = {}
    for x in sorted(feats(), key=lambda x: nf[x["noteId"]]["fetchedAt"]):
        first.setdefault(x["userId"], x)
    A = list(first.values())
    for x in A:
        x["sig"] = shell.signals(x, pr.get(x["userId"]))
    return A


@cache
def ages():
    """group -> note age in days at fetch (= accounts.py)."""
    nf, out = notes_first(), defaultdict(list)
    for x in feats():
        n = nf[x["noteId"]]["note"]
        if n.get("time"): out[x["group"]].append((nf[x["noteId"]]["fetchedAt"] - n["time"]) / 86400000)
    return out


@cache
def eng_models():
    """= accounts.py section 3: OLS log(y+1) ~ group + log fans + log age + video + img, author-clustered SE."""
    import statsmodels.formula.api as smf
    nf, E = notes_first(), []
    for x in feats():
        if x["fans"] is None or x["group"] not in TESTED: continue
        n = nf[x["noteId"]]["note"]
        age = max((nf[x["noteId"]]["fetchedAt"] - (n.get("time") or 0)) / 86400000, 0.04)
        E.append(dict(group=x["group"], ll=math.log1p(x["likes"]), lc=math.log1p(x["comments"]), lf=math.log1p(x["fans"]),
                      la=math.log(age), video=int(bool(x["video"])), img=x["img"] or 0, uid=x["userId"]))
    df = pd.DataFrame(E)
    df["group"] = pd.Categorical(df["group"], categories=["control"] + FOCUS)
    return {y: smf.ols(f"{y} ~ C(group) + lf + la + video + img", df).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df["uid"])[0]})
            for y in ("ll", "lc")}


@cache
def gate():
    """gatekeep.load(): content codes (content.py) + threshold codes + first-screen comment variables, all groups."""
    import gatekeep
    df, raw = gatekeep.load()
    return df, raw, gatekeep


@cache
def cm_notes():
    """comments.load() notes with feat, v0.3 score and age (= comments.py main)."""
    import comments as CM
    _, raw, _ = gate()
    pr = profiles_last()
    ns = list(raw.values())
    for n in ns:
        n["feat"] = analyze.features(n["raw"], pr.get(n["uid"]), n["group"])
        n["shell"] = shell.score(n["feat"], pr.get(n["uid"]))
        sg = shell.signals(n["feat"], pr.get(n["uid"]))
        n["s4"] = None if sg is None else sum(sg) - sg[2]  # score without "author never replied": not circular for reply models
        n["age_d"] = max((n["fetched"] - n["t"]) / 86400, 1 / 24) if n["t"] else None
        n["lure"] = {k for c in n["cs"] for k in CM.lure_hits(c.get("text"))}
    return ns, CM


@cache
def k5_models():
    """= comments.py 4.1, dating only: NB comments ~ band + controls; logit author first-screen reply ~ band + controls."""
    import statsmodels.formula.api as smf
    ns, CM = cm_notes()
    elig = lambda n: any(c["layer"] == "other" for c in n["cs"])
    d = pd.DataFrame([{"ncom": n["ncom"], "lk": np.log1p(n["likes"]), "lf": np.log1p(n["feat"]["fans"] or 0), "la": np.log(n["age_d"]),
                       "video": int(bool(n["feat"]["video"])), "band": CM.bucket(n["shell"]), "rep": int(any(c["layer"] == "author" for c in n["cs"])),
                       "el": elig(n), "lc": np.log1p(n["ncom"]), "uid": n["uid"],
                       "band4": "0–1" if n["s4"] <= 1 else "2" if n["s4"] == 2 else "3–4"}
                      for n in ns if n["group"] == "dating" and n["shell"] is not None and n["age_d"]])
    d["band"] = pd.Categorical(d["band"], categories=["0–1 分", "2–3 分", "4–5 分"])
    d["band4"] = pd.Categorical(d["band4"], categories=["0–1", "2", "3–4"])
    fit = lambda fn, f, dd: fn(f, dd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["uid"])[0]}, disp=0, maxiter=200)
    return dict(nb=fit(smf.negativebinomial, "ncom ~ C(band) + lk + lf + la + video", d), lg=fit(smf.logit, "rep ~ C(band) + lc + lf + la", d[d["el"]]),
                lg4=fit(smf.logit, "rep ~ C(band4) + lc + lf + la", d[d["el"]]), d=d)


@cache
def deletion_items():
    import deletion
    latest, items = deletion.load_items()
    return latest, items, deletion


# ---------------------------------------------------------------- compute helpers
def n_notes(g): return lambda: dict(v=sum(x["group"] == g for x in feats()))
def n_auth(g): return lambda: dict(v=sum(x["group"] == g for x in authors()))


def sig_share(g, i):
    def f():
        v = [x["sig"][i] for x in authors() if x["group"] == g and x["sig"] is not None]
        return P(sum(v), len(v))
    return f


def le3(g):
    def f():
        v = [x["posted"] <= 3 for x in authors() if x["group"] == g and x["posted"] is not None]
        return P(sum(v), len(v))
    return f


def band_share(g, b):
    def f():
        v = [shell.band(sum(x["sig"])) for x in authors() if x["group"] == g and x["sig"] is not None]
        return P(sum(s == BANDS[b] for s in v), len(v))
    return f


def band45_ratio():
    d, c = band_share("dating", "45")(), band_share("control", "45")()
    return dict(v=d["v"] / c["v"], n=d["n"] + c["n"])


def band45_sensmin():
    pr = profiles_last()
    def share(g, cuts):
        v = [shell.score(x, pr.get(x["userId"]), **cuts) for x in authors() if x["group"] == g]
        v = [s for s in v if s is not None]
        return sum(s >= 4 for s in v) / len(v)
    grid = [dict(fan_cut=f, old_days=d) for f, d in ((50, 180), (30, 180), (100, 180), (50, 90), (50, 365))]  # = accounts.py
    return dict(v=min(share("dating", c) / share("control", c) for c in grid))


def eng(y, g):
    def f():
        m = eng_models()[y]; t = f"C(group)[T.{g}]"; lo, hi = m.conf_int().loc[t]
        return dict(v=math.exp(m.params[t]), lo=math.exp(lo), hi=math.exp(hi), n=int(m.nobs))
    return f


def k5(kind):
    def f():
        m = k5_models()[kind]; t = "C(band4)[T.3–4]" if kind == "lg4" else "C(band)[T.4–5 分]"; lo, hi = m.conf_int().loc[t]
        return dict(v=math.exp(m.params[t]), lo=math.exp(lo), hi=math.exp(hi), n=int(m.nobs))
    return f


def k5_reply(b, four=False):
    def f():
        d = k5_models()["d"]; d = d[d["el"] & ((d["band4"] == b) if four else (d["band"] == f"{BANDS[b]} 分"))]
        return P(int(d.rep.sum()), len(d))
    return f


EXPLICIT = ["L1 群聊口令", "L3 拆字变形（丝 安排分配✔️象）", "L4 群名/进群邀约（无口令）"]


def lead_share(g):
    def f():
        ns, _ = cm_notes(); xs = [n for n in ns if n["group"] == g]
        return P(sum(bool(n["lure"] & set(EXPLICIT)) for n in xs), len(xs))
    return f


def lead_kind(kind):
    def f():
        ns, _ = cm_notes()
        return dict(v=sum(kind in n["lure"] for n in ns if n["group"] == "dating"), n=sum(n["group"] == "dating" for n in ns))
    return f


def lead_by(who):
    """dating notes with an explicit entry posted by the author (pinned/author reply) or by other accounts."""
    def f():
        ns, CM = cm_notes(); k = 0
        for n in ns:
            if n["group"] != "dating": continue
            lay = {c["layer"] for c in n["cs"] if set(CM.lure_hits(c.get("text"))) & set(EXPLICIT)}
            k += bool(lay - {"other"}) if who == "own" else "other" in lay
        return dict(v=k, n=sum(n["group"] == "dating" for n in ns))
    return f


def l3_gd():
    ns, CM = cm_notes()
    ips = [c.get("ip") for n in ns for c in n["cs"] if EXPLICIT[1] in CM.lure_hits(c.get("text"))]
    return P(sum(i == "广东" for i in ips), len(ips))


def lead_band45(has):
    def f():
        ns, CM = cm_notes()
        xs = [n for n in ns if n["group"] == "dating" and bool(n["lure"] & set(EXPLICIT)) == has and n["shell"] is not None]
        return P(sum(CM.bucket(n["shell"]) == "4–5 分" for n in xs), len(xs))
    return f


def k2(extra):
    def f():
        ns, CM = cm_notes()
        fams = {**CM.FAMILIES, **CM.EXTRA} if extra else CM.FAMILIES
        xs = [n for n in ns if n["group"] == "dating"]
        hit = sum(any(c["layer"] == "pinned" and any(re.search(p, c.get("text") or "", re.I) for p in fams.values()) for c in n["cs"]) for n in xs)
        return P(hit, len(xs))
    return f


def fast(g):
    """Mean over notes of the share of other-user first-screen comments posted <1 h after the note (= comments.py 5.1)."""
    def f():
        ns, _ = cm_notes(); v = []
        for n in ns:
            if n["group"] != g: continue
            oc = [c for c in n["cs"] if c["layer"] == "other" and c.get("t") and n["t"]]
            if oc: v.append(sum((c["t"] / 1000 - n["t"]) < 3600 for c in oc) / len(oc))
        return dict(v=float(np.mean(v)), n=len(v))
    return f


def code_share(g, col, sub=None):
    def f():
        df, _, _ = gate(); s = df[df.group == g]
        if sub == "newkw":
            kw = {x["noteId"]: x["kw"] for x in feats()}
            s = s[s.noteId.map(kw).isin(NEW_KW)]
        elif sub in (0, 1):
            s = s[s.gender == sub]
        return P(int(s[col].sum()), len(s))
    return f


def max_amount(g):
    def f():
        df, _, _ = gate(); mx = [max(a for a, _ in xs) for xs in df[df.group == g].amounts if xs]
        return dict(v=float(np.median(mx)), n=len(mx))
    return f


def hostile(g):
    def f():
        df, _, gk = gate(); t = gk.group_hostility(df).set_index("group").loc[g]
        return dict(v=t.p, k=int(t.k), n=int(t.n), lo=t.lo, hi=t.hi)
    return f


def gone(g, young, key="group"):
    def f():
        _, items, D = deletion_items()
        xs = [x for x in items if x[key] == g and (x["age"] <= 14 or not young)]
        k, n, lo, hi = D.gone_rate(xs)
        return dict(v=k / n, k=k, n=n, lo=lo, hi=hi)
    return f


def not_listed(g):
    def f():
        _, items, _ = deletion_items(); xs = [x for x in items if x["group"] == g]
        return P(sum(x["st"] == "not_listed" for x in xs), len(xs))
    return f


def rc(what):
    def f():
        latest, items, D = deletion_items()
        if what == "rows":
            return dict(v=sum(1 for r in analyze.rows("rechecks.jsonl") if r["at"] <= D.RECHECK_CUTOFF))
        if what == "notes": return dict(v=len(latest))
        if what == "matched": return dict(v=len(items))
        if what == "decidable": return dict(v=sum(x["st"] in ("alive", "gone") for x in items))
        if what == "share": return P(len(latest), len(feats()))
    return f


# ---------------------------------------------------------------- registry
R = []  # (id, unit, definition, fn)


def reg(id_, unit, definition, fn): R.append((id_, unit, definition, fn))


reg("n.notes", "n", "成功打开并去重的笔记数（data/features.jsonl 行数）", lambda: dict(v=len(feats())))
for g in G: reg(f"n.notes.{g}", "n", f"{ZH[g]}组笔记数（按 cards.jsonl 首个分组）", n_notes(g))
reg("n.nogroup", "n", "没有分组的笔记数（group 不在 8 组里）", lambda: dict(v=sum(x["group"] not in G for x in feats())))
reg("n.newkw", "n", "来自 5 个新对立词（上嫁、下嫁、慕强、女生 慕强、扶贫式恋爱）的笔记数，不分组", lambda: dict(v=sum(x["kw"] in NEW_KW for x in feats())))
reg("n.authors", "n", "作者数（每位作者只取第一次抓到的那篇）", lambda: dict(v=len(authors())))
for g in G: reg(f"n.authors.{g}", "n", f"{ZH[g]}组作者数（按该作者第一篇的分组）", n_auth(g))
reg("n.comments", "n", "首屏评论条数（含楼中楼，全样本）", lambda: dict(v=sum(len(n["cs"]) for n in cm_notes()[0])))
for g in TESTED: reg(f"age.{g}", "days", f"{ZH[g]}组笔记被抓到时的帖龄中位数（天，按帖）", (lambda g: lambda: dict(v=float(np.median(ages()[g])), n=len(ages()[g])))(g))

for i, short in enumerate(["fans50", "noold", "noreply", "nogender", "ontopic"]):
    for g in ("dating", "conflict", "control"):
        reg(f"sig.{short}.{g}", "pct", f"{ZH[g]}组作者中命中小号信号“{shell.NAMES[i]}”的比例（按作者，分母=有主页数据的作者）", sig_share(g, i))
for g in ("dating", "control"):
    reg(f"acc.le3.{g}", "pct", f"{ZH[g]}组作者主页只有 1–3 篇笔记的比例（v0.5 旧口径，按作者）", le3(g))
for g in ("dating", "control"):
    reg(f"acc.span.{g}", "days", f"{ZH[g]}组作者主页最早到最新一篇的间隔中位数（天，按作者；主页最多约 60 篇）",
        (lambda g: lambda: (lambda v: dict(v=float(np.median(v)), n=len(v)))([x["span_d"] for x in authors() if x["group"] == g and x["span_d"] is not None]))(g))
    reg(f"acc.late.{g}", "pct", f"{ZH[g]}组作者注册一年后才发第一篇的比例（已撤销的信号，只作对照）",
        (lambda g: lambda: (lambda v: P(sum(v), len(v)))([x["first_post_gap_d"] > 365 for x in authors() if x["group"] == g and x["first_post_gap_d"] is not None]))(g))
for g in TESTED:
    for b in BANDS:
        reg(f"band.{b}.{g}", "pct", f"{ZH[g]}组作者小号评分 {BANDS[b]} 分的比例（v0.3 五项信号，按作者）", band_share(g, b))
reg("band.45.ratio", "x", "小号评分 4–5 分比例：相亲组作者 ÷ 对照组作者", band45_ratio)
reg("band.45.ratio.sensmin", "x", "敏感性：粉丝阈值 30/50/100、旧帖天数 90/180/365 这 5 套口径下，4–5 分比例相亲÷对照的最小值", band45_sensmin)
reg("n.keywords", "n", "keywords.json 里的搜索词总数（含 5 个新对立词）", lambda: dict(v=sum(len(v) for v in json.load(open(f"{ROOT}/keywords.json")).values())))

for g in FOCUS:
    reg(f"reg.likes.{g}", "x", f"{ZH[g]}帖点赞是对照帖的倍数（OLS，控制粉丝、帖龄、视频、图片数，按作者聚类，e^β）", eng("ll", g))
    reg(f"reg.comments.{g}", "x", f"{ZH[g]}帖评论是对照帖的倍数（同上模型，因变量 log(评论+1)）", eng("lc", g))
reg("k5.irr.dating", "x", "相亲帖内：评分 4–5 分 vs 0–1 分作者的评论数倍数（负二项，控制赞、粉丝、帖龄、视频，按作者聚类）", k5("nb"))
reg("k5.or.dating", "x", "相亲帖内：评分 4–5 分 vs 0–1 分作者首屏回话的优势比（logistic，控制总评论、粉丝、帖龄；只用有他人评论的帖）", k5("lg"))
reg("k5.or4.dating", "x", "同上，但评分去掉“作者一条没回”这一项（4 项，3–4 vs 0–1），避免拿回话去解释回话", k5("lg4"))
for b in ("3–4", "0–1"):
    reg(f"k5.reply4.{b[0]}.dating", "pct", f"相亲帖内：4 项评分（不含“作者没回”）{b} 分的帖首屏能看到作者回话的比例", k5_reply(b, True))
for b in ("45", "01"):
    reg(f"k5.reply.{b}.dating", "pct", f"相亲帖内：评分 {BANDS[b]} 分作者的帖首屏能看到作者回话的比例（分母=首屏有他人评论的帖）", k5_reply(b))

for g in TESTED:
    reg(f"lead.{g}", "pct", f"{ZH[g]}组笔记首屏评论里有显性导流入口（群聊口令、拆字暗号、群名/进群邀约）的比例（按帖）", lead_share(g))
for kind, short in zip(EXPLICIT, ("L1", "L3", "L4")):
    reg(f"lead.dating.{short}", "n", f"相亲组首屏出现“{kind}”的帖数（下限）", lead_kind(kind))
reg("lead.dating.own", "n", "相亲组里作者本人在置顶或回复里发显性导流的帖数", lead_by("own"))
reg("lead.dating.third", "n", "相亲组里由其他账号在评论里发显性导流的帖数", lead_by("third"))
reg("lead.L3.gd", "pct", "拆字暗号评论中 IP 属地为广东的比例（全样本，按评论条）", l3_gd)
reg("lead.band45.with", "pct", "相亲组有显性导流的帖里，作者小号评分 4–5 分的比例（按帖）", lead_band45(True))
reg("lead.band45.without", "pct", "相亲组没有显性导流的帖里，作者小号评分 4–5 分的比例（按帖）", lead_band45(False))
reg("k2.dating.p6", "pct", "相亲组置顶命中 6 种事先列的套话（P1–P6）的帖占比（分母=全部相亲帖）", k2(False))
reg("k2.dating.p10", "pct", "相亲组置顶命中 10 种套话（P1–P6 加数据里找出的 X1–X4）的帖占比", k2(True))
for g in ("dating", "conflict", "control"):
    reg(f"fast.{g}", "pct", f"{ZH[g]}组首屏他人评论中发帖后 1 小时内发出的比例（先按帖算，再取帖均）", fast(g))

for g in ("conflict", "control"):
    reg(f"money.v6.{g}", "pct", f"{ZH[g]}组标题+正文命中“谈钱”词表（V6）的比例（按帖）", code_share(g, "V6 金钱化叙事"))
reg("money.v6.conflict_newkw", "pct", "对立组里来自 5 个新词（上嫁等，搜索词不含钱）的笔记命中 V6 的比例", code_share("conflict", "V6 金钱化叙事", "newkw"))
reg("money.t3.conflict", "pct", "对立组写出具体金额（T3）的比例（按帖）", code_share("conflict", "has_amount"))
reg("money.max.conflict", "yuan", "对立组有金额的帖，每帖最大金额的中位数（元）", max_amount("conflict"))
reg("money.v5.conflict", "pct", "对立组用“男的都”“普信男”等概括整个异性群体（V5）的比例", code_share("conflict", "V5 异性群体指代"))
reg("money.boost.conflict", "pct", "对立组命中“抬身价”词表（配得感、很多人追、颜值 N 分）的比例", code_share("conflict", "抬身价"))
for col, short in (("G1 卡身高", "height"), ("G2 卡颜", "looks"), ("G3 卡钱", "income")):
    reg(f"gate.{short}.dating", "pct", f"相亲组对另一半提出“{col[3:]}”要求的帖占比（gatekeep.py 语境规则）", code_share("dating", col))
for g in ("dating", "conflict", "threshold"):
    reg(f"gate.any.{g}", "pct", f"{ZH[g]}组设硬门槛（身高、外貌、收入任一，G1–G3）的帖占比", code_share(g, "门槛 G1–G3"))
reg("gate.female.dating", "pct", "相亲组女性作者（主页性别=女）的帖设门槛的比例", code_share("dating", "门槛 G1–G3", 1))
reg("gate.male.dating", "pct", "相亲组男性作者的帖设门槛的比例", code_share("dating", "门槛 G1–G3", 0))
for g in TESTED:
    reg(f"host.{g}", "pct", f"{ZH[g]}组首屏至少有 1 条他人敌意评论的帖占比（分母=有他人首屏评论的帖）", hostile(g))

for g in TESTED:
    reg(f"del14.{g}", "pct", f"{ZH[g]}组复查时发帖 ≤14 天的笔记中已不见的比例（主结果；分母=可判定的 alive+gone）", gone(g, True))
for g in ("dating", "threshold", "buddy"):
    reg(f"del14.ratio.{g}", "x", f"{ZH[g]}组 ≤14 天不见的比例 ÷ 对照组（del14.{g} / del14.control）",
        (lambda g: lambda: (lambda a, c: dict(v=a["v"] / c["v"], n=a["n"] + c["n"]))(gone(g, True)(), gone("control", True)()))(g))
for b in BANDS:
    reg(f"del14.band.{b}", "pct", f"作者小号评分 {BANDS[b]} 分的笔记，复查时 ≤14 天已不见的比例（按帖）", gone(BANDS[b], True, "band"))
reg("del14.ratio.band", "x", "评分 0–1 分笔记 ≤14 天不见的比例 ÷ 评分 4–5 分（del14.band.01 / del14.band.45）",
    lambda: (lambda a, c: dict(v=a["v"] / c["v"], n=a["n"] + c["n"]))(gone("0–1", True, "band")(), gone("4–5", True, "band")()))
for g in TESTED:
    reg(f"delall.{g}", "pct", f"{ZH[g]}组全部帖龄的笔记已不见的比例（次要结果，帖龄混杂）", gone(g, False))
for g in TESTED:
    reg(f"notlisted.{g}", "pct", f"{ZH[g]}组复查笔记中，第一次看作者主页时就不在主页上的比例（无法判定删帖）", not_listed(g))
reg("rc.rows", "n", "截止时间前的复查记录行数（含失败）", rc("rows"))
reg("rc.notes", "n", "截止时间前复查过的笔记数（有成功主页快照）", rc("notes"))
reg("rc.matched", "n", "其中能对上特征和第一次主页快照的笔记数", rc("matched"))
reg("rc.decidable", "n", "其中可判定在或不在（alive+gone）的笔记数", rc("decidable"))
reg("rc.share", "pct", "复查覆盖率：复查过的笔记 ÷ 全部笔记", rc("share"))

# ---- score self-check (analysis/score_check.py; same author rows as authors(), dating vs control, author level)
import score_check as SC


@cache
def sc_rows():
    ns, CM = cm_notes()
    return SC.behaviours(authors(), notes_first(), ns, CM, EXPLICIT)


def sc_phi(i, j):
    return lambda: dict(v=float(SC.phi(authors())[i, j]), n=len(SC.dc(authors())[0]))


for i, short in enumerate(SC.SHORT):
    reg(f"sig.{short}.ratio", "x", f"信号“{shell.NAMES[i]}”命中比例：相亲组作者 ÷ 对照组作者（sig.{short}.dating / sig.{short}.control）",
        (lambda i: lambda: (lambda r: dict(v=r[0], n=r[2] + r[4]))(SC.sig_ratio(authors(), i)))(i))
for i, short in enumerate(SC.SHORT):
    reg(f"s45.{short}", "pct", f"相亲组评分 4–5 分的作者中命中“{shell.NAMES[i]}”的比例", (lambda i: lambda: P(*SC.in45(authors(), i)))(i))
for i, short in enumerate(SC.SHORT):
    reg(f"loo.{short}.ratio", "x", f"去掉“{shell.NAMES[i]}”，剩下 4 项命中 ≥3 项（最多漏一项）的比例：相亲组作者 ÷ 对照组作者",
        (lambda i: lambda: (lambda r: dict(v=r[0], n=r[2] + r[4]))(SC.loo(authors(), i)))(i))
reg("loo.ontopic.ratio4", "x", "去掉“其他笔记八成以上是两性题材”，剩下 4 项全中的比例：相亲组作者 ÷ 对照组作者",
    lambda: (lambda r: dict(v=r[0], n=r[2] + r[4]))(SC.loo(authors(), 4, cut=4)))
reg("phi.fans50_noold.dating", "x", "相亲组作者中“粉丝关注都 <50”与“无半年旧帖”的 phi 系数（0 无关，1 完全同步）", sc_phi(0, 1))
reg("phi.fans50_nogender.dating", "x", "相亲组作者中“粉丝关注都 <50”与“性别未设置”的 phi 系数", sc_phi(0, 3))
reg("phi.noreply_max.dating", "x", "相亲组作者中“作者没回”与其余 4 项 phi 系数的最大值",
    lambda: dict(v=float(max(SC.phi(authors())[2, j] for j in (0, 1, 3, 4))), n=len(SC.dc(authors())[0])))
for g in ("dating", "control"):
    for s in range(6):
        reg(f"dist.{s}.{g}", "pct", f"{ZH[g]}组作者小号评分恰好 {s} 分的比例（按作者）", (lambda g, s: lambda: P(*SC.dist(authors(), g, s)))(g, s))
VAL = {"img": "头像或本帖图片与另一账号的照片类图片几乎相同（phash ≤6 位，排除默认头像、文字卡片和通用图）",
       "tpl": "本帖与另一账号的某篇笔记有 ≥2 个 ≥8 字的相同分句",
       "own": "作者本人在置顶或回复里发显性导流入口", "third": "其他账号在本帖首屏评论发显性导流入口",
       "bio": "简介自称“本人/小号/非中介/不是中介/真人”", "any": "有任一作者侧行为证据（图片复用、共用文案、本人发入口）"}
for key, d in VAL.items():
    for b in BANDS:
        reg(f"val.{key}.{b}", "pct", f"相亲组评分 {BANDS[b]} 分的作者中，{d}的比例（按作者第一篇）",
            (lambda key, b: lambda: P(*SC.val_share(sc_rows(), key, b)))(key, b))
reg("val.any.rr", "x", "有任一作者侧行为证据的比例：相亲组 4–5 分作者 ÷ 0–1 分作者（Katz 95% CI）",
    lambda: (lambda a, c: (lambda r: dict(v=r[0], lo=r[1], hi=r[2], n=a[1] + c[1]))(SC.risk_ratio(*a, *c)))(
        SC.val_share(sc_rows(), "any", "45"), SC.val_share(sc_rows(), "any", "01")))
FAIL = {"posted1": "主页只有被抽到的这一篇", "lurk": "注册一年以上才发第一篇（先刷后发）",
        "varied": "另有 ≥2 篇笔记且不到一半是两性题材", "anyreal": "有任一真人迹象（先刷后发、题材杂、简介自称本人等）"}
for key, d in FAIL.items():
    for b in ("45", "01"):
        reg(f"fail.{key}.{b}", "pct", f"相亲组评分 {BANDS[b]} 分的作者中，{d}的比例",
            (lambda key, b: lambda: P(*SC.fail(authors(), profiles_last(), key, b)))(key, b))
reg("fail.posted1.reach45", "pct", "相亲组里主页只有一篇的作者，评分落进 4–5 分的比例", lambda: P(*SC.posted1_reach45(authors())))

# ---------------------------------------------------------------- extra registry modules
# Each report/regs/<topic>.py defines register(reg, H, why) where H is this module's namespace (helpers like
# feats(), authors(), P(), wilson(), G, ZH) and why(id_prefix, text) adds a reading. Lets several analyses add
# numbers without editing this file. A module that fails to import is reported and skipped, never fatal.
import glob as _glob, importlib.util as _ilu
WHY_EXTRA = {}
FAM_EXTRA = []  # (id prefix, section title) from regs modules: set FAM_EXTRA via H["FAM_EXTRA"].append(...)
for _p in sorted(_glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "regs", "*.py"))):
    try:
        _spec = _ilu.spec_from_file_location(f"regs_{os.path.basename(_p)[:-3]}", _p)
        _m = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_m)
        _m.register(reg, globals(), lambda k, t: WHY_EXTRA.__setitem__(k, t))
    except Exception as _e:
        print(f"WARN regs/{os.path.basename(_p)} skipped: {str(_e)[:200]}", file=sys.stderr)


# ---------------------------------------------------------------- stored values (rewritten by --freeze)
# STORED-BEGIN
STORED = {
    "n.notes": {"v": 10423},
    "n.notes.dating": {"v": 1394},
    "n.notes.conflict": {"v": 1791},
    "n.notes.threshold": {"v": 1240},
    "n.notes.buddy": {"v": 1324},
    "n.notes.relation": {"v": 2187},
    "n.notes.wealth": {"v": 887},
    "n.notes.consume": {"v": 246},
    "n.notes.control": {"v": 1354},
    "n.nogroup": {"v": 0},
    "n.newkw": {"v": 419},
    "n.authors": {"v": 9634},
    "n.authors.dating": {"v": 1366},
    "n.authors.conflict": {"v": 1624},
    "n.authors.threshold": {"v": 1128},
    "n.authors.buddy": {"v": 1289},
    "n.authors.relation": {"v": 1965},
    "n.authors.wealth": {"v": 815},
    "n.authors.consume": {"v": 237},
    "n.authors.control": {"v": 1210},
    "n.comments": {"v": 118254},
    "age.dating": {"v": 16.672232951388892, "n": 1394},
    "age.conflict": {"v": 152.5300567013889, "n": 1791},
    "age.threshold": {"v": 35.01137302083333, "n": 1240},
    "age.buddy": {"v": 7.266842829861111, "n": 1324},
    "age.relation": {"v": 69.7304583449074, "n": 2187},
    "age.wealth": {"v": 109.38029355324075, "n": 887},
    "age.control": {"v": 55.616297430555555, "n": 1354},
    "sig.fans50.dating": {"v": 0.4882869692532943, "k": 667, "n": 1366, "lo": 0.46184919839182753, "hi": 0.5147904340313663},
    "sig.fans50.conflict": {"v": 0.33004926108374383, "k": 536, "n": 1624, "lo": 0.3076038135114988, "hi": 0.35329682456421285},
    "sig.fans50.control": {"v": 0.11074380165289256, "k": 134, "n": 1210, "lo": 0.09427887324412557, "hi": 0.12967249770739994},
    "sig.noold.dating": {"v": 0.7408491947291361, "k": 1012, "n": 1366, "lo": 0.716960417610859, "hi": 0.7633871406872206},
    "sig.noold.conflict": {"v": 0.5788177339901478, "k": 940, "n": 1624, "lo": 0.5546455582913029, "hi": 0.6026179139054685},
    "sig.noold.control": {"v": 0.34049586776859503, "k": 412, "n": 1210, "lo": 0.3143376142263945, "hi": 0.3676636906433389},
    "sig.noreply.dating": {"v": 0.43265007320644217, "k": 591, "n": 1366, "lo": 0.4066017071429682, "hi": 0.4590761792903955},
    "sig.noreply.conflict": {"v": 0.40701970443349755, "k": 661, "n": 1624, "lo": 0.38337265093042844, "hi": 0.4311055967124428},
    "sig.noreply.control": {"v": 0.25041322314049586, "k": 303, "n": 1210, "lo": 0.22681742654658693, "hi": 0.27558876034802177},
    "sig.nogender.dating": {"v": 0.5102489019033675, "k": 697, "n": 1366, "lo": 0.4837478445632752, "hi": 0.5366924770664304},
    "sig.nogender.conflict": {"v": 0.43903940886699505, "k": 713, "n": 1624, "lo": 0.41507490489093046, "hi": 0.4632916283318791},
    "sig.nogender.control": {"v": 0.3181818181818182, "k": 385, "n": 1210, "lo": 0.2925486236512192, "hi": 0.3449658171329329},
    "sig.ontopic.dating": {"v": 0.05197657393850659, "k": 71, "n": 1366, "lo": 0.041410919185108835, "hi": 0.06505502100204978},
    "sig.ontopic.conflict": {"v": 0.02894088669950739, "k": 47, "n": 1624, "lo": 0.021833313544955088, "hi": 0.03827171590402844},
    "sig.ontopic.control": {"v": 0.0049586776859504135, "k": 6, "n": 1210, "lo": 0.0022745285903318056, "hi": 0.010776153362882146},
    "acc.le3.dating": {"v": 0.6149341142020498, "k": 840, "n": 1366, "lo": 0.5888409546464292, "hi": 0.6403826522009829},
    "acc.le3.control": {"v": 0.09173553719008265, "k": 111, "n": 1210, "lo": 0.07673789931275501, "hi": 0.10931725408438639},
    "acc.span.dating": {"v": 7.30306712962963, "n": 1346},
    "acc.late.dating": {"v": 0.6924219910846954, "k": 932, "n": 1346, "lo": 0.6672493314832019, "hi": 0.7164994388742868},
    "acc.span.control": {"v": 298.0566087962963, "n": 1175},
    "acc.late.control": {"v": 0.8468085106382979, "k": 995, "n": 1175, "lo": 0.8250869974255545, "hi": 0.8662697527987896},
    "band.01.dating": {"v": 0.3052708638360176, "k": 417, "n": 1366, "lo": 0.28142355092563176, "hi": 0.33021033810996336},
    "band.23.dating": {"v": 0.5226939970717424, "k": 714, "n": 1366, "lo": 0.4961797030131767, "hi": 0.5490810091668856},
    "band.45.dating": {"v": 0.1720351390922401, "k": 235, "n": 1366, "lo": 0.15294763036578446, "hi": 0.19296207748363886},
    "band.01.conflict": {"v": 0.4328817733990148, "k": 703, "n": 1624, "lo": 0.4089703393670698, "hi": 0.4571099850903671},
    "band.23.conflict": {"v": 0.48091133004926107, "k": 781, "n": 1624, "lo": 0.45668490721782196, "hi": 0.5052278456095224},
    "band.45.conflict": {"v": 0.08620689655172414, "k": 140, "n": 1624, "lo": 0.07351403260871964, "hi": 0.10085273835823061},
    "band.01.threshold": {"v": 0.3962765957446808, "k": 447, "n": 1128, "lo": 0.36813113935494274, "hi": 0.42512612456980087},
    "band.23.threshold": {"v": 0.5, "k": 564, "n": 1128, "lo": 0.4708710187213494, "hi": 0.5291289812786506},
    "band.45.threshold": {"v": 0.10372340425531915, "k": 117, "n": 1128, "lo": 0.0872545837198828, "hi": 0.12288214255670156},
    "band.01.buddy": {"v": 0.39720713731574864, "k": 512, "n": 1289, "lo": 0.37083805578603435, "hi": 0.424187081912034},
    "band.23.buddy": {"v": 0.5228859581070597, "k": 674, "n": 1289, "lo": 0.4955914824937359, "hi": 0.5500444302451847},
    "band.45.buddy": {"v": 0.07990690457719161, "k": 103, "n": 1289, "lo": 0.06632221678604684, "hi": 0.09598806293851238},
    "band.01.relation": {"v": 0.4727735368956743, "k": 929, "n": 1965, "lo": 0.4507735839883369, "hi": 0.49487973435244437},
    "band.23.relation": {"v": 0.48295165394402034, "k": 949, "n": 1965, "lo": 0.4609119553713962, "hi": 0.5050578794775041},
    "band.45.relation": {"v": 0.044274809160305344, "k": 87, "n": 1965, "lo": 0.03603427260586773, "hi": 0.05429370074309783},
    "band.01.wealth": {"v": 0.5668711656441717, "k": 462, "n": 815, "lo": 0.5326170110055356, "hi": 0.6004978903295569},
    "band.23.wealth": {"v": 0.3901840490797546, "k": 318, "n": 815, "lo": 0.3572848106194142, "hi": 0.42411365416057134},
    "band.45.wealth": {"v": 0.04294478527607362, "k": 35, "n": 815, "lo": 0.031038578020841135, "hi": 0.05913938991820476},
    "band.01.control": {"v": 0.7123966942148761, "k": 862, "n": 1210, "lo": 0.686251745387926, "hi": 0.7371972942414964},
    "band.23.control": {"v": 0.271900826446281, "k": 329, "n": 1210, "lo": 0.24758189622887009, "hi": 0.29766349311852075},
    "band.45.control": {"v": 0.015702479338842976, "k": 19, "n": 1210, "lo": 0.010075353567144082, "hi": 0.024394929612460883},
    "band.45.ratio": {"v": 10.955922015874238, "n": 2576},
    "band.45.ratio.sensmin": {"v": 9.184326115434999},
    "n.keywords": {"v": 139},
    "reg.likes.dating": {"v": 0.8103900402560695, "lo": 0.7090667760771503, "hi": 0.9261920590604263, "n": 9975},
    "reg.comments.dating": {"v": 1.7149417590956417, "lo": 1.4930237101042325, "hi": 1.969844964407653, "n": 9975},
    "reg.likes.conflict": {"v": 0.5677770239612734, "lo": 0.4897789377780474, "hi": 0.6581964312324285, "n": 9975},
    "reg.comments.conflict": {"v": 1.2565932312487007, "lo": 1.0825059148727108, "hi": 1.458677063215608, "n": 9975},
    "reg.likes.threshold": {"v": 0.8654270711187382, "lo": 0.7498813681141825, "hi": 0.9987766695799739, "n": 9975},
    "reg.comments.threshold": {"v": 1.9351343862439554, "lo": 1.6609400519836037, "hi": 2.2545937695653433, "n": 9975},
    "reg.likes.buddy": {"v": 0.4375249370424437, "lo": 0.37970390484766486, "hi": 0.5041509136199014, "n": 9975},
    "reg.comments.buddy": {"v": 1.8370266366837937, "lo": 1.5903971523788378, "hi": 2.121901978281406, "n": 9975},
    "reg.likes.relation": {"v": 0.951731708591655, "lo": 0.832274417196791, "hi": 1.0883348405561004, "n": 9975},
    "reg.comments.relation": {"v": 1.0707143197056754, "lo": 0.9357758105680551, "hi": 1.2251109095530655, "n": 9975},
    "reg.likes.wealth": {"v": 0.4582005008972183, "lo": 0.3847460025689098, "hi": 0.5456787013267517, "n": 9975},
    "reg.comments.wealth": {"v": 1.1508833371722929, "lo": 0.9635944679881854, "hi": 1.3745745744537357, "n": 9975},
    "k5.irr.dating": {"v": 0.9015861323231634, "lo": 0.684552470521375, "hi": 1.187429143858534, "n": 1394},
    "k5.or.dating": {"v": 0.008659398869812762, "lo": 0.004289227532663046, "hi": 0.01748221287294559, "n": 1296},
    "k5.or4.dating": {"v": 0.6449236484552447, "lo": 0.464689675122164, "hi": 0.895062951909744, "n": 1296},
    "k5.reply4.3.dating": {"v": 0.4528735632183908, "k": 197, "n": 435, "lo": 0.4067120803557433, "hi": 0.49986010152018984},
    "k5.reply4.0.dating": {"v": 0.5575396825396826, "k": 281, "n": 504, "lo": 0.5139046977783294, "hi": 0.6003041738933282},
    "k5.reply.45.dating": {"v": 0.05128205128205128, "k": 12, "n": 234, "lo": 0.029575637960101746, "hi": 0.08748325899900022},
    "k5.reply.01.dating": {"v": 0.7298701298701299, "k": 281, "n": 385, "lo": 0.683407041183302, "hi": 0.7717913333337008},
    "lead.dating": {"v": 0.05595408895265423, "k": 78, "n": 1394, "lo": 0.04506428604587202, "hi": 0.06928448921190743},
    "lead.conflict": {"v": 0.01060859854829704, "k": 19, "n": 1791, "lo": 0.006802003755772854, "hi": 0.01651006016779295},
    "lead.threshold": {"v": 0.041935483870967745, "k": 52, "n": 1240, "lo": 0.03212149529938905, "hi": 0.054578829774949884},
    "lead.buddy": {"v": 0.05060422960725076, "k": 67, "n": 1324, "lo": 0.040043457534632725, "hi": 0.06376521473194668},
    "lead.relation": {"v": 0.009602194787379973, "k": 21, "n": 2187, "lo": 0.006289014655592924, "hi": 0.014635118688756915},
    "lead.wealth": {"v": 0.010146561443066516, "k": 9, "n": 887, "lo": 0.005347186309648655, "hi": 0.019170598088944665},
    "lead.control": {"v": 0.003692762186115214, "k": 5, "n": 1354, "lo": 0.0015783273662399928, "hi": 0.008615394979456865},
    "lead.dating.L1": {"v": 27, "n": 1394},
    "lead.dating.L3": {"v": 24, "n": 1394},
    "lead.dating.L4": {"v": 27, "n": 1394},
    "lead.dating.own": {"v": 18, "n": 1394},
    "lead.dating.third": {"v": 61, "n": 1394},
    "lead.L3.gd": {"v": 0.9009009009009009, "k": 100, "n": 111, "lo": 0.8312216653336615, "hi": 0.9437597822545194},
    "lead.band45.with": {"v": 0.20512820512820512, "k": 16, "n": 78, "lo": 0.13039795219832023, "hi": 0.307539730452461},
    "lead.band45.without": {"v": 0.1702127659574468, "k": 224, "n": 1316, "lo": 0.15087464883977747, "hi": 0.19147060467606825},
    "k2.dating.p6": {"v": 0.020086083213773313, "k": 28, "n": 1394, "lo": 0.013933006438702314, "hi": 0.028876897676732995},
    "k2.dating.p10": {"v": 0.036585365853658534, "k": 51, "n": 1394, "lo": 0.027934926941953764, "hi": 0.04778285789895985},
    "fast.dating": {"v": 0.12546183376856107, "n": 1296},
    "fast.conflict": {"v": 0.16244344671177852, "n": 1586},
    "fast.control": {"v": 0.13713214230503393, "n": 1173},
    "money.v6.conflict": {"v": 0.4600781686208822, "k": 824, "n": 1791, "lo": 0.4371057372575143, "hi": 0.4832214875805176},
    "money.v6.control": {"v": 0.014032496307237814, "k": 19, "n": 1354, "lo": 0.009001693217208204, "hi": 0.021812993246286636},
    "money.v6.conflict_newkw": {"v": 0.17936117936117937, "k": 73, "n": 407, "lo": 0.14514021736605803, "hi": 0.21957822962517004},
    "money.t3.conflict": {"v": 0.1440536013400335, "k": 258, "n": 1791, "lo": 0.12855254684088688, "hi": 0.1610783039877192},
    "money.max.conflict": {"v": 300000.0, "n": 258},
    "money.v5.conflict": {"v": 0.02121719709659408, "k": 38, "n": 1791, "lo": 0.015496758749575793, "hi": 0.02898709158066685},
    "money.boost.conflict": {"v": 0.08375209380234507, "k": 150, "n": 1791, "lo": 0.07179643904295813, "hi": 0.09748952063190591},
    "gate.height.dating": {"v": 0.27116212338593976, "k": 378, "n": 1394, "lo": 0.2484775172878177, "hi": 0.2951044848240267},
    "gate.looks.dating": {"v": 0.13701578192252512, "k": 191, "n": 1394, "lo": 0.11995946331981591, "hi": 0.15606716071966134},
    "gate.income.dating": {"v": 0.024390243902439025, "k": 34, "n": 1394, "lo": 0.017505749279772557, "hi": 0.03388881937274406},
    "gate.any.dating": {"v": 0.3385939741750359, "k": 472, "n": 1394, "lo": 0.3142255139372186, "hi": 0.3638495659222328},
    "gate.any.conflict": {"v": 0.12004466778336124, "k": 215, "n": 1791, "lo": 0.10579974797740091, "hi": 0.1359160072992523},
    "gate.any.threshold": {"v": 0.20725806451612902, "k": 257, "n": 1240, "lo": 0.18561786531158123, "hi": 0.2307064621567023},
    "gate.female.dating": {"v": 0.3639705882352941, "k": 198, "n": 544, "lo": 0.3246235884977504, "hi": 0.40522526171780127},
    "gate.male.dating": {"v": 0.10317460317460317, "k": 13, "n": 126, "lo": 0.06129226990674776, "hi": 0.16853770190452083},
    "host.dating": {"v": 0.014660493827160493, "k": 19, "n": 1296, "lo": 0.00940538361359905, "hi": 0.022784279623220292},
    "host.conflict": {"v": 0.05737704918032787, "k": 91, "n": 1586, "lo": 0.046964959284965656, "hi": 0.06992811693317928},
    "host.threshold": {"v": 0.03926701570680628, "k": 45, "n": 1146, "lo": 0.029474729076336068, "hi": 0.05213779072003677},
    "host.buddy": {"v": 0.013227513227513227, "k": 15, "n": 1134, "lo": 0.008032237391819259, "hi": 0.021709567635894194},
    "host.relation": {"v": 0.028824833702882482, "k": 52, "n": 1804, "lo": 0.022048727589915808, "hi": 0.03760332779056105},
    "host.wealth": {"v": 0.02746566791510612, "k": 22, "n": 801, "lo": 0.018206786946859094, "hi": 0.04123530353738923},
    "host.control": {"v": 0.005967604433077579, "k": 7, "n": 1173, "lo": 0.0028936712829649904, "hi": 0.012266789530994561},
    "del14.dating": {"v": 0.13882863340563992, "k": 64, "n": 461, "lo": 0.11023939268535397, "hi": 0.17338732846636257},
    "del14.conflict": {"v": 0.046875, "k": 6, "n": 128, "lo": 0.021657844171923762, "hi": 0.09849752245094325},
    "del14.threshold": {"v": 0.14410480349344978, "k": 33, "n": 229, "lo": 0.10448645039444943, "hi": 0.1954663980992436},
    "del14.buddy": {"v": 0.1412556053811659, "k": 63, "n": 446, "lo": 0.11198868754662408, "hi": 0.1766495788352406},
    "del14.relation": {"v": 0.08808290155440414, "k": 34, "n": 386, "lo": 0.0637168484603978, "hi": 0.12056693458828321},
    "del14.wealth": {"v": 0.05333333333333334, "k": 4, "n": 75, "lo": 0.02093342774665432, "hi": 0.1292598715379856},
    "del14.control": {"v": 0.04721030042918455, "k": 11, "n": 233, "lo": 0.026563022790421286, "hi": 0.08254565670077352},
    "del14.ratio.dating": {"v": 2.9406428712285546, "n": 694},
    "del14.ratio.threshold": {"v": 3.0524017467248905, "n": 462},
    "del14.ratio.buddy": {"v": 2.992050550346514, "n": 679},
    "del14.band.01": {"v": 0.14982164090368608, "k": 126, "n": 841, "lo": 0.127295334587495, "hi": 0.17553243996066778},
    "del14.band.23": {"v": 0.08700102354145343, "k": 85, "n": 977, "lo": 0.07090665362627657, "hi": 0.1063304087525006},
    "del14.band.45": {"v": 0.03783783783783784, "k": 7, "n": 185, "lo": 0.018447429972747672, "hi": 0.0760310756060229},
    "del14.ratio.band": {"v": 3.959571938168846, "n": 1026},
    "delall.dating": {"v": 0.07229965156794425, "k": 83, "n": 1148, "lo": 0.0587019080538448, "hi": 0.08875020657535539},
    "delall.conflict": {"v": 0.020155038759689922, "k": 13, "n": 645, "lo": 0.011815909003576418, "hi": 0.03417600229465144},
    "delall.threshold": {"v": 0.08735632183908046, "k": 38, "n": 435, "lo": 0.06430512945597358, "hi": 0.11763178014061149},
    "delall.buddy": {"v": 0.10014513788098693, "k": 69, "n": 689, "lo": 0.07989963873970081, "hi": 0.12482462684066246},
    "delall.relation": {"v": 0.06174496644295302, "k": 46, "n": 745, "lo": 0.04660808780048039, "hi": 0.08137822718217178},
    "delall.wealth": {"v": 0.03076923076923077, "k": 10, "n": 325, "lo": 0.016797499676565474, "hi": 0.0557038780578462},
    "delall.control": {"v": 0.037694013303769404, "k": 17, "n": 451, "lo": 0.02366536640356069, "hi": 0.05953166431305182},
    "notlisted.dating": {"v": 0.027591349739000747, "k": 37, "n": 1341, "lo": 0.02008302705747645, "hi": 0.03779848626897478},
    "notlisted.conflict": {"v": 0.15085158150851583, "k": 124, "n": 822, "lo": 0.1280117734444287, "hi": 0.17693956573915393},
    "notlisted.threshold": {"v": 0.1195079086115993, "k": 68, "n": 569, "lo": 0.09537330981766985, "hi": 0.14874564607736093},
    "notlisted.buddy": {"v": 0.02059202059202059, "k": 16, "n": 777, "lo": 0.012714235279484598, "hi": 0.03318683518214986},
    "notlisted.relation": {"v": 0.1232583065380493, "k": 115, "n": 933, "lo": 0.1036961713524633, "hi": 0.14591005243171487},
    "notlisted.wealth": {"v": 0.15538847117794485, "k": 62, "n": 399, "lo": 0.12314552476546764, "hi": 0.19420378479900974},
    "notlisted.control": {"v": 0.11380597014925373, "k": 61, "n": 536, "lo": 0.08962416993129045, "hi": 0.14348400796893968},
    "rc.rows": {"v": 7294},
    "rc.notes": {"v": 5515},
    "rc.matched": {"v": 5469},
    "rc.decidable": {"v": 4518},
    "rc.share": {"v": 0.5291182960759858, "k": 5515, "n": 10423, "lo": 0.5195267131224024, "hi": 0.5386884234937301},
    "sig.fans50.ratio": {"v": 4.40915845370512, "n": 2576},
    "sig.noold.ratio": {"v": 2.17579496510256, "n": 2576},
    "sig.noreply.ratio": {"v": 1.727744516765, "n": 2576},
    "sig.nogender.ratio": {"v": 1.603639405982012, "n": 2576},
    "sig.ontopic.ratio": {"v": 10.481942410932161, "n": 2576},
    "s45.fans50": {"v": 0.9617021276595744, "k": 226, "n": 235, "lo": 0.9288297166704922, "hi": 0.9797227644249644},
    "s45.noold": {"v": 1.0, "k": 235, "n": 235, "lo": 0.983916281370656, "hi": 1.0},
    "s45.noreply": {"v": 0.9276595744680851, "k": 218, "n": 235, "lo": 0.8872156625104892, "hi": 0.9543467738959015},
    "s45.nogender": {"v": 0.9446808510638298, "k": 222, "n": 235, "lo": 0.9076678696643663, "hi": 0.9673895890865576},
    "s45.ontopic": {"v": 0.20425531914893616, "k": 48, "n": 235, "lo": 0.15766226598081315, "hi": 0.2603617207829266},
    "loo.fans50.ratio": {"v": 5.676337885080827, "n": 2576},
    "loo.noold.ratio": {"v": 9.864568081991216, "n": 2576},
    "loo.noreply.ratio": {"v": 6.200585651537335, "n": 2576},
    "loo.nogender.ratio": {"v": 8.779820859529755, "n": 2576},
    "loo.ontopic.ratio": {"v": 4.887994143484627, "n": 2576},
    "loo.ontopic.ratio4": {"v": 10.212729308414435, "n": 2576},
    "phi.fans50_noold.dating": {"v": 0.42733673205677325, "n": 1366},
    "phi.fans50_nogender.dating": {"v": 0.28319424932563086, "n": 1366},
    "phi.noreply_max.dating": {"v": 0.09832723514631923, "n": 1366},
    "dist.0.dating": {"v": 0.1054172767203514, "k": 144, "n": 1366, "lo": 0.09022401398066499, "hi": 0.1228236032756724},
    "dist.1.dating": {"v": 0.19985358711566617, "k": 273, "n": 1366, "lo": 0.17950209569917885, "hi": 0.2218884851451594},
    "dist.2.dating": {"v": 0.23865300146412885, "k": 326, "n": 1366, "lo": 0.21680108626355965, "hi": 0.26197071217894957},
    "dist.3.dating": {"v": 0.2840409956076135, "k": 388, "n": 1366, "lo": 0.26075820724977805, "hi": 0.3085350155528557},
    "dist.4.dating": {"v": 0.16544655929721816, "k": 226, "n": 1366, "lo": 0.1466849444653545, "hi": 0.1860845566221153},
    "dist.5.dating": {"v": 0.006588579795021962, "k": 9, "n": 1366, "lo": 0.003470119993314428, "hi": 0.012474395833719738},
    "dist.0.control": {"v": 0.3702479338842975, "k": 448, "n": 1210, "lo": 0.3434911764032736, "hi": 0.3978259472472349},
    "dist.1.control": {"v": 0.3421487603305785, "k": 414, "n": 1210, "lo": 0.31595426198934695, "hi": 0.36934236614598515},
    "dist.2.control": {"v": 0.19586776859504132, "k": 237, "n": 1210, "lo": 0.17448344991358913, "hi": 0.2191770692162652},
    "dist.3.control": {"v": 0.07603305785123966, "k": 92, "n": 1210, "lo": 0.06240389582574278, "hi": 0.09234568654821172},
    "dist.4.control": {"v": 0.015702479338842976, "k": 19, "n": 1210, "lo": 0.010075353567144082, "hi": 0.024394929612460883},
    "dist.5.control": {"v": 0.0, "k": 0, "n": 1210, "lo": 2.168404344971009e-19, "hi": 0.0031647121564180964},
    "val.img.01": {"v": 0.016786570743405275, "k": 7, "n": 417, "lo": 0.008154685672693089, "hi": 0.03424004147869184},
    "val.img.23": {"v": 0.029411764705882353, "k": 21, "n": 714, "lo": 0.019316316290677826, "hi": 0.04454382755780478},
    "val.img.45": {"v": 0.0425531914893617, "k": 10, "n": 235, "lo": 0.02327566802203059, "hi": 0.07654560646864597},
    "val.tpl.01": {"v": 0.03357314148681055, "k": 14, "n": 417, "lo": 0.020102333117565332, "hi": 0.0555590784503968},
    "val.tpl.23": {"v": 0.06582633053221289, "k": 47, "n": 714, "lo": 0.049861155272170346, "hi": 0.08643838220708445},
    "val.tpl.45": {"v": 0.059574468085106386, "k": 14, "n": 235, "lo": 0.035815410114506716, "hi": 0.0975008867207028},
    "val.own.01": {"v": 0.011990407673860911, "k": 5, "n": 417, "lo": 0.005132162955246145, "hi": 0.02775779721997387},
    "val.own.23": {"v": 0.012605042016806723, "k": 9, "n": 714, "lo": 0.006645480423462113, "hi": 0.02378109713389487},
    "val.own.45": {"v": 0.00425531914893617, "k": 1, "n": 235, "lo": 0.0007515636750901628, "hi": 0.02370591054038721},
    "val.third.01": {"v": 0.045563549160671464, "k": 19, "n": 417, "lo": 0.029360676070561007, "hi": 0.0700626529378134},
    "val.third.23": {"v": 0.037815126050420166, "k": 27, "n": 714, "lo": 0.026117050304077283, "hi": 0.05445987668996814},
    "val.third.45": {"v": 0.059574468085106386, "k": 14, "n": 235, "lo": 0.035815410114506716, "hi": 0.0975008867207028},
    "val.bio.01": {"v": 0.03597122302158273, "k": 15, "n": 417, "lo": 0.021918191687405098, "hi": 0.05849560336863949},
    "val.bio.23": {"v": 0.04341736694677871, "k": 31, "n": 714, "lo": 0.030753571929185233, "hi": 0.06096787716190205},
    "val.bio.45": {"v": 0.029787234042553193, "k": 7, "n": 235, "lo": 0.014502373186064697, "hi": 0.06019763454621214},
    "val.any.01": {"v": 0.06235011990407674, "k": 26, "n": 417, "lo": 0.04290128534360571, "hi": 0.08978872808134591},
    "val.any.23": {"v": 0.09943977591036414, "k": 71, "n": 714, "lo": 0.07958740281946798, "hi": 0.12357926724203804},
    "val.any.45": {"v": 0.09787234042553192, "k": 23, "n": 235, "lo": 0.06610503093011713, "hi": 0.14257506618029156},
    "val.any.rr": {"v": 1.569721767594108, "lo": 0.9167746273307983, "hi": 2.687712284133361, "n": 652},
    "fail.posted1.45": {"v": 0.6382978723404256, "k": 150, "n": 235, "lo": 0.575096029865734, "hi": 0.6970510266835964},
    "fail.posted1.01": {"v": 0.09832134292565947, "k": 41, "n": 417, "lo": 0.07330542557437153, "hi": 0.13067034017181692},
    "fail.lurk.45": {"v": 0.5404255319148936, "k": 127, "n": 235, "lo": 0.4765687886214882, "hi": 0.6029818894467776},
    "fail.lurk.01": {"v": 0.815347721822542, "k": 340, "n": 417, "lo": 0.7752863458049526, "hi": 0.8496520828778904},
    "fail.varied.45": {"v": 0.07234042553191489, "k": 17, "n": 235, "lo": 0.04565322610409853, "hi": 0.1127843374895107},
    "fail.varied.01": {"v": 0.750599520383693, "k": 313, "n": 417, "lo": 0.7069115410334522, "hi": 0.7897125334711644},
    "fail.anyreal.45": {"v": 0.6085106382978723, "k": 143, "n": 235, "lo": 0.5448412617433407, "hi": 0.6686895057030569},
    "fail.anyreal.01": {"v": 0.9592326139088729, "k": 400, "n": 417, "lo": 0.9356879981639391, "hi": 0.9743934398038513},
    "fail.posted1.reach45": {"v": 0.26785714285714285, "k": 150, "n": 560, "lo": 0.23285186305361616, "hi": 0.3060256069646323},
    "gd.fshare.dating": {"v": 0.8131699846860643, "k": 531, "n": 653, "lo": 0.7814743021015019, "hi": 0.8412025927679639},
    "gd.fshare.conflict": {"v": 0.8105625717566016, "k": 706, "n": 871, "lo": 0.7831968257957154, "hi": 0.8352009359304837},
    "gd.fshare.control": {"v": 0.83, "k": 664, "n": 800, "lo": 0.8024078511415792, "hi": 0.8544380905626746},
    "gd.male.all": {"v": 0.1202197337840693, "k": 1138, "n": 9466, "lo": 0.11382182364415153, "hi": 0.12692576106827608},
    "gd.claim.prec": {"v": 1.0, "k": 173, "n": 173, "lo": 0.9782773855954833, "hi": 0.9999999999999999},
    "gd.claim.cov.f": {"v": 0.2647058823529412, "k": 144, "n": 544, "lo": 0.2293758686011276, "hi": 0.3033356560960429},
    "gd.claim.cov.m": {"v": 0.23015873015873015, "k": 29, "n": 126, "lo": 0.16530051481234975, "hi": 0.3109838660193129},
    "gd.claim.unset.cov": {"v": 0.256011315417256, "k": 181, "n": 707, "lo": 0.22521980935172095, "hi": 0.28943990032198796},
    "gd.claim.unset.f": {"v": 0.8950276243093923, "k": 162, "n": 181, "lo": 0.8418738423542448, "hi": 0.931762120661593},
    "gd.claim.set.f": {"v": 0.8119402985074626, "k": 544, "n": 670, "lo": 0.7806045527282988, "hi": 0.8397194040842602},
    "gd.n.tests": {"v": 29},
    "gd.n.sig": {"v": 20},
    "gd.likes.all": {"v": 1.2962104956036091, "n": 5839, "lo": 1.1519951750864568, "hi": 1.4584797621108598},
    "gd.comments.all": {"v": 1.1236016446803796, "n": 5839, "lo": 0.9957827811762991, "hi": 1.2678273613419084},
    "gd.collects.all": {"v": 0.9967757172110914, "n": 5839, "lo": 0.8871465637066293, "hi": 1.1199522954475951},
    "gd.likes.dating": {"v": 1.631970352805452, "n": 670, "lo": 1.202621503787042, "hi": 2.2146013721267774},
    "gd.comments.dating": {"v": 1.7259725240809631, "n": 670, "lo": 1.266452749277642, "hi": 2.3522244754741615},
    "gd.likes.conflict": {"v": 1.4908106140490516, "n": 961, "lo": 1.0792843417485807, "hi": 2.0592500057589507},
    "gd.comments.conflict": {"v": 0.9739289055579857, "n": 961, "lo": 0.6874525358531046, "hi": 1.3797861868445562},
    "gd.reply.or": {"v": 1.1802193355700588, "n": 5148, "lo": 1.012331442954722, "hi": 1.3759502283045564},
    "gd.reply.f": {"v": 0.6382103990326481, "k": 2639, "n": 4135, "lo": 0.6234423124364823, "hi": 0.652721926124538},
    "gd.reply.m": {"v": 0.596248766041461, "k": 604, "n": 1013, "lo": 0.5657256836526214, "hi": 0.626044624597945},
    "gd.acc.fans.f": {"v": 165.0},
    "gd.acc.fans.m": {"v": 99.0},
    "gd.acc.follows.f": {"v": 49.0},
    "gd.acc.follows.m": {"v": 21.0},
    "gd.acc.fans.x": {"v": 1.3720089144979333, "n": 5399, "lo": 1.1325627852051932, "hi": 1.6620786821286466},
    "gd.acc.follows.x": {"v": 1.909196326570912, "n": 5399, "lo": 1.672721260064293, "hi": 2.179102221282082},
    "gd.acc.age.x": {"v": 1.368601908166699, "n": 5399, "lo": 1.2683701813357273, "hi": 1.4767543502678282},
    "gd.acc.s4hi.f": {"v": 0.08049753578972073, "k": 343, "n": 4261, "lo": 0.07270150061430816, "hi": 0.08904928554772842},
    "gd.acc.s4hi.dating.f": {"v": 0.1694915254237288, "k": 90, "n": 531, "lo": 0.13998022215497724, "hi": 0.2037505335460819},
    "gd.acc.fans50.f": {"v": 0.21051396385824925, "k": 897, "n": 4261, "lo": 0.19853678288528517, "hi": 0.22301264074037755},
    "gd.acc.s4hi.m": {"v": 0.11599297012302284, "k": 132, "n": 1138, "lo": 0.0986667041132826, "hi": 0.13590304000629386},
    "gd.acc.s4hi.dating.m": {"v": 0.20491803278688525, "k": 25, "n": 122, "lo": 0.1428295793380959, "hi": 0.2850219357767314},
    "gd.acc.fans50.m": {"v": 0.327768014059754, "k": 373, "n": 1138, "lo": 0.30111501876750724, "hi": 0.35557987790854995},
    "gd.acc.s4hi.u": {"v": 0.17752643225965084, "k": 722, "n": 4067, "lo": 0.16608867306311617, "hi": 0.18957279729051627},
    "gd.acc.s4hi.dating.u": {"v": 0.31850789096126253, "k": 222, "n": 697, "lo": 0.28499552407842704, "hi": 0.35400985036713867},
    "gd.acc.fans50.u": {"v": 0.4339808212441603, "k": 1765, "n": 4067, "lo": 0.4188180091500004, "hi": 0.449268231635322},
    "gd.acc.s4hi.or": {"v": 0.680905202459847, "n": 5399, "lo": 0.5481908327158731, "hi": 0.8457490842010947},
    "gd.acc.fans50.or": {"v": 0.5561225652845425, "n": 5399, "lo": 0.47939116252923714, "hi": 0.6451356048930049},
    "gd.acc.noreply.or": {"v": 0.9125829831941147, "n": 5399, "lo": 0.7932457662439276, "hi": 1.0498734902284705},
    "gd.del14.f": {"v": 0.1198547215496368, "k": 99, "n": 826, "lo": 0.09944639589047014, "hi": 0.14378254462008888},
    "gd.del14.m": {"v": 0.13087248322147652, "k": 39, "n": 298, "lo": 0.0972339847558672, "hi": 0.17390656412847683},
    "gd.del14.u": {"v": 0.09111617312072894, "k": 80, "n": 878, "lo": 0.0738205202180053, "hi": 0.11197416791085961},
    "gd.del14.or": {"v": 0.9948872289944145, "n": 1093, "lo": 0.6669348536145411, "hi": 1.4841038716927601},
    "gd.t3.or": {"v": 0.6666700549834111, "n": 5839, "lo": 0.5079572323405406, "hi": 0.8749731944236213},
    "gd.v6.or": {"v": 0.9505225218209011, "n": 5839, "lo": 0.7626627190518257, "hi": 1.1846561290055269},
    "gd.v6.dating.f": {"v": 0.07904411764705882, "k": 43, "n": 544, "lo": 0.05921080395971205, "hi": 0.10478090819381956},
    "gd.t3.dating.f": {"v": 0.03860294117647059, "k": 21, "n": 544, "lo": 0.025385243861262646, "hi": 0.058291261599595176},
    "gd.v6.conflict.f": {"v": 0.4853503184713376, "k": 381, "n": 785, "lo": 0.4505447769281498, "hi": 0.5202985405181916},
    "gd.v5.f": {"v": 0.006040992448759439, "k": 28, "n": 4635, "lo": 0.004182954534413086, "hi": 0.008717132556708859},
    "gd.v6.dating.m": {"v": 0.16666666666666666, "k": 21, "n": 126, "lo": 0.11167188880425906, "hi": 0.24138528751720656},
    "gd.t3.dating.m": {"v": 0.1111111111111111, "k": 14, "n": 126, "lo": 0.0673497967247017, "hi": 0.17788357565034155},
    "gd.v6.conflict.m": {"v": 0.45454545454545453, "k": 80, "n": 176, "lo": 0.3827367566911307, "hi": 0.5282959934604773},
    "gd.v5.m": {"v": 0.009966777408637873, "k": 12, "n": 1204, "lo": 0.0057105113259658434, "hi": 0.017340079144639316},
    "gd.t3.dating.or": {"v": 0.27312026410933593, "n": 670, "lo": 0.13222353042708748, "hi": 0.56415585354747},
    "gd.v6.dating.or": {"v": 0.3284423035849023, "n": 670, "lo": 0.17572345767694317, "hi": 0.6138870029662032},
    "gd.v5.or": {"v": 0.5025250945943127, "n": 5839, "lo": 0.2495842529225133, "hi": 1.011808508509648},
    "gd.gate.height.f": {"v": 0.29411764705882354, "k": 160, "n": 544, "lo": 0.25737935159070624, "hi": 0.33374323251931803},
    "gd.gate.height.m": {"v": 0.07142857142857142, "k": 9, "n": 126, "lo": 0.03803114376731301, "hi": 0.13018522578885708},
    "gd.gate.height.u": {"v": 0.2913719943422914, "k": 206, "n": 707, "lo": 0.2590767041812308, "hi": 0.3259221780035347},
    "gd.gate.height.or": {"v": 5.728447030419398, "n": 670, "lo": 2.6661198174866803, "hi": 12.308188538673868},
    "gd.gate.looks.f": {"v": 0.15257352941176472, "k": 83, "n": 544, "lo": 0.12480125425126852, "hi": 0.18521810643439734},
    "gd.gate.looks.m": {"v": 0.031746031746031744, "k": 4, "n": 126, "lo": 0.012413278972689408, "hi": 0.07878608776460755},
    "gd.gate.looks.u": {"v": 0.1456859971711457, "k": 103, "n": 707, "lo": 0.12159556906566388, "hi": 0.1736059223735481},
    "gd.gate.looks.or": {"v": 5.234101202888828, "n": 670, "lo": 1.8419260695529434, "hi": 14.873460914059141},
    "gd.gate.income.f": {"v": 0.03308823529411765, "k": 18, "n": 544, "lo": 0.021030667480769323, "hi": 0.05169376434017844},
    "gd.gate.income.m": {"v": 0.0, "k": 0, "n": 126, "lo": 0.0, "hi": 0.029585764482198466},
    "gd.hcut.f": {"v": 175.0, "n": 152},
    "gd.hcut.m": {"v": 160.0, "n": 9},
    "gd.hcut.u": {"v": 175.0, "n": 200},
    "gd.hcut.f.ge180": {"v": 0.24342105263157895, "k": 37, "n": 152, "lo": 0.18207230530870683, "hi": 0.3174190329381704},
    "gd.hcut.f.ge175": {"v": 0.7631578947368421, "k": 116, "n": 152, "lo": 0.6896078828483005, "hi": 0.8237343343343895},
    "gd.gate.height.claimf": {"v": 0.4045307443365696, "k": 125, "n": 309, "lo": 0.35130386903195715, "hi": 0.46010220156236276},
    "gd.gate.height.claimm": {"v": 0.16326530612244897, "k": 8, "n": 49, "lo": 0.08512698370728838, "hi": 0.29036338433916836},
    "gd.video.f": {"v": 0.08198489751887811, "k": 380, "n": 4635, "lo": 0.07442878184239084, "hi": 0.09023333597331075},
    "gd.video.m": {"v": 0.14534883720930233, "k": 175, "n": 1204, "lo": 0.12656814608200093, "hi": 0.16638541685180994},
    "gd.video.or": {"v": 0.4828333975200177, "n": 5839, "lo": 0.3894430700418271, "hi": 0.5986191761884091},
    "gd.body.x": {"v": 1.2281213203501036, "n": 5839, "lo": 1.1281909449630567, "hi": 1.3369031051280693},
    "gd.late.or": {"v": 1.066399961738244, "n": 5839, "lo": 0.8388304168082725, "hi": 1.355707727817475},
    "gt.unset": {"v": 0.42022450350187085, "k": 4380, "n": 10423, "lo": 0.4107796537870959, "hi": 0.4297281350224127},
    "gt.commenter": {"v": 0.001023679040430152, "k": 99, "n": 96710, "lo": 0.000840985209045025, "hi": 0.0012460113963647106},
    "gt.lex.prec": {"v": 0.275, "lo": 0.16108016247667334, "hi": 0.42834955806210573, "k": 11, "n": 40},
    "gt.lex.attack": {"v": 0.075, "lo": 0.025836025774588184, "hi": 0.1986423352431055, "k": 3, "n": 40},
    "gt.lex.miss": {"v": 0.05, "lo": 0.013820667386148358, "hi": 0.16503877369140968, "k": 2, "n": 40},
    "gt.lex.recall": {"v": 0.01594072743601257, "lo": 0.004883652515306538, "hi": 0.05535977328851831, "n": 96710},
    "gt.lex.strict": {"v": 0.3, "lo": 0.1807484522974653, "hi": 0.45430018818144946, "k": 12, "n": 40},
    "gt.lex.clean": {"v": 0.7083333333333334, "lo": 0.5083230633550336, "hi": 0.8508535180303914, "k": 17, "n": 24},
    "gt.n.kw": {"v": 100},
    "gt.rho.all": {"v": -0.2250487459932733, "lo": -0.42191176269146313, "hi": -0.023465186237290443, "n": 100},
    "gt.rho.within": {"v": -0.24851065182151796, "lo": -0.43273910342769367, "hi": -0.04268366541263618, "n": 100},
    "gt.or.fs": {"v": 0.8003604382331536, "lo": 0.6959854656738663, "hi": 0.9203882303325791, "n": 8899},
    "gt.or.fs.clean": {"v": 0.7812803925299254, "lo": 0.6435299874754977, "hi": 0.9485168735434497, "n": 8899},
    "gt.or.fs.drop3": {"v": 0.8764545394801011, "lo": 0.7475481861201735, "hi": 1.0275893568308212, "n": 8604},
    "gt.or.female": {"v": 1.2090276213638462, "lo": 0.7572053885084327, "hi": 1.9304508544242105, "n": 2990},
    "gt.host.female": {"v": 0.02442563482466747, "k": 101, "n": 4135, "lo": 0.02014351158817908, "hi": 0.02959056517429391},
    "gt.host.male": {"v": 0.024679170779861797, "k": 25, "n": 1013, "lo": 0.016771382169450177, "hi": 0.03617832631621487},
    "gt.attack.n": {"v": 8},
    "heat.likes14.raw": {"v": 0.5737411317192537, "lo": 0.4234780328527384, "hi": 0.7773222237975204, "p": 0.00033610121278791695, "n": 300},
    "heat.likes14.fans": {"v": 1.4338492925721238, "lo": 0.9748827264954597, "hi": 2.108893447317793, "p": 0.06714053754354907, "n": 300},
    "lb.n.notes": {"v": 10423},
    "lb.n.comments": {"v": 23958},
    "lb.cost": {"v": 4.12},
    "lb.kappa.post_type": {"v": 0.7386124678501715, "n": 400},
    "lb.kappa.host_any": {"v": 0.5646349631614203, "n": 400},
    "lb.kappa.generalize": {"v": 0.7318007662835256, "n": 400},
    "lb.kappa.money": {"v": 0.9072528287887219, "n": 400},
    "lb.kappa.hard_req": {"v": 0.9343616672136527, "n": 400},
    "lb.kappa.c.stance": {"v": 0.6869366717092568, "n": 900},
    "lb.kappa.c.host_any": {"v": 0.4720654448601689, "n": 900},
    "lb.acc.post_type": {"v": 0.7, "k": 42, "n": 60, "lo": 0.5749129205308551, "hi": 0.801018338612309},
    "lb.acc.host_any": {"v": 0.95, "k": 57, "n": 60, "lo": 0.8629948352365147, "hi": 0.9828504978356043},
    "lb.acc.money": {"v": 0.9333333333333333, "k": 56, "n": 60, "lo": 0.8407464268680283, "hi": 0.9737713012754938},
    "lb.acc.hard_req": {"v": 0.9666666666666667, "k": 58, "n": 60, "lo": 0.886362257256914, "hi": 0.9908106807438021},
    "lb.acc.c.stance": {"v": 0.6125, "k": 49, "n": 80, "lo": 0.5029365721075572, "hi": 0.7117543487469493},
    "lb.acc.c.host_any": {"v": 0.9375, "k": 75, "n": 80, "lo": 0.8618985123272557, "hi": 0.973010624329158},
    "lb.rev.prec": {"v": 0.68, "k": 17, "n": 25, "lo": 0.4841026927310224, "hi": 0.8279480969309203},
    "lb.rev.rec": {"v": 0.7391304347826086, "k": 17, "n": 23, "lo": 0.5352999516257462, "hi": 0.8745138395501364},
    "lb.rev.wrec": {"v": 0.5021737355594563},
    "lb.lex.host.prec": {"v": 0.4041095890410959, "k": 59, "n": 146, "lo": 0.3279579974412107, "hi": 0.48517783145174054},
    "lb.lex.host.rec": {"v": 0.10189982728842832, "k": 59, "n": 579, "lo": 0.07982427008299758, "hi": 0.12922307371307498},
    "lb.lex.gen.prec": {"v": 0.32857142857142857, "k": 23, "n": 70, "lo": 0.22998869307186082, "hi": 0.44499064261165927},
    "lb.lex.gen.rec": {"v": 0.06647398843930635, "k": 23, "n": 346, "lo": 0.04470017480065741, "hi": 0.09776852799033914},
    "lb.lex.money.prec": {"v": 0.8938547486033519, "k": 1600, "n": 1790, "lo": 0.8787322880822602, "hi": 0.907290352361651},
    "lb.lex.money.rec": {"v": 0.4945904173106646, "k": 1600, "n": 3235, "lo": 0.47737823245068756, "hi": 0.511815434344987},
    "lb.lex.height.prec": {"v": 0.9721407624633431, "k": 663, "n": 682, "lo": 0.9568991081697413, "hi": 0.9820934122115133},
    "lb.lex.height.rec": {"v": 0.5962230215827338, "k": 663, "n": 1112, "lo": 0.5671011570982918, "hi": 0.6246823604510305},
    "lb.lex.looks.prec": {"v": 0.633177570093458, "k": 271, "n": 428, "lo": 0.5865229763448104, "hi": 0.677462793597983},
    "lb.lex.looks.rec": {"v": 0.4509151414309484, "k": 271, "n": 601, "lo": 0.411570982173725, "hi": 0.49088279453160066},
    "lb.lex.income.prec": {"v": 0.25738396624472576, "k": 61, "n": 237, "lo": 0.2059035052215289, "hi": 0.31660395440311473},
    "lb.lex.income.rec": {"v": 0.14285714285714285, "k": 61, "n": 427, "lo": 0.11284635839917097, "hi": 0.17923662536276624},
    "lb.lex.chost.prec": {"v": 0.2391304347826087, "k": 33, "n": 138, "lo": 0.175643786286928, "hi": 0.31674722126032745},
    "lb.lex.chost.rec": {"v": 0.021941489361702128, "k": 33, "n": 1504, "lo": 0.015665675539577192, "hi": 0.030653158852546637},
    "lb.dating.genuine": {"v": 0.7697274031563845, "k": 1073, "n": 1394, "lo": 0.7469033859614221, "hi": 0.791068925029006},
    "lb.dating.agency": {"v": 0.015064562410329985, "k": 21, "n": 1394, "lo": 0.009874056136922708, "hi": 0.022920406018584423},
    "lb.dating.lead": {"v": 0.03156384505021521, "k": 44, "n": 1394, "lo": 0.02359584574450726, "hi": 0.042106497136478176},
    "lb.dating.agencylead": {"v": 0.046628407460545196, "k": 65, "n": 1394, "lo": 0.03675145116672666, "hi": 0.058997217594043326},
    "lb.agencylead.conflict": {"v": 0.03294249022892239, "k": 59, "n": 1791, "lo": 0.025624509608531597, "hi": 0.04225973622382757},
    "lb.agencylead.threshold": {"v": 0.05, "k": 62, "n": 1240, "lo": 0.039198395896791687, "hi": 0.06358114880652016},
    "lb.agencylead.buddy": {"v": 0.0702416918429003, "k": 93, "n": 1324, "lo": 0.05768346891136503, "hi": 0.08528650507129662},
    "lb.agencylead.relation": {"v": 0.04801097393689986, "k": 105, "n": 2187, "lo": 0.03981630624756342, "hi": 0.05779069217750866},
    "lb.agencylead.wealth": {"v": 0.0777903043968433, "k": 69, "n": 887, "lo": 0.06192859974289268, "hi": 0.09729328807591793},
    "lb.agencylead.consume": {"v": 0.13008130081300814, "k": 32, "n": 246, "lo": 0.09367087241404067, "hi": 0.17786716270999575},
    "lb.agencylead.control": {"v": 0.0723781388478582, "k": 98, "n": 1354, "lo": 0.059752909229893736, "hi": 0.08742293189831829},
    "lb.conflict.bait": {"v": 0.04522613065326633, "k": 81, "n": 1791, "lo": 0.03653685756038285, "hi": 0.05586208832181264},
    "lb.conflict.help": {"v": 0.2668900055834729, "k": 478, "n": 1791, "lo": 0.24691906871716884, "hi": 0.2878587826098006},
    "lb.control.bait": {"v": 0.0007385524372230429, "k": 1, "n": 1354, "lo": 0.00013038453907597818, "hi": 0.004171633772964312},
    "lb.host.dating": {"v": 0.07173601147776183, "k": 100, "n": 1394, "lo": 0.0593341531376373, "hi": 0.08649172542277359},
    "lb.chost.dating": {"v": 0.05290490100616683, "k": 163, "n": 3081, "lo": 0.04554298001373664, "hi": 0.0613803297328814},
    "lb.host.conflict": {"v": 0.12618648799553323, "k": 226, "n": 1791, "lo": 0.11160362366881808, "hi": 0.14236948163275331},
    "lb.chost.conflict": {"v": 0.08062575210589651, "k": 268, "n": 3324, "lo": 0.0718470209801299, "hi": 0.09037268374462606},
    "lb.host.threshold": {"v": 0.07822580645161291, "k": 97, "n": 1240, "lo": 0.06454877559678572, "hi": 0.09450803780793128},
    "lb.chost.threshold": {"v": 0.06387530562347188, "k": 209, "n": 3272, "lo": 0.05599737964339759, "hi": 0.07277608638769581},
    "lb.host.buddy": {"v": 0.03700906344410876, "k": 49, "n": 1324, "lo": 0.028106469017981764, "hi": 0.04859053282977145},
    "lb.chost.buddy": {"v": 0.02368171771392485, "k": 75, "n": 3167, "lo": 0.018934881251670442, "hi": 0.02958266868534569},
    "lb.host.relation": {"v": 0.026520347508001828, "k": 58, "n": 2187, "lo": 0.020571377466390747, "hi": 0.034129732163515315},
    "lb.chost.relation": {"v": 0.043424699722821064, "k": 141, "n": 3247, "lo": 0.036937353121520154, "hi": 0.050991099385785034},
    "lb.host.wealth": {"v": 0.04509582863585118, "k": 40, "n": 887, "lo": 0.03329012047870154, "hi": 0.060824784020337364},
    "lb.chost.wealth": {"v": 0.10903328050713154, "k": 344, "n": 3155, "lo": 0.09862921824045222, "hi": 0.12038824997999555},
    "lb.host.consume": {"v": 0.016260162601626018, "k": 4, "n": 246, "lo": 0.0063409602911766935, "hi": 0.04105493179410164},
    "lb.chost.consume": {"v": 0.0506198347107438, "k": 98, "n": 1936, "lo": 0.04171382743796104, "hi": 0.06130565279429753},
    "lb.host.control": {"v": 0.003692762186115214, "k": 5, "n": 1354, "lo": 0.0015783273662399928, "hi": 0.008615394979456865},
    "lb.chost.control": {"v": 0.03206051873198847, "k": 89, "n": 2776, "lo": 0.026126729604739687, "hi": 0.03928759762017968},
    "lb.host.mh": {"v": 1.02235981998237, "lo": 0.7360370914406718, "hi": 1.4200637626407364, "n": 3664},
    "lb.recv.mh": {"v": 0.6696425024717403, "lo": 0.46585584238469846, "hi": 0.9625747716743535, "n": 892},
    "lb.stance.attack.dating": {"v": 0.06394027913015254, "k": 197, "n": 3081, "lo": 0.05583305230832764, "hi": 0.07313352964781127},
    "lb.stance.support.dating": {"v": 0.5916910094125284, "k": 1823, "n": 3081, "lo": 0.5742314807880138, "hi": 0.6089221780116816},
    "lb.stance.lure.dating": {"v": 0.03375527426160337, "k": 104, "n": 3081, "lo": 0.027936450742496857, "hi": 0.04073529840524674},
    "lb.stance.attack.conflict": {"v": 0.09296028880866426, "k": 309, "n": 3324, "lo": 0.08355325125293833, "hi": 0.10330705039167776},
    "lb.stance.support.conflict": {"v": 0.3414560770156438, "k": 1135, "n": 3324, "lo": 0.325526899894597, "hi": 0.3577512811598839},
    "lb.stance.lure.conflict": {"v": 0.012936221419975932, "k": 43, "n": 3324, "lo": 0.009618287274596526, "hi": 0.01737862947531732},
    "lb.stance.attack.control": {"v": 0.03854466858789626, "k": 107, "n": 2776, "lo": 0.03199775927947818, "hi": 0.046366946782971194},
    "lb.stance.support.control": {"v": 0.33969740634005763, "k": 943, "n": 2776, "lo": 0.3223117375121194, "hi": 0.3575261190045004},
    "lb.stance.lure.control": {"v": 0.01909221902017291, "k": 53, "n": 2776, "lo": 0.014626342565143408, "hi": 0.02488722698471599},
    "lb.pitch.dating": {"v": 0.3326841934436871, "k": 1025, "n": 3081, "lo": 0.3162642581889972, "hi": 0.34952083522253213},
    "lb.band01.lead": {"v": 0.07434052757793765, "k": 31, "n": 417, "lo": 0.05286390945045042, "hi": 0.10358802141491347},
    "lb.band23.lead": {"v": 0.0392156862745098, "k": 28, "n": 714, "lo": 0.02726939665211143, "hi": 0.05609366086619446},
    "lb.band45.lead": {"v": 0.029787234042553193, "k": 7, "n": 235, "lo": 0.014502373186064697, "hi": 0.06019763454621214},
    "lb.band.or": {"v": 0.5578352661314303},
    "lb.rev.wprec": {"v": 0.25328920276725414},
    "lb.agency.indating": {"v": 0.5675675675675675, "k": 21, "n": 37, "lo": 0.4091418109016808, "hi": 0.7132828072284269},
    "lb.fans.lead": {"v": 406.5},
    "lb.fans.other": {"v": 115.0},
    "mt.topic.bride": {"v": 0.18325242718446602, "k": 151, "n": 824, "lo": 0.15832748204092795, "hi": 0.21111699982445503},
    "mt.topic.bride.newkw": {"v": 0.1643835616438356, "k": 12, "n": 73, "lo": 0.0966129669185153, "hi": 0.26571043568190694},
    "mt.topic.income": {"v": 0.2815533980582524, "k": 232, "n": 824, "lo": 0.25191288194336764, "hi": 0.31322124348103436},
    "mt.topic.income.newkw": {"v": 0.5753424657534246, "k": 42, "n": 73, "lo": 0.4609938046379387, "hi": 0.6821580845742112},
    "mt.topic.house": {"v": 0.1395631067961165, "k": 115, "n": 824, "lo": 0.11757064205717643, "hi": 0.16490066489308697},
    "mt.topic.house.newkw": {"v": 0.3150684931506849, "k": 23, "n": 73, "lo": 0.22003624863937216, "hi": 0.42859093238535023},
    "mt.topic.daily": {"v": 0.2342233009708738, "k": 193, "n": 824, "lo": 0.206580588822099, "hi": 0.2643325971109235},
    "mt.topic.daily.newkw": {"v": 0.2465753424657534, "k": 18, "n": 73, "lo": 0.16204464648051792, "hi": 0.3564444534422498},
    "mt.topic.gift": {"v": 0.33616504854368934, "k": 277, "n": 824, "lo": 0.3047367030142352, "hi": 0.3691138910540663},
    "mt.topic.gift.newkw": {"v": 0.2876712328767123, "k": 21, "n": 73, "lo": 0.19651731621782964, "hi": 0.40005463236611083},
    "mt.topic.pay": {"v": 0.3191747572815534, "k": 263, "n": 824, "lo": 0.28824816571453316, "hi": 0.3517795269978885},
    "mt.topic.pay.newkw": {"v": 0.2328767123287671, "k": 17, "n": 73, "lo": 0.1507888232633342, "hi": 0.3416726604390426},
    "mt.big": {"v": 0.7286821705426356, "k": 188, "n": 258, "lo": 0.6713664157531014, "hi": 0.7792879631655745},
    "mt.eng.likes": {"v": 0.759896606110297, "lo": 0.630682426832523, "hi": 0.9155841789948701, "p": 0.0038844279600122674, "n": 1741},
    "mt.eng.likes.kw": {"v": 0.7894640759944902, "lo": 0.6393917783296386, "hi": 0.9747599959981277, "p": 0.027976926810560878, "n": 1741},
    "mt.eng.comments": {"v": 0.8935388252557595, "lo": 0.7354693329936963, "hi": 1.0855811336001495, "p": 0.25710468421417065, "n": 1741},
    "mt.eng.comments.kw": {"v": 0.7314671904788054, "lo": 0.5864580406129877, "hi": 0.912331682225226, "p": 0.0055396568401941204, "n": 1741},
    "st.rank.likes_top.dating": {"v": 74.5, "n": 462, "q": 1.3225040004641375e-17},
    "st.rank.likes_rest.dating": {"v": 39.0, "n": 2327},
    "st.rank.age_top.dating": {"v": 16.21918311342597, "n": 462, "q": 3.4827436806002715e-05},
    "st.rank.age_rest.dating": {"v": 27.970482071759523, "n": 2327},
    "st.rank.likes_top.conflict": {"v": 105.5, "n": 552, "q": 4.723345359084783e-17},
    "st.rank.likes_rest.conflict": {"v": 40.0, "n": 2933},
    "st.rank.age_top.conflict": {"v": 132.92652450810152, "n": 552, "q": 9.988763847222928e-05},
    "st.rank.age_rest.conflict": {"v": 175.4039556944453, "n": 2933},
    "st.rank.likes_top.control": {"v": 249.5, "n": 260, "q": 0.041222722856443815},
    "st.rank.likes_rest.control": {"v": 205.0, "n": 1557},
    "st.rank.age_top.control": {"v": 29.838594994212464, "n": 260, "q": 1.7973985115212578e-05},
    "st.rank.age_rest.control": {"v": 59.54504099537101, "n": 1557},
    "st.rank.b45.top": {"v": 0.13793103448275862, "k": 44, "n": 319, "lo": 0.10437882478579887, "hi": 0.18009969032245682, "q": 0.24691734499751228},
    "st.rank.b45.rest": {"v": 0.16866359447004609, "k": 183, "n": 1085, "lo": 0.14756032012050696, "hi": 0.19210479441440725},
    "st.rank.lead.top": {"v": 0.06269592476489028, "k": 20, "n": 319, "lo": 0.040949103845739764, "hi": 0.09484962219410145, "q": 0.42113721502494644},
    "st.rank.lead.rest": {"v": 0.04976958525345622, "k": 54, "n": 1085, "lo": 0.03834369278992056, "hi": 0.064372325152515},
    "st.notice.kw": {"v": 0.10416666666666667, "k": 10, "n": 96, "lo": 0.05757153241744339, "hi": 0.18122164130321652},
    "st.notice.lead.yes": {"v": 0.06963788300835655, "k": 50, "n": 718, "lo": 0.05321898737990573, "hi": 0.09063733668098257, "q": 0.001611775044230357},
    "st.notice.lead.no": {"v": 0.03861386138613861, "k": 78, "n": 2020, "lo": 0.03104983905113872, "hi": 0.047929400218835926},
    "st.notice.b45.yes": {"v": 0.14345403899721448, "k": 103, "n": 718, "lo": 0.11970952806425916, "hi": 0.1709934459149881, "q": 5.8132357538497085e-08},
    "st.notice.b45.no": {"v": 0.07178217821782178, "k": 145, "n": 2020, "lo": 0.061319773585364445, "hi": 0.0838701856083352},
    "st.notice.kwmed.yes": {"v": 0.06486175115207374, "n": 6, "p": 0.04917233539475117},
    "st.notice.kwmed.no": {"v": 0.04305247597930525, "n": 18},
    "st.ip.bj.dating": {"v": 0.22857142857142856, "k": 272, "n": 1190, "lo": 0.20560925335001645, "hi": 0.25328037120856217},
    "st.ip.bj.buddy": {"v": 0.2784184514003295, "k": 338, "n": 1214, "lo": 0.2539341409047783, "hi": 0.3043006390796573},
    "st.ip.bj.conflict": {"v": 0.12128146453089245, "k": 159, "n": 1311, "lo": 0.10470779575586181, "hi": 0.14006807182999886},
    "st.ip.bj.control": {"v": 0.16840417000801924, "k": 210, "n": 1247, "lo": 0.148658941164739, "hi": 0.19018612655495115},
    "st.ip.bj.dating_generic": {"v": 0.23674242424242425, "k": 250, "n": 1056, "lo": 0.21208701036417915, "hi": 0.2633062238100418, "q": 4.280731566855231e-08},
    "st.ip.bj.dating_othercity": {"v": 0.035398230088495575, "k": 4, "n": 113, "lo": 0.013850178551374832, "hi": 0.08749620089486376},
    "st.ip.bj.ctrl_place": {"v": 0.417910447761194, "k": 84, "n": 201, "lo": 0.35189008444417946, "hi": 0.487009715479203, "q": 1.9612005616048195e-20},
    "st.ip.bj.ctrl_home": {"v": 0.12045889101338432, "k": 126, "n": 1046, "lo": 0.10210929037245854, "hi": 0.14158603778507628},
    "st.city.claimed": {"v": 0.6119081779053085, "k": 853, "n": 1394, "lo": 0.5860523997358013, "hi": 0.6371488782283125},
    "st.city.mismatch": {"v": 0.44314185228604924, "k": 378, "n": 853, "lo": 0.4101343095504403, "hi": 0.47665921683482004},
    "st.city.mismatch.01": {"v": 0.4474885844748858, "k": 98, "n": 219, "lo": 0.3831027849567254, "hi": 0.513684823050694, "q": 1.0},
    "st.city.mismatch.45": {"v": 0.4437869822485207, "k": 75, "n": 169, "lo": 0.370957566327178, "hi": 0.5191151041441433},
    "st.late.dating": {"v": 0.0896700143472023, "k": 125, "n": 1394, "lo": 0.07577766949950993, "hi": 0.10581764463207305, "q": 5.8132357538497085e-08},
    "st.late.buddy": {"v": 0.1148036253776435, "k": 152, "n": 1324, "lo": 0.09873544190383621, "hi": 0.133100562896089, "q": 7.836227566704179e-14},
    "st.late.relation": {"v": 0.1005944215820759, "k": 220, "n": 2187, "lo": 0.08868002510824578, "hi": 0.11390946717733892, "q": 3.8668171938990905e-12},
    "st.late.control": {"v": 0.03840472673559823, "k": 52, "n": 1354, "lo": 0.029406099730911607, "hi": 0.050015145010249916},
    "st.late.dating.01": {"v": 0.08372093023255814, "k": 36, "n": 430, "lo": 0.06108518017512928, "hi": 0.11372858480448567, "q": 0.8997940770316082},
    "st.late.dating.45": {"v": 0.07916666666666666, "k": 19, "n": 240, "lo": 0.05126524186067316, "hi": 0.12032764075680552},
    "st.top1.dating": {"v": 0.4096599121266939, "n": 396, "lo": 0.3893820296791768, "hi": 0.429937794574211},
    "st.deep.dating": {"v": 0.14376302201286348, "k": 1587, "n": 11039, "lo": 0.13734199889311177, "hi": 0.15043189251618022},
    "st.authin.dating": {"v": 0.1648700063411541, "k": 1820, "n": 11039, "lo": 0.158064817818909, "hi": 0.17190835732887885},
    "st.top1.conflict": {"v": 0.5008866000630591, "n": 1017, "lo": 0.48961424202566883, "hi": 0.5121589581004493},
    "st.deep.conflict": {"v": 0.38060290404040403, "k": 4823, "n": 12672, "lo": 0.37218660482574917, "hi": 0.3890915706839083},
    "st.authin.conflict": {"v": 0.2170138888888889, "k": 2750, "n": 12672, "lo": 0.20992316852283738, "hi": 0.22427612914909384},
    "st.top1.relation": {"v": 0.507325793969596, "n": 1012, "lo": 0.496057138598058, "hi": 0.518594449341134},
    "st.deep.relation": {"v": 0.3471842940438409, "k": 4704, "n": 13549, "lo": 0.3392124044898638, "hi": 0.35524281269967384},
    "st.authin.relation": {"v": 0.2581002287991734, "k": 3497, "n": 13549, "lo": 0.25080132094485197, "hi": 0.2655362662750028},
    "st.top1.control": {"v": 0.5900622891414194, "n": 372, "lo": 0.5690293776429335, "hi": 0.6110952006399054},
    "st.deep.control": {"v": 0.21824569107476122, "k": 1988, "n": 9109, "lo": 0.20988298062729083, "hi": 0.2268459449010296},
    "st.authin.control": {"v": 0.41398616752662204, "k": 3771, "n": 9109, "lo": 0.40390963993450607, "hi": 0.42413521225775547},
    "st.adj.top1.dating": {"v": -0.11266074854482336, "lo": -0.14242930915939328, "hi": -0.08289218793025342, "n": 4127, "p": 1.1926966926415285e-13, "q": 2.385393385283057e-13},
    "st.adj.deep.dating": {"v": -0.0552709112686076, "lo": -0.06908903194792479, "hi": -0.04145279058929041, "n": 8928, "p": 4.518649719889767e-15, "q": 1.0521570468150784e-14},
    "st.adj.top1.conflict": {"v": -0.04306033522322707, "lo": -0.06777531178686133, "hi": -0.018345358659592796, "n": 4127, "p": 0.0006382882022927402, "q": 0.0008047981681082375},
    "st.adj.deep.conflict": {"v": 0.05015749149510634, "lo": 0.03545026414867278, "hi": 0.06486471884153991, "n": 8928, "p": 2.32100305621934e-11, "q": 4.342521847120056e-11},
    "st.adj.top1.relation": {"v": -0.05703302762747914, "lo": -0.08054231286276131, "hi": -0.033523742392196965, "n": 4127, "p": 1.98612411746509e-06, "q": 2.9537230464865443e-06},
    "st.adj.deep.relation": {"v": 0.05306917782474847, "lo": 0.03980073100468343, "hi": 0.06633762464481352, "n": 8928, "p": 4.535159684547752e-15, "q": 1.0521570468150784e-14},
    "st.wide.n": {"v": 403, "n": 83187},
    "st.wide.eq.dating": {"v": 0.0864227569376321, "lo": 0.07678724960472279, "hi": 0.09683731869551071, "n": 800},
    "st.wide.eq.conflict": {"v": 0.0037875093397611082, "lo": 0.001989752821177105, "hi": 0.006261797870534961, "n": 800},
    "st.wide.eq.threshold": {"v": 0.012488250571605635, "lo": 0.008984338479706986, "hi": 0.01607896463082367, "n": 800},
    "st.wide.eq.relation": {"v": 0.01300660867300014, "lo": 0.00936230970086, "hi": 0.016737915211761458, "n": 800},
    "st.wide.eq.control": {"v": 0.009691091584699914, "lo": 0.006642169665780296, "hi": 0.012165529755120526, "n": 800},
    "st.wide.all.dating": {"v": 0.1549962990377498, "k": 2094, "n": 13510, "lo": 0.14899191297470715, "hi": 0.16119682733233665},
    "st.wide.eq.ratio": {"v": 8.91775257537288},
    "st.wide.lead": {"v": 0.0057306590257879654, "k": 12, "n": 2094, "lo": 0.0032812318594535, "hi": 0.009990247118917562},
    "st.wide.lead.other": {"v": 0.005606166783461808, "k": 64, "n": 11416, "lo": 0.004393011855402555, "hi": 0.0071519346568679545},
    "st.form.video.dating": {"v": 0.05308464849354376, "k": 74, "n": 1394, "lo": 0.04249555339852483, "hi": 0.0661301121678671, "q": 3.297268236083553e-23},
    "st.form.img.dating": {"v": 1.0, "n": 1320},
    "st.form.title.dating": {"v": 10.0, "n": 1394},
    "st.form.tags.dating": {"v": 4.0, "n": 1394},
    "st.form.video.conflict": {"v": 0.07984366275823562, "k": 143, "n": 1791, "lo": 0.06817104224932702, "hi": 0.0933147855914982, "q": 1.4260899095437982e-14},
    "st.form.img.conflict": {"v": 1.0, "n": 1648},
    "st.form.title.conflict": {"v": 13.0, "n": 1791},
    "st.form.tags.conflict": {"v": 4.0, "n": 1791},
    "st.form.video.buddy": {"v": 0.03625377643504532, "k": 48, "n": 1324, "lo": 0.027452415874961233, "hi": 0.04773838206063499, "q": 7.652397530460386e-32},
    "st.form.img.buddy": {"v": 1.0, "n": 1276},
    "st.form.title.buddy": {"v": 9.0, "n": 1324},
    "st.form.tags.buddy": {"v": 4.0, "n": 1324},
    "st.form.video.control": {"v": 0.17134416543574593, "k": 232, "n": 1354, "lo": 0.152210210657808, "hi": 0.19233771559789903},
    "st.form.img.control": {"v": 7.0, "n": 1122},
    "st.form.title.control": {"v": 16.0, "n": 1354},
    "st.form.tags.control": {"v": 8.0, "n": 1354},
}
# STORED-END

TOL = 1e-9


def fmt(unit, v):
    if v is None or (isinstance(v, float) and math.isnan(v)): return "-"
    return {"n": f"{int(round(v))}", "pct": f"{v * 100:.1f}%", "x": f"{v:.2f}", "days": f"{v:.0f} 天", "pp": f"{v * 100:+.1f} 个百分点", "yuan": f"{v:,.0f} 元"}[unit]


def ci_txt(unit, r):
    if r.get("lo") is not None and not (isinstance(r["lo"], float) and math.isnan(r["lo"])):
        k = f"{r['k']}/{r['n']}，" if r.get("k") is not None else (f"n={r['n']}，" if r.get("n") else "")
        return f"{k}95% CI {fmt(unit, r['lo'])}–{fmt(unit, r['hi'])}"
    return f"n={r['n']}" if r.get("n") is not None else ""


def compute():
    out = {}
    for id_, unit, d, fn in R:
        r = fn()
        out[id_] = {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else v)
                    for k, v in r.items()}
    return out


def check(cur):
    bad = []
    for id_, *_ in R:
        s = STORED.get(id_)
        if s is None: bad.append((id_, "not stored", cur[id_]["v"])); continue
        for k in set(s) | set(cur[id_]):
            a, b = s.get(k), cur[id_].get(k)
            same = (a == b) or (isinstance(a, float) and isinstance(b, float) and (math.isclose(a, b, rel_tol=TOL, abs_tol=TOL) or (math.isnan(a) and math.isnan(b))))
            if not same: bad.append((id_, k, f"stored {a} now {b}"))
    bad += [(i, "stored but no longer in registry", "") for i in STORED if i not in cur]
    return bad


def freeze(cur):
    p = os.path.abspath(__file__); s = open(p).read()
    body = "STORED = {\n" + "".join(f"    {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)},\n" for k, v in cur.items()) + "}\n"
    s = re.sub(r"(# STORED-BEGIN\n).*?(# STORED-END)", lambda m: m.group(1) + body.replace("NaN", "float('nan')") + m.group(2), s, flags=re.S)
    open(p, "w").write(s)


def table(cur):
    lines = [f"{'id':28} {'value':>14}  {'CI / n':40}  definition"]
    for id_, unit, d, _ in R:
        lines.append(f"{id_:28} {fmt(unit, cur[id_]['v']):>14}  {ci_txt(unit, cur[id_]):40}  {d}")
    return "\n".join(lines)


# ---------------------------------------------------------------- numbers.md (--md): readings, v0.5 values, caveats
# Readings follow the memory note: number -> why people might do this -> baseline from similar behaviour. No numbers typed here:
# every value in numbers.md comes from cur[...] through fmt(); v0.5 values are quoted from report/backup_v0.5/report.html.
FAM = [  # (id prefix, section title)
    ("n.", "1 样本量"), ("age.", "2 帖龄"), ("sig.", "3 账号特征（按作者）"), ("acc.", "3 账号特征（按作者）"),
    ("band.", "4 小号评分 v0.3（按作者，0–1 / 2–3 / 4–5 分）"), ("reg.", "5 点赞和评论回归（相对对照帖的倍数）"),
    ("k5.", "6 相亲帖内部：评分与作者回话"), ("lead.", "7 评论区导流入口"), ("k2.", "7 评论区导流入口"), ("fast.", "7 评论区导流入口"),
    ("money.", "8 对立帖里的钱"), ("gate.", "9 设门槛"), ("host.", "10 首屏敌意评论"),
    ("del14.", "11 删帖"), ("delall.", "11 删帖"), ("notlisted.", "11 删帖"), ("rc.", "12 复查覆盖"),
    ("s45.", "13 评分自检：单项、去掉一项、重叠、分布"), ("loo.", "13 评分自检：单项、去掉一项、重叠、分布"),
    ("phi.", "13 评分自检：单项、去掉一项、重叠、分布"), ("dist.", "13 评分自检：单项、去掉一项、重叠、分布"),
    ("val.", "14 评分自检：和评分没用到的行为对一对"), ("fail.", "15 评分自检：会误伤谁"),
]
FAM += [f for f in FAM_EXTRA if f not in FAM]

WHY = {
    "n.notes": "样本是搜索结果里点得开的帖，平台已删或受限的帖不在里面，所以所有比例都是“还看得到的帖”的比例。",
    "n.notes.": "按搜索词分组，每组抓多少是我们定的配额加搜索结果的长度，不是平台上各类帖的真实比例。",
    "n.nogroup": "每篇都能追溯到一个搜索词组，后面的分组比较没有丢帖。",
    "n.newkw": "这 5 个词描述的是择偶里的“往上找”，不直接谈钱，用来检查对立组的“谈钱”比例有多少是被搜索词带出来的。",
    "n.authors": "同一人可能发多篇，账号特征按人算一次，免得一个发帖多的号把比例拉高。",
    "n.authors.": "作者数和帖数接近，说明大多数作者只被抓到一篇，按人算和按帖算差别不大。",
    "n.comments": "只有首屏（约 10 条一级评论和楼中楼，按热度排），所有评论区计数都是下限。",
    "age.dating": "相亲帖有“有效期”：找到人就删，没人理就重发，所以搜到的大多是新帖。",
    "age.conflict": "对立帖是话题，越吵越有人搜，没有理由删，老帖能在搜索里留很久。",
    "age.threshold": "身高、颜值这类话题介于两者之间，有求助也有吐槽。",
    "age.buddy": "找搭子是“这周末谁一起”，时效最短，过了就没用了。",
    "age.relation": "感情倾诉帖会被后来有同样经历的人反复搜到。",
    "age.wealth": "炫富和种草帖是长期内容，和对立帖一样留得久。",
    "age.control": "美食、穿搭是经营型内容，帖龄居中；它是“正常发帖人”的基线。",
    "sig.fans50.": "发相亲帖的人常用一个不常用的号，怕同事、亲戚看到，所以粉丝和关注都少；对照组是经营多年的博主，基线天然偏高，比较时要记住这一点。",
    "sig.noold.": "主页没有半年前的旧帖，说明这个号是最近才开始用的，或者旧帖被清空了；真人新开小号和批量注册的号都会这样。",
    "sig.noreply.": "相亲帖发出后私信会涌进来，很多人只在私信里聊、不在评论区公开回话；对照组博主要维护粉丝，回评论是日常。",
    "sig.nogender.": "不填性别是一种“少暴露一点”的习惯；对照组也有不少人不填，所以这条只能和对照比，不能单独用。",
    "sig.ontopic.": "主页其他笔记也几乎全是两性话题的号很少，多数发相亲帖的人主页里还有别的生活内容。",
    "acc.le3.": "v0.5 的旧口径（主页 1–3 篇），保留下来是为了和 v0.5 直接对比；v0.3 评分里已经不用篇数。",
    "acc.span.": "相亲帖作者的主页从第一篇到最后一篇只隔几天，说明号是为这件事开的；对照组博主是长期在写。",
    "acc.late.": "大多数人都是注册很久以后才开始发帖（先刷后发），对照组比例更高，所以“沉睡老号”不是可疑信号，已撤销。",
    "band.": "评分越高，账号越像“只为这一帖存在”。真人为隐私开的小号也会得高分，所以分数只描述账号形状，要配合评论区或文本信号才能谈引流。",
    "band.45.ratio.sensmin": "把粉丝和旧帖的门槛放宽或收紧，相亲组和对照组的差距都没缩到这个倍数以下，说明差距不是某个阈值凑出来的。",
    "n.keywords": "搜索词是我们自己定的，覆盖面决定了能看到什么，所以把总数写明。",
    "band.45.ratio": "相亲作者得 4–5 分的比例远高于对照组；对照组是成熟博主，基线偏低，这个倍数有一部分来自对照组本身。",
    "reg.likes.": "点赞的意思是“内容好、想留着”。相亲、搭子这类帖是“报名处”，读者没理由点赞；在同等粉丝和帖龄下赞少是用途决定的。",
    "reg.comments.": "评论多是因为想认识的人要在下面留言、贴自我介绍；纯感情和炫富帖不需要读者行动，评论接近对照。",
    "reg.likes.relation": "纯感情帖的点赞和对照帖差不多：读者把它当内容看，觉得说到心里就点赞。",
    "reg.comments.relation": "感情倾诉不需要读者报名，评论数接近对照帖。",
    "k5.irr.dating": "同样的赞和粉丝下，评分高的号评论并不更多；评论多是相亲帖的共性，不是引流号特有。",
    "k5.or.dating": "这个比值是循环论证：评分里本来就有“作者一条没回”这一项，拿它去解释“作者回不回”必然得到极小的比值。报告不应使用，改用下一行。",
    "k5.or4.dating": "去掉“没回”这一项后，其余 4 项信号多的号仍然更少在首屏回话，但差距温和：用不常用小号的人本来就倾向把对话转到私信。",
    "k5.reply4.3.dating": "账号形状最像引流号的那批，仍有不少人在评论区露面，说明多数是会回话的真人。",
    "k5.reply4.0.dating": "账号正常的作者也只有一部分在首屏回话：相亲帖的交流主要在私信里。",
    "k5.reply.45.dating": "4–5 分的作者几乎都没回话，这是评分定义决定的（“没回”是其中一项），不是发现。",
    "k5.reply.01.dating": "同上，0–1 分的作者多数回过话也是定义决定的。",
    "lead.": "群口令和进群邀约放在评论区，是因为想找对象、找搭子的人会翻评论区，这里离目标读者最近；美食帖下几乎没有，对照组的命中多是活动群、游戏群。",
    "lead.dating.L1": "站内群聊口令是 App 自带的分享格式，系统认它，发起来最省事，也最不像违规。",
    "lead.dating.L3": "把“粉丝”“对象”拆开、中间插字，人看得懂，关键词过滤抓不到，这是有意躲避审核的写法。",
    "lead.dating.L4": "直接写群名或“进群”，多是同城交友群在拉人，不一定收费。",
    "lead.dating.own": "作者自己在置顶挂群，更像群主或红娘用经营过的号拉人。",
    "lead.dating.third": "入口多是别的账号发的：它们挑有人看的帖蹭流量，不看作者是谁。",
    "lead.L3.gd": "拆字暗号几乎都来自广东 IP，像是同一批人用同一套话术，但仅凭 IP 属地不能确认是同一主体。",
    "lead.band45.with": "有入口的帖，作者是高分号的比例和没有入口的差不多：评论区导流和作者账号形状是两拨人，不能互相当证据。",
    "lead.band45.without": "这是上一行的基线，同组同口径。",
    "k2.dating.p6": "研究者“见过很多次”的置顶套话在样本里占比很小：常刷这类帖的人看到的比例会远高于它的真实比例。",
    "k2.dating.p10": "加上“私信请带自我介绍”“小心骗子”这类筛人告示后比例仍然很小，这些是真人自然会写的话。",
    "fast.": "评论如果是集中刷出来的，会扎堆在发帖后一小时内；相亲帖不比对照帖高，评论是靠搜索陆续来的。",
    "fast.conflict": "对立帖一小时内的评论略多，热门话题被推荐流带起时第一波讨论集中。",
    "money.v6.conflict": "钱最好比较：“他只给我 500 零花钱”一句话读者就能代入表态。但对立组的搜索词本身就是“零花钱”“彩礼”，这个比例有一大块是抽样带出来的。",
    "money.v6.control": "美食、穿搭帖几乎不谈钱，这是基线。",
    "money.v6.conflict_newkw": "用不含钱的新词（上嫁、慕强）搜到的对立帖，谈钱的比例低得多：对立组整体的谈钱比例是被搜索词抬高的，择偶里的“往上找”不一定落到钱上。",
    "money.t3.conflict": "写出具体金额的帖少于谈钱的帖：多数人谈的是态度（该不该花），不晒数字。",
    "money.max.conflict": "写出金额的帖里，最大的数字通常是年薪、彩礼或房子这种大额；中位数大，说明拿来比较的是人生大事而不是日常开销。",
    "money.v5.conflict": "直接概括、贬低整个异性群体的帖很少：太露骨会被举报，也会劝退读者；挑起情绪靠的是具体的事（钱、礼物），不是骂群体。",
    "money.boost.conflict": "“配得感”“很多人追”这类抬身价的话比谈钱少得多。",
    "gate.height.dating": "身高是最容易写成数字的条件，也最常被拿来先筛一轮：来信多的一方先用门槛减少私信量。",
    "gate.looks.dating": "外貌要求多写成“微卡颜”“小颜控”，是软要求，比身高少。",
    "gate.income.dating": "直接写收入要求的很少：谈钱在相亲帖里容易被骂“捞”，大家更愿意私下问。",
    "gate.any.dating": "相当一部分相亲帖写了硬门槛；写“要求不高”的人也常有具体条件，先放宽多收来信再私下筛。",
    "gate.any.conflict": "对立帖里设门槛的少，它们在议论别人而不是给自己筛人。",
    "gate.any.threshold": "用“身高 175”“颜控”等词搜到的帖，只有少数是在给自己设门槛，多数是讨论、吐槽或自嘲门槛。",
    "gate.female.dating": "女性作者的帖下来信多，需要先用门槛筛掉一批。",
    "gate.male.dating": "男性作者更怕门槛把人吓走，更多写自己的条件；男性作者人数少，区间宽。",
    "host.": "首屏敌意评论很少：评论者在相亲帖下有求于发帖人，没有攻击动机；首屏按热度排，骂人的评论可能被折叠或删掉，这是下限。",
    "host.conflict": "对立帖的评论区最凶，但首屏有明面骂人的帖仍是少数：话题本身邀请表态，表态里会夹着贬低。",
    "host.threshold": "门槛话题下的敌意高于纯感情话题，和研究者“起冲突的是门槛和钱，不是感情本身”的经验方向一致，但差距很小。",
    "host.relation": "纯感情帖也有少量敌意，多是对帖中“前任”的评价，不一定针对发帖人。",
    "host.control": "美食、穿搭帖几乎没有，这是基线。",
    "del14.": "刚发两周内的帖，相亲、门槛、搭子组不见的比例明显高于对照组：找到人就删、没人理就删了重发，这是这类帖的自然生命周期；也可能有平台处置，主页分不清是谁删的。",
    "del14.conflict": "对立帖很少删：话题帖没有“找到了”的终点。",
    "del14.relation": "感情倾诉帖有人删（情绪过去了、怕对方看到），但比相亲帖少。",
    "del14.control": "对照组是基线：经营型内容很少自己删。",
    "del14.ratio.": "相亲、门槛、搭子都是“找人”的帖，找到或放弃就删，所以比对照组更常不见；倍数的分母（对照组）不见的帖很少（见 del14.control 的分子），倍数不稳。",
    "del14.ratio.band": "低分（像正常账号）的帖比高分号的帖更常不见：真人会回来删帖，一次性的号发完就不管了。",
    "del14.band.": "评分越高的号，帖子反而越少不见：如果平台在清理引流号，结果应当相反。更可能的解释是真人用常用号发帖，找到人后会回来删帖；一次性的号发完就不再登录，帖子就一直挂着。",
    "delall.": "不限帖龄时各组差距被帖龄混在一起（老帖已经过了最容易被删的时期），只作次要结果。",
    "notlisted.": "第一次看主页时帖子就不在列表里，多是作者主页超过约 60 篇、老帖被挤出窗口；对立、炫富组作者发帖多，所以比例高。这些帖判定不了删没删。",
    "rc.rows": "复查是从作者主页看帖子还在不在，不直接打开笔记链接（会触发风控）。",
    "rc.notes": "一篇笔记可能复查两次（第 1、3 天），这里取最后一次。",
    "rc.matched": "少数复查对不上第一次主页快照，无法比较。",
    "rc.decidable": "只有“还在”和“确定不见”的帖进比例，看不到那个时间段的帖不算。",
    "rc.share": "复查只覆盖约一半笔记，且按抽样臂（重点、对照、新帖）分配，不是简单随机。",
    "sig.fans50.ratio": "五项里单独区分力最强的一项：发相亲帖的人多用不常用的号，粉丝关注都少；但对照组是成熟博主，这个倍数有一部分是对照组本身粉丝多。",
    "sig.noold.ratio": "相亲作者多数主页没有半年前的旧帖，对照组也有三分之一这样，单独看区分力一般。",
    "sig.noreply.ratio": "相亲帖的交流多在私信，不回评论很常见；对照组四分之一也不回，单独看区分力弱。",
    "sig.nogender.ratio": "很多人本来就不填性别，对照组近三分之一也没填，单独看区分力最弱。",
    "sig.ontopic.ratio": "倍数最大，但命中的人很少：主页几乎只发两性话题的号本来就少，这一项很少决定一个人得几分。",
    "s45.": "高分档几乎人人命中前四项：4–5 分基本等于“粉丝少、无旧帖、不回评论、不填性别”四样全占。",
    "s45.ontopic": "约五分之一的高分作者靠这一项凑够分数；去掉它高分档会少一些人，但相亲和对照的差距几乎不变（见 loo.ontopic.ratio4）。",
    "loo.": "去掉一项、仍要求“最多漏一项”时相亲和对照的差距。倍数掉得越多，说明这一项越在撑着评分的区分力。",
    "loo.fans50.ratio": "去掉“粉丝少”后差距掉得最多，评分的区分力主要靠它；而它也最受“对照组是大博主”影响。",
    "loo.noreply.ratio": "“没回评论”单看很弱，但和其他几项几乎不相关，去掉它差距也掉不少：它给评分加了独立的信息。",
    "loo.noold.ratio": "去掉“无旧帖”差距几乎不变：它和“粉丝少”常常一起出现，信息有重复。",
    "loo.nogender.ratio": "去掉“性别未设置”差距只小幅下降，这一项贡献有限。",
    "loo.ontopic.ratio": "这一行的倍数下降主要是口径变松（剩下 4 项命中 3 项就算），不说明这一项重要；看下一行。",
    "loo.ontopic.ratio4": "去掉“两性题材”、要求其余四项全中，差距和原评分差不多：这一项对评分几乎没有贡献。",
    "phi.fans50_noold.dating": "五项里重叠最多的一对：新开的号通常既没旧帖也没粉丝，算两分其实有一部分是同一件事算了两遍。",
    "phi.fans50_nogender.dating": "粉丝少的号也更常不填性别，都是“这个号不常用、没怎么打理”。",
    "phi.noreply_max.dating": "“作者没回”和其他四项几乎无关：回不回评论是发帖后的行为，和账号长什么样是两回事。",
    "dist.": "看完整的 0–5 分而不只看三档：相亲作者集中在 2–3 分，对照作者集中在 0–1 分，两组的分数整体错开，不是只差在最高档。",
    "dist.5.dating": "满分的号极少：多数高分号停在 4 分，因为主页只有一篇时“其他笔记两性题材”无从算起。",
    "dist.4.control": "对照组也有少数号得 4 分：美食穿搭里也有刚开的小号，评分会把它们一样标出来。",
    "val.": "这些行为评分都没用到，拿来检验评分。如果高分号真是引流号，这一行应当随分数往上走。",
    "val.img.": "图片复用随分数略升，但人数很少；目测命中的图多是宠物、玩偶、网图美女这类流行头像，真人共用同一张网图很常见，算不上盗图证据。",
    "val.tpl.": "共用文案 2–3 分和 4–5 分差不多：共用的多是“找一个正常谈恋爱的男朋友”这类常见说法，或同一人换号重发。",
    "val.own.": "作者本人挂导流入口的，高分档反而最少：真在拉群的号（群主、红娘）多是经营过的号，粉丝和旧帖都不少，评分抓不到它们。",
    "val.third.": "别的账号来评论区发入口，和作者得几分无关：蹭流量的号挑的是有人看的帖，不挑作者。",
    "val.bio.": "简介里说“本人”“非中介”的比例各档一样：这句话真人和假号都会写，不能当证据，也不能当反证。",
    "val.any.": "把三种作者侧证据合起来，高分档也只比低分档多一点，2–3 分和 4–5 分几乎一样。",
    "val.any.rr": "高分档有行为证据的比例约是低分档的一倍半，但区间跨过 1：数据不足以说明高分号更常做引流的事。",
    "fail.posted1.45": "高分号里大半主页只有这一篇。一个人为了相亲新开号、只发一篇、不填性别、在私信里聊，就会得 4 分。",
    "fail.posted1.01": "低分号很少只有一篇：评分高低很大程度就是“是不是新开的单帖号”。",
    "fail.lurk.45": "高分号里有一半是注册一年多才第一次发帖：先刷后发是普通用户的习惯；但买来的老号也会这样，只能算弱迹象。",
    "fail.lurk.01": "低分作者大多是先刷很久才发帖的普通用户。",
    "fail.varied.45": "主页另有好几篇、且多是生活内容的高分号很少：评分本来就会把这类号压低。",
    "fail.varied.01": "低分作者多数主页有杂七杂八的生活内容，这是真人最常见的样子。",
    "fail.anyreal.45": "高分号里有六成带着至少一种真人迹象：评分标出来的人里，很大一部分看着就像普通人。",
    "fail.anyreal.01": "低分号几乎都有真人迹象，这是基线。",
    "fail.posted1.reach45": "只发一篇相亲帖的新号，约四分之一会被评为 4–5 分，这正是“真人小号”和“引流号”分不开的地方。",
}

V05 = {  # id -> (v0.5 value, display text, reason for the change); v0.5 = report/backup_v0.5/report.html (1432 notes, 2026-11-13)
    "n.notes": (1432, "1432", "样本从 1432 扩到约 1 万，并新增门槛、搭子、纯感情三组"),
    "n.notes.dating": (1048, "1048", "扩样"), "n.notes.conflict": (176, "176", "扩样，另加 5 个新词"),
    "n.notes.control": (116, "116", "扩样"), "n.notes.wealth": (79, "79", "扩样"), "n.notes.consume": (13, "13", "扩样"),
    "n.authors.dating": (1034, "1034", "扩样"), "n.authors.conflict": (173, "173", "扩样"), "n.authors.control": (112, "112", "扩样"),
    "n.comments": (16137, "16137", "扩样"),
    "age.dating": (12, "12 天", "扩样后抓取时间拉长，搜到的老帖变多（原因未单独验证）"), "age.control": (23, "23 天", "对照组扩样后搜到更多老帖（原因未单独验证）"),
    "age.conflict": (134, "134 天", ""),
    "acc.le3.dating": (.61, "61%", ""), "acc.le3.control": (.07, "7%", "对照组从 112 位作者扩到一千多位，混进了更多刚起步的小博主"),
    "acc.span.dating": (8, "8 天", ""), "acc.late.dating": (.69, "69%", ""), "acc.late.control": (.81, "81%", ""),
    "band.45.dating": (.32, "约 32%（旧五项）", "口径改了：v0.5 用旧五项（粉丝<100、1–3 篇、跨度<30 天等），v0.3 换成粉丝和关注都<50、无半年旧帖、作者没回等；CRITERIA 第十节首轮 2826 帖时 v0.3 为 18%"),
    "band.45.control": (.04, "4%（旧五项）", "口径改了，同上"),
    "reg.likes.dating": (.57, "0.57（0.38–0.85）", "对照组从 116 帖扩到 1354 帖，粉丝分布和相亲组重叠多了，模型少靠外推；新值在旧区间内"),
    "reg.comments.dating": (2.28, "2.28（1.52–3.39）", "同上，新值在旧区间内但更窄"),
    "reg.likes.conflict": (.48, "0.48（0.30–0.76）", ""),
    "reg.comments.conflict": (1.94, "1.94（1.22–3.10）", "对立组加了 5 个新词，帖子更像普通话题帖；评论倍数下降"),
    "k5.or.dating": (.48, "0.48（0.32–0.71）", "口径改了：v0.3 评分把“作者没回”放进了分数，比值变成循环，不再可用；见 k5.or4"),
    "k5.irr.dating": (1.08, "1.08", ""),
    "k5.reply.45.dating": (.45, "45%（旧五项）", "口径改了，评分含“没回”一项，循环"),
    "k5.reply.01.dating": (.58, "58%（旧五项）", "口径改了，同上"),
    "lead.dating": (.059, "5.9%（62/1048）", ""),
    "lead.dating.L1": (23, "23", ""), "lead.dating.L3": (17, "17", ""), "lead.dating.L4": (22, "22", ""),
    "lead.dating.own": (17, "17", ""), "lead.dating.third": (46, "46", ""),
    "lead.L3.gd": (.96, "24/25", "拆字评论从 25 条增加到一百多条，新出现了江西和不显示属地的评论；仍以广东为主"),
    "lead.band45.with": (.34, "34%（21/62，旧五项）", "口径改了，评分换成 v0.3"),
    "lead.band45.without": (.32, "32%（旧五项）", "口径改了，评分换成 v0.3"),
    "k2.dating.p6": (.021, "2.1%", ""), "k2.dating.p10": (.04, "4.0%", ""),
    "fast.dating": (.135, "13.5%", ""), "fast.conflict": (.145, "14.5%", ""), "fast.control": (.185, "18.5%", "对照组扩样，新帖少了"),
    "money.v6.conflict": (.57, "57%（100/176）", "对立组加了 5 个不含钱的新词（上嫁、慕强等），也扩了样；新词部分谈钱的比例低得多（见 money.v6.conflict_newkw）"),
    "money.t3.conflict": (.22, "22%", "同上，新词帖很少写金额"),
    "money.max.conflict": (450000, "45 万元", "样本扩大后中位数回落，v0.5 的中位数只基于几十帖，不稳定"),
    "money.v5.conflict": (.04, "4%（7/176）", "v0.5 只有 7 篇，很不稳定；扩样和新词后比例更低"),
    "gate.height.dating": (.25, "25%（266/1048）", ""), "gate.looks.dating": (.13, "13%", ""), "gate.income.dating": (.02, "21 篇", ""),
    "gate.female.dating": (.35, "35%（135/390）", ""), "gate.male.dating": (.10, "10%（10/101）", ""),
    "host.conflict": (.036, "3.6%（6/165）", "对立组扩样并加了新词；v0.5 只有 6 帖命中，很不稳定"),
    "host.dating": (.016, "1.6%（16/971）", ""),
    "rc.rows": (169, "169 次（直接打开链接，9 次不可见）", "复查方法改了：直接打开链接会触发风控，改为从作者主页看；v0.5 的 169 次不能和现在比"),
}


def changed(unit, old, new):
    if new is None or (isinstance(new, float) and math.isnan(new)): return False
    if unit == "pct": return abs(new - old) >= .05 or (old and abs(new - old) / old >= .3 and abs(new - old) >= .01)
    if unit in ("x", "days", "yuan"): return old and abs(new - old) / old >= .2
    return old and abs(new - old) / old >= .5


def why(id_):
    WHY.update(WHY_EXTRA)
    if id_ in WHY: return WHY[id_]
    best = max((k for k in WHY if k.endswith(".") and id_.startswith(k)), key=len, default=None)
    return WHY[best] if best else ""


def write_md(cur):
    import deletion
    defs = {i: (u, d) for i, u, d, _ in R}
    L = ["# v0.6 数字表（report/numbers.py 生成，勿手改）\n",
         "每个数字都由 `report/numbers.py` 从 data/ 重算，改数据后先跑 `--freeze` 再跑 `--md`。分组按搜索词，不是逐帖判定。"
         "账号特征按作者算一次，其余按帖。比例都写了分母；CI 为 Wilson 95% 区间，回归倍数为 e^β 及其 95% 区间。\n",
         f"删帖和复查数字只用 {deletion.CUTOFF_TXT} 之前的复查记录。复查在这个时间停止，不再补查，这些就是最终数字，只覆盖约一半笔记。\n",
         "“v0.5”列取自 report/backup_v0.5/report.html（1432 帖）。⚑ 表示和 v0.5 差得多（比例差 ≥5 个百分点或相对变化 ≥30%，倍数和天数相对变化 ≥20%），后面写了原因。"
         "样本量只列不标。\n"]
    seen = set()
    for pre, title in FAM:
        ids = [i for i in defs if i.startswith(pre) and i not in seen]
        if not ids: continue
        if title not in seen:
            L.append(f"\n## {title}\n"); seen.add(title)
        L.append("| id | 值 | CI / n | 定义 | 解读 | v0.5 |")
        L.append("|---|---|---|---|---|---|")
        for i in ids:
            seen.add(i); unit, d = defs[i]; r = cur[i]
            old = V05.get(i); v5 = ""
            if old:
                flag = unit != "n" and changed(unit, old[0], r["v"])
                v5 = ("⚑ " if flag else "") + old[1] + (f"。{old[2]}" if old[2] and (flag or "口径" in old[2]) else "")
            L.append(f"| `{i}` | {fmt(unit, r['v'])} | {ci_txt(unit, r)} | {d} | {why(i)} | {v5} |")
    L.append("\n## 数据说明不了什么\n")
    L += [
        "1. **分不清引流号和真人小号。** 小号评分只描述账号形状。为隐私开小号的真人会得同样的分。要说是引流号，得有行为证据：跨账号共用图片、同一文案模板、评论区往外引。",
        "2. **分不清谁删的帖。** “不见了”可能是作者自删、设成私密，也可能是平台处置。主页上看不出区别。",
        "3. **删帖只覆盖一半笔记。** 复查在 2026-11-27 17:30 停止，覆盖率见 `rc.share`，按抽样臂分配，不是简单随机。",
        "4. **只看得到首屏评论。** 导流入口、套话、敌意评论都是下限。“作者没回”是上限。被折叠或删掉的评论看不到。",
        "5. **没有曝光量。** 点赞、评论的倍数说明不了推荐算法有没有放大某类帖。互动高可能来自推荐、搜索、投放，也可能来自内容本身。",
        "6. **分组靠搜索词。** 对立组“谈钱”的比例有一块是“零花钱”“彩礼”这类搜索词带出来的。用新词搜到的对立帖谈钱少得多（见 `money.v6.conflict_newkw`）。",
        "7. **对照组不够像。** 对照组多是经营多年的博主，粉丝、主页跨度天然高。“相亲组是对照组几倍”里有一部分来自对照组本身。",
        "8. **词表没做人工信度检验。** 门槛、谈钱、敌意都是词表命中，只做过 10 条一组的抽查。命中比例不等于人工判断的比例。",
        "9. **不能推断个人动机或心理。** 这里的“人为什么会这样做”是给读者的可能解释，没有问卷或访谈支持。",
        "10. **`k5.or.dating` 不能用。** v0.3 评分里含“作者一条没回”。拿这个分数去解释作者回不回话，结论是循环的。请用 `k5.or4.dating`。",
    ]
    os.makedirs(f"{ROOT}/report/drafts", exist_ok=True)
    open(f"{ROOT}/report/drafts/numbers.md", "w").write("\n".join(L) + "\n")
    print(f"wrote report/drafts/numbers.md ({len(defs)} numbers)")


if __name__ == "__main__":
    cur = compute()
    if "--freeze" in sys.argv:
        freeze(cur); print(table(cur)); print(f"\nfroze {len(cur)} values"); sys.exit(0)
    print(table(cur))
    bad = check(cur)
    if bad:
        print(f"\nFAIL: {len(bad)} value(s) differ from STORED:", file=sys.stderr)
        for b in bad: print("  ", *b, file=sys.stderr)
        sys.exit(1)
    print(f"\nOK: {len(cur)} values match STORED")
    if "--md" in sys.argv:
        write_md(cur)
