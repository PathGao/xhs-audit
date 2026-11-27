"""平台与结构：搜索排名、搜索页安全提示、IP 地区、发帖时间、评论区结构、内容形态。
所有数字从 data/ 在内存里重算，不写 data/。笔记表复用 report/numbers.py 的 cm_notes()/feats()，保证口径一致。
输出 analysis/out/structure.md 和 fig_st_*.svg/.png。report/regs/structure.py 调用这里的函数登记数字。
Usage: .venv/bin/python -I analysis/structure.py
"""
import importlib.util, math, os, random, sys
from collections import Counter, defaultdict

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

import analyze

OUT = f"{ROOT}/analysis/out"
ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富",
      "consume": "消费", "control": "对照"}
TESTED = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "control"]
FOCUS = TESTED[:-1]
CN = set("北京 天津 上海 重庆 河北 山西 辽宁 吉林 黑龙江 江苏 浙江 安徽 福建 江西 山东 河南 湖北 湖南 广东 海南 四川 贵州 云南 陕西 甘肃 "
         "青海 内蒙古 广西 西藏 宁夏 新疆".split())
CITY_KW_SUFFIX = "相亲"  # 城市+相亲：北京相亲、深圳相亲…
CITIES = ["北京", "上海", "深圳", "杭州", "成都", "广州", "武汉", "南京", "重庆", "西安", "苏州", "天津", "长沙", "郑州", "厦门", "青岛"]
PLACE_CTRL = {"美食探店", "咖啡探店"}  # 对照组里和“去某个地方”有关的词（探店），其余对照词不依赖地点
_C = {}


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (float("nan"),) * 2
    return dict(v=k / n if n else float("nan"), k=int(k), n=int(n), lo=float(lo), hi=float(hi))


def once(f):
    def g(H):
        key = (f.__name__, id(H))
        if key not in _C: _C[key] = f(H)
        return _C[key]
    g.__name__ = f.__name__
    return g


def band(H, n):
    return None if n["shell"] is None else H["shell"].band(n["shell"])


# ---------------------------------------------------------------- base table
@once
def base(H):
    ns, CM = H["cm_notes"]()
    fg = {x["noteId"]: x for x in H["feats"]()}
    pr = H["profiles_last"]()
    first_kw = {}
    for c in analyze.rows("cards.jsonl"): first_kw.setdefault(c["noteId"], c["kw"])
    EX = set(H["EXPLICIT"])
    rows = []
    for n in ns:
        f = fg[n["nid"]]
        p = (pr.get(n["uid"]) or {}).get("basic") or {}
        rows.append(dict(n=n, f=f, group=f["group"], kw=f["kw"] or first_kw.get(n["nid"]), band=band(H, n),
                         lead=bool(n["lure"] & EX), ip=p.get("ipLocation") or n["raw"]["note"].get("ipLocation")))
    return rows, CM


# ---------------------------------------------------------------- Q1 search rank
@once
def rank(H):
    """Phase-1 search lists (220 cards per keyword, rank 0 = first). Card fields cover every listed note; band/lead only opened ones."""
    rows, _ = base(H)
    by = {r["n"]["nid"]: r for r in rows}
    cards = [c for c in analyze.rows("cards.jsonl") if "via" not in c]
    best = {}
    for c in cards:
        k = (c["group"], c["noteId"])
        if k not in best or c["rank"] < best[k]["rank"]: best[k] = c
    out = {"cards": {}, "dating": {}}
    for g in ["dating", "conflict", "wealth", "control"]:
        xs = [c for (gg, _), c in best.items() if gg == g]
        top = [c for c in xs if c["rank"] < 20]; rest = [c for c in xs if c["rank"] >= 100]
        lk = lambda s: [analyze.num(c["likes"]) for c in s]
        age = lambda s: [(c["at"] / 1000 - analyze.ts(c["noteId"])) / 86400 for c in s]
        out["cards"][g] = dict(n_top=len(top), n_rest=len(rest), likes_top=float(np.median(lk(top))), likes_rest=float(np.median(lk(rest))),
                               age_top=float(np.median(age(top))), age_rest=float(np.median(age(rest))),
                               p_likes=stats.mannwhitneyu(lk(top), lk(rest)).pvalue, p_age=stats.mannwhitneyu(age(top), age(rest)).pvalue,
                               opened_top=np.mean([c["noteId"] in by for c in top]), opened_rest=np.mean([c["noteId"] in by for c in rest]))
    d = [(c["rank"], by[c["noteId"]]) for (g, _), c in best.items() if g == "dating" and c["noteId"] in by and by[c["noteId"]]["band"]]
    for name, sel in (("top", lambda r: r < 20), ("rest", lambda r: r >= 20)):
        s = [r for rk, r in d if sel(rk)]
        out["dating"][name] = dict(b45=wilson(sum(r["band"] == "4–5" for r in s), len(s)), lead=wilson(sum(r["lead"] for r in s), len(s)))
    t, r_ = out["dating"]["top"], out["dating"]["rest"]
    for k in ("b45", "lead"):
        out["dating"][f"p_{k}"] = stats.fisher_exact([[t[k]["k"], t[k]["n"] - t[k]["k"]], [r_[k]["k"], r_[k]["n"] - r_[k]["k"]]])[1]
    out["n_kw"] = len({c["kw"] for c in cards if c["group"] == "dating"})
    return out


# ---------------------------------------------------------------- Q2 search-page notices
@once
def notice(H):
    rows, _ = base(H)
    sn = analyze.rows("search_notice.jsonl")
    has, grp = {}, {}
    for r in sn:
        has[r["kw"]] = has.get(r["kw"], False) or bool(r["notice"]); grp[r["kw"]] = r["group"]
    text = Counter(t for r in sn for t in r["notice"])
    kwn = defaultdict(list)
    for r in rows: kwn[r["kw"]].append(r)
    out = dict(kw_total=len(has), kw_yes=sum(has.values()), groups=sorted({grp[k] for k in has}),
               yes_by_group={g: (sum(has[k] for k in has if grp[k] == g), sum(grp[k] == g for k in has)) for g in set(grp.values())},
               yes_kw=sorted(k for k in has if has[k]), texts=text.most_common())
    # same groups only (threshold + buddy carry notices): lead share & 4–5 share under notice vs no-notice keywords
    for g2 in (("threshold", "buddy"),):
        for flag in (True, False):
            s = [r for k in has if grp[k] in g2 and has[k] == flag for r in kwn.get(k, [])]
            sb = [r for r in s if r["band"]]
            out[f"lead_{flag}"] = wilson(sum(r["lead"] for r in s), len(s))
            out[f"b45_{flag}"] = wilson(sum(r["band"] == "4–5" for r in sb), len(sb))
    # keyword as the unit (notes inside one keyword are not independent): per-keyword lead share, Mann–Whitney
    kr = {f: [np.mean([r["lead"] for r in kwn[k]]) for k in has if grp[k] in ("threshold", "buddy") and has[k] == f and kwn.get(k)] for f in (True, False)}
    out["kw_lead_med"] = {f: float(np.median(v)) for f, v in kr.items()}
    out["kw_n"] = {f: len(v) for f, v in kr.items()}
    out["p_lead_kw"] = stats.mannwhitneyu(kr[True], kr[False]).pvalue
    a, b = out["lead_True"], out["lead_False"]
    out["p_lead"] = stats.fisher_exact([[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]])[1]
    a, b = out["b45_True"], out["b45_False"]
    out["p_b45"] = stats.fisher_exact([[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]])[1]
    return out


# ---------------------------------------------------------------- Q3 IP regions & search localisation
@once
def region(H):
    rows, _ = base(H)
    out = {"group": {}}
    for g in ZH:
        ips = [r["ip"] for r in rows if r["group"] == g and r["ip"]]
        c = Counter(ips)
        out["group"][g] = dict(bj=wilson(c["北京"], len(ips)), gd=wilson(c["广东"], len(ips)),
                               abroad=wilson(sum(v for k, v in c.items() if k not in CN), len(ips)), top=c.most_common(4),
                               cover=wilson(len(ips), sum(r["group"] == g for r in rows)))
    def kwset(pred):
        ips = [r["ip"] for r in rows if r["ip"] and pred(r)]
        return wilson(ips.count("北京"), len(ips))
    is_city = lambda kw: kw and kw.endswith(CITY_KW_SUFFIX) and kw[:-2] in CITIES
    out["kw"] = dict(
        dating_generic=kwset(lambda r: r["group"] == "dating" and not is_city(r["kw"])),
        dating_othercity=kwset(lambda r: r["group"] == "dating" and is_city(r["kw"]) and r["kw"] != "北京相亲"),
        dating_bjcity=kwset(lambda r: r["group"] == "dating" and r["kw"] == "北京相亲"),
        ctrl_place=kwset(lambda r: r["group"] == "control" and r["kw"] in PLACE_CTRL),
        ctrl_home=kwset(lambda r: r["group"] == "control" and r["kw"] not in PLACE_CTRL),
    )
    a, b = out["kw"]["ctrl_place"], out["kw"]["ctrl_home"]
    out["p_ctrl"] = stats.fisher_exact([[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]])[1]
    a, b = out["kw"]["dating_generic"], out["kw"]["dating_othercity"]
    out["p_dating"] = stats.fisher_exact([[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]])[1]
    # claimed city vs IP, dating only
    d = [r for r in rows if r["group"] == "dating"]
    cl = [r for r in d if r["f"]["claimed_city"]]
    out["claimed"] = wilson(len(cl), len(d))
    out["mismatch"] = wilson(sum(r["f"]["ip_mismatch"] for r in cl), len(cl))
    for b_ in ("0–1", "4–5"):
        s = [r for r in cl if r["band"] == b_]
        out[f"mismatch_{b_}"] = wilson(sum(r["f"]["ip_mismatch"] for r in s), len(s))
    s = [r for r in cl if r["lead"]]
    out["mismatch_lead"] = wilson(sum(r["f"]["ip_mismatch"] for r in s), len(s))
    a, b = out["mismatch_0–1"], out["mismatch_4–5"]
    out["p_mismatch"] = stats.fisher_exact([[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]])[1]
    return out


# ---------------------------------------------------------------- Q4 late-night posting
@once
def late(H):
    rows, _ = base(H)
    out = {}
    for g in ZH:
        h = [r["f"]["hour"] for r in rows if r["group"] == g and r["f"]["hour"] is not None]
        out[g] = wilson(sum(x < 6 for x in h), len(h))
    c = out["control"]
    out["p"] = {g: stats.fisher_exact([[out[g]["k"], out[g]["n"] - out[g]["k"]], [c["k"], c["n"] - c["k"]]])[1] for g in FOCUS}
    for b_ in ("0–1", "4–5"):
        h = [r["f"]["hour"] for r in rows if r["group"] == "dating" and r["band"] == b_ and r["f"]["hour"] is not None]
        out[f"dating_{b_}"] = wilson(sum(x < 6 for x in h), len(h))
    a, b = out["dating_0–1"], out["dating_4–5"]
    out["p_band"] = stats.fisher_exact([[a["k"], a["n"] - a["k"]], [b["k"], b["n"] - b["k"]]])[1]
    return out


# ---------------------------------------------------------------- Q5/Q6 comment-section structure
@once
def threads(H):
    """First-screen other-user top-level comments. top1 = share of their likes held by the most-liked one (notes with ≥5 such
    comments and ≥10 likes among them). deep = share of top-level comments with ≥3 replies (subCount, the platform's own count).
    author_in = share of those comment threads where the note's author replied inside the thread."""
    rows, _ = base(H)
    num = analyze.num
    T, out = [], {"top1": {}, "deep": {}, "author_in": {}}
    for r in rows:
        n = r["n"]; raw = n["raw"].get("comments") or []
        oth = [c for c in raw if "is_author" not in (c.get("tags") or []) and c.get("uid") != n["uid"]]
        if not oth or not n["age_d"]: continue
        L = [num(c["likes"]) for c in oth]; S = [num(c.get("subCount")) for c in oth]
        A = [any("is_author" in (s.get("tags") or []) for s in c.get("subs") or []) for c in oth]
        T.append(dict(group=r["group"], uid=n["uid"], k=len(oth), top1=max(L) / sum(L) if len(oth) >= 5 and sum(L) >= 10 else None,
                      deep=sum(s >= 3 for s in S), ain=sum(A), lnc=math.log1p(n["ncom"]), lnl=math.log1p(n["likes"]), la=math.log(n["age_d"])))
    df = pd.DataFrame(T)
    for g in ZH:
        s = df[df.group == g]; t1 = s.top1.dropna()
        out["top1"][g] = dict(v=float(t1.mean()), n=len(t1), lo=float(t1.mean() - 1.96 * t1.std() / math.sqrt(len(t1))),
                              hi=float(t1.mean() + 1.96 * t1.std() / math.sqrt(len(t1))))
        out["deep"][g] = wilson(int(s.deep.sum()), int(s.k.sum()))
        out["author_in"][g] = wilson(int(s.ain.sum()), int(s.k.sum()))
    d1 = df[df.group != "consume"].dropna(subset=["top1"]).copy(); d1["lk"] = np.log(d1.k)
    import statsmodels.formula.api as smf
    d1["group"] = pd.Categorical(d1["group"], categories=["control"] + FOCUS); d1 = d1.dropna(subset=["group"])
    m1 = smf.ols("top1 ~ C(group) + lk + lnc + lnl + la", d1).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d1["uid"])[0]})
    d2 = df[df.group != "consume"].copy(); d2["dshare"] = d2.deep / d2.k; d2["lk"] = np.log(d2.k)
    d2["group"] = pd.Categorical(d2["group"], categories=["control"] + FOCUS); d2 = d2.dropna(subset=["group"])
    m2 = smf.ols("dshare ~ C(group) + lk + lnc + lnl + la", d2).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d2["uid"])[0]})
    out["adj"] = {}
    for name, m in (("top1", m1), ("deep", m2)):
        for g in FOCUS:
            t = f"C(group)[T.{g}]"; lo, hi = m.conf_int().loc[t]
            out["adj"][(name, g)] = dict(v=float(m.params[t]), lo=float(lo), hi=float(hi), n=int(m.nobs), p=float(m.pvalues[t]))
    return out


# ---------------------------------------------------------------- Q7 accounts commenting under many authors
@once
def wide(H, B=200, N=800, MIN_AUTH=5):
    rows, CM = base(H)
    EX = set(H["EXPLICIT"])
    def pairs(rs):
        for r in rs:
            n = r["n"]
            for c in n["cs"]:
                if c["layer"] == "other" and c.get("uid") and c["uid"] != n["uid"]: yield r, n, c
    auth = defaultdict(set)
    for r, n, c in pairs(rows): auth[c["uid"]].add(n["uid"])
    W = {u for u, s in auth.items() if len(s) >= MIN_AUTH}
    out = dict(n_wide=len(W), n_commenters=len(auth), all={}, eq={})
    for g in ZH:
        cs = [c["uid"] for r, n, c in pairs([r for r in rows if r["group"] == g])]
        out["all"][g] = wilson(sum(u in W for u in cs), len(cs))
    lk = [bool(set(CM.lure_hits(c.get("text"))) & EX) for r, n, c in pairs([r for r in rows if r["group"] == "dating"]) if c["uid"] in W]
    out["lead_wide"] = wilson(sum(lk), len(lk))
    lo_ = [bool(set(CM.lure_hits(c.get("text"))) & EX) for r, n, c in pairs([r for r in rows if r["group"] == "dating"]) if c["uid"] not in W]
    out["lead_other"] = wilson(sum(lo_), len(lo_))
    # equal volume: N notes per group, ≥5 distinct authors counted inside the sample only
    rng = random.Random(0)
    for g in TESTED:
        xs = [r for r in rows if r["group"] == g]; vals = []
        for _ in range(B):
            s = rng.sample(xs, N); ao = defaultdict(set); cs = []
            for r, n, c in pairs(s): ao[c["uid"]].add(n["uid"]); cs.append(c["uid"])
            w = {u for u, v in ao.items() if len(v) >= MIN_AUTH}
            vals.append(sum(u in w for u in cs) / len(cs))
        out["eq"][g] = dict(v=float(np.mean(vals)), lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)), n=N)
    out["eq_ratio"] = out["eq"]["dating"]["v"] / out["eq"]["control"]["v"]
    return out


# ---------------------------------------------------------------- Q8 content form
@once
def form(H):
    rows, _ = base(H)
    out = {}
    for g in ZH:
        s = [r for r in rows if r["group"] == g]
        title = [len(r["n"]["raw"]["note"].get("title") or "") for r in s]
        img = [r["f"]["img"] or 0 for r in s if not r["f"]["video"]]
        out[g] = dict(video=wilson(sum(bool(r["f"]["video"]) for r in s), len(s)), img=float(np.median(img)), img_mean=float(np.mean(img)),
                      title=float(np.median(title)), tags=float(np.median([r["f"]["hashtags"] for r in s])),
                      tags0=wilson(sum(r["f"]["hashtags"] == 0 for r in s), len(s)), _img=img, _title=title, _tags=[r["f"]["hashtags"] for r in s])
    c = out["control"]
    out["p"] = {}
    for g in FOCUS:
        o = out[g]
        out["p"][("video", g)] = stats.fisher_exact([[o["video"]["k"], o["video"]["n"] - o["video"]["k"]], [c["video"]["k"], c["video"]["n"] - c["video"]["k"]]])[1]
        for k in ("_img", "_title", "_tags"): out["p"][(k[1:], g)] = stats.mannwhitneyu(o[k], c[k]).pvalue
    return out


# ---------------------------------------------------------------- BH across every test in this file
@once
def bh(H):
    P = {}
    r = rank(H)
    for g, v in r["cards"].items(): P[f"rank.likes.{g}"] = v["p_likes"]; P[f"rank.age.{g}"] = v["p_age"]
    P["rank.b45"] = r["dating"]["p_b45"]; P["rank.lead"] = r["dating"]["p_lead"]
    nt = notice(H); P["notice.lead"] = nt["p_lead"]; P["notice.b45"] = nt["p_b45"]
    rg = region(H); P["ip.ctrl"] = rg["p_ctrl"]; P["ip.dating"] = rg["p_dating"]; P["city.mismatch"] = rg["p_mismatch"]
    lt = late(H)
    for g, p in lt["p"].items(): P[f"late.{g}"] = p
    P["late.band"] = lt["p_band"]
    th = threads(H)
    for (k, g), v in th["adj"].items(): P[f"{k}.{g}"] = v["p"]
    fm = form(H)
    for (k, g), p in fm["p"].items(): P[f"form.{k}.{g}"] = p
    keys = list(P); q = multipletests([P[k] for k in keys], method="fdr_bh")[1]
    return {k: (P[k], float(qq)) for k, qq in zip(keys, q)}


# ---------------------------------------------------------------- figures + markdown
def load_H():
    spec = importlib.util.spec_from_file_location("numbers_reg", f"{ROOT}/report/numbers.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return vars(m)


def pc(d): return f"{d['v'] * 100:.1f}%（{d['k']}/{d['n']}，{d['lo'] * 100:.1f}–{d['hi'] * 100:.1f}%）"


def figs(H):
    from style import plt, RED, MID, DARK, MM, save, GC
    gs = TESTED
    lab = [ZH[g] for g in gs]
    # F1 comment structure: top1 share and deep-thread share
    th = threads(H)
    fig, axs = plt.subplots(1, 2, figsize=(166 * MM, 62 * MM), layout="constrained")
    for ax, key, xl in ((axs[0], "top1", "最热评论占首屏他人评论点赞的比例（帖均）"), (axs[1], "deep", "首屏他人评论里有 ≥3 条回复的比例")):
        v = [th[key][g]["v"] for g in gs]; lo = [th[key][g]["lo"] for g in gs]; hi = [th[key][g]["hi"] for g in gs]
        y = np.arange(len(gs))[::-1]
        ax.barh(y, v, color=[GC[g] if g != "control" else MID for g in gs], height=.6)
        ax.errorbar(v, y, xerr=[np.array(v) - lo, np.array(hi) - v], fmt="none", ecolor=DARK, lw=.7, capsize=1.5)
        for yy, hh, vv in zip(y, hi, v): ax.text(hh + .008, yy, f"{vv * 100:.0f}%", va="center", fontsize=7.5)
        ax.set_yticks(y, lab); ax.set_xlabel(xl); ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    save(fig, f"{OUT}/fig_st_threads")
    # F2 Beijing share by keyword type
    rg = region(H)["kw"]
    items = [("相亲·不带城市的词", rg["dating_generic"], RED), ("相亲·其他城市+相亲", rg["dating_othercity"], RED),
             ("对照·探店（美食/咖啡）", rg["ctrl_place"], MID), ("对照·其余 11 个词", rg["ctrl_home"], MID)]
    fig, ax = plt.subplots(figsize=(166 * MM, 46 * MM), layout="constrained")
    y = np.arange(len(items))[::-1]
    v = [d["v"] for _, d, _ in items]
    ax.barh(y, v, color=[c for *_, c in items], height=.6)
    ax.errorbar(v, y, xerr=[[d["v"] - d["lo"] for _, d, _ in items], [d["hi"] - d["v"] for _, d, _ in items]], fmt="none", ecolor=DARK, lw=.7, capsize=1.5)
    for yy, (_, d, _) in zip(y, items): ax.text(d["hi"] + .01, yy, f"{d['v'] * 100:.0f}%（{d['k']}/{d['n']}）", va="center", fontsize=7.5)
    ax.set_yticks(y, [a for a, *_ in items]); ax.set_xlabel("作者 IP 属地为北京的比例")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    save(fig, f"{OUT}/fig_st_beijing")
    # F3 equal-volume wide commenters
    w = wide(H)["eq"]
    fig, ax = plt.subplots(figsize=(166 * MM, 52 * MM), layout="constrained")
    y = np.arange(len(gs))[::-1]; v = [w[g]["v"] for g in gs]
    ax.barh(y, v, color=[GC[g] if g != "control" else MID for g in gs], height=.6)
    ax.errorbar(v, y, xerr=[[w[g]["v"] - w[g]["lo"] for g in gs], [w[g]["hi"] - w[g]["v"] for g in gs]], fmt="none", ecolor=DARK, lw=.7, capsize=1.5)
    for yy, g in zip(y, gs): ax.text(w[g]["hi"] + .001, yy, f"{w[g]['v'] * 100:.1f}%", va="center", fontsize=7.5)
    ax.set_yticks(y, lab); ax.set_xlabel("每组随机抽 800 帖：在 ≥5 位不同作者帖下留言的账号写的评论占比（200 次抽样）")
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    save(fig, f"{OUT}/fig_st_wide")
    # F4 search rank (dating): top-20 vs rank ≥20
    r = rank(H)["dating"]
    fig, ax = plt.subplots(figsize=(166 * MM, 40 * MM), layout="constrained")
    items = [("前 20 名·小号评分 4–5 分", r["top"]["b45"]), ("第 21 名以后·小号评分 4–5 分", r["rest"]["b45"]),
             ("前 20 名·评论区有导流入口", r["top"]["lead"]), ("第 21 名以后·评论区有导流入口", r["rest"]["lead"])]
    y = np.arange(len(items))[::-1]; v = [d["v"] for _, d in items]
    ax.barh(y, v, color=[RED, MID, RED, MID], height=.6)
    ax.errorbar(v, y, xerr=[[d["v"] - d["lo"] for _, d in items], [d["hi"] - d["v"] for _, d in items]], fmt="none", ecolor=DARK, lw=.7, capsize=1.5)
    for yy, (_, d) in zip(y, items): ax.text(d["hi"] + .004, yy, f"{d['v'] * 100:.1f}%（{d['k']}/{d['n']}）", va="center", fontsize=7.5)
    ax.set_yticks(y, [a for a, _ in items]); ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("相亲关键词搜索结果里，已打开的帖")
    save(fig, f"{OUT}/fig_st_rank")


def write_md(H):
    Q = bh(H)
    q = lambda k: f"q={Q[k][1]:.3g}"
    L = ["# 平台与结构：搜索、提示、地区、时间、评论区（analysis/structure.py 生成）\n",
         "所有比例带 Wilson 95% CI。本文件所有检验（Fisher 精确检验、Mann–Whitney、回归系数）合在一起做 BH 校正，共 "
         f"{len(Q)} 次，表里的 q 是校正后的值。评论只有首屏。\n"]
    r = rank(H)
    L.append("## 1 搜索排名\n")
    L.append(f"第一轮搜索每个词一次列 220 张卡片（rank 0 = 第一张）。相亲 {r['n_kw']} 个词。卡片自带点赞数，笔记 ID 前 8 位是发帖时间，所以点赞和帖龄覆盖全部卡片；评分和导流只在打开过的帖上有。打开顺序按排名优先，所以靠后的帖打开得少，但同一排名内打开与否和帖子内容无关。\n")
    L.append("| 组 | 前 20 名 n | 第 101 名以后 n | 点赞中位（前 20 / 后） | q | 帖龄中位天（前 20 / 后） | q | 打开比例（前 20 / 后） |")
    L.append("|---|---|---|---|---|---|---|---|")
    for g, v in r["cards"].items():
        L.append(f"| {ZH[g]} | {v['n_top']} | {v['n_rest']} | {v['likes_top']:.0f} / {v['likes_rest']:.0f} | {q('rank.likes.' + g)} | {v['age_top']:.0f} / {v['age_rest']:.0f} | {q('rank.age.' + g)} | {v['opened_top']:.0%} / {v['opened_rest']:.0%} |")
    d = r["dating"]
    L.append(f"\n相亲组已打开的帖：小号评分 4–5 分，前 20 名 {pc(d['top']['b45'])}，第 21 名以后 {pc(d['rest']['b45'])}，{q('rank.b45')}。"
             f"评论区有显性导流入口，前 20 名 {pc(d['top']['lead'])}，第 21 名以后 {pc(d['rest']['lead'])}，{q('rank.lead')}。\n")
    nt = notice(H)
    L.append("## 2 搜索页安全提示\n")
    L.append(f"记录了提示的搜索词 {nt['kw_total']} 个，出提示的 {nt['kw_yes']} 个。记录开始得晚，相亲组的词一个都没记录到（覆盖组：{'、'.join(ZH[g] for g in nt['groups'])}）。\n")
    L.append("各组出提示的词数：" + "，".join(f"{ZH[g]} {a}/{b}" for g, (a, b) in sorted(nt["yes_by_group"].items())) + "。\n")
    L.append("出提示的词：" + "、".join(nt["yes_kw"]) + "。\n")
    L.append("提示文字（按出现次数）：" + "；".join(f"“{t}” {c}" for t, c in nt["texts"]) + "。\n")
    L.append(f"只比门槛组和搭子组（两组都有出提示和不出提示的词）：出提示的词下，帖子评论区有显性导流入口 {pc(nt['lead_True'])}，不出提示的词 {pc(nt['lead_False'])}，{q('notice.lead')}。"
             f"作者小号评分 4–5 分：{pc(nt['b45_True'])} vs {pc(nt['b45_False'])}，{q('notice.b45')}。\n")
    L.append(f"以搜索词为单位（同一个词下的帖不独立）：出提示的 {nt['kw_n'][True]} 个词，导流帖比例中位数 {nt['kw_lead_med'][True]:.1%}；"
             f"不出提示的 {nt['kw_n'][False]} 个词 {nt['kw_lead_med'][False]:.1%}；Mann–Whitney p={nt['p_lead_kw']:.3g}（未进 BH）。\n")
    rg = region(H)
    L.append("## 3 IP 属地\n")
    L.append("作者 IP 属地取主页，没有再取笔记页。IP 属地是省级标签，境外显示国家。\n")
    L.append("| 组 | 有属地的帖 | 北京 | 广东 | 境外/港澳台 | 前四 |")
    L.append("|---|---|---|---|---|---|")
    for g, v in rg["group"].items():
        L.append(f"| {ZH[g]} | {pc(v['cover'])} | {pc(v['bj'])} | {pc(v['gd'])} | {pc(v['abroad'])} | {'、'.join(f'{a} {b}' for a, b in v['top'])} |")
    k = rg["kw"]
    L.append(f"\n按搜索词类型看北京占比：相亲·不带城市的词 {pc(k['dating_generic'])}；相亲·其他城市+相亲 {pc(k['dating_othercity'])}（{q('ip.dating')}）；"
             f"北京相亲 {pc(k['dating_bjcity'])}。对照·探店 {pc(k['ctrl_place'])}；对照·其余词 {pc(k['ctrl_home'])}（{q('ip.ctrl')}）。\n")
    L.append(f"相亲帖正文提到城市：{pc(rg['claimed'])}。其中 IP 省份不在提到的城市里：{pc(rg['mismatch'])}。评分 0–1 分 {pc(rg['mismatch_0–1'])}，4–5 分 {pc(rg['mismatch_4–5'])}，{q('city.mismatch')}；评论区有导流入口的帖 {pc(rg['mismatch_lead'])}。"
             "注意：比的是城市名和省名，城市名在本省时（如 深圳/广东）会被判为不一致，这个口径沿用 analyze.py，偏高。\n")
    lt = late(H)
    L.append("## 4 深夜发帖（北京时间 0–5 点）\n")
    L.append("| 组 | 0–5 点发帖 | vs 对照 q |"); L.append("|---|---|---|")
    for g in ZH: L.append(f"| {ZH[g]} | {pc(lt[g])} | {q('late.' + g) if g in FOCUS else ''} |")
    L.append(f"\n相亲组内：评分 0–1 分 {pc(lt['dating_0–1'])}，4–5 分 {pc(lt['dating_4–5'])}，{q('late.band')}。\n")
    th = threads(H)
    L.append("## 5 评论区结构\n")
    L.append("| 组 | 最热评论点赞占比（帖均，n 帖） | 有 ≥3 条回复的评论 | 作者在楼里回过话的评论 |"); L.append("|---|---|---|---|")
    for g in ZH:
        t1 = th["top1"][g]
        L.append(f"| {ZH[g]} | {t1['v'] * 100:.1f}%（n={t1['n']}，{t1['lo'] * 100:.1f}–{t1['hi'] * 100:.1f}%） | {pc(th['deep'][g])} | {pc(th['author_in'][g])} |")
    L.append("\n控制首屏评论条数、总评论数、点赞、帖龄后（OLS，按作者聚类），各组减对照组，单位是百分点：\n")
    L.append("| 组 | 最热评论占比 | q | ≥3 回复的评论占比 | q |"); L.append("|---|---|---|---|---|")
    for g in FOCUS:
        a, b = th["adj"][("top1", g)], th["adj"][("deep", g)]
        L.append(f"| {ZH[g]} | {a['v'] * 100:+.1f}（{a['lo'] * 100:+.1f}, {a['hi'] * 100:+.1f}） | {q('top1.' + g)} | {b['v'] * 100:+.1f}（{b['lo'] * 100:+.1f}, {b['hi'] * 100:+.1f}） | {q('deep.' + g)} |")
    w = wide(H)
    L.append("\n## 6 在很多作者帖下留言的账号\n")
    L.append(f"全部 {w['n_commenters']} 个评论账号里，在 ≥5 位不同作者的帖下留过首屏评论的 {w['n_wide']} 个。\n")
    L.append("| 组 | 全数据：这些账号写的评论占比 | 等量抽样（800 帖 ×200 次，组内算 ≥5 作者） |"); L.append("|---|---|---|")
    for g in ZH:
        e = w["eq"].get(g)
        es = f"{e['v'] * 100:.2f}%（{e['lo'] * 100:.2f}–{e['hi'] * 100:.2f}%）" if e else ""
        L.append(f"| {ZH[g]} | {pc(w['all'][g])} | {es} |")
    L.append(f"\n等量抽样下相亲组是对照组的 {w['eq_ratio']:.1f} 倍。相亲帖下这些账号写的评论里，显性导流入口 {pc(w['lead_wide'])}；其他账号 {pc(w['lead_other'])}。\n")
    fm = form(H)
    L.append("## 7 内容形态\n")
    L.append("| 组 | 视频 | q | 图文帖图片数中位 | q | 标题字数中位 | q | 话题标签数中位 | q | 不带话题标签 |"); L.append("|---|---|---|---|---|---|---|---|---|---|")
    for g in ZH:
        o = fm[g]; qq = (lambda k: q(f"form.{k}.{g}")) if g in FOCUS else (lambda k: "")
        L.append(f"| {ZH[g]} | {pc(o['video'])} | {qq('video')} | {o['img']:.0f} | {qq('img')} | {o['title']:.0f} | {qq('title')} | {o['tags']:.0f} | {qq('tags')} | {pc(o['tags0'])} |")
    L.append("\n图：fig_st_rank、fig_st_beijing、fig_st_threads、fig_st_wide（.svg/.png）。\n")
    open(f"{OUT}/structure.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    H = load_H()
    figs(H); write_md(H)
    print(open(f"{OUT}/structure.md").read())
