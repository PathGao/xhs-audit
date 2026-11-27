"""女性作者多的话题，评论区是不是更爱吵、更有戾气？
没有读者性别数据。代理变量：每个搜索词下“填了性别的作者”里女性的比例（主页性别图标）。
结果变量：首屏他人评论命中 gatekeep.py 敌意词表（HOSTILE_RX）。先人工复核词表，再做：
  1. 搜索词层面：女性作者比例 vs 敌意帖比例（散点 + Spearman）；
  2. 帖子层面：logit / 分数 logit，控制组别固定效应、点赞、评论、帖龄、首屏他人评论数、视频、作者本人性别，按搜索词聚类；
  3. 同一搜索词内：女性作者帖 vs 男性作者帖（Mantel–Haenszel，按搜索词分层）。
输出 analysis/out/gender_topics.md 和 fig_gt_*.svg/.png。只读 data/。
Usage: .venv/bin/python -I analysis/gender_topics.py
"""
import os, re, sys, datetime as dt
from collections import Counter
from functools import cache

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
import analyze as A
import content as CT
import comments as CM
import gatekeep as GK
from style import plt, RED, MID, DARK, LINE, INK, MM, save  # 在 content/gatekeep 之后导入，用它的 rcParams

import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.contingency_tables import StratifiedTable
from scipy.stats import spearmanr

OUT = f"{ROOT}/analysis/out"
CST = dt.timezone(dt.timedelta(hours=8))
GZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富", "consume": "消费", "control": "对照"}
GENDER_FOCUS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth"]  # 两性话题组；consume、control 是美妆和日常话题
MIN_KW = 20  # 搜索词层面：至少 20 位填了性别的作者、20 篇有他人首屏评论的帖

# ---------- 词表复核 ----------
# 2026-11-27 人工读了三份随机样本（文本经 comments.mask() 脱敏后阅读，不写进输出）：
#   H：gatekeep 敌意词命中 40 条；N：未命中 40 条；S：试做的“更严词表”STRICT 命中 40 条。
# 判定：A = 攻击发帖人或其他评论者；B = 贬低不在场的第三方或整个性别群体；X = 不是敌意（自述、自嘲、情绪词、剧情复述、字面撞词）。
# 公开版：人工复核样本（评论 id 前缀 -> 判定）不公开，只留判定计数。原表 118 个键，A=10 B=13 X=95。
# The hand-review sample is withheld in the public copy: its keys are comment-id prefixes from the crawled data.
REVIEW = {}
# 复核看到的误判类型（不引原文）：情绪自述（“破防了”）、“男的女的都……”这类撞词、相亲自我介绍里的“拜金勿扰”、
# 自嘲（穷鬼、矮子、长得丑）、剧情或经历复述（活该、下贱、舔狗、白嫖）、“匹配吗/般配吗”撞“配吗”、“水滚开”撞“滚开”、
# 叙事里的“有病”。真正的敌意多是贬低不在场的第三方（前任、某类男女），直接冲着发帖人的少。
STRICT = re.compile(r"傻逼|傻b|傻B|煞笔|沙比|(?<![a-zA-Z])sb(?![a-zA-Z])|脑残|弱智|智障|神经病|滚吧|滚开|滚远|给我滚|爬开|贱人|贱货|婊"
                    r"|你也配|也配|配吗|照照镜子|撒泡尿|做梦吧|醒醒吧|想屁吃|垃圾[男女人]|你个垃圾|真垃圾|丑八怪|你算什么|什么玩意|没脑子|废物(?!测试)|cnm|nmsl|有病|你急了")
# 敏感性分析用的“清洗词表”：从 HOSTILE_RX 去掉上面两轮复核里多数是误判的词，以及和搜索词重名、会被话题带出来的词（丑男、矮男、普信）。
# 这是看过样本以后才定的，它的精确率是事后估计，偏乐观。
DROP = {"破防了", "男的都", "女的都", "男人都", "女人都", "活该", "舔狗", "白嫖", "穷鬼", "矮子", "长得丑", "这么丑", "又丑", "丑男", "矮男",
        "闭嘴", "配吗", "有病", "滚开", "下贱", "废物", "拜金", "也配", "普信"}


def hostile_clean(t):
    t = t or ""
    for m in GK.HOSTILE_RX.finditer(t):
        a = m.start()
        if GK.NEG.search(t[max(0, a - 2):a]): continue
        if m.group(0) in DROP: continue
        return m
    return None


def review_samples(notes):
    """同 2026-11-27 复核时的抽样：他人评论按 id 排序，种子 20261127 先抽 40 条命中、再抽 40 条未命中；STRICT 命中用种子 7。"""
    allc = [(n["group"], x) for n in notes if n["group"] in CT.GROUPS for x in n["cs"] if x["layer"] == "other" and x.get("uid") != n["uid"]]
    allc.sort(key=lambda z: z[1].get("id") or "")
    hit = [x for _, x in allc if GK.hostile(x.get("text") or "")]
    non = [x for _, x in allc if not GK.hostile(x.get("text") or "")]
    strict = [x for _, x in allc if GK.first(x.get("text") or "", STRICT)]
    rng = np.random.default_rng(20261127)
    H = [hit[i] for i in sorted(rng.choice(len(hit), 40, replace=False))]
    N = [non[i] for i in sorted(rng.choice(len(non), 40, replace=False))]
    S = [strict[i] for i in sorted(np.random.default_rng(7).choice(len(strict), 40, replace=False))]
    return dict(H=H, N=N, S=S, n_all=len(allc), n_hit=len(hit), n_non=len(non), n_strict=len(strict), n_clean=sum(bool(hostile_clean(x.get("text"))) for _, x in allc))


def verdicts(xs):
    v = [REVIEW.get((x.get("id") or "")[:8]) for x in xs]
    assert all(v), "抽样换了（数据变了？），有未复核的评论"
    return Counter(v)


# ---------- 数据 ----------
def gender_check(profs):
    """主页 basic.gender 和性别图标对一对：1 = gender-female 图标，0 = gender-male 图标，2 = 无图标（未设置）。"""
    c = Counter()
    for p in profs.values():
        icons = [t.get("icon") or "" for t in p.get("tags") or [] if t.get("tagType") == "info"]
        ic = "female" if any("gender-female" in i for i in icons) else "male" if any("gender-male" in i for i in icons) else "none"
        c[((p.get("basic") or {}).get("gender"), ic)] += 1
    return c


@cache
def load():
    df, raw = GK.load()  # 全部 8 组；n_oth/n_host/any_host/attack 等首屏他人评论变量；gender = 作者主页性别
    cards = {}
    for c in A.rows("cards.jsonl"): cards.setdefault(c["noteId"], c)
    df["kw"] = df.noteId.map(lambda i: cards[i]["kw"])  # 和 group 同一张卡（第一张）
    profs = {p["userId"]: p for p in A.rows("profiles.jsonl")}

    def clean_counts(i):
        n = raw[i]; h = 0
        for c in n["raw"].get("comments") or []:
            for x in [c] + (c.get("subs") or []):
                if "is_author" in (x.get("tags") or []) or x.get("uid") == n["uid"]: continue
                h += bool(hostile_clean(x.get("text")))
        return h
    df["n_host_c"] = df.noteId.map(clean_counts)
    df["any_host_c"] = (df.n_host_c > 0).astype(int)
    df["gcat"] = df.gender.map({0: "男", 1: "女", 2: "未设置"}).fillna("无主页")
    # 搜索词的女性作者比例：只算填了性别的作者（0/1）。帖子层面用“去掉本帖作者”的留一比例，避免和作者本人性别机械相关。
    df["is_f"] = (df.gender == 1).astype(int); df["is_set"] = df.gender.isin([0, 1]).astype(int)
    kf = df.groupby("kw")[["is_f", "is_set"]].transform("sum")
    df["kw_f"], df["kw_set"] = kf.is_f, kf.is_set
    loo_set = df.kw_set - df.is_set
    df["fs_loo"] = np.where(loo_set >= 10, (df.kw_f - df.is_f) / loo_set.clip(lower=1), np.nan)
    # 评论者性别：评论记录里没有性别字段；只有同时也是本样本作者的评论者才有主页
    oc = [x for n in raw.values() for x in n["cs"] if x["layer"] == "other" and x.get("uid") != n["uid"]]
    cov = dict(n=len(oc), prof=sum(x.get("uid") in profs for x in oc),
               setg=sum(((profs.get(x.get("uid")) or {}).get("basic") or {}).get("gender") in (0, 1) for x in oc))
    return df, raw, profs, cov


@cache
def model_frame():
    df, *_ = load()
    d = df[(df.n_oth > 0) & df.fs_loo.notna() & df.age_d.notna()].copy()
    d["fs10"] = d.fs_loo * 10  # 每 10 个百分点
    d["llike"], d["lcom"], d["lage"], d["loth"] = np.log1p(d.likes), np.log1p(d.comments), np.log(d.age_d), np.log(d.n_oth)
    # 作者本人性别三档：男、女、未知（未设置或没抓到主页）。分四档时清洗词表的模型因“无主页”档没有事件而不收敛。
    d["gcat"] = pd.Categorical(d.gcat.replace({"未设置": "未知", "无主页": "未知"}), categories=["男", "女", "未知"])
    d["kwid"] = pd.factorize(d.kw)[0]
    d["n_fail"], d["n_fail_c"] = d.n_oth - d.n_host, d.n_oth - d.n_host_c
    return d


CTRL = "llike + lcom + lage + loth + video + C(gcat)"


@cache
def models():
    """主模型：logit(≥1 条敌意) 和分数 logit(敌意占比)，女性作者比例每 +10pp 的优势比；按搜索词聚类。"""
    d = model_frame()
    out = {}
    for lab, y, k, f in [("main", "any_host", "n_host", "n_fail"), ("clean", "any_host_c", "n_host_c", "n_fail_c")]:
        for fe, rhs in [("fe", f"fs10 + C(group) + {CTRL}"), ("nofe", f"fs10 + {CTRL}"), ("raw", "fs10")]:
            m = smf.logit(f"{y} ~ {rhs}", d).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": d.kwid})
            assert m.mle_retvals["converged"], (lab, fe)
            out[(lab, "logit", fe)] = m
        # 二项 GLM，因变量 = (敌意条数, 非敌意条数)：敌意评论占他人评论的比例
        out[(lab, "frac", "fe")] = smf.glm(f"{k} + {f} ~ fs10 + C(group) + {CTRL}", d, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d.kwid})
    return out


MALE_LOOKS = ["丑男", "矮男", "男生 身高 自卑"]  # 门槛组里谈男性外貌的三个词：女性作者比例最低（四成上下），评论又会复述“丑男、矮子”


@cache
def robust():
    """主模型的稳健性：逐个去掉一个搜索词（范围）；去掉 MALE_LOOKS 三个词；换代理 = 女性作者占全部作者（未设置、无主页算非女）。"""
    d = model_frame()
    def fit(s, x="fs10"):
        s = s[s.groupby("group").any_host.transform("sum") > 0]  # 去掉某个词后整组没有事件（如消费组去掉热玛吉），该组固定效应不可估，整组不进模型
        m = smf.logit(f"any_host ~ {x} + C(group) + {CTRL}", s).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": pd.factorize(s.kw)[0]})
        assert m.mle_retvals["converged"]
        return m
    loo = sorted((orci(fit(d[d.kw != kw]), "fs10")["v"], kw) for kw in d.kw.unique())
    df, *_ = load()
    fa = df.groupby("kw").is_f.mean()
    d2 = d.assign(fa10=d.kw.map(fa) * 10)
    return dict(loo_min=loo[0], loo_max=loo[-1], drop3=orci(fit(d[~d.kw.isin(MALE_LOOKS)]), "fs10"), alt=orci(fit(d2, "fa10"), "fa10"))


def orci(m, term):
    b, (lo, hi) = m.params[term], m.conf_int().loc[term]
    return dict(v=float(np.exp(b)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(m.pvalues[term]), n=int(m.nobs))


@cache
def kw_table():
    """搜索词层面：女性作者比例（填了性别的作者）和 ≥1 条敌意评论的帖占比（有他人首屏评论的帖）。"""
    df, *_ = load()
    rows = []
    for (g, kw), s in df.groupby(["group", "kw"]):
        e = s[s.n_oth > 0]
        nf, nm = int((s.gender == 1).sum()), int((s.gender == 0).sum())
        rows.append(dict(group=g, kw=kw, n=len(s), nf=nf, nm=nm, fs=nf / (nf + nm) if nf + nm else np.nan, nel=len(e),
                         rate=e.any_host.mean() if len(e) else np.nan, rate_c=e.any_host_c.mean() if len(e) else np.nan,
                         share=e.n_host.sum() / max(e.n_oth.sum(), 1)))
    t = pd.DataFrame(rows)
    return t, t[(t.nf + t.nm >= MIN_KW) & (t.nel >= MIN_KW)].copy()


@cache
def kw_rho():
    """Spearman：全部合格搜索词；组内（先减去各组均值）。95% CI 按搜索词 bootstrap 4000 次。"""
    _, k = kw_table()
    rng = np.random.default_rng(0)
    res = {}
    for col in ("rate", "rate_c"):
        dm = k.assign(x=k.fs - k.groupby("group").fs.transform("mean"), y=k[col] - k.groupby("group")[col].transform("mean"))
        for lab, x, y in [("all", k.fs.to_numpy(), k[col].to_numpy()), ("within", dm.x.to_numpy(), dm.y.to_numpy())]:
            r = spearmanr(x, y)
            bs = [spearmanr(x[i], y[i]).statistic for i in rng.integers(0, len(x), (4000, len(x)))]
            res[(col, lab)] = dict(v=float(r.statistic), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)), p=float(r.pvalue), n=len(x))
    return res


@cache
def author_mh():
    """同一搜索词内：女性作者帖 vs 男性作者帖，≥1 条敌意评论的 Mantel–Haenszel 合并优势比（只用两种性别都有、且有事件的搜索词）。"""
    df, *_ = load()
    e = df[(df.n_oth > 0) & df.gender.isin([0, 1])]
    res = {}
    for y in ("any_host", "any_host_c"):
        tabs = []
        for _, s in e.groupby("kw"):
            f, m = s[s.gender == 1][y], s[s.gender == 0][y]
            if len(f) and len(m) and (f.sum() + m.sum()) > 0:
                tabs.append(np.array([[f.sum(), len(f) - f.sum()], [m.sum(), len(m) - m.sum()]], float))
        st = StratifiedTable(tabs)
        lo, hi = st.oddsratio_pooled_confint()
        res[y] = dict(v=float(st.oddsratio_pooled), lo=float(lo), hi=float(hi), p=float(st.test_null_odds().pvalue), n=int(sum(t.sum() for t in tabs)), strata=len(tabs))
    return res


def prop(s):
    k, n = int(s.sum()), len(s)
    v, lo, hi = CM.prop(k, n)
    return dict(v=float(v), k=k, n=n, lo=float(lo), hi=float(hi))


@cache
def lexicon():
    _, raw, *_ = load()
    smp = review_samples(list(raw.values()))
    H, N, S = verdicts(smp["H"]), verdicts(smp["N"]), verdicts(smp["S"])
    clean_rev = [x for x in smp["H"] + smp["S"] if hostile_clean(x.get("text"))]
    seen, cr = set(), []
    for x in clean_rev:
        if x["id"] not in seen: seen.add(x["id"]); cr.append(REVIEW[x["id"][:8]])
    C = Counter(cr)
    P_ = lambda k, n: dict(zip(("v", "lo", "hi"), map(float, CM.prop(k, n))), k=k, n=n)
    prec = P_(H["A"] + H["B"], 40)
    miss = P_(N["A"] + N["B"], 40)
    # 召回率粗估：命中里真敌意的条数 ÷ (命中里真敌意 + 未命中里漏掉的)。区间用 miss 的 Wilson 区间端点。
    tp = prec["v"] * smp["n_hit"]
    rec = lambda m: tp / (tp + m * smp["n_non"])
    recall = dict(v=rec(miss["v"]), lo=rec(miss["hi"]), hi=rec(miss["lo"]), n=smp["n_all"])
    return dict(smp=smp, H=H, N=N, S=S, prec=prec, attack=P_(H["A"], 40), miss=miss, recall=recall,
                strict=P_(S["A"] + S["B"], 40), clean=P_(C["A"] + C["B"], len(cr)))


# ---------- 图 ----------
def fig_kw(k, rho):
    fig, ax = plt.subplots(figsize=(166 * MM, 78 * MM), layout="constrained")
    foc = k.group.isin(GENDER_FOCUS)
    for m, c, lab in [(~foc, MID, "美妆、日常话题（消费组、对照组）"), (foc, RED, "两性话题（相亲、对立、门槛、搭子、纯感情、炫富）")]:
        s = k[m]
        ax.scatter(s.fs * 100, s.rate * 100, s=np.clip(s.nel, 10, 200) / 4, color=c, alpha=.75, lw=0, label=lab, zorder=3)
    for _, r in k.nlargest(4, "rate").iterrows():
        ax.annotate(r.kw, (r.fs * 100, r.rate * 100), xytext=(4, 2), textcoords="offset points", fontsize=7, color=DARK)
    ax.set_xlabel("该搜索词下填了性别的作者中女性的比例（%）")
    ax.set_ylabel("首屏有 ≥1 条敌意评论的帖（%）")
    ax.grid(axis="y", color="#F0ECEA", lw=.6)
    r = rho[("rate", "all")]; w = rho[("rate", "within")]
    ax.set_title(f"Spearman ρ = {r['v']:+.2f}（{r['lo']:+.2f}～{r['hi']:+.2f}），组内 ρ = {w['v']:+.2f}（{w['lo']:+.2f}～{w['hi']:+.2f}）；{r['n']} 个搜索词",
                 loc="left", fontsize=7.5, color=INK)
    ax.set_ylim(-0.8, 16.5)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, fontsize=7)
    save(fig, f"{OUT}/fig_gt_kw")


def fig_author(rows):
    fig, ax = plt.subplots(figsize=(166 * MM, 70 * MM), layout="constrained")
    labs = [r["label"] for r in rows if r["sex"] == "女"]
    y = np.arange(len(labs))[::-1]
    for sex, c, off in [("女", RED, .15), ("男", MID, -.15)]:
        rs = [r for r in rows if r["sex"] == sex]
        v = np.array([r["v"] for r in rs]) * 100
        ax.hlines(y + off, np.array([r["lo"] for r in rs]) * 100, np.array([r["hi"] for r in rs]) * 100, color=c, lw=1.3)
        ax.scatter(v, y + off, s=14, color=c, zorder=3, label=f"{sex}性作者的帖")
    ax.set_yticks(y, labs)
    ax.axvline(0, color=LINE, lw=.8)
    ax.set_xlabel("首屏有 ≥1 条敌意评论的帖（%，Wilson 95% CI）")
    ax.legend(loc="lower right", fontsize=7)
    save(fig, f"{OUT}/fig_gt_author")


# ---------- 报告 ----------
def main():
    df, raw, profs, cov = load()
    gc = gender_check(profs)
    lx = lexicon()
    kall, k = kw_table()
    rho = kw_rho()
    M = models()
    mh = author_mh()
    d = model_frame()
    e = df[df.n_oth > 0]

    arow = []
    for g in GENDER_FOCUS + ["consume", "control", "全部"]:
        s = e if g == "全部" else e[e.group == g]
        for sex, gv in [("女", 1), ("男", 0)]:
            x = s[s.gender == gv].any_host
            arow.append(dict(label=GZH.get(g, g), sex=sex, **prop(x)))
    fig_kw(k, rho); fig_author(arow)

    L = []; w = L.append
    w("# 女性作者多的话题，评论区更有戾气吗（analysis/gender_topics.py）\n")
    w(f"生成时间：{dt.datetime.now(CST):%Y-%m-%d %H:%M}。样本：{len(df)} 帖，{df.kw.nunique()} 个搜索词，8 个组。"
      f"有他人首屏评论的帖 {len(e)}。只读 data/。评论只有首屏，下文“评论区”都指“首屏他人评论”（去掉作者本人）。\n")

    w("## 1. 性别编码核对\n")
    w("作者主页 `basic.gender` 和主页上的性别图标逐个对过：\n")
    w("| basic.gender | 女性图标 | 男性图标 | 无图标 |")
    w("|---|---|---|---|")
    for gv in (0, 1, 2, None):
        w(f"| {gv} | {gc.get((gv, 'female'), 0)} | {gc.get((gv, 'male'), 0)} | {gc.get((gv, 'none'), 0)} |")
    w("\n所以 1 = 女，0 = 男，2 = 没有公开性别。gatekeep.py 的标注一致。"
      f"全部帖里作者性别：女 {(df.gender == 1).mean():.1%}，男 {(df.gender == 0).mean():.1%}，未设置 {(df.gender == 2).mean():.1%}，没抓到主页 {df.gender.isna().mean():.1%}。"
      "“未设置”占四成上下，下文的女性比例只在填了性别的作者里算。\n")
    w(f"**评论者性别**：评论记录没有性别字段。首屏他人评论 {cov['n']} 条，评论者恰好也是本样本作者、有主页的 {cov['prof']} 条（{cov['prof'] / cov['n']:.1%}），"
      f"其中填了性别的 {cov['setg']} 条（{cov['setg'] / cov['n']:.1%}）。这些人是“自己也在发同类帖的人”，不代表一般读者，所以不用评论者性别做代理。\n")

    w("## 2. 敌意词表复核\n")
    s = lx["smp"]
    w(f"词表 = gatekeep.py 的 HOSTILE_RX（前 2 字有否定词跳过）。全部 8 组的他人首屏评论 {s['n_all']} 条，命中 {s['n_hit']} 条。"
      "随机读了 40 条命中、40 条未命中，判定为 A 攻击发帖人或其他评论者、B 贬低不在场的第三方或整个性别群体、X 不是敌意。原文不进本文件。\n")
    w("| 样本 | A 直接攻击 | B 贬低第三方/群体 | X 不是敌意 | A+B 比例 [Wilson 95% CI] |")
    w("|---|---|---|---|---|")
    for lab, c in [("命中 40 条", lx["H"]), ("未命中 40 条", lx["N"]), ("试做更严词表的命中 40 条", lx["S"])]:
        v, lo, hi = CM.prop(c["A"] + c["B"], 40)
        w(f"| {lab} | {c['A']} | {c['B']} | {c['X']} | {c['A'] + c['B']}/40 = {v:.0%} [{lo:.0%}, {hi:.0%}] |")
    r = lx["recall"]
    w(f"\n- **精确率**（命中里真是敌意的比例）约 {lx['prec']['v']:.0%}，其中直接冲着发帖人或评论者的只有 {lx['H']['A']}/40。"
      "误判主要是：情绪自述（“破防了”）、“男的女的都……”撞词、相亲自我介绍里的“拜金勿扰”、自嘲（穷鬼、矮子、长得丑）、经历或剧情复述（活该、舔狗、白嫖）。")
    w(f"- **漏判**：未命中的 40 条里有 {lx['N']['A'] + lx['N']['B']} 条是敌意（一条嘲讽发帖人信息不全，一条指责第三方）。比例小，但未命中有 {s['n_non']} 条，"
      f"按此粗估，词表抓到的敌意评论只占全部敌意评论的 {r['v']:.0%}（按漏判比例的 95% 区间，{r['lo']:.0%}～{r['hi']:.0%}）。")
    w(f"- **收紧词表救不回来**：只保留脏话和“也配/照照镜子”这类句式的更严词表（STRICT，命中 {s['n_strict']} 条），40 条里真敌意 {lx['S']['A'] + lx['S']['B']} 条，"
      "误判换成了“匹配吗/般配吗”“水滚开”“叙事里的有病”。")
    w(f"- **敏感性分析用的清洗词表**：从 HOSTILE_RX 去掉两轮复核里多数误判的词，以及和搜索词重名的丑男、矮男、普信（共 {len(DROP)} 个），命中 {s['n_clean']} 条。"
      f"两份样本里落在清洗词表内的 {lx['clean']['n']} 条中，真敌意 {lx['clean']['k']} 条（{lx['clean']['v']:.0%}）。这是看过样本才定的词表，精确率偏乐观，只作敏感性分析。\n")
    w("**结论**：现有词表测到的是“首屏里出现了某些刺耳的词”，大约四分之三不是敌意，又漏掉了绝大多数敌意。下面的结果都要按这个打折。\n")

    w("## 3. 搜索词层面：女性作者比例 vs 敌意帖比例\n")
    w(f"每个搜索词算两个数：填了性别的作者中女性的比例；有他人首屏评论的帖里，≥1 条敌意评论的帖占比。只留至少 {MIN_KW} 位填了性别的作者、{MIN_KW} 篇有评论的帖的搜索词，"
      f"共 {len(k)} 个（全部 {len(kall)} 个）。组内 ρ = 先各减去本组均值再算 Spearman，看的是“同一组里，女性作者多的词是不是更凶”。CI 按搜索词 bootstrap 4000 次。\n")
    w("| 结果 | 全部搜索词 ρ [95% CI] | p | 组内 ρ [95% CI] | p |")
    w("|---|---|---|---|---|")
    for col, lab in [("rate", "原词表"), ("rate_c", "清洗词表")]:
        a, b = rho[(col, "all")], rho[(col, "within")]
        w(f"| {lab} | {a['v']:+.2f} [{a['lo']:+.2f}, {a['hi']:+.2f}] | {a['p']:.3g} | {b['v']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}] | {b['p']:.3g} |")
    w("\n敌意帖比例最高的 8 个搜索词（原词表）：\n")
    w("| 组 | 搜索词 | 女性作者比例 | ≥1 条敌意评论的帖 | 清洗词表 |")
    w("|---|---|---|---|---|")
    for _, r in k.nlargest(8, "rate").iterrows():
        w(f"| {GZH[r.group]} | {r.kw} | {r.fs:.0%}（{r.nf}/{r.nf + r.nm}） | {r.rate:.1%}（n={r.nel}） | {r.rate_c:.1%} |")
    gfs = df[df.gender.isin([0, 1])].groupby("group").gender.mean()
    w("\n各组女性作者比例（填了性别的作者）：" + "，".join(f"{GZH[g]} {gfs[g]:.0%}" for g in GENDER_FOCUS + ["consume", "control"]) + "。\n")
    w("图：fig_gt_kw.svg/png（珊瑚色 = 两性话题的搜索词，灰 = 消费组、对照组；点的大小 = 有评论的帖数）。\n")

    w("## 4. 帖子层面回归\n")
    w(f"样本：有他人首屏评论、所在搜索词去掉本帖作者后仍有 ≥10 位填了性别的作者、帖龄已知的帖，n = {len(d)}，事件（≥1 条敌意评论）{int(d.any_host.sum())} 帖，"
      f"清洗词表 {int(d.any_host_c.sum())} 帖。自变量：本帖所在搜索词的女性作者比例（去掉本帖作者，每 +10 个百分点）。"
      "控制：log(点赞+1)、log(评论+1)（帖子总评论数，热帖首屏更容易碰到一条敌意）、log(帖龄)、log(首屏他人评论条数)、视频、作者本人性别（男/女/未知，未知 = 未设置或没抓到主页）。"
      "“组固定效应”= 加 8 个组的虚拟变量，只比较同一组内的搜索词。标准误按搜索词聚类。分数 logit = 因变量是敌意评论占他人评论的比例，按评论条数加权。\n")
    w("| 词表 | 模型 | 女性作者比例 +10pp 的优势比 [95% CI] | p | n |")
    w("|---|---|---|---|---|")
    for lab, ln in [("main", "原词表"), ("clean", "清洗词表")]:
        for key, mn in [(("logit", "raw"), "logit，不加控制"), (("logit", "nofe"), "logit，加控制、不加组"), (("logit", "fe"), "logit，加控制 + 组固定效应（主模型）"),
                        (("frac", "fe"), "分数 logit，加控制 + 组固定效应")]:
            o = orci(M[(lab, *key)], "fs10")
            w(f"| {ln} | {mn} | {o['v']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}] | {o['p']:.3g} | {o['n']} |")
    mf = orci(M[("main", "logit", "fe")], "C(gcat)[T.女]")
    w(f"\n主模型里作者本人是女性（对男性）的优势比：{mf['v']:.2f} [{mf['lo']:.2f}, {mf['hi']:.2f}]，p={mf['p']:.3g}。\n")
    rb = robust()
    w("稳健性（原词表，主模型）：\n")
    w(f"- 逐个去掉一个搜索词重估：优势比在 {rb['loo_min'][0]:.2f}（去掉“{rb['loo_min'][1]}”）到 {rb['loo_max'][0]:.2f}（去掉“{rb['loo_max'][1]}”）之间。")
    o = rb["drop3"]
    w(f"- 同时去掉门槛组里谈男性外貌的 3 个词（{'、'.join(MALE_LOOKS)}）：{o['v']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}]，p={o['p']:.3g}，n={o['n']}。"
      "这 3 个词女性作者比例最低，评论里又常复述“丑男、矮子”这类词表词。去掉以后负相关变弱、区间跨 1。")
    o = rb["alt"]
    w(f"- 换代理：女性作者占全部作者（未设置算非女）：{o['v']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}]，p={o['p']:.3g}。\n")

    w("## 5. 同一搜索词内：女性作者的帖 vs 男性作者的帖\n")
    w("只用作者填了性别的帖。按搜索词分层，算 Mantel–Haenszel 合并优势比（>1 = 女性作者的帖更常有敌意评论）。分层保证比较的是同一个搜索词下的帖，话题差别被拿掉。\n")
    w("| 词表 | 合并优势比 [95% CI] | p | 用到的搜索词 | 帖数 |")
    w("|---|---|---|---|---|")
    for y, lab in [("any_host", "原词表"), ("any_host_c", "清洗词表")]:
        o = mh[y]
        w(f"| {lab} | {o['v']:.2f} [{o['lo']:.2f}, {o['hi']:.2f}] | {o['p']:.3g} | {o['strata']} | {o['n']} |")
    w("\n各组描述（不检验）：\n")
    w("| 组 | 女性作者的帖 | 男性作者的帖 |")
    w("|---|---|---|")
    for i in range(0, len(arow), 2):
        f_, m_ = arow[i], arow[i + 1]
        w(f"| {f_['label']} | {f_['k']}/{f_['n']} = {f_['v']:.1%} [{f_['lo']:.1%}, {f_['hi']:.1%}] | {m_['k']}/{m_['n']} = {m_['v']:.1%} [{m_['lo']:.1%}, {m_['hi']:.1%}] |")
    w("\n图：fig_gt_author.svg/png（珊瑚色 = 女性作者的帖，灰 = 男性作者的帖）。\n")

    w("## 6. 争吵（来回互怼）测不了\n")
    th = int((df.threads > 0).sum()); at = int(df.any_attack.sum())
    w(f"数据没有“回复谁”字段，只能按楼看。有楼中楼回复的帖 {th} 篇；同一楼里 ≥2 个不同的他人账号各发了敌意评论（gatekeep.py 的“互相攻击楼”）的帖只有 {at} 篇。"
      f"按上面的精确率，这 {at} 篇里多数也不是真在吵。“反驳作者”需要判断立场，词表做不到。所以本节不报告争吵指标，只报告敌意词。\n")

    w("## 7. 话题内容代理：美妆和日常话题\n")
    gh = e.groupby("group").any_host.agg(["sum", "size"])
    w("消费组（医美、水光针、热玛吉、精致女孩、轻奢包包）和对照组（含通勤穿搭、护肤心得）女性作者比例最高，敌意帖比例最低："
      + "，".join(f"{GZH[g]} {int(gh.loc[g, 'sum'])}/{int(gh.loc[g, 'size'])}" for g in ["consume", "control"]) + "。"
      "但这两组和两性话题差的不只是性别构成，话题本身不涉及男女，不能单独归因于“女性关心”。\n")
    open(f"{OUT}/gender_topics.md", "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}/gender_topics.md; n={len(df)}; kw={len(k)}; model n={len(d)}")


if __name__ == "__main__":
    main()
