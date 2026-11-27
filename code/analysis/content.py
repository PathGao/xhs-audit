"""Rule-based content coding of crawled notes (title + body only, never comments) -> analysis/out/content.md + fig_content_*.svg/.png.
Usage: .venv/bin/python -I analysis/content.py
Codebook: research/methods_socsci.md §3 (V5 V6 V8, M11), CRITERIA.md §1 §4. Read-only on data/.
"""
import os, re, sys, math, datetime as dt
from collections import Counter, defaultdict

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, ROOT)
import analyze as A  # rows(), num(), features(), NOISE, ngrams()

import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint, confint_proportions_2indep
from statsmodels.stats.multitest import multipletests
from scipy.stats import fisher_exact, chi2_contingency
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import plt, matplotlib, GC, ZH, TEAL, TEAL1, MID, DARK, MM, save

OUT = f"{ROOT}/analysis/out"
os.makedirs(OUT, exist_ok=True)
GROUPS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "consume", "control"]  # accounts.py groups + consume
GNAME = {"dating": "相亲", "conflict": "对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富", "consume": "消费", "control": "对照"}
FG = ["dating", "conflict", "control"]  # groups drawn in figures: consume (n≈13) too small, wealth's light teal is unreadable on white
NUM = dict(fontfamily=["Avenir Next", "Hiragino Sans GB"])
PCT = matplotlib.ticker.PercentFormatter(100, decimals=0)
CST = dt.timezone(dt.timedelta(hours=8))

# ---------- dictionaries (appendix: each list is printed verbatim into content.md) ----------
LEX = {
    # V5 split (review 2026-11-13): words that refer to a whole sex vs insults aimed at one person. Only V5 enters the rage-bait score.
    "V5 异性群体指代": ["男的都", "男人都", "男生都", "女的都", "女人都", "女生都", "男人就该", "男生就该", "男的就该", "女人就该", "男人就应该",
                "男人就是", "女人就是", "男的就是", "女的就是", "男人没一个", "男的没一个", "普信男", "普信女", "捞女", "拜金女", "小仙女",
                "国男", "中国男人", "男人嘛", "天下男人", "所有男人", "所有女人"],
    "V5b 个人贬称": ["渣男", "妈宝男", "凤凰男", "下头男", "直男癌"],
    "V6 金钱化叙事": ["零花钱", "彩礼", "嫁妆", "年薪", "月薪", "年收入", "月入", "年入", "工资", "存款", "转账", "红包", "520", "1314",
                  "送包", "买包", "包包", "奢侈品", "生活费", "AA", "花钱", "给钱", "养我", "买房", "首付", "加名", "礼物"],
    "V8 互动诱导": ["你们怎么看", "大家怎么看", "你们觉得", "大家觉得", "姐妹们说说", "姐妹们觉得", "评论区", "说说看", "求解答", "求建议",
                 "怎么办", "该不该", "要不要", "正常吗", "合理吗", "过分吗", "算不算", "是不是我", "谁能教教", "有没有人", "你们会"],
    "绝对化词": ["从来", "从不", "永远", "必须", "绝对", "根本", "全都", "没有一个", "一个都没", "只会", "就该", "就应该", "一律", "千万不要", "所有人"],
    "抬身价": ["配得感", "配得上", "很多人追", "好多人追", "被很多人追", "追我的人", "追求者", "不缺人追", "颜值", "打分", "女神",
            "值得更好", "值得被爱", "高价值", "身价", "我值得"],
    "C1 模糊条件": ["要求不高", "没什么要求", "性格好就行", "人品好就行", "三观正", "三观一致", "三观合", "合得来就行", "聊得来就行",
                "看眼缘", "眼缘", "随缘", "靠谱就行", "真诚就行", "踏实就行", "有上进心", "对我好就行", "差不多就行"],
}
LEX_RE = {k: re.compile("|".join(map(re.escape, v))) for k, v in LEX.items()}
# "X都" only when not "男生女生都可以" / "认识的男生都…": 10-hit hand check below found 2 misfires; the plain list misfired on 12/21.
LEX_RE["V5 异性群体指代"] = re.compile(r"(?<![的生了个这那此有])(男的|男人|男生|女的|女人|女生)都(?![可以来])"
                                r"|(男人|男生|男的|女人|女的)(就该|就应该|就是|没一个)|普信男|普信女|捞女|拜金女|小仙女|国男|中国男人|男人嘛|天下男人|所有男人|所有女人")
LEX_RE["抬身价"] = re.compile(LEX_RE["抬身价"].pattern + r"|(长相|外貌|样貌|颜值)\D{0,3}\d(\.\d)?\s*分|\d(\.\d)?\s*分(女|男)")
TITLE_TPL = ["坐标", "有不介意", "不介意的(吗|没|嘛|么)", "要求不高", "捞捞", "捞一个", "蹲一个", "有人要吗", "还有人要", "本人小号", "小号",
             "非中介", "真人", "诚心找", "认真找"]
LEX["T2 标题模板"] = TITLE_TPL
T2_RE = re.compile("|".join(TITLE_TPL))
CONCRETE = re.compile(r"\d{3}\s*(cm|CM)|1[4-9]\d(?!\d)|kg|斤|本科|硕士|博士|研究生|985|211|大专|专科|\d{2}\s*岁|\d{2}\s*年|\d{2}后|体制内|公务员|教师|医生|程序员|国企|央企|有房|有车")
CODES = ["V5 异性群体指代", "V5b 个人贬称", "V6 金钱化叙事", "V8 互动诱导", "绝对化词", "抬身价", "C1 模糊条件", "T2 标题模板"]
# Codes whose words overlap the search keywords of a group (keywords.json): prevalence there is partly set by sampling.
KW_OVERLAP = {"conflict": {"V6 金钱化叙事", "V5 异性群体指代", "抬身价"}, "dating": {"C1 模糊条件", "T2 标题模板"}, "wealth": {"V6 金钱化叙事"},
              "threshold": {"抬身价"}}

HASHTAG = re.compile(r"#[^#\n]{1,40}?\[话题\]#|#[^#\s]{1,30}#?|\[[^\]]{1,8}R?\]|@\S+")
CN_BIG = {"十万": 1e5, "几十万": None, "百万": 1e6, "几百万": None, "千万": 1e7, "过亿": 1e8, "上亿": 1e8, "亿": 1e8}
# k/K excluded: in dating posts "56k" is almost always body weight (kg). 千万 followed by 不/别/要/记 is the adverb "by all means".
AMT = re.compile(r"(\d+(?:\.\d+)?)\s*(w|W|万|千|元|块|rmb|RMB)|(几十万|几百万|十万|百万|千万(?![不别要记])|过亿|上亿)")
AMT_CTX = [("收入", re.compile("年薪|月薪|年收入|月入|年入|工资|收入|税后|税前")), ("彩礼/嫁妆", re.compile("彩礼|嫁妆|三金|改口")),
           ("零花钱/红包/转账", re.compile("零花钱|红包|转账|生活费|给我|发了")), ("礼物/消费", re.compile("礼物|包|送|买|花了|价格|人均|下午茶")),
           ("房车资产", re.compile("房|车|首付|存款|资产|贷"))]


def clean(s):
    return HASHTAG.sub(" ", s or "")


def amounts(text):
    """[(yuan, context_label)] for every money-like number. ponytail: unit-required regex; bare '年薪30' without unit is missed."""
    out = []
    for m in AMT.finditer(text):
        if m.group(3):
            v = CN_BIG.get(m.group(3))
        else:
            x, u = float(m.group(1)), m.group(2).lower()
            v = x * {"w": 1e4, "万": 1e4, "千": 1e3}.get(u, 1)
        if not v or v < 1: continue
        ctx = text[max(0, m.start() - 10):m.start()]
        hits = [(ms[-1].end(), lab) for lab, r in AMT_CTX if (ms := list(r.finditer(ctx)))]
        out.append((v, max(hits)[1] if hits else "其他"))  # nearest keyword before the number wins
    return out


def multi_group():
    """Notes whose search cards fall in more than one keyword group (counted once, first group wins)."""
    gs = defaultdict(set)
    for c in A.rows("cards.jsonl"): gs[c["noteId"]].add(c.get("group"))
    return sum(len(v) > 1 for v in gs.values())


def load():
    cards = {}
    for c in A.rows("cards.jsonl"): cards.setdefault(c["noteId"], c)
    profiles = {p["userId"]: p for p in A.rows("profiles.jsonl")}
    recs, seen = [], set()
    for r in A.rows("notes.jsonl"):
        if not r.get("note") or r.get("error") or r["noteId"] in seen: continue
        seen.add(r["noteId"])
        g = cards.get(r["noteId"], {}).get("group")
        if g not in GROUPS: continue
        n = r["note"]
        uid = (n.get("user") or {}).get("userId")
        f = A.features(r, profiles.get(uid), g)
        title, body = clean(n.get("title")), clean(n.get("desc"))
        text = title + "\n" + body
        x = {k: bool(LEX_RE[k].search(text)) for k in CODES if k != "T2 标题模板"}
        x["T2 标题模板"] = bool(T2_RE.search(title))
        x["concrete_n"] = len(set(m.group(0) for m in CONCRETE.finditer(text)))
        x["amounts"] = amounts(text)
        x["has_amount"] = bool(x["amounts"])
        t = dt.datetime.fromtimestamp(n["time"] / 1000, CST) if n.get("time") else None
        x.update(noteId=r["noteId"], userId=uid, group=g, title=n.get("title") or "", body=n.get("desc") or "", text=text,
                 ip=n.get("ipLocation"), hour=t.hour if t else None, wday=t.weekday() if t else None, date=t.date() if t else None,
                 likes=f["likes"], comments=f["comments"], collects=f["collects"], fans=f["fans"], video=int(f["video"]),
                 age_d=max((r["fetchedAt"] - n["time"]) / 864e5, 0.04) if n.get("time") else None)
        recs.append(x)
    return pd.DataFrame(recs)


def pct(p): return f"{p * 100:.1f}%"


# ---------- 1+2: prevalence by group, Wilson CI, diff vs control (Newcombe), Fisher, BH ----------
def prevalence(df):
    rows = []
    for code in CODES + ["has_amount"]:
        ctl = df[df.group == "control"][code]
        for g in GROUPS:
            s = df[df.group == g][code]
            k, n = int(s.sum()), len(s)
            lo, hi = proportion_confint(k, n, method="wilson")
            row = dict(code="T3 具体金额" if code == "has_amount" else code, group=g, k=k, n=n, p=k / n, lo=lo, hi=hi)
            if g != "control":
                k0, n0 = int(ctl.sum()), len(ctl)
                dlo, dhi = confint_proportions_2indep(k, n, k0, n0, method="newcomb", compare="diff")
                row.update(diff=k / n - k0 / n0, dlo=dlo, dhi=dhi, pval=fisher_exact([[k, n - k], [k0, n0 - k0]])[1])
            rows.append(row)
    t = pd.DataFrame(rows)
    m = t.pval.notna()
    t.loc[m, "q"] = multipletests(t.loc[m, "pval"], method="fdr_bh")[1]
    return t


def fig_codes(t):
    """Conflict group vs control on the wording codes; money talk first. Dating-only codes (C1, T2) are left out."""
    rows = [("V6 金钱化叙事", "谈钱"), ("T3 具体金额", "写出具体金额"), ("抬身价", "抬高自身条件"),
            ("V5 异性群体指代", "概括整个异性群体"), ("绝对化词", "绝对化说法"), ("V8 互动诱导", "问“你们怎么看”")]
    fig, ax = plt.subplots(figsize=(166 * MM, 62 * MM), layout="constrained")
    for i, (code, _) in enumerate(rows):
        s = t[t.code == code].set_index("group")
        for g, dy in (("conflict", -.14), ("control", .14)):
            r, c = s.loc[g], (TEAL if i == 0 else TEAL1) if g == "conflict" else MID
            ax.plot([r.lo * 100, r.hi * 100], [i + dy] * 2, color=c, lw=.9, alpha=.7)
            ax.scatter(r.p * 100, i + dy, s=30 if g == "conflict" else 20, color=c, edgecolor="white", linewidth=.8, zorder=3,
                       label=f"{ZH[g]}（n={r.n}）" if i == 0 else None)
            ax.text(r.hi * 100 + 1, i + dy, f"{r.p:.0%}", va="center", fontsize=7 if g == "control" else 8, color=c,
                    fontweight="bold" if i == 0 and g == "conflict" else None, **NUM)
    ax.set_yticks(range(len(rows)), [lab for _, lab in rows]); ax.set_ylim(len(rows) - .5, -.5)
    ax.set_xlim(0, 62); ax.xaxis.set_major_formatter(PCT); ax.grid(False); ax.grid(axis="y")
    ax.legend(loc="lower right", frameon=False, fontsize=7.5)  # rows 2+ stay under 25%, so the lower right is empty
    ax.set_xlabel("命中词表的帖子占比（横线：误差范围）")
    save(fig, f"{OUT}/fig_content_codes")


def fig_amounts(t):
    """V6 money narrative and T3 concrete amounts: two shares per group, side by side."""
    fig, axs = plt.subplots(1, 2, figsize=(166 * MM, 36 * MM), sharey=True, layout="constrained")
    y = np.arange(len(FG))
    for ax, code, lab in ((axs[0], "V6 金钱化叙事", "谈钱的帖子占比"), (axs[1], "T3 具体金额", "写出具体金额的帖子占比")):
        s = t[t.code == code].set_index("group").loc[FG]
        ax.barh(y, s.p * 100, .62, color=[GC[g] for g in FG])
        ax.hlines(y, s.lo * 100, s.hi * 100, color=DARK, lw=.6)
        for yy, g in zip(y, FG):
            ax.text(s.loc[g, "hi"] * 100 + 1.5, yy, f"{s.loc[g, 'p']:.0%}", va="center", fontsize=8, color=GC[g],
                    fontweight="bold" if g == "dating" else None, **NUM)
        ax.set_xlim(0, 75); ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False)
        ax.set_xlabel(f"{lab}，95% CI")
    axs[0].set_yticks(y, [f"{ZH[g]}（n={t[(t.code == 'V6 金钱化叙事') & (t.group == g)].n.iloc[0]}）" for g in FG]); axs[0].invert_yaxis()
    save(fig, f"{OUT}/fig_content_amounts")


# ---------- 3: rage-bait composite vs engagement structure ----------
def ragebait(df):
    d = df.copy()
    d["c_out"] = d["V5 异性群体指代"].astype(int)
    d["c_money_abs"] = (d["V6 金钱化叙事"] | d["绝对化词"]).astype(int)
    d["c_ask"] = d["V8 互动诱导"].astype(int)
    d["score"] = d.c_out + d.c_money_abs + d.c_ask
    d["bait"] = ((d.c_out == 1) & (d.c_money_abs == 1) & (d.c_ask == 1)).astype(int)
    d = d.dropna(subset=["fans", "age_d"])
    d["lfans"], d["lage"], d["llikes"] = np.log1p(d.fans), np.log(d.age_d), np.log1p(d.likes)
    d["r_cl"] = np.log((d.comments + 1) / (d.likes + 1))
    d["r_sl"] = np.log((d.collects + 1) / (d.likes + 1))
    d["uid"] = d.userId.fillna(d.noteId)
    ctrl = "lfans + lage + video"
    res = []
    for name, sub, extra in [("全样本", d, " + C(group, Treatment('control'))"), ("对立组内", d[d.group == "conflict"], ""),
                             ("相亲组内", d[d.group == "dating"], "")]:
        sub = sub.reset_index(drop=True)
        cl = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.uid)[0]})  # SE clustered by author
        for x in ["score", "c_out + c_money_abs + c_ask"]:  # bait dummy itself has ~1 positive post: not estimable
            fits = [(m_, lab) for m_, lab in [("ols", "log 评/赞"), ("ols", "log 藏/赞"), ("nb", "评论数|赞")]]
            for kind, lab in fits:
                if kind == "ols":
                    m = smf.ols(f"{'r_cl' if '评' in lab else 'r_sl'} ~ {x} + {ctrl}{extra}", sub).fit(**cl)
                else:  # NB on comment count with log(likes+1) as covariate: effect = comment rate at equal likes
                    m = smf.negativebinomial(f"comments ~ {x} + llikes + {ctrl}{extra}", sub).fit(disp=0, maxiter=300, **cl)
                for term in x.split(" + "):
                    res.append(dict(sample=name, n=int(m.nobs), n_auth=sub.uid.nunique(), k=int(sub[term].gt(0).sum()) if term != "score" else None,
                                    model="OLS" if kind == "ols" else "负二项", y=lab, term=term, b=m.params[term],
                                    lo=m.conf_int().loc[term, 0], hi=m.conf_int().loc[term, 1], p=m.pvalues[term]))
    res = pd.DataFrame(res)
    res["q"] = multipletests(res.p, method="fdr_bh")[1]
    return d, pd.DataFrame(res)


# ---------- 4: near-duplicate dating posts across accounts ----------
def neardup(df, thr=0.7, n=5):
    d = df[df.group == "dating"].reset_index(drop=True)
    sh = [A.ngrams(t, n) for t in d.text]
    ok = [i for i, s in enumerate(sh) if len(s) >= 20]
    parent = list(range(len(d)))

    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    pairs = same_acct = 0
    for a_i, i in enumerate(ok):  # ponytail: O(n^2) exact Jaccard, fine to ~5k posts; switch to datasketch MinHash-LSH beyond that
        for j in ok[a_i + 1:]:
            inter = len(sh[i] & sh[j])
            if inter and inter / len(sh[i] | sh[j]) >= thr:
                if d.userId[i] == d.userId[j]: same_acct += 1; continue
                pairs += 1; parent[find(i)] = find(j)
    cl = defaultdict(list)
    for i in ok: cl[find(i)].append(i)
    clusters = [sorted(v) for v in cl.values() if len({d.userId[i] for i in v}) >= 2]
    clusters.sort(key=lambda v: -len(v))
    # exact title duplicates across accounts (normalized)
    tnorm = d.title.map(lambda s: A.NOISE.sub("", s))
    tdup = {t: g for t, g in d.groupby(tnorm) if len(t) >= 6 and g.userId.nunique() >= 2}
    return d, sh, clusters, pairs, same_acct, len(ok), tdup


def mask(s, k=40):
    s = re.sub(r"\s+", " ", clean(s)).strip()
    s = re.sub(r"\d", "X", s)
    s = re.sub(r"[A-Za-z]{4,}", "*", s)
    return s[:k] + ("…" if len(s) > k else "")


# ---------- 5: posting time ----------
def timing(df):
    d = df.dropna(subset=["hour"])
    hb = (d.hour // 4).astype(int)
    out = {}
    ctl_h = np.bincount(hb[d.group == "control"], minlength=6)
    ctl_w = np.bincount(d.wday[d.group == "control"].astype(int), minlength=7)
    for g in GROUPS:
        if g == "control": continue
        gh = np.bincount(hb[d.group == g], minlength=6); gw = np.bincount(d.wday[d.group == g].astype(int), minlength=7)
        out[g] = (chi2_contingency([gh, ctl_h])[1], chi2_contingency([gw, ctl_w])[1])
    fig, ax = plt.subplots(figsize=(166 * MM, 52 * MM), layout="constrained")
    ends = {}
    for g in FG:
        s = d[d.group == g]
        h = np.bincount(s.hour.astype(int), minlength=24).reshape(8, 3).sum(1) / len(s) * 100  # 3-hour bins: hourly lines are noise at n<200
        ax.plot(np.arange(8) * 3 + 1.5, h, marker="o", ms=2.5, color=GC[g], lw=1.8 if g == "dating" else 1.1, zorder=3 if g == "dating" else 2)
        ends[g] = (h[-1], len(s))
    y = -1e9
    for g in sorted(ends, key=lambda g: ends[g][0]):  # spread end labels so they don't overlap
        y = max(ends[g][0], y + 1.8)
        ax.text(23.2, y, f"{ZH[g]}（n={ends[g][1]}）", va="center", fontsize=7.5, color=GC[g], fontweight="bold" if g == "dating" else None)
    ax.set_xticks(range(0, 25, 3), [f"{x}点" for x in range(0, 25, 3)]); ax.set_xlim(0, 27.5)
    ax.set_xlabel("发帖时刻（北京时间，3 小时一档）"); ax.set_ylabel("占该组帖子的比例")
    ax.yaxis.set_major_formatter(PCT); ax.grid(axis="x", visible=False); ax.grid(axis="y"); ax.set_ylim(bottom=0)
    save(fig, f"{OUT}/fig_content_time")
    return d, out


# ---------- 6: Entman four functions, written by hand after reading the 20 highest-engagement conflict posts ----------
# Selection: conflict group, top 20 by likes+comments+collects (data as of 2026-11-13). Paraphrase only; accounts not shown.
# 公开版：逐帖手工编码（帖 id 前缀 -> 问题/归因/评判/对策/备注）不公开。原表 20 帖，内容是对真实帖子的转述。
# The per-post hand coding is withheld in the public copy: keys are note-id prefixes and values paraphrase real posts.
ENTMAN = {}


def main():
    df = load()
    N = df.group.value_counts().reindex(GROUPS).fillna(0).astype(int)
    t = prevalence(df)
    fig_codes(t); fig_amounts(t)
    rb, reg = ragebait(df)
    dd, sh, clusters, pairs, same_acct, n_ok, tdup = neardup(df)
    td, tp = timing(df)

    L = []
    w = L.append
    w("# 正文规则编码与统计（analysis/content.py）\n")
    w(f"生成时间：{dt.datetime.now(CST):%Y-%m-%d %H:%M}。数据：data/notes.jsonl 去重、去 error 后按 cards.jsonl 首个分组归组。"
      f"样本：" + "，".join(f"{GNAME[g]} {N[g]}" for g in GROUPS) + f"，共 {len(df)} 帖。爬虫仍在运行，重跑数字会变。\n")
    w("编码只用标题+正文，先删去 `#话题#`、`[表情]`、`@提及`；不用评论，避免和互动结果循环。规则是子串匹配，没有人工信度检验，"
      "下文所有比例都是“命中词表”的比例，不是人工判断，不能写成某叙事的占比。\n")
    w("**抽样限制**：分组来自搜索关键词（keywords.json）。对立组的搜索词本身含“零花钱、彩礼、普信男、配得感、很多人追”等，"
      "这些编码在对立组的比例部分由抽样决定，不是平台上的自然比例。表中 ※ 标出这种重叠。"
      f"一帖在多个搜索词下出现时只取第一个组（{multi_group()} 帖在搜索卡片里跨组）。\n")

    w("## 1. 编码比例（Wilson 95% CI；差值=该组−对照组，Newcombe 95% CI；q=Fisher 精确检验 BH 校正，全表共 "
      f"{int(t.pval.notna().sum())} 次比较）\n")
    w("| 编码 | " + " | ".join(f"{GNAME[g]}（n={N[g]}）" for g in GROUPS) + " |")
    w("|---" * (len(GROUPS) + 1) + "|")
    for code in dict.fromkeys(t.code):
        cells = []
        for g in GROUPS:
            r = t[(t.code == code) & (t.group == g)].iloc[0]
            c = f"{pct(r.p)} [{pct(r.lo)}, {pct(r.hi)}]"
            if g != "control":
                c += f"<br>差 {r['diff'] * 100:+.1f} [{r.dlo * 100:+.1f}, {r.dhi * 100:+.1f}] q={r.q:.3g}"
                if code in KW_OVERLAP.get(g, ()): c += " ※"
            cells.append(c)
        w(f"| {code} | " + " | ".join(cells) + " |")
    w("\n图：fig_content_codes.png\n")
    w("C1 模糊条件只在相亲组有意义。相亲组细分：")
    dg = df[df.group == "dating"]
    vague = dg["C1 模糊条件"]; low = dg.concrete_n <= 1
    w(f"- 命中模糊词 {vague.sum()}/{len(dg)}（{pct(vague.mean())}）；具体信息项（身高、学历、年龄、职业、房车等）≤1 项 {low.sum()}（{pct(low.mean())}）；"
      f"两者同时成立（“只有模糊条件”）{(vague & low).sum()}（{pct((vague & low).mean())}）。具体信息项中位数 {dg.concrete_n.median():.0f}。\n")

    # hits per word for appendix review
    w("### 词表命中次数（帖数，全样本；0 次的词省略）\n")
    for k in CODES:
        src = df.title if k == "T2 标题模板" else df.text
        rx = T2_RE if k == "T2 标题模板" else LEX_RE[k]
        cnt = Counter(g for t_ in src for g in {m.group(0) for m in rx.finditer(t_)})
        w(f"- **{k}**（命中 {int(df[k].sum())} 帖）：" + "，".join(f"{p} {c}" for p, c in cnt.most_common()))
    w("- **V5 异性群体指代**用正则：“男的/男人/男生/女的/女人/女生+都”前面不能是“的、生、了、个、这、那、此、有”，后面不能是“可、以、来”"
      "（排除“男生女生都可以”“认识的男生都…”）；另含“男人/男生/女人…+就该/就应该/就是/没一个”和上列标签词。"
      "**人工抽检**：命中的 10 帖全部人工核对，2 帖误判（一帖感叹自己认识的女生少，一帖是穿搭推荐，都不是对异性下判断；公开版不引原文），误判率 2/10；"
      "另 2 帖是边界（一帖中性概括“现在女生都会打扮”，一帖作者自嘲“普信男”）。改前的纯词表命中 21 帖，其中 12 帖是“男生女生都可以”这类误判。"
      "“渣男、妈宝男”等骂个人的词单列为 V5b，不进群体指代和愤怒诱饵得分。")
    w("- **抬身价**另含正则：`(长相|外貌|样貌|颜值)…N分`、`N分女/男`。")
    w("- **T3 金额**：数字+单位（w/万/千/元/块/rmb；k 不计，相亲帖里多是体重）或“十万/百万/千万/过亿/上亿”；没有单位的数字（如“年薪30”）不计。\n")

    w("## 2. T3 金额分布\n")
    w("| 组 | 有金额的帖 | 金额个数 | 每帖最大金额中位数（元） | P25–P75 | 金额语境构成（前 10 字） |")
    w("|---|---|---|---|---|---|")
    for g in GROUPS:
        s = df[df.group == g]
        mx = [max(a for a, _ in xs) for xs in s.amounts if xs]
        ctx = Counter(c for xs in s.amounts for _, c in xs)
        tot = sum(ctx.values())
        if mx:
            w(f"| {GNAME[g]} | {len(mx)}/{len(s)} | {tot} | {np.median(mx):,.0f} | {np.percentile(mx, 25):,.0f}–{np.percentile(mx, 75):,.0f} | "
              + "，".join(f"{c} {v / tot:.0%}" for c, v in ctx.most_common()) + " |")
        else:
            w(f"| {GNAME[g]} | 0/{len(s)} | 0 | - | - | - |")
    w("\n图：fig_content_amounts.png。语境按金额前 10 个字的关键词归类，粗分，只作描述。\n")

    w("## 3. 愤怒诱饵复合指标与互动结构\n")
    w("定义（只用标题+正文）：外群体 = V5 异性群体指代（不含 V5b 个人贬称）；金钱/绝对化 = V6 或 绝对化词；互动诱导 = V8。"
      "**诱饵** = 三者同时命中；**得分** = 命中个数 0–3。结果变量：log((评+1)/(赞+1))、log((藏+1)/(赞+1))；"
      "负二项模型以评论数为因变量、log(赞+1) 为协变量。控制：log(粉丝+1)、log(帖龄天数)、是否视频；全样本模型另加组别固定效应（对照组为基准）。缺粉丝数的帖剔除。"
      "标准误按作者聚类（同一作者多帖不算独立）。q = 下表全部系数（3 个样本 × 3 个模型 × 得分与 3 个分项 = "
      f"{len(reg)} 个检验）一起做 BH 校正。\n")
    w("| 组 | n | 命中群体指代词表 | 命中金钱或绝对化词表 | 命中互动诱导词表 | 三项全中 | 得分≥2 |")
    w("|---|---|---|---|---|---|---|")
    for g in GROUPS:
        s = rb[rb.group == g]
        w(f"| {GNAME[g]} | {len(s)} | {pct(s.c_out.mean())} | {pct(s.c_money_abs.mean())} | {pct(s.c_ask.mean())} | {s.bait.sum()}（{pct(s.bait.mean())}） | {pct((s.score >= 2).mean())} |")
    w(f"\n三项全中的帖全样本只有 {int(rb.bait.sum())} 条，复合二分指标无法估计，回归改用得分（0–3）和三个分项。")
    TERM = {"score": "得分 0–3", "c_out": "群体指代", "c_money_abs": "金钱/绝对化", "c_ask": "互动诱导"}
    samples = list(dict.fromkeys(reg["sample"]))
    head = []
    for sm in samples:
        r0 = reg[reg["sample"] == sm].iloc[0]
        head.append(f"{sm}（n={r0.n} 帖，{r0.n_auth} 个作者）")
    w("\n| 模型 | 因变量 | 自变量 | " + " | ".join(head) + " |")
    w("|---" * (3 + len(samples)) + "|")
    for (mod, y, term), g in reg.groupby(["model", "y", "term"], sort=False):
        cells = []
        for sm in samples:
            r = g[g["sample"] == sm].iloc[0]
            k = "" if pd.isna(r.k) else f"，命中 {int(r.k)} 帖" + ("（<10，不解读）" if r.k < 10 else "")
            cells.append(f"{r.b:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]<br>p={r.p:.2g} q={r.q:.2g}{k}")
        w(f"| {mod} | {y} | {TERM[term]} | " + " | ".join(cells) + " |")
    get = lambda sm, mod, y, term: reg[(reg["sample"] == sm) & (reg.model == mod) & (reg.y == y) & (reg.term == term)].iloc[0]
    a1, a2 = get("全样本", "OLS", "log 评/赞", "c_out"), get("全样本", "负二项", "评论数|赞", "c_out")
    c1, c2 = get("对立组内", "OLS", "log 评/赞", "c_out"), get("对立组内", "OLS", "log 评/赞", "c_money_abs")
    c3 = get("对立组内", "负二项", "评论数|赞", "c_money_abs")
    w("\n读法：OLS 系数是对数比值的差，exp(系数)−1 ≈ 比值的相对变化；负二项系数是同等点赞下评论数的对数倍数。观察数据，只能写“关联”。\n")
    w("**结论（结果分析层）**\n")
    sig = lambda r: "BH 后显著" if r.q < .05 else "BH 后不显著"
    w(f"1. 群体指代与评/赞比：全样本（含组别固定效应，n={a1.n}，命中 {int(a1.k)} 帖）OLS {a1.b:+.2f}（p={a1.p:.2g}，q={a1.q:.2g}，{sig(a1)}），"
      f"负二项 {a2.b:+.2f}（q={a2.q:.2g}，{sig(a2)}）；对立组内（n={c1.n}，命中 {int(c1.k)} 帖）OLS {c1.b:+.2f}（p={c1.p:.2g}，q={c1.q:.2g}，{sig(c1)}），"
      "同组负二项不显著。方向都为正，但命中帖数个位数，换一两帖结论就可能变，只能作方向性证据。"
      "相亲组内命中只有 2 帖，那一列的群体指代系数不解读（聚类标准误在极少命中时会严重低估）。")
    w(f"2. 对立组内，命中金钱或绝对化词表的帖，评/赞比反而更低：OLS {c2.b:+.2f}（exp≈{np.exp(c2.b):.2f} 倍，p={c2.p:.2g}，q={c2.q:.2g}），"
      f"负二项 {c3.b:+.2f}（q={c3.q:.2g}）。可能的解释：这一类里很多是晒礼物、晒转账、讲“配得感”和消费观的帖（见第 6 节 P06 P07 P19），"
      "读者的反应是点赞、收藏、代入，而不是争论；评论区吵起来的更可能是指名一个群体的帖。这只是解释，不是检验结果："
      "也可能是“谈钱”的帖本身更像经验分享、点赞基数大，导致比值被压低。")
    w("3. 互动诱导词（“评论区”“你们怎么看”）和评论比的正关联是预期中的：帖子本来就在要评论。它不是平台放大的证据。")
    sc = get("全样本", "OLS", "log 藏/赞", "score")
    w(f"4. 愤怒诱饵三项全中只有 1 帖，无法检验。得分 0–3 与评/赞比在三个样本里都无关联；与藏/赞比在全样本正相关（{sc.b:+.2f}，q={sc.q:.2g}），"
      "这来自“金钱/绝对化”分项（谈钱的帖收藏相对多），不是“愤怒诱饵带来高评论”的证据。\n")

    w("## 4. 相亲组跨账号近重复正文\n")
    sizes = [len(c) for c in clusters]
    w(f"方法：标题+正文去话题、标点、数字后取字 5-gram，两两精确 Jaccard ≥ 0.7，只连不同账号的帖，连通分量为簇。"
      f"参与比较 {n_ok}/{len(dd)} 帖（5-gram ≥ 20 个）。\n")
    w(f"- 跨账号近重复帖对 {pairs} 对；同账号近重复对 {same_acct} 对（不计入簇）。")
    w(f"- 跨账号簇 {len(clusters)} 个，覆盖 {sum(sizes)} 帖、{len({dd.userId[i] for c in clusters for i in c})} 个账号；簇大小分布 {dict(sorted(Counter(sizes).items()))}。")
    ipn = [len({dd.ip[i] for i in c if dd.ip[i]}) for c in clusters]
    w(f"- 每簇 IP 属地数：{dict(sorted(Counter(ipn).items()))}（键=属地数，值=簇数）。")
    w(f"- 标题完全相同（规范化后 ≥6 字）且来自 ≥2 个账号：{len(tdup)} 个标题，覆盖 {sum(len(g) for g in tdup.values())} 帖："
      + "；".join(f"“{t}” {len(g)} 帖" for t, g in tdup.items()) + "。这些多是通用标题，不作协同证据。\n")
    w("脱敏示例（账号以 A1、A2… 代替；数字替换为 X；只截前 40 字）：\n")
    for ci, c in enumerate(clusters[:3], 1):
        acc = {u: f"A{k + 1}" for k, u in enumerate(dict.fromkeys(dd.userId[i] for i in c))}
        jac = [len(sh[i] & sh[j]) / len(sh[i] | sh[j]) for a, i in enumerate(c) for j in c[a + 1:]]
        w(f"**簇 {ci}**：{len(c)} 帖、{len(acc)} 个账号、属地 {'/'.join(sorted({dd.ip[i] or '?' for i in c}))}，簇内 Jaccard {min(jac):.2f}–{max(jac):.2f}。")
        for i in c[:4]:
            w(f"- {acc[dd.userId[i]]}，{dd.date[i]}，{dd.ip[i] or '?'}：{mask(dd.title[i], 20)}｜{mask(dd.body[i])}")
        w("")
    w("局限：相似不等于同一主体。模板也可能被模仿或复制自同一攻略。报告写“疑似协同”。\n")

    w("## 5. 发帖时间（北京时间，按 note.time）\n")
    w("| 组 | n | 0–5 点 | 6–11 点 | 12–17 点 | 18–23 点 | 周末(六日) | 发帖日期中位数 | 对照组比较 p（小时 6 段 χ² / 星期 χ²） |")
    w("|---|---|---|---|---|---|---|---|---|")
    for g in GROUPS:
        s = td[td.group == g]
        if not len(s): continue
        b = lambda a, z: pct(((s.hour >= a) & (s.hour <= z)).mean())
        dmed = pd.Series(pd.to_datetime(s.date)).median().date()
        pv = f"{tp[g][0]:.3g} / {tp[g][1]:.3g}" if g in tp else "基线"
        w(f"| {GNAME[g]} | {len(s)} | {b(0, 5)} | {b(6, 11)} | {b(12, 17)} | {b(18, 23)} | {pct((s.wday >= 5).mean())} | {dmed} | {pv} |")
    w("\n图：fig_content_time.png。p 值未校正。各组发帖日期范围不同（搜索结果偏向近期和热门），星期分布受抓取窗口影响，只作描述。\n")

    w("## 6. 对立组高互动帖的 Entman 框架摘要（20 帖）\n")
    w("选取：对立组按 赞+评+藏 排前 20（2026-11-13 数据）。人工阅读标题和正文后概括，不引原文；“仅标题”指视频或图片帖正文只有一句，图片和视频内容未看。\n")
    w("| 编号 | 赞/评/藏 | 问题界定 | 归因 | 道德评判 | 方案 | 备注 |")
    w("|---|---|---|---|---|---|---|")
    cf = df[df.group == "conflict"]
    for k, (key, v) in enumerate(ENTMAN.items(), 1):
        r = cf[cf.noteId.str.startswith(key)]
        m = f"{r.likes.iloc[0]}/{r.comments.iloc[0]}/{r.collects.iloc[0]}" if len(r) else "未找到"
        w(f"| P{k:02d} | {m} | " + " | ".join(v) + " |")
    w("\n汇总：20 帖中 7 帖只有标题（视频/图片），框架无法从文字判断；能判断的 13 帖里，"
      "“男方在我身上花钱少 → 男方不重视 → 女性应要求更多/离开”或“女性配得更好 → 应敢要、敢花”的框架 6 帖（P03 P06 P07 P15 P19 P20），"
      "带反驳或立场混合的个人叙事 3 帖（P08 P09 P11），中性或非两性 2 帖（P16 P18），炫富 1 帖（P14），疑似品牌植入的晒恩爱 1 帖（P13）。"
      "高互动对立组内容很杂，包括影视剪辑和漫画，不全是“引战帖”。")
    open(f"{OUT}/content.md", "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}/content.md; n={len(df)}; clusters={len(clusters)}; bait={int(rb.bait.sum())}")


def _selfcheck():
    assert amounts("年薪30w，零花钱5000元，彩礼十万") == [(3e5, "收入"), (5000.0, "零花钱/红包/转账"), (1e5, "彩礼/嫁妆")], amounts("年薪30w，零花钱5000元，彩礼十万")
    assert clean("hi #相亲[话题]# x[笑哭R]") == "hi   x "
    assert amounts("体重56k，千万不要抽烟") == []
    assert LEX_RE["抬身价"].search("颜值7分") and not LEX_RE["抬身价"].search("考了90分")


if __name__ == "__main__":
    _selfcheck()
    main()
