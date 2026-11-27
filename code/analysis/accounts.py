"""Account-level and engagement statistics for the report (H1/H2/H3/H4 partial).
Usage: .venv/bin/python -I analysis/accounts.py   (run analyze.py first: reads data/features.jsonl)
Writes analysis/out/accounts.md and analysis/out/fig_acc_*.png.
Unit: one row per author (first note seen) for account traits, so prolific authors don't count twice.
"""
import json, os, math, random, statistics as st, time
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import plt, matplotlib, GC, ZH, TEAL, TEAL1, TEAL2, MID, DARK, INK, LINE, ACCENT, MM, save, RED, RED_D, RED_L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = f"{ROOT}/data"
OUT = f"{ROOT}/analysis/out"
os.makedirs(OUT, exist_ok=True)
GROUPS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "control"]  # consume (246 notes, beauty/luxury) reported in counts only
FOCUS = [g for g in GROUPS if g != "control"]
models = {}
rng = np.random.default_rng(7)
md = []


def rows(name):
    return [json.loads(l) for l in open(f"{DATA}/{name}") if l.strip()]


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (float("nan"),) * 2
    return lo, hi


def boot_median(v, b=2000):
    v = np.asarray(v, float)
    if len(v) < 5: return float("nan"), float("nan")
    m = np.median(rng.choice(v, (b, len(v))), axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def cliffs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    u = stats.mannwhitneyu(a, b).statistic
    return 2 * u / (len(a) * len(b)) - 1


def pct(x): return f"{x*100:.0f}%"


feats = rows("features.jsonl")
notes = {}
for r in rows("notes.jsonl"):
    if r.get("note") and not r.get("error"): notes.setdefault(r["noteId"], r)
cards = rows("cards.jsonl")

# ---------- 0. data inventory ----------
md.append("# 账号与互动统计（analysis/accounts.py 生成）\n")
md.append(f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}\n")
raw = rows("notes.jsonl")
gc = Counter(x["group"] for x in feats)
authors = defaultdict(list)
for x in feats: authors[x["userId"]].append(x)
md.append("## 0 数据清点\n")
md.append(f"- 搜索卡片 {len(cards)} 行，去重笔记 {len({c['noteId'] for c in cards})} 篇（搜索时看到的，不是全部打开过）。")
md.append(f"- 打开详情 {len(raw)} 次，成功且去重 {len(feats)} 篇；失败/无数据 {sum(1 for r in raw if r.get('error') or not r.get('note'))} 次。")
md.append(f"- 作者 {len(authors)} 人；有主页数据 {sum(1 for x in feats if x['posted'] is not None)} 篇对应。")
md.append("- 分组按搜索关键词，不是内容标签：" + "，".join(f"{ZH.get(g,g)} {gc[g]}" for g in GROUPS[:-1] + ["consume", "control"]) + f"。无分组 {sum(1 for x in feats if x['group'] not in ZH)} 篇。")
multi = Counter(len(v) for v in authors.values())
md.append(f"- 同一作者被抓到多篇：{sum(c for k, c in multi.items() if k > 1)} 人（最多 {max(multi)} 篇）。账号特征按作者计一次。\n")

# post age when fetched -> survivorship
ages = defaultdict(list)
for x in feats:
    n = notes[x["noteId"]]["note"]
    if n.get("time"): ages[x["group"]].append((notes[x["noteId"]]["fetchedAt"] - n["time"]) / 86400000)
md.append("帖龄（抓取时距发帖天数）。搜索结果里能看到的都是“还活着”的帖，老帖有幸存者偏差：\n")
md.append("| 组 | 帖数 | 中位(天) | ≤2天 | ≤30天 | >365天 |\n|---|---|---|---|---|---|")
for g in GROUPS:
    a = np.array(ages[g])
    md.append(f"| {ZH[g]} | {len(a)} | {np.median(a):.0f} | {pct((a<=2).mean())} | {pct((a<=30).mean())} | {pct((a>365).mean())} |")
md.append("")

# ---------- 1. author-level traits ----------
first = {}
for x in sorted(feats, key=lambda x: notes[x["noteId"]]["fetchedAt"]):
    first.setdefault(x["userId"], x)
A = list(first.values())
sys.path.insert(0, ROOT)
from analyze import TOPIC
profiles = {p["userId"]: p for p in rows("profiles.jsonl")}
for x in A:
    # topic share among the author's OTHER notes: the sampled note is on-topic by construction (review F3)
    others = [n for n in (profiles.get(x["userId"]) or {}).get("notes") or [] if n.get("id") != x["noteId"]]
    x["on_topic_ex"] = sum(bool(TOPIC.search(n.get("title") or "")) for n in others) / len(others) if others else None
    x["late_start"] = None if x["first_post_gap_d"] is None else x["first_post_gap_d"] > 365
    x["dormant"] = None if x["first_post_gap_d"] is None or x["span_d"] is None else (x["first_post_gap_d"] > 365 and x["span_d"] < 30)
    x["hot_fewfans"] = None if x["fans"] is None else (x["fans"] < 100 and x["likes"] >= 100)

TRAITS = [
    ("S1 粉丝<100", lambda x: None if x["fans"] is None else x["fans"] < 100),
    ("S1' 粉丝<100 且本帖赞≥100", lambda x: x["hot_fewfans"]),
    ("S2 主页笔记≤3", lambda x: None if x["posted"] is None else x["posted"] <= 3),
    ("本帖是主页前3帖", lambda x: None if x["pos"] is None else x["pos"] <= 3),
    ("主页跨度<30天", lambda x: None if x["span_d"] is None else x["span_d"] < 30),
    ("其他笔记八成以上是两性题材(不含本帖)", lambda x: None if x["on_topic_ex"] is None else x["on_topic_ex"] >= .8),
    ("注册一年后才发第一篇", lambda x: x["late_start"]),
    ("N2 性别未设置", lambda x: None if x["gender"] is None else x["gender"] == 2),
    ("关注=0", lambda x: None if x["follows"] is None else x["follows"] == 0),
    ("简介为空", lambda x: None if x["posted"] is None else not (x["bio"] or "").strip()),
    ("S4 IP与帖中城市不符(有城市者)", lambda x: x["ip_mismatch"] if x["claimed_city"] else None),
]
md.append("## 1 账号特征（按作者计，对照组为基线）\n")
md.append("比例 [95% Wilson CI]；差值 = 该组 − 对照组（百分点）；p 为 Fisher 精确检验，BH 校正后的 q。\n")
md.append("| 特征 | " + " | ".join(f"{ZH[g]}" for g in GROUPS) + " | " + " | ".join(f"{ZH[g]}−对照 (q)" for g in FOCUS) + " |")
md.append("|---" * (len(GROUPS) + len(FOCUS) + 1) + "|")
table, pvals = [], []
for name, f in TRAITS:
    cells, kn = [], {}
    for g in GROUPS:
        v = [f(x) for x in A if x["group"] == g]
        v = [bool(b) for b in v if b is not None]
        k, n = sum(v), len(v)
        kn[g] = (k, n)
        lo, hi = wilson(k, n)
        cells.append(f"{pct(k/n)} [{pct(lo)}–{pct(hi)}] n={n}" if n else "-")
    res = []
    for g in FOCUS:
        (k1, n1), (k0, n0) = kn[g], kn["control"]
        p = stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1]
        res.append(((k1 / n1 - k0 / n0) * 100, p))
        pvals.append(p)
    table.append((name, cells, res))
q = multipletests(pvals, method="fdr_bh")[1]
K = len(FOCUS)
for i, (name, cells, res) in enumerate(table):
    md.append(f"| {name} | " + " | ".join(cells) + " | " + " | ".join(f"{d:+.0f} ({q[K*i+j]:.1g})" for j, (d, _) in enumerate(res)) + " |")
md.append("")

CONT = [("粉丝数", "fans"), ("主页笔记数", "posted"), ("账号年龄(天)", "uid_age_d"), ("注册→首帖(天)", "first_post_gap_d"), ("主页跨度(天)", "span_d")]
md.append("连续变量：中位数 [bootstrap 95% CI]；Cliff's δ（−1~1，|δ|≥0.33 算中等、≥0.47 算大）以对照组为参照。\n")
md.append("| 指标 | " + " | ".join(ZH[g] for g in GROUPS) + " | δ(相亲) | δ(对立) |")
md.append("|---" * (len(GROUPS) + 3) + "|")
for name, k in CONT:
    vals = {g: [x[k] for x in A if x["group"] == g and x[k] is not None] for g in GROUPS}
    cells = []
    for g in GROUPS:
        lo, hi = boot_median(vals[g])
        cells.append(f"{np.median(vals[g]):.0f} [{lo:.0f}–{hi:.0f}]")
    md.append(f"| {name} | " + " | ".join(cells) + f" | {cliffs(vals['dating'], vals['control']):+.2f} | {cliffs(vals['conflict'], vals['control']):+.2f} |")
md.append("")

md.append("### 1b 只比小号（粉丝<1000），排除“对照组都是大博主”的解释\n")
md.append("对照关键词（美食、穿搭等）搜出来的多是成熟博主，粉丝中位数上千。只在粉丝<1000 的作者里再比一次：\n")
md.append("| 特征 | 相亲 | 对照 | 差(百分点) | Fisher p |\n|---|---|---|---|---|")
small = [x for x in A if x["fans"] is not None and x["fans"] < 1000]
for name, f in TRAITS[2:9]:
    kn = {}
    for g in ("dating", "control"):
        v = [bool(b) for b in (f(x) for x in small if x["group"] == g) if b is not None]
        kn[g] = (sum(v), len(v))
    (k1, n1), (k0, n0) = kn["dating"], kn["control"]
    p = stats.fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1]
    md.append(f"| {name} | {pct(k1/n1)} (n={n1}) | {pct(k0/n0)} (n={n0}) | {(k1/n1-k0/n0)*100:+.0f} | {p:.1g} |")
md.append("")

# ---------- 2. lead-account score + sensitivity ----------
import shell
SH = {x["noteId"]: shell.signals(x, profiles.get(x["userId"])) for x in A}


def score(x, **cuts):
    return shell.score(x, profiles.get(x["userId"]), **cuts) if cuts else sum(SH[x["noteId"]])


md.append("## 2 疑似引流号特征叠加（账号侧打分，0–5 分，定义在 analysis/shell.py）\n")
md.append("5 项：" + "、".join(shell.NAMES) + "。依据 CRITERIA 第十节（2026-11-16 用户判定）。只是账号侧，账号形状分不开引流号和真人小号，定性还需评论区或文本信号叠加。\n")
D_ = [x for x in A if x["group"] == "dating" and SH[x["noteId"]] is not None]
M_ = np.array([SH[x["noteId"]] for x in D_], float)
C_ = np.corrcoef(M_.T)
md.append("5 项信号在相亲组作者里的两两相关（phi 系数）。相关高的两项不算两条独立证据：\n")
md.append("| | " + " | ".join(shell.NAMES) + " |\n|---" + "|---" * len(shell.NAMES) + "|")
for i, n in enumerate(shell.NAMES):
    md.append(f"| {n} | " + " | ".join(f"{C_[i, j]:.2f}" for j in range(len(shell.NAMES))) + " |")
md.append("")
md.append("| 组 | n | 0–1分 | 2–3分 | ≥4分 | ≥4分 95%CI |\n|---|---|---|---|---|---|")
sc = {}
for g in GROUPS:
    v = np.array([score(x) for x in A if x["group"] == g and SH[x["noteId"]] is not None])
    sc[g] = v
    lo, hi = wilson((v >= 4).sum(), len(v))
    md.append(f"| {ZH[g]} | {len(v)} | {pct((v<=1).mean())} | {pct(((v>=2)&(v<=3)).mean())} | {pct((v>=4).mean())} | {pct(lo)}–{pct(hi)} |")
md.append("\n敏感性：换阈值后“≥4 分”的占比（相亲 / 对照）：\n")
md.append("| 粉丝与关注阈值 | 旧帖天数 | 相亲 | 对照 | 比值 |\n|---|---|---|---|---|")
for fc, od in [(50, 180), (30, 180), (100, 180), (50, 90), (50, 365)]:
    d = np.mean([score(x, fan_cut=fc, old_days=od) >= 4 for x in A if x["group"] == "dating" and SH[x["noteId"]] is not None])
    c = np.mean([score(x, fan_cut=fc, old_days=od) >= 4 for x in A if x["group"] == "control" and SH[x["noteId"]] is not None])
    md.append(f"| {fc} | {od} | {pct(d)} | {pct(c)} | {d/c if c else float('inf'):.1f} |")
md.append("")

# ---------- 3. engagement residual (T2/T3) ----------
md.append("## 3 互动是否偏高（T2 互动残差 / T3 粉丝外溢）\n")
md.append("没有曝光量。这里只回答：在粉丝数、帖龄、形式相同的情况下，各组帖子的赞是否系统性更高。高残差可能来自推荐、搜索、买量或内容本身，分不开。\n")
E = []
for x in feats:
    if x["fans"] is None or x["group"] not in GROUPS: continue
    n = notes[x["noteId"]]["note"]
    age = max((notes[x["noteId"]]["fetchedAt"] - (n.get("time") or 0)) / 86400000, 0.04)
    E.append(dict(group=x["group"], ll=math.log1p(x["likes"]), lc=math.log1p(x["comments"]), lf=math.log1p(x["fans"]),
                  la=math.log(age), video=int(bool(x["video"])), img=x["img"] or 0, uid=x["userId"]))
import pandas  # noqa: statsmodels formula needs it; installed with statsmodels
df = pandas.DataFrame(E)
df["group"] = pandas.Categorical(df["group"], categories=["control"] + [g for g in GROUPS if g != "control"])
for y, lab in (("ll", "log(赞+1)"), ("lc", "log(评论+1)")):
    m = smf.ols(f"{y} ~ C(group) + lf + la + video + img", df).fit(cov_type="cluster", cov_kwds={"groups": pandas.factorize(df["uid"])[0]})
    models[y] = m
    md.append(f"**{lab}** ~ 组 + log(粉丝+1) + log(帖龄) + 视频 + 图片数，OLS，按作者聚类稳健标准误，n={int(m.nobs)}，R²={m.rsquared:.2f}\n")
    md.append("| 项 | 系数 | 95% CI | 倍数 e^β | p |\n|---|---|---|---|---|")
    for term in m.params.index:
        if term == "Intercept": continue
        lo, hi = m.conf_int().loc[term]
        md.append(f"| {term} | {m.params[term]:+.2f} | {lo:+.2f}~{hi:+.2f} | {math.exp(m.params[term]):.2f} | {m.pvalues[term]:.1g} |")
    md.append("")
md.append("赞/粉丝 比值，按粉丝分箱（中位数）：\n")
bins = [(0, 10), (10, 100), (100, 1000), (1000, 10**9)]
md.append("| 粉丝 | " + " | ".join(ZH[g] for g in GROUPS) + " |\n|---" * 1 + "|---" * len(GROUPS) + "|")
for lo_, hi_ in bins:
    cells = []
    for g in GROUPS:
        v = [x["likes"] / max(x["fans"], 1) for x in feats if x["group"] == g and x["fans"] is not None and lo_ <= x["fans"] < hi_]
        cells.append(f"{np.median(v):.2f} (n={len(v)})" if v else "-")
    md.append(f"| {lo_}–{hi_ if hi_ < 10**9 else '∞'} | " + " | ".join(cells) + " |")
md.append("")
hot = [x for x in A if x["group"] == "dating" and x["hot_fewfans"]]
md.append(f"相亲组“粉丝<100 却获赞≥100”的作者 {len(hot)} 人，占有主页数据作者的 {pct(len(hot)/sum(1 for x in A if x['group']=='dating' and x['fans'] is not None))}。\n")

# ---------- 4. recheck visibility: moved to analysis/deletion.py (v0.6). The old status-based count here misread the
# profile-recheck rows (no "status" field) as timeouts. ----------
md.append("## 4 复查可见性\n\n见 analysis/deletion.py 和 deletion.md（从作者主页复查）。\n")

# ---------- figures (report/STYLE.md V9: plain bars, direct labels, control grey, no titles in the image) ----------
NUMF = dict(fontfamily=["Avenir Next", "Hiragino Sans GB"])
SIGNALS = [(n, lambda x, i=i: None if SH[x["noteId"]] is None else SH[x["noteId"]][i]) for i, n in enumerate(shell.NAMES)]  # analysis/shell.py


def prop(f, g):
    v = [bool(b) for b in (f(x) for x in A if x["group"] == g) if b is not None]
    return sum(v) / len(v), sum(v), len(v)


def bars(ax, labels, vals, colors, fmt, xmax):
    y = np.arange(len(labels))
    ax.barh(y, vals, 0.62, color=colors)
    for i, v in enumerate(vals):
        ax.text(v + xmax * .012, i, fmt(v), va="center", fontsize=8, color=INK, **NUMF)
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, xmax); ax.set_xticks([])
    ax.grid(False); ax.spines["bottom"].set_visible(False)


def fig_traits():
    rows_ = sorted(((n, prop(f, "dating"), prop(f, "control")) for n, f in SIGNALS), key=lambda r: r[2][0] - r[1][0])
    fig = plt.figure(figsize=(166 * MM, 74 * MM)); ax = fig.add_axes([.25, .04, .7, .86])
    y = np.arange(len(rows_)); h = .36
    ax.barh(y - h / 2, [r[1][0] for r in rows_], h, color=TEAL)
    ax.barh(y + h / 2, [r[2][0] for r in rows_], h, color=MID)
    for i, (_, d, c) in enumerate(rows_):
        ax.text(d[0] + .01, i - h / 2, f"{d[0]:.0%}", va="center", fontsize=8, color=TEAL, fontweight="bold", **NUMF)
        ax.text(c[0] + .01, i + h / 2, f"{c[0]:.0%}", va="center", fontsize=7.5, color=DARK, **NUMF)
    ax.set_yticks(y, [r[0] for r in rows_]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([]); ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.text(rows_[0][1][0] + .07, -h / 2, "相亲组作者", va="center", fontsize=7.5, color=TEAL)
    ax.text(rows_[0][2][0] + .07, h / 2, "对照组作者", va="center", fontsize=7.5, color=DARK)
    save(fig, f"{OUT}/fig_acc_traits")


ALLG = FOCUS + ["control"]


def fig_span():
    med = {g: np.median([x["span_d"] for x in A if x["group"] == g and x["span_d"] is not None]) for g in ALLG}
    age = {g: np.median([x["uid_age_d"] for x in A if x["group"] == g and x["uid_age_d"] is not None]) / 365 for g in ALLG}
    fig = plt.figure(figsize=(166 * MM, 58 * MM))
    a1 = fig.add_axes([.12, .04, .36, .82]); a2 = fig.add_axes([.62, .04, .34, .82])
    labs = [ZH[g] for g in ALLG]; cols = [GC[g] for g in ALLG]
    bars(a1, labs, list(med.values()), cols, lambda v: f"{v:.0f} 天", 380)
    bars(a2, labs, list(age.values()), cols, lambda v: f"{v:.1f} 年", 6.5)
    a2.set_yticklabels([])
    a1.set_title("主页最早到最新一篇相隔（中位数）", loc="left", fontsize=8, color=DARK)
    a2.set_title("账号注册了多久（中位数）", loc="left", fontsize=8, color=DARK)
    save(fig, f"{OUT}/fig_acc_span")


def fig_score():
    fig = plt.figure(figsize=(166 * MM, 60 * MM)); ax = fig.add_axes([.2, .03, .76, .84])
    for i, g in enumerate(ALLG):
        shades = ["#EEEEEE", "#C9C9C9", "#8F8F8F"] if g == "control" else ["#F6E9EA", RED_L, RED]
        v = sc[g]; parts = [(v <= 1).mean(), ((v >= 2) & (v <= 3)).mean(), (v >= 4).mean()]
        left = 0
        for j, p in enumerate(parts):
            ax.barh(i, p, .64, left=left, color=shades[j], edgecolor="white", linewidth=1.5)
            if p > .045:
                ax.text(left + p / 2, i, f"{p:.0%}", ha="center", va="center", fontsize=8, color="white" if j == 2 else INK,
                        fontweight="bold" if j == 2 else None, **NUMF)
            elif j == 2:  # thin 4–5 segment: label it just right of the bar end
                ax.text(left + p + .008, i, f"{p:.0%}" if p >= .01 else f"{p:.1%}", ha="left", va="center", fontsize=8, color=RED,
                        fontweight="bold", **NUMF)
            left += p
    ax.set_yticks(range(len(ALLG)), [f"{ZH[g]}（{len(sc[g])} 人）" for g in ALLG]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False)
    for x, t, c in ((0.0, "0–1 分", DARK), (.5, "2–3 分", RED_D), (1.0, "4–5 分", RED)):
        ax.text(x, -0.75, t, ha={0.0: "left", .5: "center", 1.0: "right"}[x], fontsize=8, color=c, fontweight="bold" if x == 1 else None)
    save(fig, f"{OUT}/fig_acc_score")


def fig_mult():
    fig = plt.figure(figsize=(166 * MM, 52 * MM))
    axs = [fig.add_axes([.12, .14, .38, .74]), fig.add_axes([.58, .14, .38, .74])]
    for ax, (y_, lab) in zip(axs, (("ll", "点赞"), ("lc", "评论"))):
        m = models[y_]
        for i, g in enumerate(FOCUS):
            t = f"C(group)[T.{g}]"; b = m.params[t]; lo, hi = m.conf_int().loc[t]
            ax.barh(i, b, .58, color=GC[g])
            ax.hlines(i, lo, hi, color=INK, lw=.6)
            e = math.exp(b)
            ax.text((hi + .05) if b > 0 else (lo - .05), i, f"{e:.2f}", va="center", ha="left" if b > 0 else "right", fontsize=8, color=INK, **NUMF)
        ax.axvline(0, color=INK, lw=.6)
        ax.set_yticks(range(len(FOCUS)), [ZH[g] for g in FOCUS] if ax is axs[0] else [""] * len(FOCUS)); ax.invert_yaxis()
        ax.set_xlim(-1.9, 1.9); ax.set_xticks([math.log(.25), math.log(.5), 0, math.log(2), math.log(4)], ["¼", "½", "1", "2", "4"])
        ax.grid(False)
        ax.set_title(f"{lab}：相对对照帖的倍数", loc="left", fontsize=8, color=DARK)
    save(fig, f"{OUT}/fig_acc_mult")


def fig_age():
    med = {g: np.median(ages[g]) for g in ALLG}
    fig = plt.figure(figsize=(166 * MM, 44 * MM)); ax = fig.add_axes([.12, .04, .84, .92])
    bars(ax, [ZH[g] for g in med], list(med.values()), [GC[g] for g in med], lambda v: f"{v:.0f} 天", max(med.values()) * 1.15)
    save(fig, f"{OUT}/fig_acc_age")


for f in (fig_traits, fig_span, fig_score, fig_mult, fig_age): f()
open(f"{OUT}/accounts.md", "w").write("\n".join(md) + "\n")
print("ok")
