"""Chapter 03 figures (report/drafts/figure_plan.md, package C). Writes analysis/out/fc_*.svg/.png.
Usage: .venv/bin/python -I analysis/figs_ch03.py

Registry values come from report/numbers.py STORED through style.reg() (no recompute). Values not in the registry are read
from existing analysis outputs (score_check.md, structure.md) or counted from data/ read-only. Counts and shares only:
no nicknames, ids or text.
Colours: the group a chart is about = EM, other focus groups = EM_L, control = CTL, every group labelled on the chart.
"""
import json, math, os, re, sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f"{ROOT}/analysis")
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from style import plt, MM, save, reg, EM, EM_D, EM_L, CTL, CTL_L, INK, DARK, LINE

OUT, DATA = f"{ROOT}/analysis/out", f"{ROOT}/data"
NUMF = dict(fontfamily=["Avenir Next", "PingFang SC"])
ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富",
      "consume": "消费", "control": "对照"}
W = 156  # mm, inner width of a full-width figure card


def ramp(hi, lo="#FFFFFF"):
    return LinearSegmentedColormap.from_list("r", [lo, hi])


def ink_on(rgb):
    r, g, b = to_rgb(rgb)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.55 else INK


def md_table(path, after, nrows):
    """Rows of the first markdown table after the line containing `after`."""
    L = open(path).read().splitlines()
    i = next(k for k, s in enumerate(L) if after in s)
    rows = [s for s in L[i + 1:] if s.startswith("|")]
    return [[c.strip() for c in r.strip("|").split("|")] for r in rows[2:2 + nrows]]


# ---------------------------------------------------------------- FC01 slopegraph: likes -> comments, log axis
def fc01():
    gs = ["dating", "threshold", "buddy", "conflict", "relation", "wealth"]
    focus = {"dating", "threshold", "buddy"}
    fig = plt.figure(figsize=(W * MM, 56 * MM)); ax = fig.add_axes([.20, .1, .6, .86])
    ax.set_yscale("log"); ax.set_ylim(.34, 2.6); ax.set_xlim(-.08, 1.08)
    ax.grid(False)
    from matplotlib.ticker import NullLocator
    ax.axhline(1, color=CTL, lw=.9, zorder=0)
    ax.yaxis.set_major_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks([0, 1], ["点赞", "评论"]); ax.tick_params(axis="x", length=0, labelsize=9)
    ends = {0: [], 1: []}
    for i, g in enumerate(gs):
        c = EM if g in focus else EM_L
        z = 3 if g in focus else 2
        dx = (i - 2.5) * .012
        L = (reg(f"reg.likes.{g}"), reg(f"reg.likes.{g}", "lo"), reg(f"reg.likes.{g}", "hi"))
        C = (reg(f"reg.comments.{g}"), reg(f"reg.comments.{g}", "lo"), reg(f"reg.comments.{g}", "hi"))
        ax.plot([dx, 1 + dx], [L[0], C[0]], color=c, lw=2, solid_capstyle="round", zorder=z)
        for x, v in ((dx, L), (1 + dx, C)):
            ax.vlines(x, v[1], v[2], color=c, lw=.8, zorder=z, alpha=.9)
            ax.scatter([x], [v[0]], s=26, color=c, edgecolor="white", linewidth=1.2, zorder=z + 1)
        ends[0].append([g, L[0], L[0]]); ends[1].append([g, C[0], C[0]])
    # simple repel in log space so end labels do not overlap; a leader line joins a moved label to its dot
    for side, E in ends.items():
        E.sort(key=lambda e: e[1])
        gap = .12
        for _ in range(60):
            for a, b in zip(E, E[1:]):
                d = math.log(b[2]) - math.log(a[2])
                if d < gap:
                    m = (gap - d) / 2; a[2] = math.exp(math.log(a[2]) - m); b[2] = math.exp(math.log(b[2]) + m)
        for g, v, y in E:
            x0 = -.03 if side == 0 else 1.03
            xt = -.12 if side == 0 else 1.12
            ax.plot([x0, xt + (.02 if side == 0 else -.02)], [v, y], color=LINE, lw=.5, clip_on=False, zorder=1)
            bold = "semibold" if g in ("dating", "threshold", "buddy") else "normal"
            txt = f"{ZH[g]}  {v:.2f}×" if side == 1 else f"{v:.2f}×  {ZH[g]}"
            ax.text(xt, y, txt, ha="left" if side == 1 else "right", va="center", fontsize=7.8, color=INK if bold == "semibold" else DARK,
                    fontweight=bold, clip_on=False)
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, f"{OUT}/fc_01_slope")


# ---------------------------------------------------------------- FC17 score distribution, back to back
def fc17():
    rows = md_table(f"{OUT}/score_check.md", "## 4 完整 0–5 分分布", 6)
    frac = lambda s: tuple(int(x) for x in re.match(r"(\d+)/(\d+)", s).groups())
    D = [frac(r[1]) for r in rows]; C = [frac(r[2]) for r in rows]
    d = [k / n for k, n in D]; c = [k / n for k, n in C]
    fig = plt.figure(figsize=(W * MM, 46 * MM)); ax = fig.add_axes([.02, .1, .97, .88])
    x = np.arange(6)
    ax.axvspan(3.5, 5.5, color="#FDF1F1", zorder=0)
    ax.bar(x, d, .56, color=EM, zorder=2)
    ax.bar(x, [-v for v in c], .56, color=CTL, zorder=2)
    ax.axhline(0, color=INK, lw=.6, zorder=3)
    for i in range(6):
        ax.text(i, d[i] + .012, f"{d[i]:.1%}", ha="center", va="bottom", fontsize=7.3, color=INK, **NUMF)
        ax.text(i, -c[i] - .012, f"{c[i]:.1%}", ha="center", va="top", fontsize=7.3, color=DARK, **NUMF)
    ax.set_xticks(x, [f"{i} 分" for i in range(6)])
    ax.set_ylim(-.46, .40); ax.set_xlim(-.6, 7.4); ax.set_yticks([]); ax.grid(False)
    ax.tick_params(axis="x", length=0, labelsize=7.8, pad=2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.add_patch(Rectangle((5.95, .16), .14, .04, color=EM))
    ax.text(6.2, .18, f"相亲组作者\n{D[0][1]:,} 人", fontsize=8, color=INK, va="center")
    ax.add_patch(Rectangle((5.95, -.2), .14, .04, color=CTL))
    ax.text(6.2, -.18, f"对照组作者\n{C[0][1]:,} 人", fontsize=8, color=INK, va="center")
    ax.text(4.5, .33, "4–5 分档", ha="center", fontsize=8, color=EM_D)
    save(fig, f"{OUT}/fc_17_score_dist")


# ---------------------------------------------------------------- FC18 signal co-occurrence (phi), dating vs control
def fc18():
    short = ["粉丝少", "没旧帖", "不回评论", "没填性别", "只发两性题材"]
    P = {}
    for g, head in (("dating", "**相亲组**"), ("control", "**对照组**")):
        P[g] = np.array([[float(v) for v in r[1:]] for r in md_table(f"{OUT}/score_check.md", head, 5)])
    fig, axs = plt.subplots(1, 2, figsize=(W * MM, 46 * MM))
    fig.subplots_adjust(left=.12, right=.99, top=.99, bottom=.02, wspace=.32)
    for ax, g in zip(axs, ("dating", "control")):
        cm = ramp(EM if g == "dating" else "#6B6B6B")
        M = P[g]
        for i in range(5):
            for j in range(i):
                v = M[i, j]; col = cm(min(max(v, 0) / .5, 1))
                ax.add_patch(Rectangle((j, 4 - i), .94, .94, color=col, lw=0))
                ax.text(j + .47, 4 - i + .47, f"{v:.2f}", ha="center", va="center", fontsize=7.6, color=ink_on(col), **NUMF)
        ax.set_xlim(0, 4); ax.set_ylim(0, 4.9); ax.set_aspect("equal"); ax.axis("off")
        for i in range(1, 5): ax.text(-.12, 4 - i + .47, short[i], ha="right", va="center", fontsize=7.6, color=INK)
        for j in range(4): ax.text(j + .47, 4 - j + .3, short[j], ha="center", va="center", fontsize=7.6, color=DARK)
        ax.text(4, 4.6, ZH[g] + "组", ha="right", va="center", fontsize=9, color=INK, fontweight="semibold")
    save(fig, f"{OUT}/fc_18_phi")


# ---------------------------------------------------------------- FC07 heatmap: three rulers x four groups
def fc07():
    gs = ["threshold", "relation", "conflict", "control"]
    deep_thr = md_table(f"{OUT}/structure.md", "## 5 评论区结构", 8)
    deep_thr = next(r for r in deep_thr if r[0] == "门槛")[2]
    dt = float(re.match(r"([\d.]+)%", deep_thr).group(1)) / 100
    cols = [("host", "首屏刺耳词\n（词表）"), ("lb.chost", "评论带敌意\n（模型判）"), ("st.deep", "深楼比例\n（≥3 条回复）")]
    val = lambda p, g: dt if (p, g) == ("st.deep", "threshold") else reg(f"{p}.{g}")
    fig = plt.figure(figsize=(W * MM, 46 * MM)); ax = fig.add_axes([.14, .02, .7, .76])
    cm = ramp(EM)
    for j, (p, _) in enumerate(cols):
        base = val(p, "control")
        for i, g in enumerate(gs):
            v = val(p, g); r = v / base
            col = "white" if g == "control" else cm(min(math.log(r) / math.log(10), 1))
            ax.add_patch(Rectangle((j, 3 - i), .97, .94, color=col, lw=0))
            if g == "control": ax.add_patch(Rectangle((j, 3 - i), .97, .94, fill=False, ec=CTL_L, lw=.6))
            ax.text(j + .485, 3 - i + .58, f"{v:.1%}", ha="center", va="center", fontsize=9, color=ink_on(col), fontweight="semibold", **NUMF)
            ax.text(j + .485, 3 - i + .27, "参照" if g == "control" else f"对照的 {r:.1f} 倍", ha="center", va="center", fontsize=7,
                    color=ink_on(col) if g != "control" else DARK)
    for i, g in enumerate(gs): ax.text(-.06, 3 - i + .47, ZH[g], ha="right", va="center", fontsize=8.5, color=INK)
    for j, (_, nm) in enumerate(cols): ax.text(j + .485, 4.08, nm, ha="center", va="bottom", fontsize=7.8, color=INK, linespacing=1.3)
    ax.set_xlim(0, 3); ax.set_ylim(0, 4); ax.axis("off")
    # scale key
    kx = fig.add_axes([.87, .2, .022, .5])
    kx.imshow(np.linspace(1, 0, 50)[:, None], cmap=cm, aspect="auto"); kx.set_xticks([]); kx.set_yticks([0, 49], ["10 倍", "1 倍"])
    kx.yaxis.tick_right(); kx.tick_params(length=0, labelsize=7)
    for s in kx.spines.values(): s.set_visible(False)
    kx.grid(False)
    save(fig, f"{OUT}/fc_07_heat")


# ---------------------------------------------------------------- FC11 heatmap: model post type x group (full shape)
def fc11():
    TYPES = ["真诚个人征婚", "中介或红娘", "引流或广告", "情感求助或倾诉", "对立引战", "炫耀", "段子玩梗", "日常分享", "其他"]
    short = ["真诚征婚", "中介红娘", "引流广告", "求助倾诉", "对立引战", "炫耀", "段子玩梗", "日常分享", "其他"]
    gs = ["dating", "threshold", "buddy", "conflict", "relation", "wealth", "consume", "control"]
    grp = {json.loads(l)["noteId"]: json.loads(l)["group"] for l in open(f"{DATA}/features.jsonl") if l.strip()}
    cnt = defaultdict(Counter)
    for l in open(f"{DATA}/labels_haiku_notes.jsonl"):
        if not l.strip(): continue
        r = json.loads(l)
        if r["noteId"] in grp: cnt[grp[r["noteId"]]][r["post_type"]] += 1
    assert cnt["dating"]["真诚个人征婚"] == reg("lb.dating.genuine", "k"), "post-type counts drifted from the registry"
    fig = plt.figure(figsize=(W * MM, 52 * MM)); ax = fig.add_axes([.09, .01, .9, .97])
    for i, g in enumerate(gs):
        n = sum(cnt[g].values())
        cm = ramp(EM if g != "control" else "#6B6B6B")
        for j, t in enumerate(TYPES):
            v = cnt[g][t] / n; col = cm(min(math.sqrt(v / .9), 1))
            ax.add_patch(Rectangle((j, 7 - i), .95, .9, color=col, lw=0))
            s = "·" if cnt[g][t] == 0 else ("<1" if v < .005 else f"{v * 100:.0f}")
            ax.text(j + .475, 7 - i + .45, s, ha="center", va="center", fontsize=7.6, color=ink_on(col), **NUMF)
        ax.text(-.08, 7 - i + .45, f"{ZH[g]}", ha="right", va="center", fontsize=8.2, color=INK,
                fontweight="semibold" if g == "dating" else "normal")
    for j, t in enumerate(short):
        ax.text(j + .475, 8.08, t, ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="semibold" if j < 3 or j == 4 else "normal")
    ax.set_xlim(0, 9); ax.set_ylim(0, 8.55); ax.axis("off")
    save(fig, f"{OUT}/fc_11_types")


# ---------------------------------------------------------------- FC14 dumbbell: post hostility -> comment hostility
def fc14():
    gs = ["wealth", "conflict", "threshold", "dating", "consume", "relation", "buddy", "control"]
    focus = {"conflict", "wealth"}
    fig = plt.figure(figsize=(W * MM, 54 * MM)); ax = fig.add_axes([.12, .12, .84, .8])
    for i, g in enumerate(gs):
        y = len(gs) - 1 - i
        c = EM if g in focus else (CTL if g == "control" else EM_L)
        edge = EM_D if g in focus else ("#7A7A7A" if g == "control" else "#E59AA0")
        p = [reg(f"lb.host.{g}", f) for f in ("v", "lo", "hi")]; q = [reg(f"lb.chost.{g}", f) for f in ("v", "lo", "hi")]
        ax.plot([p[0], q[0]], [y, y], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.hlines(y + .2, p[1], p[2], color=edge, lw=.7, zorder=1); ax.hlines(y - .2, q[1], q[2], color=edge, lw=.7, zorder=1)
        ax.scatter([p[0]], [y], s=34, facecolor="white", edgecolor=edge, linewidth=1.4, zorder=3)
        ax.scatter([q[0]], [y], s=34, color=c, edgecolor="white", linewidth=1.2, zorder=4)
        ax.text(-.004, y, ZH[g], ha="right", va="center", fontsize=8.2, color=INK, fontweight="semibold" if g in focus else "normal")
        if g in focus or g == "control":
            ax.text(p[0], y + .36, f"{p[0]:.1%}", ha="center", va="bottom", fontsize=7, color=DARK, **NUMF)
            ax.text(q[0], y + .36, f"{q[0]:.1%}", ha="center", va="bottom", fontsize=7, color=INK, **NUMF)
    ax.set_xlim(0, .16); ax.set_ylim(-.6, len(gs) - .2); ax.set_yticks([])
    ax.set_xticks([0, .04, .08, .12, .16], ["0", "4%", "8%", "12%", "16%"])
    ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    ax.scatter([.112], [2.0], s=30, facecolor="white", edgecolor=DARK, linewidth=1.3)
    ax.text(.116, 2.0, "帖子本身带性别敌意", va="center", fontsize=7.6, color=INK)
    ax.scatter([.112], [1.3], s=30, color=DARK)
    ax.text(.116, 1.3, "首屏别人评论带敌意", va="center", fontsize=7.6, color=INK)
    ax.text(.112, .6, "细横线：95% 区间", va="center", fontsize=7, color=DARK)
    save(fig, f"{OUT}/fc_14_host")


# ---------------------------------------------------------------- FC19 how many authors one commenter reaches
def fc19():
    grp = {json.loads(l)["noteId"] for l in open(f"{DATA}/features.jsonl") if l.strip()}
    seen, auth = set(), defaultdict(set)
    for l in open(f"{DATA}/notes.jsonl"):
        r = json.loads(l)
        if r.get("error") or not r.get("note") or r["noteId"] in seen: continue
        seen.add(r["noteId"])
        if r["noteId"] not in grp: continue
        nu = (r["note"].get("user") or {}).get("userId", "")
        for c in r.get("comments") or []:
            for x in [c] + (c.get("subs") or []):
                t = x.get("tags") or []
                if "user_top" in t or "is_author" in t: continue
                if x.get("uid") and x["uid"] != nu: auth[x["uid"]].add(nu)
    k = Counter(len(s) for s in auth.values())
    assert sum(v for a, v in k.items() if a >= 5) == reg("st.wide.n"), "wide-commenter count drifted from the registry"
    cap = 20
    xs = list(range(1, cap + 1)); ys = [k[a] for a in xs[:-1]] + [sum(v for a, v in k.items() if a >= cap)]
    fig = plt.figure(figsize=(W * MM, 42 * MM)); ax = fig.add_axes([.08, .2, .9, .76])
    ax.bar(xs, ys, .72, color=[CTL if a < 5 else EM for a in xs], zorder=2)
    ax.set_yscale("log"); ax.set_ylim(.8, 3e5)
    from matplotlib.ticker import NullLocator; ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks([1, 10, 100, 1000, 10000, 100000], ["1", "10", "100", "1,000", "10,000", "100,000"])
    ax.grid(axis="y", color="#F0ECEA", lw=.6); ax.grid(axis="x", visible=False); ax.tick_params(axis="y", labelsize=7)
    ax.set_xticks(xs, [str(a) for a in xs[:-1]] + [f"{cap}+"]); ax.tick_params(axis="x", length=0, labelsize=7.3)
    ax.set_xlabel("一个评论账号在几位不同作者的帖下留过首屏评论", fontsize=7.8, color=DARK, labelpad=3)
    ax.text(1, ys[0] * 1.35, f"{ys[0]:,}", ha="center", va="bottom", fontsize=7.3, color=INK, **NUMF)
    n5 = sum(v for a, v in k.items() if a >= 5)
    ax.annotate(f"≥5 位作者：{n5} 个账号\n（共 {len(auth):,} 个评论账号）", xy=(9, 30), xytext=(12, 2000), fontsize=7.6, color=INK,
                arrowprops=dict(arrowstyle="-", color=DARK, lw=.5))
    save(fig, f"{OUT}/fc_19_wide")




# ---------------------------------------------------------------- FC10 ordered dot plot: model lead label by score band
def fc10():
    bs = [("01", "0–1 分"), ("23", "2–3 分"), ("45", "4–5 分")]
    fig = plt.figure(figsize=(74 * MM, 34 * MM)); ax = fig.add_axes([.16, .2, .8, .78])
    for i, (b, nm) in enumerate(bs):
        y = 2 - i; v, lo, hi = (reg(f"lb.band{b}.lead", f) for f in ("v", "lo", "hi"))
        c = EM if b == "45" else EM_L
        ax.hlines(y, lo, hi, color=INK, lw=.6, alpha=.6, zorder=1)
        ax.scatter([v], [y], s=34, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(hi + .003, y, f"{v:.1%}", va="center", fontsize=7.4, color=INK, **NUMF)
        ax.text(-.004, y, nm, ha="right", va="center", fontsize=7.8, color=INK)
    ax.plot([reg(f"lb.band{b}.lead") for b, _ in bs], [2, 1, 0], color=EM_L, lw=1, zorder=2)
    ax.set_xlim(0, .12); ax.set_ylim(-.5, 2.5); ax.set_yticks([])
    ax.set_xticks([0, .04, .08, .12], ["0", "4%", "8%", "12%"]); ax.tick_params(axis="x", length=0, labelsize=7)
    ax.spines["bottom"].set_visible(False)
    save(fig, f"{OUT}/fc_10_band")


if __name__ == "__main__":
    for f in (fc01, fc17, fc18, fc07, fc10, fc11, fc14, fc19):
        f(); print("wrote", f.__name__)
