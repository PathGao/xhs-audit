"""Chapter 02 figures for the v0.7 figure pass (package B, report/drafts/figure_plan.md FB01–FB14).
Writes analysis/out/fb_*.svg/.png. Registry values come from style.reg(); raw distributions are rebuilt in memory from data/
through the same loaders numbers.py and structure.py use (never writes data/).
Colour rule: the group a chart is about = EM, other focus groups = EM_L, control = CTL, every group labelled on the chart.
Usage: .venv/bin/python -I analysis/figs_ch02.py
"""
import importlib.util, os, sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
os.environ.setdefault("XHS_DATA", f"{ROOT}/data")
import numpy as np

from style import plt, matplotlib, EM, EM_D, EM_L, CTL, CTL_L, INK, DARK, LINE, MM, save, reg, ZH

OUT = f"{ROOT}/analysis/out"
TESTED = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "control"]
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)


def H():
    spec = importlib.util.spec_from_file_location("numbers_reg", f"{ROOT}/report/numbers.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return vars(m)


def col(g, focus):
    return EM if g == focus else CTL if g == "control" else EM_L


def ring(ax, x, y, c, s=34, hollow=False, z=3):
    ax.scatter(x, y, s=s, color="white" if hollow else c, edgecolor=c if hollow else "white", linewidth=1.3 if hollow else 1.2, zorder=z)


def pct(v, d=1): return f"{v * 100:.{d}f}%"


# ---------------------------------------------------------------- FB01 note age: distribution per group
def fb01(h):
    ages = h["ages"]()
    order = sorted(TESTED, key=lambda g: reg(f"age.{g}"))
    bins = np.logspace(np.log10(.25), np.log10(4000), 46)
    fig, ax = plt.subplots(figsize=(166 * MM, 60 * MM), layout="constrained")
    for i, g in enumerate(order[::-1]):
        v = np.clip(np.array(ages[g]), .25, 3999)
        hist, _ = np.histogram(v, bins=bins); hist = hist / hist.max() * .82
        c = col(g, "dating")
        ax.fill_between(np.repeat(bins, 2)[1:-1], i, i + np.repeat(hist, 2), color=c if g != "dating" else EM, alpha=.55 if g != "dating" else .8, lw=0)
        ax.plot(np.repeat(bins, 2)[1:-1], i + np.repeat(hist, 2), color=DARK if g == "control" else (EM_D if g == "dating" else EM), lw=.6)
        md = reg(f"age.{g}")
        ax.plot([md, md], [i, i + .9], color=INK, lw=1)
        ax.text(md * 1.08, i + .62, f"中位 {md:.0f} 天", fontsize=7, color=INK)
        ax.text(.22, i + .25, ZH[g], ha="right", fontsize=8.5, color=INK, fontweight="bold" if g == "dating" else "normal")
    for d, lab in ((1, "1 天"), (7, "1 周"), (30, "1 个月"), (365, "1 年"), (1095, "3 年")):
        ax.axvline(d, color=LINE, lw=.6, zorder=0)
    ax.set_xscale("log"); ax.set_xlim(.25, 4000); ax.set_ylim(-.1, len(order))
    ax.set_xticks([1, 7, 30, 365, 1095], ["1 天", "1 周", "1 个月", "1 年", "3 年"]); ax.set_yticks([])
    ax.grid(False); ax.set_xlabel("被抓到时，帖子已经发出多久（对数轴）")
    save(fig, f"{OUT}/fb01_age")


# ---------------------------------------------------------------- FB07 the 40 lexicon hits read by hand
def fb07():
    n, k, a = reg("gt.lex.prec", "n"), reg("gt.lex.prec", "k"), reg("gt.lex.attack", "k")
    fig, ax = plt.subplots(figsize=(80 * MM, 32 * MM)); fig.subplots_adjust(0, 0, 1, 1)
    cols = 10
    for i in range(n):
        x, y = i % cols, 3 - i // cols
        fc = EM_D if i < a else EM if i < k else "white"
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x + .1, y + .1), .8, .8, boxstyle="round,pad=0,rounding_size=.12",
                                                       fc=fc, ec=fc if i < k else CTL, lw=.8))
    ax.set_xlim(-1.2, cols + 1.2); ax.set_ylim(-2.6, 4.02); ax.set_aspect("equal"); ax.axis("off")
    for x, yy, c, ec, t in ((0, -.95, EM_D, EM_D, f"冲着发帖人去 {a}"), (5.2, -.95, EM, EM, f"其他真有敌意 {k - a}"), (0, -2.15, "white", CTL, f"没有敌意 {n - k}")):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x + .15, yy - .3), .6, .6, boxstyle="round,pad=0,rounding_size=.1", fc=c, ec=ec, lw=.8))
        ax.text(x + 1, yy, t, va="center", fontsize=7.5, color=INK)
    save(fig, f"{OUT}/fb07_units")


# ---------------------------------------------------------------- FB07b lexicon hits by group: dot + CI
def dotci(ax, items, focus, xmax, fmt=pct, labw=None):
    y = np.arange(len(items))[::-1]
    for yy, (g, lab, id_) in zip(y, items):
        v, lo, hi = reg(id_), reg(id_, "lo"), reg(id_, "hi"); c = col(g, focus)
        ax.plot([lo, hi], [yy, yy], color=DARK if g == "control" else (EM_D if g == focus else EM), lw=1, alpha=.7, solid_capstyle="round")
        ring(ax, v, yy, c, s=42)
        ax.text(hi + xmax * .015, yy, fmt(v), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [lab for _, lab, _ in items]); ax.set_xlim(0, xmax); ax.set_ylim(-.6, len(items) - .4)
    ax.xaxis.set_major_formatter(PCT)
    for t, (g, _, _) in zip(ax.get_yticklabels(), items):
        if g == focus: t.set_fontweight("bold")


def fb07b():
    gs = sorted(TESTED, key=lambda g: -reg(f"host.{g}"))
    fig, ax = plt.subplots(figsize=(80 * MM, 40 * MM), layout="constrained")
    dotci(ax, [(g, ZH[g], f"host.{g}") for g in gs], "conflict", .085)
    ax.set_xlabel("首屏他人评论里出现敌意词的帖子占比")
    save(fig, f"{OUT}/fb07b_host")


# ---------------------------------------------------------------- FB08 deletion by account score band: ordered dot-line
def fb08():
    bs = [("01", "0–1 分"), ("23", "2–3 分"), ("45", "4–5 分")]
    v = [reg(f"del14.band.{b}") for b, _ in bs]
    fig, ax = plt.subplots(figsize=(80 * MM, 52 * MM), layout="constrained")
    x = np.arange(3)
    ax.plot(x, v, color=EM, lw=1.6, zorder=2)
    for xx, (b, lab) in zip(x, bs):
        lo, hi = reg(f"del14.band.{b}", "lo"), reg(f"del14.band.{b}", "hi")
        ax.plot([xx, xx], [lo, hi], color=EM_D, lw=1, alpha=.7)
        ring(ax, xx, reg(f"del14.band.{b}"), EM, s=46)
        ax.text(xx + .1, reg(f"del14.band.{b}") + .022, f"{pct(reg(f'del14.band.{b}'))}\n{reg(f'del14.band.{b}', 'k')}/{reg(f'del14.band.{b}', 'n')}",
                va="center", fontsize=7, color=INK, linespacing=1.2)
    ax.set_xticks(x, [lab for _, lab in bs]); ax.set_xlim(-.3, 2.6); ax.set_ylim(0, .2)
    ax.yaxis.set_major_formatter(PCT); ax.grid(axis="y"); ax.grid(axis="x", visible=False)
    ax.set_xlabel("作者小号评分"); ax.set_ylabel("已消失的比例")
    save(fig, f"{OUT}/fb08_band")


# ---------------------------------------------------------------- FB10 search rank: likes by rank (shape) + top-20 vs later dumbbells
def best_cards():
    import analyze
    best = {}
    for c in analyze.rows("cards.jsonl"):
        if "via" in c: continue
        k = (c["group"], c["noteId"])
        if k not in best or c["rank"] < best[k]["rank"]: best[k] = c
    return best


def fb10a():
    import analyze
    best = best_cards()
    gs = ["dating", "conflict", "control"]
    fig, axs = plt.subplots(1, 3, figsize=(166 * MM, 46 * MM), layout="constrained", sharey=True)
    rng = np.random.default_rng(7)
    for ax, g in zip(axs, gs):
        cs = [c for (gg, _), c in best.items() if gg == g]
        r = np.array([c["rank"] + 1 for c in cs]); lk = np.array([analyze.num(c["likes"]) for c in cs]) + 1
        c = EM if g != "control" else CTL
        ax.scatter(r + rng.uniform(-.4, .4, len(r)), lk, s=1.2, color=c, alpha=.22, lw=0, rasterized=True)
        edges = np.arange(0, 230, 10); mids, meds = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            s = lk[(r > a) & (r <= b)]
            if len(s) >= 20: mids.append((a + b) / 2); meds.append(np.median(s))
        ax.plot(mids, meds, color=INK if g == "control" else EM_D, lw=1.6)
        ax.axvline(20.5, color=DARK, lw=.6); ax.axvline(100.5, color=DARK, lw=.6)
        ax.set_yscale("log"); ax.set_xlim(0, 221); ax.set_ylim(1, 2e5)
        ax.set_title(f"{ZH[g]}词", fontsize=8.5, loc="left", fontweight="bold" if g == "dating" else "normal")
        ax.set_xticks([1, 20, 100, 220]); ax.grid(axis="y"); ax.grid(axis="x", visible=False)
        ax.text(3, 1.15e5, "前 20", ha="left", fontsize=6.5, color=DARK); ax.text(104, 1.15e5, "第 101 名以后", ha="left", fontsize=6.5, color=DARK)
    axs[0].set_ylabel("卡片点赞数 + 1（对数轴）")
    axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v < 1e4 else f"{v / 1e4:.0f}万"))
    fig.supxlabel("搜索结果名次（每个词一次完整结果页，同一帖取最好名次）", fontsize=8, color=DARK)
    save(fig, f"{OUT}/fb10a_rank_likes")


def fb10b():
    fig, axs = plt.subplots(1, 4, figsize=(166 * MM, 38 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    gs = ["dating", "conflict", "control"]

    def db(ax, rows, xmax, fmt):
        y = np.arange(len(rows))[::-1]
        for yy, (g, a, b) in zip(y, rows):
            c = EM if g == "dating" else (EM_L if g != "control" else CTL)
            ax.plot([a, b], [yy, yy], color=LINE if g == "control" else EM_L, lw=2.2, solid_capstyle="round", zorder=1)
            ring(ax, b, yy, c, s=30, hollow=True); ring(ax, a, yy, c if g != "dating" else EM, s=34)
            ax.text(max(a, b) + xmax * .045, yy, f"{fmt(a)} / {fmt(b)}", va="center", fontsize=6.6, color=INK)
        ax.set_yticks(y, [ZH[g] for g, *_ in rows]); ax.set_xlim(0, xmax); ax.set_ylim(-.7, len(rows) - .3)
    db(axs[0], [(g, reg(f"st.rank.likes_top.{g}"), reg(f"st.rank.likes_rest.{g}")) for g in gs], 420, lambda v: f"{v:.0f}")
    axs[0].set_title("点赞中位数", fontsize=8, loc="left")
    db(axs[1], [(g, reg(f"st.rank.age_top.{g}"), reg(f"st.rank.age_rest.{g}")) for g in gs], 300, lambda v: f"{v:.0f} 天")
    axs[1].set_title("帖龄中位数", fontsize=8, loc="left")
    db(axs[2], [("dating", reg("st.rank.b45.top"), reg("st.rank.b45.rest"))], .3, pct); axs[2].xaxis.set_major_formatter(PCT)
    axs[2].set_title("相亲：4–5 分小号", fontsize=8, loc="left")
    db(axs[3], [("dating", reg("st.rank.lead.top"), reg("st.rank.lead.rest"))], .13, pct); axs[3].xaxis.set_major_formatter(PCT)
    axs[3].set_title("相亲：有导流入口", fontsize=8, loc="left")
    for ax in axs[2:]: ax.set_yticks([0], [""])
    h1 = plt.Line2D([], [], marker="o", ls="", color=EM, mec="white", ms=6, label="前 20 名（斜杠前的数）")
    h2 = plt.Line2D([], [], marker="o", ls="", mfc="white", mec=EM, ms=5.5, label="点赞、帖龄：第 101 名以后；占比：第 21 名以后")
    fig.legend(handles=[h1, h2], loc="outside lower center", ncol=2, fontsize=7, handletextpad=.3, columnspacing=1.5)
    save(fig, f"{OUT}/fb10b_rank_db")


# ---------------------------------------------------------------- FB13 late-night posting: hour profile + late share
def fb13(h):
    fe = h["feats"]()
    gs = ["dating", "buddy", "relation", "control"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(166 * MM, 46 * MM), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1]))
    a1.axvspan(-.5, 5.5, color="#F6F2F1", lw=0, zorder=0)
    for g in ["buddy", "relation", "control", "dating"]:
        hs = [x["hour"] for x in fe if x["group"] == g and x["hour"] is not None]
        c = Counter(hs); v = np.array([c[i] for i in range(24)]) / len(hs)
        a1.plot(range(24), v, color=col(g, "dating"), lw=2 if g == "dating" else 1.3, zorder=3 if g == "dating" else 2,
                ls=":" if g == "relation" else "-", label=ZH[g])
    a1.legend(loc="upper left", bbox_to_anchor=(.27, 1), ncol=2, fontsize=7, handlelength=1.6, columnspacing=1); a1.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(.02))
    a1.set_xlim(-.5, 23.5); a1.set_xticks([0, 6, 12, 18, 23], ["0 点", "6", "12", "18", "23"]); a1.yaxis.set_major_formatter(PCT)
    a1.grid(axis="y"); a1.grid(axis="x", visible=False); a1.set_ylim(0)
    a1.text(2.5, a1.get_ylim()[1] * .93, "0–5 点", ha="center", fontsize=7, color=DARK)
    a1.set_title("每个整点发出的帖占本组的比例（北京时间）", fontsize=8, loc="left")
    items = [("dating", "相亲", "st.late.dating"), ("buddy", "搭子", "st.late.buddy"), ("relation", "纯感情", "st.late.relation"),
             ("control", "对照", "st.late.control"), ("dating", "相亲·0–1 分作者", "st.late.dating.01"), ("dating", "相亲·4–5 分作者", "st.late.dating.45")]
    dotci(a2, items, "dating", .16)
    a2.axhline(1.5, color=LINE, lw=.6)
    a2.set_title("0–5 点发帖占比", fontsize=8, loc="left")
    save(fig, f"{OUT}/fb13_late")


# ---------------------------------------------------------------- FB14 comment-section shape: small multiples + reply-depth distribution
def fb14(h):
    import structure as S
    th = S.threads(h)
    for g in ("dating", "conflict", "relation", "control"):  # registry agreement for the four registered groups
        assert abs(th["top1"][g]["v"] - reg(f"st.top1.{g}")) < 1e-9 and abs(th["deep"][g]["v"] - reg(f"st.deep.{g}")) < 1e-9
    gs = TESTED
    fig, axs = plt.subplots(1, 3, figsize=(166 * MM, 50 * MM), layout="constrained", sharey=True)
    for ax, key, title, xmax in ((axs[0], "top1", "最热一条评论占首屏他人总赞", .7), (axs[1], "deep", "一级评论里 ≥3 条回复的", .45),
                                 (axs[2], "author_in", "作者在楼里回过话的", .5)):
        y = np.arange(len(gs))[::-1]
        for yy, g in zip(y, gs):
            d = th[key][g]; c = col(g, "dating")
            ax.plot([d["lo"], d["hi"]], [yy, yy], color=DARK if g == "control" else EM_D, lw=1, alpha=.6)
            ring(ax, d["v"], yy, c, s=40)
            ax.text(d["hi"] + xmax * .03, yy, pct(d["v"], 0), va="center", fontsize=7, color=INK)
        if key in ("top1", "deep"):
            adj = reg(f"st.adj.{key}.dating")
            ax.text(xmax * .02, y[0] - .62, f"拉齐条件后比对照 {adj * 100:+.1f} 个百分点", fontsize=6.5, color=EM_D)
        ax.set_xlim(0, xmax); ax.xaxis.set_major_formatter(PCT); ax.set_title(title, fontsize=8, loc="left"); ax.set_ylim(-.8, len(gs) - .4)
    axs[0].set_yticks(np.arange(len(gs))[::-1], [ZH[g] for g in gs]); axs[0].get_yticklabels()[0].set_fontweight("bold")
    save(fig, f"{OUT}/fb14_threads")
    # reply-depth distribution, per top-level comment by others
    import analyze
    rows, _ = S.base(h)
    bins = [(0, 0, "0 条回复"), (1, 1, "1"), (2, 2, "2"), (3, 9, "3–9"), (10, 10 ** 9, "≥10")]
    shares = {}
    for g in gs:
        sc = []
        for r in rows:
            if r["group"] != g: continue
            n = r["n"]
            if not n["age_d"]: continue
            sc += [analyze.num(c.get("subCount")) for c in n["raw"].get("comments") or [] if "is_author" not in (c.get("tags") or []) and c.get("uid") != n["uid"]]
        sc = np.array(sc); shares[g] = [((sc >= a) & (sc <= b)).mean() for a, b, _ in bins]
        assert g not in ("dating", "conflict", "relation", "control") or abs(sum(shares[g][3:]) - reg(f"st.deep.{g}")) < 1e-9
    ramp = ["#F4ECEA", "#F7C6C8", "#F08A90", EM, EM_D]
    fig, ax = plt.subplots(figsize=(166 * MM, 44 * MM), layout="constrained")
    y = np.arange(len(gs))[::-1]
    for yy, g in zip(y, gs):
        left = 0
        for i, s in enumerate(shares[g]):
            ax.barh(yy, s - .004, left=left + .002, height=.62, color=ramp[i], lw=0)
            if s > .07: ax.text(left + s / 2, yy, pct(s, 0), ha="center", va="center", fontsize=6.6, color="white" if i >= 3 else INK)
            left += s
    ax.set_yticks(y, [ZH[g] for g in gs]); ax.get_yticklabels()[0].set_fontweight("bold"); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(PCT)
    ax.grid(False)
    hs = [matplotlib.patches.Patch(color=ramp[i], label=lab) for i, (*_, lab) in enumerate(bins)]
    fig.legend(handles=hs, loc="outside upper center", ncol=5, fontsize=7, handlelength=1.2, columnspacing=1.2, title_fontsize=7)
    ax.set_xlabel("首屏他人一级评论，按楼下回复条数分档（平台显示的回复数）；后两档合起来就是“深楼比例”")
    save(fig, f"{OUT}/fb14b_depth")


# ---------------------------------------------------------------- FB14c accounts commenting under many authors (emphasis redraw of fig_st_wide)
def fb14c(h):
    import structure as S
    w = S.wide(h)["eq"]
    gs = sorted([g for g in TESTED if g in w], key=lambda g: -w[g]["v"])
    for g in ("dating", "conflict", "threshold", "relation", "control"):
        assert abs(w[g]["v"] - reg(f"st.wide.eq.{g}")) < 1e-9
    fig, ax = plt.subplots(figsize=(80 * MM, 50 * MM), layout="constrained")
    y = np.arange(len(gs))[::-1]
    for yy, g in zip(y, gs):
        d = w[g]; c = col(g, "dating")
        ax.plot([d["lo"], d["hi"]], [yy, yy], color=DARK if g == "control" else EM_D, lw=1, alpha=.7)
        ring(ax, d["v"], yy, c, s=42)
        ax.text(d["hi"] + .002, yy, pct(d["v"]), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [ZH[g] for g in gs]); ax.get_yticklabels()[0].set_fontweight("bold")
    ax.set_xlim(0, .11); ax.set_ylim(-.6, len(gs) - .4); ax.xaxis.set_major_formatter(PCT)
    ax.set_xlabel("“到处留言”账号写的评论占比")
    save(fig, f"{OUT}/fb14c_wide")


if __name__ == "__main__":
    h = H()
    fb01(h); fb07(); fb07b(); fb08(); fb10a(); fb10b(); fb13(h); fb14(h); fb14c(h)
    print("wrote", sorted(f for f in os.listdir(OUT) if f.startswith("fb") and f.endswith(".svg")))
