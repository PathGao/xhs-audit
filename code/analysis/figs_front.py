"""Package A figures (report front: chapter 01 and the data-shape section). Writes analysis/out/fa_*.svg/.png.

  .venv/bin/python -I analysis/figs_front.py

Reads data/ read-only. Registry values come from style.reg() (frozen STORED), never recomputed here.
Distributions in the data-shape figures are computed directly from data/ and are not registry numbers.
Colour rule: the group a chart is about = EM, other focus groups = EM_L, control = CTL, every group labelled.
"""
import collections, datetime as dt, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from style import plt, save, MM, EM, EM_D, EM_L, CTL, CTL_L, INK, DARK, MID, LINE, ZH, reg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/analysis/out"
TZ = dt.timezone(dt.timedelta(hours=8))
ORDER = ["dating", "threshold", "buddy", "conflict", "relation", "wealth", "consume", "control"]
COL = {g: (EM if g == "dating" else CTL if g == "control" else EM_L) for g in ORDER}


def jl(name):
    with open(f"{ROOT}/data/{name}") as f:
        for line in f:
            yield json.loads(line)


def day(ms):
    return dt.datetime.fromtimestamp(ms / 1000, TZ)


# ---------------------------------------------------------------- load once
FEAT = {d["noteId"]: d for d in jl("features.jsonl")}
NOTES = {}
for d in jl("notes.jsonl"):  # first error-free row per note, as accounts.py does
    if "note" in d and d["noteId"] in FEAT and d["noteId"] not in NOTES:
        NOTES[d["noteId"]] = d
FIRST_KW = {}
for d in jl("cards.jsonl"):
    FIRST_KW.setdefault(d["noteId"], d["kw"])


# ---------------------------------------------------------------- Gantt: audit timeline
def gantt():
    D0 = dt.datetime(2026, 11, 12, tzinfo=TZ)
    ndays = 16  # 11-12 .. 11-27
    x = lambda t: (t - D0).total_seconds() / 86400
    rows = []  # (label, kind, per-day counts or spans)
    per = collections.defaultdict(collections.Counter)
    for nid, d in NOTES.items():
        per[FEAT[nid]["group"]][(day(d["fetchedAt"]).date() - D0.date()).days] += 1
    new_kw = set(json.load(open(f"{ROOT}/keywords_new.json"))["conflict"])
    newc = collections.Counter((day(NOTES[n]["fetchedAt"]).date() - D0.date()).days for n, f in FEAT.items() if f["kw"] in new_kw)
    rc = collections.defaultdict(collections.Counter)
    for d in jl("rechecks.jsonl"):
        rc[d["arm"]][(day(d["at"]).date() - D0.date()).days] += 1
    for g in ORDER:
        rows.append((f"抓取·{ZH[g]}", per[g], COL[g]))
    rows.append(("抓取·新增 5 词", newc, EM_L))
    rows.append(("复查·新帖", rc["fresh"], INK))
    rows.append(("复查·重点帖", rc["focus"], INK))
    rows.append(("复查·随机对照", rc["control"], INK))
    fig, ax = plt.subplots(figsize=(166 * MM, 84 * MM))
    crawl_max = max(max(c.values()) for _, c, col in rows if c and col != INK)
    rc_max = max(max(c.values()) for _, c, col in rows if c and col == INK)
    for i, (lab, cnt, col) in enumerate(rows):
        y = -i
        days = sorted(cnt)
        m = max(cnt.values()) if cnt else 1  # each row scaled to its own busiest day
        if days:  # thin span = first to last active day; bar height = that day's count relative to the row's busiest day
            ax.plot([days[0] + .5, days[-1] + .5], [y - .38, y - .38], color=LINE, lw=.8, zorder=1)
        for dd in days:
            h = max(.76 * cnt[dd] / m, .05)
            ax.add_patch(plt.Rectangle((dd + .1, y - .38), .8, h, color=DARK if col == INK else col, lw=0, zorder=2))
        ax.text(-.25, y, lab, ha="right", va="center", fontsize=7.6, color=INK)
    # model labelling + report versions as milestones (dates: analysis/labels_work file times, report/*.pdf, appendix C)
    y = -len(rows)
    ax.add_patch(plt.Rectangle((15 + .08, y - .32), .84, .64, color=DARK, lw=0))
    ax.text(-.25, y, "模型打标", ha="right", va="center", fontsize=7.6)
    y2 = y - 1
    for d_, lab in [(1, "v0.4"), (13, "v0.5"), (15, "v0.6")]:
        ax.plot(d_ + .5, y2, marker="D", ms=5, color=EM_D, zorder=3)
        ax.text(d_ + .5 + (-.35 if lab == "v0.6" else 0), y2 - .55, lab, ha="center", va="top", fontsize=7, color=DARK)
    ax.text(-.25, y2, "报告版本", ha="right", va="center", fontsize=7.6)
    stop = x(dt.datetime(2026, 11, 27, 17, 30, tzinfo=TZ))
    ax.axvline(stop, color=EM_D, lw=1, ls=(0, (3, 2)), zorder=0)
    ax.text(stop - .08, .9, "复查停止 11-27 17:30", ha="right", va="bottom", fontsize=7, color=EM_D)
    ax.set_xlim(0, ndays + .1)
    ax.set_ylim(y2 - 1.3, 1.5)
    ax.set_xticks([i + .5 for i in range(ndays)])
    ax.set_xticklabels([f"{(D0 + dt.timedelta(days=i)).day}" for i in range(ndays)], fontsize=7)
    ax.set_xlabel("2026 年 11 月（日）", fontsize=7.4)
    ax.set_yticks([]); ax.grid(False)
    ax.spines["bottom"].set_color(LINE)
    fig.subplots_adjust(left=.17, right=.99, top=.97, bottom=.13)
    save(fig, f"{OUT}/fa_gantt")


# ---------------------------------------------------------------- treemap: sample by group and keyword
def treemap():
    cnt = collections.defaultdict(collections.Counter)
    for nid, f in FEAT.items():
        cnt[f["group"]][f["kw"] or FIRST_KW.get(nid, "?")] += 1
    total = sum(sum(c.values()) for c in cnt.values())
    fig, ax = plt.subplots(figsize=(166 * MM, 66 * MM))
    x0 = 0
    for g in ORDER:  # slice-and-dice: one column per group (width = notes), keywords stacked inside (height = notes)
        c = cnt[g]; n = sum(c.values()); w = n / total
        y0 = 0
        top = c.most_common(6); rest = n - sum(k for _, k in top)
        blocks = top + ([("其余搜索词", rest)] if rest else [])
        for j, (kw, k) in enumerate(blocks):  # six biggest keywords, the rest folded into one block
            h = k / n
            last = j == len(blocks) - 1 and rest
            ax.add_patch(plt.Rectangle((x0, y0), w, h, facecolor=COL[g], edgecolor="white", lw=1, alpha=.55 if last else 1))
            if h * 66 > 3.4 and w * 166 > 12:
                ax.text(x0 + w / 2, y0 + h / 2, kw, ha="center", va="center", fontsize=6.2,
                        color="white" if g == "dating" and not last else INK, clip_on=True)
            y0 += h
        ax.text(x0 + w / 2, 1.02, f"{ZH[g]}", ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="bold" if g == "dating" else None)
        ax.text(x0 + w / 2, -.03, f"{n:,}", ha="center", va="top", fontsize=6.8, color=DARK)
        x0 += w
    ax.set_xlim(0, 1); ax.set_ylim(-.1, 1.1); ax.axis("off")
    fig.subplots_adjust(left=.005, right=.995, top=.99, bottom=.01)
    save(fig, f"{OUT}/fa_tree")


# ---------------------------------------------------------------- ridgelines: six distributions by group
def ridges():
    vals = collections.defaultdict(lambda: collections.defaultdict(list))
    for nid, d in NOTES.items():
        f = FEAT[nid]; g = f["group"]; cs = d.get("comments") or []
        age = (d["fetchedAt"] - d["note"]["time"]) / 864e5 if d["note"].get("time") else None
        vals["likes"][g].append(f["likes"]); vals["comments"][g].append(f["comments"])
        if f["fans"] is not None: vals["fans"][g].append(f["fans"])
        if age is not None and age > 0: vals["age"][g].append(age)
        vals["first"][g].append(len(cs) + sum(len(c.get("subs") or []) for c in cs))
        if not f["video"]: vals["img"][g].append(f["img"])
    P = [("likes", "点赞数", "log", [0, 10, 100, 1e3, 1e4, 1e5], ["0", "10", "100", "1千", "1万", "10万"]),
         ("comments", "评论数（平台计数）", "log", [0, 10, 100, 1e3, 1e4], ["0", "10", "100", "1千", "1万"]),
         ("fans", "作者粉丝数", "log", [0, 10, 100, 1e3, 1e4, 1e5, 1e6], ["0", "10", "100", "1千", "1万", "10万", "100万"]),
         ("age", "抓到时帖子发出多少天", "log", [0, 7, 30, 365, 1825], ["0", "7", "30", "1年", "5年"]),
         ("first", "我们存下的首屏评论条数", "lin", [0, 5, 10, 15, 20], ["0", "5", "10", "15", "20"]),
         ("img", "图文帖的图片张数", "lin", [1, 6, 12, 18], ["1", "6", "12", "18"])]
    fig, axs = plt.subplots(2, 3, figsize=(166 * MM, 96 * MM), sharey=True)
    for ax, (k, title, scale, ticks, tl) in zip(axs.flat, P):
        lo, hi = ticks[0], ticks[-1]
        if scale == "log":  # x = log10(v + 1) so zeros stay on the axis; 0.25-decade bins keep small integers from leaving empty bins
            top = np.log10(hi + 1); edges_t = np.arange(0, top + .25, .25); tr = lambda v: np.log10(np.asarray(v, float) + 1)
        else:
            edges_t = np.arange(lo - .5, hi + 1.5, 1); tr = lambda v: np.asarray(v, float)
        for i, g in enumerate(ORDER):
            v = tr(vals[k][g]); v = np.clip(v, edges_t[0], edges_t[-1] - 1e-9)
            h, _ = np.histogram(v, bins=edges_t); h = h / h.max() * .9 if h.max() else h
            base = -i
            xs = np.repeat(edges_t, 2)[1:-1]; ys = np.repeat(h, 2) + base
            ax.fill_between(xs, base, ys, color=COL[g], lw=0, zorder=10 - i * .1)
            ax.plot(xs, ys, color="white", lw=.5, zorder=10 - i * .1)
            med = np.median(v)
            ax.plot([med, med], [base, base + .45], color=INK, lw=.9, zorder=11)
        ax.set_title(title, fontsize=8, loc="left", color=INK, pad=3)
        tt = np.log10(np.asarray(ticks, float) + 1) if scale == "log" else ticks
        ax.set_xticks(tt); ax.set_xticklabels(tl, fontsize=6.8)
        ax.set_xlim(edges_t[0], edges_t[-1])
        ax.set_yticks([-i for i in range(len(ORDER))])
        ax.set_yticklabels([ZH[g] for g in ORDER], fontsize=7.2)
        ax.grid(axis="x", color="#F0ECEA", lw=.5); ax.set_axisbelow(True)
    axs[0, 0].set_ylim(-len(ORDER) + .8, 1.05)
    fig.subplots_adjust(left=.075, right=.99, top=.95, bottom=.06, wspace=.12, hspace=.32)
    save(fig, f"{OUT}/fa_ridges")


# ---------------------------------------------------------------- FA08: kappa and agreement, two panels sharing rows
def kappa():
    rows = [("笔记：硬门槛", "hard_req", "很稳"), ("笔记：提到钱", "money", "很稳"), ("笔记：帖子类型（9 类）", "post_type", "可用"),
            ("笔记：一概而论", "generalize", "可用"), ("评论：立场（6 类）", "c.stance", "勉强"),
            ("笔记：性别敌意", "host_any", "不稳"), ("评论：敌意", "c.host_any", "最不稳")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(166 * MM, 52 * MM), sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    for i, (lab, k, rd) in enumerate(rows):
        y = -i; weak = rd in ("不稳", "最不稳")
        kv = reg(f"lb.kappa.{k}")
        a1.plot([0, kv], [y, y], color=LINE, lw=1, zorder=1)
        a1.plot(kv, y, "o", ms=6.5, color=EM if weak else CTL, zorder=3)
        a1.text(kv + .04, y, f"{kv:.2f}", va="center", fontsize=7, color=INK)
        try:
            av = reg(f"lb.acc.{k}"); lo, hi = reg(f"lb.acc.{k}", "lo"), reg(f"lb.acc.{k}", "hi")
            a2.plot([lo * 100, hi * 100], [y, y], color=EM_L if weak else CTL_L, lw=3, solid_capstyle="round", zorder=1)
            a2.plot(av * 100, y, "o", ms=6.5, color=EM if weak else CTL, zorder=3)
            a2.text(101, y, rd, va="center", fontsize=7.2, color=EM_D if weak else INK)
        except KeyError:
            a2.text(70, y, "没做人工核对", va="center", ha="center", fontsize=7, color=MID)
            a2.text(101, y, rd, va="center", fontsize=7.2, color=INK)
    for v in (.6, .8):
        a1.axvline(v, color=MID, lw=.7, ls=(0, (2, 2)), zorder=0)
    a1.text(.6, .55, "0.6 可用", ha="center", fontsize=6.6, color=DARK); a1.text(.8, .55, "0.8 很好", ha="center", fontsize=6.6, color=DARK)
    a1.set_xlim(0, 1.05); a1.set_xticks([0, .2, .4, .6, .8, 1]); a1.set_title("换问法打两遍的 κ（0 = 碰运气，1 = 完全一致）", loc="left", fontsize=7.8, pad=10)
    a2.set_xlim(40, 100); a2.set_xticks([40, 60, 80, 100]); a2.set_xticklabels(["40%", "60%", "80%", "100%"])
    a2.set_title("和人工标注一致的比例（线 = 95% 区间）", loc="left", fontsize=7.8, pad=10)
    a1.set_yticks([-i for i in range(len(rows))]); a1.set_yticklabels([r[0] for r in rows], fontsize=7.4)
    a1.set_ylim(-len(rows) + .4, .9)
    for a in (a1, a2): a.grid(axis="x", color="#F0ECEA", lw=.5)
    fig.subplots_adjust(left=.2, right=.92, top=.86, bottom=.09, wspace=.08)
    save(fig, f"{OUT}/fa_kappa")


if __name__ == "__main__":
    gantt(); treemap(); ridges(); kappa()
    print("wrote", ", ".join(f for f in sorted(os.listdir(OUT)) if f.startswith("fa_") and f.endswith(".svg")))
