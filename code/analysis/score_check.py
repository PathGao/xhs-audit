"""Does the lead-account score (analysis/shell.py v0.3) hold up? Five checks, all within data we already have.
Usage: .venv/bin/python -I analysis/score_check.py
Writes analysis/out/score_check.md and analysis/out/fig_sc_*.{svg,png}. Never writes to data/.

  1 each signal's own power (dating / control ratio) and leave-one-out
  2 signal overlap (phi)
  3 external validation inside the dating group, by score band, against behaviour the score does not use:
    image reuse across accounts, shared text, lead entries in comments, bio claiming "本人/小号/非中介"
  4 full 0-5 distribution
  5 failure modes: how many high scorers look like real people

Unit: one row per author (first note seen), the same rows as report/numbers.py authors(). The functions below take
those rows as arguments, so report/numbers.py registers the numbers through the same code (no second definition).
Output is counts and shares only: no nicknames, ids or images.
"""
import json, os, re, sys
from collections import Counter, defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, f"{ROOT}/analysis")
import shell

DATA = os.environ.get("XHS_DATA", f"{ROOT}/data")
SHORT = ["fans50", "noold", "noreply", "nogender", "ontopic"]  # same order as shell.NAMES and the sig.* registry ids
BANDS = {"01": "0–1", "23": "2–3", "45": "4–5"}

# ---- definitions for the external checks (fixed before looking at the band split, except where noted in the md) ----
IMG_FLAT_MAX = .25    # own image must be photo-like: the most common colour bin covers < 25% of a 64x64 thumbnail.
                      # Text cards from the app's built-in text-to-image templates share a background and sit at 3-8 bits
                      # from each other (checked by eye), so without this filter "reuse" mostly means "used a text card".
IMG_DEFAULT_MIN = 5   # an avatar hash shared exactly by >= 5 accounts is a platform default icon (checked by eye)
IMG_HUB = 20          # an image near >= 20 other accounts is a generic picture, not reuse between a few accounts
IMG_MAX_DIST = 6      # phash bits. images.py uses 14 (re-crop + recompress on avatars), but across 28k images pairs at
                      # 11-14 bits were almost all different pictures by eye, 7-10 about half, <= 6 the same picture.
TPL_LEN, TPL_SHARED = 8, 2  # shared text: >= 2 clauses of >= 8 characters in common with one other account's note
BIO = re.compile(r"本人|小号|非中介|不是中介|真人")


def dc(A):
    """dating / control author rows that have a profile (sig not None)."""
    return ([x for x in A if x["group"] == "dating" and x["sig"] is not None],
            [x for x in A if x["group"] == "control" and x["sig"] is not None])


def band_of(x): return shell.band(sum(x["sig"]))


def share(xs, f):
    v = [bool(f(x)) for x in xs]
    return sum(v), len(v)


# ---------------------------------------------------------------- 1 single signals and leave-one-out
def sig_ratio(A, i):
    D, C = dc(A)
    (kd, nd), (kc, nc) = share(D, lambda x: x["sig"][i]), share(C, lambda x: x["sig"][i])
    return (kd / nd) / (kc / nc), kd, nd, kc, nc


def loo(A, i, cut=3):
    """Drop signal i, call 'high' >= cut of the remaining 4 (cut=3: at most one miss, like 4-5 of 5)."""
    D, C = dc(A)
    hi = lambda x: sum(s for j, s in enumerate(x["sig"]) if j != i) >= cut
    (kd, nd), (kc, nc) = share(D, hi), share(C, hi)
    return (kd / nd) / (kc / nc) if kc else float("inf"), kd, nd, kc, nc


def in45(A, i):
    """Among dating authors scoring 4-5, how many hit signal i."""
    D, _ = dc(A)
    return share([x for x in D if band_of(x) == "4–5"], lambda x: x["sig"][i])


# ---------------------------------------------------------------- 2 overlap
def phi(A, group="dating"):
    D, C = dc(A)
    M = np.array([x["sig"] for x in (D if group == "dating" else C)], float)
    return np.corrcoef(M.T)


# ---------------------------------------------------------------- 4 distribution
def dist(A, group, s):
    D, C = dc(A)
    return share(D if group == "dating" else C, lambda x: sum(x["sig"]) == s)


# ---------------------------------------------------------------- 3 external behaviour
def _flat(kind, fid, cache={}):
    k = (kind, fid)
    if k not in cache:
        from PIL import Image
        try:
            im = np.asarray(Image.open(f"{DATA}/img/{kind}/{fid}.webp").convert("RGB").resize((64, 64))) // 32
            q = (im[..., 0].astype(int) * 64 + im[..., 1] * 8 + im[..., 2]).ravel()
            cache[k] = np.bincount(q, minlength=512).max() / q.size
        except Exception:
            cache[k] = None
    return cache[k]


def image_reuse(xs, max_dist=IMG_MAX_DIST):
    """userId -> (has hashed image, reuses a photo-like image with another account). Own images = avatar + images of the
    sampled note. Pairwise phash distance (no chaining, unlike data/img_reuse.jsonl whose top group joins 5970 accounts
    through text cards)."""
    H = [json.loads(l) for l in open(f"{DATA}/img_hashes.jsonl") if l.strip()]
    H = [h for h in H if h.get("userId")]
    exact = defaultdict(set)
    for h in H:
        if h["kind"] == "avatar": exact[h["phash"]].add(h["userId"])
    default = {p for p, u in exact.items() if len(u) >= IMG_DEFAULT_MIN}
    v = np.array([int(h["phash"], 16) for h in H], dtype=np.uint64)
    kinds = np.array([h["kind"] for h in H])
    users = np.array([h["userId"] for h in H])
    own = defaultdict(list)
    for i, h in enumerate(H):
        own[("avatar", h["userId"]) if h["kind"] == "avatar" else ("note", h["id"].rsplit("_", 1)[0])].append(i)
    out = {}
    for x in xs:
        idx = own.get(("avatar", x["userId"]), []) + own.get(("note", x["noteId"]), [])
        hit = False
        for i in idx:
            if H[i]["kind"] == "avatar" and H[i]["phash"] in default: continue
            near = np.nonzero(np.bitwise_count(v[i] ^ v) <= max_dist)[0]
            near = near[~((kinds[near] == "avatar") & np.isin([H[k]["phash"] for k in near], list(default)))] if len(near) else near
            others = set(users[near]) - {x["userId"]}
            if not 1 <= len(others) < IMG_HUB: continue
            f = _flat(H[i]["kind"], H[i]["id"])
            if f is not None and f < IMG_FLAT_MAX:
                hit = True; break
        out[x["userId"]] = (bool(idx), hit)
    return out


def shared_text(xs, nf):
    """userId -> body shares >= TPL_SHARED clauses (>= TPL_LEN chars, templates.sentences) with one other account's note."""
    import templates
    owner, clause = defaultdict(set), {}
    for nid, r in nf.items():
        n = r["note"]; uid = (n.get("user") or {}).get("userId")
        ss = {s for s in templates.sentences((n.get("title") or "") + "\n" + (n.get("desc") or "")) if len(s) >= TPL_LEN}
        clause[nid] = ss
        for s in ss: owner[s].add(uid)
    out = {}
    for x in xs:
        c = Counter(u for s in clause.get(x["noteId"], ()) for u in owner[s] - {x["userId"]})
        out[x["userId"]] = any(k >= TPL_SHARED for k in c.values())
    return out


def lead_layers(xs, ns, CM, explicit):
    """userId -> set of comment layers (pinned / author / other) carrying an explicit lead entry on the sampled note."""
    by = {n["nid"]: n for n in ns}
    out = {}
    for x in xs:
        n = by.get(x["noteId"])
        out[x["userId"]] = {c["layer"] for c in (n["cs"] if n else []) if set(CM.lure_hits(c.get("text"))) & set(explicit)}
    return out


def behaviours(A, nf, ns, CM, explicit):
    """dating authors -> dict of booleans per behaviour. Cached by the caller."""
    D, _ = dc(A)
    img, tpl, lay = image_reuse(D), shared_text(D, nf), lead_layers(D, ns, CM, explicit)
    rows = []
    for x in D:
        u = x["userId"]
        r = dict(band=band_of(x), img_cov=img[u][0], img=img[u][1], tpl=tpl[u], own=bool(lay[u] - {"other"}),
                 third="other" in lay[u], bio=bool(BIO.search(x["bio"] or "")))
        r["any"] = r["img"] or r["tpl"] or r["own"]  # author-side evidence only: third-party entries are not about the author
        rows.append(r)
    return rows


def val_share(rows, key, b):
    xs = [r for r in rows if r["band"] == BANDS[b]]
    return sum(r[key] for r in xs), len(xs)


def risk_ratio(k1, n1, k0, n0):
    """ratio of two proportions with a Katz log CI."""
    r = (k1 / n1) / (k0 / n0)
    se = np.sqrt(1 / k1 - 1 / n1 + 1 / k0 - 1 / n0) if k1 and k0 else float("nan")
    return r, r * np.exp(-1.96 * se), r * np.exp(1.96 * se)


# ---------------------------------------------------------------- 5 failure modes
def other_notes(x, pr):
    o = [q for q in (pr.get(x["userId"]) or {}).get("notes") or [] if q.get("id") != x["noteId"]]
    import analyze
    return len(o), (sum(bool(analyze.TOPIC.search(q.get("title") or "")) for q in o) / len(o) if o else None)


REAL = {  # signs of an ordinary person, none used by the score
    "lurk": lambda x, pr: (x["first_post_gap_d"] or 0) > 365,   # registered > 1 year before the oldest visible note
    "varied": lambda x, pr: (lambda n, s: n >= 2 and s < .5)(*other_notes(x, pr)),  # >= 2 other notes, under half on two-sex topics
    "bio": lambda x, pr: bool(BIO.search(x["bio"] or "")),
}


def fail(A, pr, what, b="45"):
    D, _ = dc(A)
    xs = [x for x in D if band_of(x) == BANDS[b]]
    if what == "posted1": return share(xs, lambda x: x["posted"] == 1)
    if what == "anyreal": return share(xs, lambda x: any(f(x, pr) for f in REAL.values()))
    return share(xs, lambda x: REAL[what](x, pr))


def posted1_reach45(A):
    D, _ = dc(A)
    return share([x for x in D if x["posted"] == 1], lambda x: band_of(x) == "4–5")


# ---------------------------------------------------------------- report
def main():
    import importlib.util
    spec = importlib.util.spec_from_file_location("registry", f"{ROOT}/report/numbers.py")
    R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
    from style import plt, MM, save, RED, RED_L, RED_M, MID, INK, DARK
    OUT = f"{ROOT}/analysis/out"; os.makedirs(OUT, exist_ok=True)
    A, nf, pr = R.authors(), R.notes_first(), R.profiles_last()
    ns, CM = R.cm_notes()
    D, C = dc(A)
    pc = lambda k, n: f"{k}/{n} = {k / n:.1%}" if n else "-"
    md = ["# 引流号评分自检（analysis/score_check.py 生成）\n",
          f"按作者计（每位作者取第一次抓到的那篇）。相亲组 {len(D)} 人，对照组 {len(C)} 人（有主页数据）。评分定义见 analysis/shell.py v0.3。\n"]

    md.append("## 1 单项信号的区分力\n")
    md.append("| 信号 | 相亲 | 对照 | 比值 | 4–5 分相亲作者中命中 |\n|---|---|---|---|---|")
    for i, nm in enumerate(shell.NAMES):
        r, kd, nd, kc, nc = sig_ratio(A, i); k45, n45 = in45(A, i)
        md.append(f"| {nm} | {pc(kd, nd)} | {pc(kc, nc)} | {r:.2f} | {pc(k45, n45)} |")
    md.append("\n去掉一项后，剩下 4 项里命中 ≥3 项（最多漏一项，和 5 项里 4–5 分同一个意思）的比例：\n")
    md.append("| 去掉 | 相亲 | 对照 | 比值 |\n|---|---|---|---|")
    full = (sum(sum(x["sig"]) >= 4 for x in D) / len(D)) / (sum(sum(x["sig"]) >= 4 for x in C) / len(C))
    md.append(f"| （不去，5 项里 ≥4） | | | {full:.2f} |")
    for i, nm in enumerate(shell.NAMES):
        r, kd, nd, kc, nc = loo(A, i)
        md.append(f"| {nm} | {pc(kd, nd)} | {pc(kc, nc)} | {r:.2f} |")
    r4 = loo(A, 4, cut=4)
    md.append(f"\n去掉“其他笔记八成以上是两性题材”后要求剩下 4 项全中：相亲 {pc(r4[1], r4[2])}，对照 {pc(r4[3], r4[4])}，比值 {r4[0]:.2f}。"
              f"4–5 分作者里 {r4[1]}/{sum(band_of(x) == '4–5' for x in D)} 是前四项全中。\n")

    md.append("## 2 信号之间的重叠（phi 系数，−1 到 1，0 表示无关）\n")
    for g in ("dating", "control"):
        P = phi(A, g)
        md.append(f"**{'相亲' if g == 'dating' else '对照'}组**\n")
        md.append("| | " + " | ".join(SHORT) + " |\n|---" + "|---" * 5 + "|")
        for i in range(5): md.append(f"| {SHORT[i]} | " + " | ".join(f"{P[i, j]:.2f}" for j in range(5)) + " |")
        md.append("")

    md.append("## 3 外部行为验证（只在相亲组内，按评分档）\n")
    md.append(f"定义：图片复用 = 头像或本帖图片与另一账号的图片 phash 相差 ≤{IMG_MAX_DIST} 位（images.py 用 14 位，但 11–14 位的图对目测几乎都是不同的图），且本图像照片"
              f"（最常见颜色占缩略图 <{IMG_FLAT_MAX:.0%}），排除被 ≥{IMG_DEFAULT_MIN} 个账号完全共用的默认头像和与 ≥{IMG_HUB} 个账号相近的通用图。"
              f"共用文案 = 本帖与另一账号的某篇笔记有 ≥{TPL_SHARED} 个 ≥{TPL_LEN} 字的相同分句。导流入口 = 首屏显性入口（群口令、拆字暗号、进群邀约），"
              "按发的人分作者本人（置顶或作者回复）和其他账号。简介自称 = 简介含“本人/小号/非中介/不是中介/真人”。\n")
    rows = behaviours(A, nf, ns, CM, R.EXPLICIT)
    keys = [("img", "图片与他号复用"), ("tpl", "与他号共用文案"), ("own", "作者本人发导流入口"), ("third", "他人在评论发导流入口"),
            ("bio", "简介自称本人等"), ("any", "任一作者侧证据")]
    md.append("| 行为 | 0–1 分 | 2–3 分 | 4–5 分 |\n|---|---|---|---|")
    for k, nm in keys:
        md.append(f"| {nm} | " + " | ".join(pc(*val_share(rows, k, b)) for b in BANDS) + " |")
    k1, n1 = val_share(rows, "any", "45"); k0, n0 = val_share(rows, "any", "01")
    rr = risk_ratio(k1, n1, k0, n0)
    md.append(f"\n任一作者侧证据（图片复用、共用文案、本人发入口，任一即算），4–5 分 ÷ 0–1 分 = {rr[0]:.2f}（95% CI {rr[1]:.2f}–{rr[2]:.2f}）。")
    md.append(f"图片覆盖：{pc(sum(r['img_cov'] for r in rows), len(rows))} 的相亲作者至少有一张图算了 hash。\n")
    md.append("敏感性（不进注册表）：\n")
    for d in (4, 8, 10):
        im = image_reuse(D, d)
        md.append(f"- 图片阈值 {d} 位：" + "，".join(f"{BANDS[b]} 分 " + pc(sum(im[x['userId']][1] for x in D if band_of(x) == BANDS[b]), sum(band_of(x) == BANDS[b] for x in D)) for b in BANDS))
    import templates
    owner, clause = defaultdict(set), {}
    for nid, r in nf.items():
        n = r["note"]; uid = (n.get("user") or {}).get("userId")
        clause[nid] = set(templates.sentences((n.get("title") or "") + "\n" + (n.get("desc") or "")))
        for s in clause[nid]: owner[s].add(uid)
    for L in (6, 8, 10, 12):
        for k in (1, 2):
            hit = lambda x: any(len(s) >= L and len(owner[s] - {x["userId"]}) >= k for s in clause.get(x["noteId"], ()))
            md.append(f"- 文案，单个 ≥{L} 字分句与 ≥{k} 个他号共用：" + "，".join(
                f"{BANDS[b]} 分 " + pc(*share([x for x in D if band_of(x) == BANDS[b]], hit)) for b in BANDS))
    md.append("")

    md.append("## 4 完整 0–5 分分布\n")
    md.append("| 分 | 相亲 | 对照 |\n|---|---|---|")
    for s in range(6): md.append(f"| {s} | {pc(*dist(A, 'dating', s))} | {pc(*dist(A, 'control', s))} |")
    md.append("")

    md.append("## 5 会误伤谁（相亲组 4–5 分作者）\n")
    for w, nm in (("posted1", "主页只有这一篇"), ("lurk", "注册一年以上才发第一篇（先刷后发）"), ("varied", "另有 ≥2 篇笔记且不到一半是两性题材"),
                  ("bio", "简介自称本人/小号/非中介"), ("anyreal", "以上三种真人迹象任一")):
        md.append(f"- {nm}：{pc(*fail(A, pr, w))}（0–1 分作者：{pc(*fail(A, pr, w, '01'))}）")
    md.append(f"- 主页只有一篇的相亲作者里，落进 4–5 分的：{pc(*posted1_reach45(A))}。只有一篇时“其他笔记两性题材”不可能命中，最高 4 分。\n")
    open(f"{OUT}/score_check.md", "w").write("\n".join(md) + "\n")

    # ---- figures: distribution, and behaviour by band (report/STYLE.md: plain bars, direct labels, control grey)
    NUMF = dict(fontfamily=["Avenir Next", "Hiragino Sans GB"])
    fig = plt.figure(figsize=(166 * MM, 52 * MM)); ax = fig.add_axes([.06, .16, .92, .76])
    x = np.arange(6); w = .38
    dv = [dist(A, "dating", s)[0] / len(D) for s in range(6)]; cv = [dist(A, "control", s)[0] / len(C) for s in range(6)]
    ax.bar(x - w / 2, dv, w, color=RED); ax.bar(x + w / 2, cv, w, color=MID)
    for i in range(6):
        ax.text(i - w / 2, dv[i] + .008, f"{dv[i]:.0%}" if dv[i] >= .01 else f"{dv[i]:.1%}", ha="center", fontsize=7.5, color=RED, **NUMF)
        ax.text(i + w / 2, cv[i] + .008, f"{cv[i]:.0%}" if cv[i] >= .01 else f"{cv[i]:.1%}", ha="center", fontsize=7.5, color=DARK, **NUMF)
    ax.set_xticks(x, [f"{s} 分" for s in range(6)]); ax.set_yticks([]); ax.grid(False)
    ax.axvspan(3.5, 5.5, color="#FDF1F1", zorder=-1)
    ax.text(.98, .92, "■ 相亲组作者", color=RED, fontsize=8, ha="right", transform=ax.transAxes)
    ax.text(.98, .80, "■ 对照组作者", color=DARK, fontsize=8, ha="right", transform=ax.transAxes)
    ax.text(4.5, max(dv) * .62, "4–5 分档", color=RED, fontsize=8, ha="center")
    save(fig, f"{OUT}/fig_sc_dist")

    fig = plt.figure(figsize=(166 * MM, 64 * MM)); ax = fig.add_axes([.2, .04, .78, .92])
    shades = {"01": RED_L, "23": RED_M, "45": RED}
    y = np.arange(len(keys)); h = .26
    for j, b in enumerate(BANDS):
        vals = [val_share(rows, k, b) for k, _ in keys]
        p = [k / n for k, n in vals]
        from statsmodels.stats.proportion import proportion_confint
        ci = [proportion_confint(k, n, method="wilson") for k, n in vals]
        yy = y + (j - 1) * h
        ax.barh(yy, p, h * .9, color=shades[b])
        ax.hlines(yy, [c[0] for c in ci], [c[1] for c in ci], color=INK, lw=.5)
        for i, v in enumerate(p): ax.text(ci[i][1] + .004, yy[i], f"{v:.1%}", va="center", fontsize=7, color=INK, **NUMF)
    ax.set_yticks(y, [nm for _, nm in keys]); ax.invert_yaxis(); ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False)
    for j, b in enumerate(BANDS):
        ax.text(.80, .30 - j * .07, f"■ 相亲组 {BANDS[b]} 分作者", color=shades[b], fontsize=7.5, transform=ax.transAxes)
    ax.set_xlim(0, .2)
    save(fig, f"{OUT}/fig_sc_valid")
    print("wrote analysis/out/score_check.md, fig_sc_dist, fig_sc_valid")


if __name__ == "__main__":
    main()
