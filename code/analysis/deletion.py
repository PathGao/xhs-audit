"""Did notes disappear between the first crawl and the profile rechecks?
Usage: .venv/bin/python -I analysis/deletion.py   (run analyze.py first: reads data/features.jsonl)
Writes analysis/out/deletion.md and fig_del_young.svg/.png.
Only rechecks with at <= RECHECK_CUTOFF are used: the crawl loop keeps appending, so a fixed cutoff keeps the numbers stable
(report/numbers.py imports the same constant). Rechecks finish 2026-11-29; all deletion numbers are preliminary.
Rule (CRITERIA): a note is gone only if the recheck profile still lists a note that was older than it in the
first profile snapshot. Otherwise a note missing from the ~60-note window may just have been pushed out.
Gone = author-deleted or platform-removed; the profile cannot tell which.
"""
import json, os, sys
from collections import Counter, defaultdict
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shell
from analyze import ts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, OUT = f"{ROOT}/data", f"{ROOT}/analysis/out"
RECHECK_CUTOFF = 1795771800000  # 2026-11-27 17:30 CST (ms): rechecks stopped here for good (user decision), so this is final
CUTOFF_TXT = "2026-11-27 17:30（北京时间，复查到此停止）"
GROUPS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "control"]
ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富", "control": "对照"}


def rows(name):
    return [json.loads(l) for l in open(f"{DATA}/{name}") if l.strip()]


def status(nid, first_ids, rec):
    """alive / gone / unknown / not_listed (never on the first snapshot, so nothing to compare against)."""
    if nid not in first_ids: return "not_listed"
    now = (rec.get("profile") or {}).get("noteIds") or []
    if nid in now: return "alive"
    older = {i for i in first_ids if ts(i) < ts(nid)}
    return "gone" if older & set(now) else "unknown"


def table(title, key, items, order):
    out = [f"\n## {title}\n", "| 分组 | 可判定 | 不见了 | 比例 | 95% 区间 | 复查时帖龄中位数（天） |", "|---|---|---|---|---|---|"]
    by = defaultdict(list)
    for x in items: by[key(x)].append(x)
    for k in order:
        xs = [x for x in by.get(k, []) if x["st"] in ("alive", "gone")]
        g = sum(x["st"] == "gone" for x in xs)
        if not xs: continue
        lo, hi = proportion_confint(g, len(xs), method="wilson")
        age = sorted(x["age"] for x in xs)[len(xs) // 2]
        out.append(f"| {ZH.get(k, k)} | {len(xs)} | {g} | {g/len(xs)*100:.1f}% | {lo*100:.1f}–{hi*100:.1f}% | {age:.0f} |")
    return out


def load_items(cutoff=RECHECK_CUTOFF):
    """(latest recheck per note, items). Latest = newest error-free recheck with a profile, at <= cutoff."""
    feats = {f["noteId"]: f for f in rows("features.jsonl")}
    profiles = {}
    for p in rows("profiles.jsonl"): profiles.setdefault(p["userId"], p)
    latest = {}
    for r in rows("rechecks.jsonl"):
        if r.get("error") or not r.get("profile") or r["at"] > cutoff: continue
        if r["at"] >= latest.get(r["noteId"], {}).get("at", 0): latest[r["noteId"]] = r
    items = []
    for nid, rec in latest.items():
        f, p = feats.get(nid), profiles.get(rec["userId"])
        if not f or not p: continue
        first = {n["id"] for n in p.get("notes") or [] if n.get("id")}
        sc = shell.score(f, p)
        items.append({"group": f["group"], "arm": rec["arm"], "band": shell.band(sc), "st": status(nid, first, rec),
                      "age": (rec["at"] / 1000 - ts(nid)) / 86400})
    return latest, items


def gone_rate(xs):
    """(gone, decidable, Wilson lo, hi) over alive+gone only."""
    d = [x for x in xs if x["st"] in ("alive", "gone")]
    g = sum(x["st"] == "gone" for x in d)
    lo, hi = proportion_confint(g, len(d), method="wilson") if d else (float("nan"),) * 2
    return g, len(d), lo, hi


def fig_young(young):
    """Share gone among notes rechecked at <=14 days old, per keyword group, Wilson CI; control grey (style.py)."""
    from style import plt, GC, INK, DARK, MM, save
    order = [g for g in GROUPS if any(x["group"] == g for x in young)]
    vals = {g: gone_rate([x for x in young if x["group"] == g]) for g in order}
    fig = plt.figure(figsize=(166 * MM, 58 * MM)); ax = fig.add_axes([.22, .1, .72, .86])
    num = dict(fontfamily=["Avenir Next", "Hiragino Sans GB"])
    for i, g in enumerate(order):
        k, n, lo, hi = vals[g]
        ax.barh(i, k / n, .62, color=GC[g])
        ax.hlines(i, lo, hi, color=INK, lw=.6)
        ax.text(hi + .006, i, f"{k / n:.1%}", va="center", fontsize=8, color=INK, **num)
    ax.set_yticks(range(len(order)), [f"{ZH[g]}（{vals[g][1]} 篇）" for g in order]); ax.invert_yaxis()
    ax.set_xlim(0, max(v[3] for v in vals.values()) * 1.18); ax.grid(False); ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("复查时已不见的比例（发帖 ≤14 天的笔记，横线为 95% 区间）", color=DARK, fontsize=7.5)
    save(fig, f"{OUT}/fig_del_young")


if __name__ == "__main__":
    assert status("a", {"a"}, {"profile": {"noteIds": ["a"]}}) == "alive"
    assert status("b", {"a"}, {"profile": {"noteIds": ["a"]}}) == "not_listed"
    old, new = "60000000" + "0" * 16, "6a000000" + "0" * 16
    assert status(new, {old, new}, {"profile": {"noteIds": [old]}}) == "gone"
    assert status(old, {old, new}, {"profile": {"noteIds": [new]}}) == "unknown"  # only a newer note left

    latest, items = load_items()
    fig_young([x for x in items if x["age"] <= 14])

    md = ["# 删帖初步分析（analysis/deletion.py 生成）\n",
          f"复查数据截至 {CUTOFF_TXT}；复查 2026-11-29 才结束，以下均为初步结果。\n",
          f"复查过的笔记 {len(latest)} 篇，能对上特征和首次主页快照的 {len(items)} 篇。\n",
          "状态：" + "，".join(f"{k} {v}" for k, v in Counter(x["st"] for x in items).most_common()) + "。",
          "alive = 还在主页；gone = 不见了，但比它更早的帖子还在；unknown = 不见了，但主页窗口已经看不到它那个时间段；"
          "not_listed = 第一次看主页时它就不在主页上，没法比。比例只用 alive + gone 算。"]
    md += table("按关键词分组", lambda x: x["group"], items, GROUPS)
    md += table("按引流号评分（v0.3）", lambda x: x["band"], items, ["0–1", "2–3", "4–5"])
    young = [x for x in items if x["age"] <= 14]
    md.append("\n帖龄会改变结果：刚发的帖子最容易被删，而各组帖龄差很多。下面两张表只看复查时发帖不超过 14 天的笔记。")
    md += table("按关键词分组（帖龄 ≤14 天）", lambda x: x["group"], young, GROUPS)
    md += table("按引流号评分（帖龄 ≤14 天）", lambda x: x["band"], young, ["0–1", "2–3", "4–5"])
    md += table("按复查抽样臂", lambda x: x["arm"], items, ["focus", "control", "fresh"])
    nl = Counter(x["group"] for x in items if x["st"] == "not_listed")
    tot = Counter(x["group"] for x in items)
    md.append("\n## 第一次看主页时就不在主页上的比例\n")
    md += [f"- {ZH[g]}：{nl[g]}/{tot[g]}（{nl[g]/tot[g]*100:.1f}%）" for g in GROUPS if tot[g]]
    os.makedirs(OUT, exist_ok=True)
    open(f"{OUT}/deletion.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
