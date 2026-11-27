"""评论区统计（K1 作者零回复、K2 置顶套话、K4/N6/N8 导流口令、K5 评/赞比、评论时间与评论者复现）。
只读 data/notes.jsonl、cards.jsonl、profiles.jsonl。输出 analysis/out/comments.md 和 fig_comments_*.svg/.png。
评论只有首屏（约 10 条一级评论+楼中楼），所有计数都是下限。
Usage: .venv/bin/python -I analysis/comments.py
"""
import json, os, re, sys
from collections import Counter, defaultdict

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
DATA = os.environ.get("XHS_DATA", f"{ROOT}/data")
OUT = f"{ROOT}/analysis/out"
GN = {"dating": "相亲组", "conflict": "对立组", "threshold": "门槛组", "buddy": "搭子组", "relation": "纯感情组", "wealth": "炫富组",
      "consume": "消费组", "control": "对照组"}  # same groups as accounts.py; consume (246 notes) shown in tables, not tested
MAIN = ["dating", "conflict", "control"]
FOCUS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth"]  # every keyword group tested against control
RNG = np.random.default_rng(0)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import plt, matplotlib, GC, ZH, TEAL, TEAL1, TEAL2, MID, DARK, LINE, MM, save
import analyze  # 复用 features()：粉丝、主页帖数、跨度、注册→首帖、性别、两性题材占比
B = 4000


def rows(name):
    return [json.loads(l) for l in open(f"{DATA}/{name}") if l.strip()]


def num(s):
    s = str(s or "0").replace("+", "")
    return int(float(s.replace("万", "")) * 10000) if "万" in s else int(re.sub(r"\D", "", s) or 0)


def load():
    cards = {}
    for c in rows("cards.jsonl"): cards.setdefault(c["noteId"], c)
    notes, seen = [], set()
    for r in rows("notes.jsonl"):
        if r.get("error") or not r.get("note") or r["noteId"] in seen: continue
        seen.add(r["noteId"])
        n = r["note"]; it = n.get("interact") or {}
        cs = []
        for c in r.get("comments") or []:
            for x in [c] + (c.get("subs") or []):
                tags = x.get("tags") or []
                layer = "pinned" if "user_top" in tags else "author" if "is_author" in tags else "other"
                cs.append(dict(x, layer=layer))
        notes.append({"nid": r["noteId"], "uid": (n.get("user") or {}).get("userId", ""), "group": cards.get(r["noteId"], {}).get("group", "?"),
                      "likes": num(it.get("likedCount")), "ncom": num(it.get("commentCount")), "t": (n.get("time") or 0) / 1000,
                      "fetched": r["fetchedAt"] / 1000, "cs": cs, "raw": r})
    return notes


# ---------- 脱敏 ----------
PSEUDO = {}


def pid(uid):
    if uid not in PSEUDO: PSEUDO[uid] = f"A{len(PSEUDO) + 1:03d}"
    return PSEUDO[uid]


NICKS = set()
ALLTEXT = []  # 全部评论文本，用来排除“小红书”这类被人拿来当昵称的常用词
_DF = {}


def rare_nick(nk):
    if nk not in _DF: _DF[nk] = sum(nk in t for t in ALLTEXT)
    return _DF[nk] <= 3


def mask(t):
    t = re.sub(r"@\S+", "@[某用户]", t or "")
    t = re.sub(r"小红\w{0,10}薯\w*|小红薯\w+", "小红薯XXXX", t)
    t = re.sub(r"(?i)((?<![a-z])(?:v|vx|wx|微信号?)\s*[:：]?\s*)[a-z0-9_-]{4,}", r"\1[ID]", t)
    t = re.sub(r"\d{7,}", "[号码]", t)
    t = re.sub(r"\b[A-Z]{2}\s?\d{4}\b", "XX####", t)
    for nk in NICKS:
        if nk in t and rare_nick(nk): t = t.replace(nk, "[昵称]")
    t = t.replace("\n", " ").replace("|", "／")
    return t if len(t) <= 80 else t[:80] + "…"


# ---------- 统计工具 ----------
TESTS = []  # 全局登记，最后统一 BH


def test(name, eff, lo, hi, p, n1, n2, note=""):
    d = {"name": name, "eff": eff, "lo": lo, "hi": hi, "p": p, "n1": n1, "n2": n2, "note": note}
    TESTS.append(d)
    return d


def prop(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return k / n if n else np.nan, lo, hi


def prop_test(name, k1, n1, k2, n2):
    """比例差（Newcombe CI）+ Fisher 精确检验；eff 用百分点。"""
    if not n1 or not n2: return None
    lo, hi = confint_proportions_2indep(k1, n1, k2, n2, method="newcomb", compare="diff")
    p = stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
    rr = (k1 / n1) / (k2 / n2) if k2 else float("inf")
    return test(name, (k1 / n1 - k2 / n2) * 100, lo * 100, hi * 100, p, f"{k1}/{n1}", f"{k2}/{n2}", f"比值 {rr:.2f}" if np.isfinite(rr) else "对照为 0")


def boot(x, f=np.median):
    x = np.asarray(x, float)
    if len(x) < 2: return f(x) if len(x) else np.nan, np.nan, np.nan
    bs = f(x[RNG.integers(0, len(x), (B, len(x)))], axis=1)
    return f(x), *np.percentile(bs, [2.5, 97.5])


def boot_test(name, x, y, f=np.median, scale=1.0, unit=""):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or len(y) < 2: return None
    d = f(x[RNG.integers(0, len(x), (B, len(x)))], axis=1) - f(y[RNG.integers(0, len(y), (B, len(y)))], axis=1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = stats.mannwhitneyu(x, y).pvalue
    return test(name, (f(x) - f(y)) * scale, lo * scale, hi * scale, p, str(len(x)), str(len(y)), unit)


def table(ts):
    """延迟渲染：BH 要等所有检验登记完。"""
    ts = [t for t in ts if t]
    def render():
        out = ["| 比较 | 样本 1 | 样本 2 | 效应 | 95% CI | p | BH q | 备注 |", "|---|---|---|---|---|---|---|---|"]
        for t in ts:
            out.append(f"| {t['name']} | {t['n1']} | {t['n2']} | {t['eff']:+.3g} | [{t['lo']:+.3g}, {t['hi']:+.3g}] | {t['p']:.3g} | {t['q']:.3g} | {t['note']} |")
        return "\n".join(out) + "\n"
    return render


sys.path.insert(0, f"{ROOT}/analysis")
import shell  # 引流号评分统一定义（5 项 0–5 分，分档 0–1/2–3/4–5）


def bucket(s):
    b = shell.band(s)
    return None if b is None else f"{b} 分"


def interp(num, why, alt, level):
    """每条发现的解读，固定顺序：数字 → 人为什么这样做 → 别的解释 → 证据层级。"""
    return f"\n**解读**\n\n- 数字：{num}\n- 人为什么会这样做：{why}\n- 还有什么别的解释：{alt}\n- 证据层级：{level}\n\n"


def pct(k, n):
    v, lo, hi = prop(k, n)
    return f"{k}/{n} = {v:.1%} [{lo:.1%}, {hi:.1%}]" if n else "-"


# ---------- K2 置顶套话：句式族 ----------
# 模糊匹配：只抓句式骨架，允许中间插字。
FAMILIES = {
    "P1 帖子在=没找到，找到会删": r"(帖子?|贴子?)\S{0,3}(还在|在|没删|不删)\S{0,6}(没|未|还没|一直在)\S{0,4}(找到|遇到|脱单|寻找)|没删帖?\S{0,4}(就是|=|就)\S{0,4}(没|还在|一直)|(找到|遇到|脱单|谈上|谈了|有了?对象|有了?男朋友|有了?女朋友)\S{0,10}(会|就|即)\S{0,2}删|删帖|删贴",
    "P2 本人真实/真实情况": r"本人真实|真实情况|是本人|本人[！!，,\s]*(不是|真实|真诚|可视频)|纯真人|真人(本人|认证|可视频)|(不是|非)照骗",
    "P3 理性讨论": r"理性(讨论|交流|看待|评论|发言)|友善(讨论|交流)|文明(讨论|用语|发言)|嘴下留德|用词\S{0,4}文明",
    "P4 没有信息/资料不回复": r"(没有|没|不带|无|只打招呼)\S{0,6}(自我介绍|介绍|信息|资料|照片)\S{0,12}(不回|不看|不予|没办法回|不一定(会)?回|不太会回)|(信息|资料)\S{0,3}(太少|不全)\S{0,8}(不回|无法)|无关(话题)?不回",
    "P5 主动一点": r"主动(一点|一些|点|些|扩圈|出击|联系)|希望\S{0,6}主动",
    "P6 非中介/中介勿扰": r"(非|不是|不为)中介|中介\S{0,2}(勿扰|勿进|别|不要|退散)|机构勿扰|拒绝中介",
}
# 数据里冒出来的另外几族（看置顶全文后补）：放在报告的新套话族里与聚类结果并列。
EXTRA = {
    "X1 私信请带自我介绍": r"(私信|私聊|私戳|打招呼|sx|✉️|联系我)\S{0,12}(带|附|发|写)\S{0,6}(自我介绍|介绍|个人信息|照片|基本信息|条件)",
    "X2 评论区不一一回复": r"评论(区)?\S{0,6}(不一一回|就不回|不回复|不看)|不一一回复",
    "X3 防骗提醒": r"骗子|被骗|杀猪盘|注意甄别|自行甄别|擦亮眼睛|小心被骗|养鱼",
    "X4 帖子留给别人": r"(帖子?|贴)\S{0,4}留(给|着)",
}


# ---------- K4/N6/N8 导流 ----------
LURE = {
    "L1 群聊口令": (r"[A-Z]{2}\s?\d{4}\s*:/#|【[^】]{0,16}(复制|口令)[^】]{0,16}】|等你归来", "显性"),
    "L3 拆字变形（丝 安排分配✔️象）": (r"丝\s*安排|安排分配|✔️\s*象", "显性"),
    "L4 群名/进群邀约（无口令）": (r"(单身|脱单|脫單|交友|相亲|恋爱|硕博|博士|留子|告别单身|拒绝單身|浪漫中转站)[^，。\n]{0,10}((?<![人一])群|俱乐部|联盟|互助会|集结营|交友站|社交圈\d|中转站)|进群|加群|拉你进|单身(的)?可进", "显性"),
    # 下面两族多是求偶者留自己的联系方式（N4：相亲正常行为），不计入显性导流合计
    "L2 微信号/手机号": (r"(?i)((?<![a-z])(v|vx|wx|v信|微信号?|威信|薇信)\s*[:：]\s*[a-z0-9_-]{5,})|(加|➕|\+)\s*v\s*[a-z0-9_-]{5,}|微信号\s*[:：]?\s*\d{6,}|1[3-9]\d{9}", "个人"),
    "L5 联系方式暗示（无 ID）": (r"(?i)绿泡泡|加\s*v(?![a-z])|➕\s*v(?![a-z])|\+\s*v(?![a-z])|私我拉你|私我进|🛰", "隐性"),
}


def lure_hits(text):
    text = text or ""
    hs = [k for k, (p, _) in LURE.items() if re.search(p, text)]
    drop = set()
    if "L1 群聊口令" in hs: drop.add("L4 群名/进群邀约（无口令）")
    if "L2 微信号/手机号" in hs: drop.add("L5 联系方式暗示（无 ID）")
    if "骗" in text: drop.add("L4 群名/进群邀约（无口令）")  # 提醒别人加群会被骗的评论是防骗提醒（公开版不引原文）
    return [h for h in hs if h not in drop]


def clauses(t):
    for s in re.split(r"[。！？!?\n～~；;…，,、\s]+", t or ""):
        s = re.sub(r"\[[^\]]{1,8}\]|[^\w一-鿿]|_|\d", "", s)
        if len(s) >= 4: yield s


def bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


# ---------- 图（report/STYLE.md V9：图里不放标题，对照组中灰，系列名直接标在图上）----------
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
NUM = dict(fontfamily=["Avenir Next", "Hiragino Sans GB"])  # 数值标签用 Avenir，夹带的中文回退到冬青


def grid_y(ax): ax.grid(False); ax.grid(axis="y")  # 折线/点图：只留横网格


def bare_x(ax): ax.set_xticks([]); ax.grid(False); ax.spines["bottom"].set_visible(False)  # 横条图：条末已标数，去刻度


def fig_k1(k1, tiers):
    """K1：帖子越火，首屏零回复越少；三组都一样。"""
    fig, ax = plt.subplots(figsize=(166 * MM, 40 * MM), layout="constrained")
    for i, g in enumerate(MAIN):
        (lo_v, *_), (hi_v, *_) = (prop(*k1[(tn, g)]) for tn, _ in tiers[:2])
        ax.plot([hi_v, lo_v], [i, i], color=LINE, lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter(lo_v, i, s=26, color="white", edgecolor=GC[g], linewidth=1.2, zorder=3)
        ax.scatter(hi_v, i, s=34, color=GC[g], edgecolor="white", linewidth=1, zorder=3)
        ax.text(lo_v + .015, i, f"{lo_v:.0%}", va="center", fontsize=7.5, color=MID, **NUM)
        ax.text(hi_v - .015, i, f"{hi_v:.0%}", va="center", ha="right", fontsize=8, color=GC[g], fontweight="bold", **NUM)
        if i == 0:
            ax.annotate("赞<100", (lo_v, i), xytext=(-2, 8), textcoords="offset points", ha="left", fontsize=7.5, color=DARK)
            ax.annotate("赞≥100", (hi_v, i), xytext=(2, 8), textcoords="offset points", ha="right", fontsize=7.5, color=DARK)
    ax.set_yticks(range(3), [f"{ZH[g]}（n={k1[(tiers[1][0], g)][1]}／{k1[(tiers[0][0], g)][1]}）" for g in MAIN]); ax.set_ylim(2.5, -.8)
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(PCT); grid_y(ax)
    ax.set_xlabel("首屏看不到作者回复的帖子占比（上限）；n = 赞≥100／赞<100 的帖子数")
    save(fig, f"{OUT}/fig_comments_k1")


def fig_k2(fam_hits, by):
    """K2：置顶套话族在相亲帖里也只是个位数，对照组为 0。"""
    rate = {f: {g: sum(n["nid"] in {m["nid"] for m, _ in h} for n in by[g]) / len(by[g]) for g in MAIN} for f, h in fam_hits.items()}
    fams = sorted(rate, key=lambda f: -rate[f]["dating"])
    fig, ax = plt.subplots(figsize=(166 * MM, 78 * MM), layout="constrained")
    y = np.arange(len(fams))
    for g, dy in (("dating", -.19), ("conflict", .19)):
        v = [rate[f][g] for f in fams]
        ax.barh(y + dy, v, .36, color=GC[g])
        named = False
        for yy, vv in zip(y, v):
            if not vv: continue
            ax.annotate(f"{vv:.1%}", (vv, yy + dy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=GC[g], **NUM)
            if not named:
                ax.annotate(f"{ZH[g]}（n={len(by[g])}）", (vv, yy + dy), xytext=(30, 0), textcoords="offset points", va="center", fontsize=7.5,
                            color=GC[g], fontweight="bold")
            named = True
    ax.set_xlim(0, max(max(r.values()) for r in rate.values()) * 1.5)
    ax.text(1, .5, f"对照组（n={len(by['control'])}）\n各族均为 0", transform=ax.transAxes, ha="right", va="center", fontsize=7.5, color=MID)
    ax.set_yticks(y, fams); ax.invert_yaxis(); bare_x(ax)
    ax.set_xlabel("置顶命中该句式族的帖子占该组帖子的比例（下限）")
    save(fig, f"{OUT}/fig_comments_k2")


def hbar(ax, labels, vals, texts, colors):
    y = np.arange(len(vals))
    ax.barh(y, vals, .62, color=colors)
    for yy, v, t in zip(y, vals, texts): ax.annotate(t, (v, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.5, color=DARK, **NUM)
    ax.set_yticks(y, labels); ax.invert_yaxis(); bare_x(ax)


def fig_k4_kinds(lh):
    """K4：显性导流的三种形态，各自命中多少帖、多少账号。"""
    kinds = [("群聊口令", "L1 群聊口令"), ("群名/进群邀约", "L4 群名/进群邀约（无口令）"), ("拆字暗号", "L3 拆字变形（丝 安排分配✔️象）")]
    dl = {k: [(n, c) for n, c in lh[k] if n["group"] == "dating"] for _, k in kinds}  # 只算相亲组帖子
    nn = [(len({n["nid"] for n, _ in dl[k]}), len({c.get("uid") or n["uid"] for n, c in dl[k]})) for _, k in kinds]
    fig, ax = plt.subplots(figsize=(80 * MM, 34 * MM), layout="constrained")  # 半栏印刷尺寸
    hbar(ax, [l for l, _ in kinds], [p for p, _ in nn], [f"{p} 帖 · {u} 个账号" for p, u in nn], TEAL)
    ax.set_xlim(0, max(p for p, _ in nn) * 1.75)
    ax.set_xlabel("相亲组首屏出现该形态的帖子数（下限）")
    save(fig, f"{OUT}/fig_comments_k4_kinds")


def fig_k4_ip(lh):
    """K4：拆字暗号评论的 IP 属地集中在广东。"""
    ipc = Counter(c.get("ip") or "未显示" for _, c in lh["L3 拆字变形（丝 安排分配✔️象）"]).most_common()
    fig, ax = plt.subplots(figsize=(80 * MM, 34 * MM), layout="constrained")  # 半栏印刷尺寸
    hbar(ax, [a for a, _ in ipc], [k for _, k in ipc], [str(k) for _, k in ipc], [MID if a == "未显示" else TEAL for a, _ in ipc])
    ax.set_xlim(0, ipc[0][1] * 1.15); ax.set_xlabel(f"拆字暗号评论条数（共 {sum(k for _, k in ipc)} 条）")
    save(fig, f"{OUT}/fig_comments_k4_ip")


def fig_k5(rat):
    """K5：相亲组内，作者引流号评分越高，首屏越少看到作者回话。"""
    bs = ("0–1 分", "2–3 分", "4–5 分")
    x = np.arange(3)
    vals = [prop(*rat[("dating", b, "rep")]) for b in bs]
    v = [m[0] for m in vals]
    fig, ax = plt.subplots(figsize=(166 * MM, 50 * MM), layout="constrained")
    ax.plot(x, v, color=TEAL, lw=1.8, zorder=2)
    ax.vlines(x, [m[1] for m in vals], [m[2] for m in vals], color=TEAL, lw=.7, alpha=.6)
    ax.scatter(x, v, s=30, color=TEAL, edgecolor="white", linewidth=1, zorder=3)
    for xx, vv in zip(x, v):
        ax.annotate(f"{vv:.0%}", (xx, vv), xytext=(0, 9), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEAL, fontweight="bold", **NUM)
    ax.set_xticks(x, [f"{b}\nn={rat[('dating', b, 'rep')][1]}" for b in bs])
    ax.set_xlim(-.4, 2.4); grid_y(ax); ax.set_ylim(0, max(m[2] for m in vals) * 1.15); ax.yaxis.set_major_formatter(PCT)
    ax.set_xlabel("作者的引流号评分（5 项信号命中数）")
    ax.set_title("首屏能看到作者回话的帖子占比", loc="left", fontsize=7.5, color=DARK, fontweight="normal", pad=6)  # y 轴标题横放在轴顶
    save(fig, f"{OUT}/fig_comments_k5")


def fig_time(fastci, fast):
    """发帖 1 小时内的评论占比：相亲、对立组不高于对照组，没有刷评论尖峰。"""
    fig, ax = plt.subplots(figsize=(166 * MM, 34 * MM), layout="constrained")
    for i, g in enumerate(MAIN):
        m, lo, hi = fastci[g]
        ax.plot([lo, hi], [i, i], color=GC[g], lw=1, alpha=.7)
        ax.scatter(m, i, s=34 if g == "dating" else 24, color=GC[g], edgecolor="white", linewidth=1, zorder=3)
        ax.text(hi + .008, i, f"{m:.1%}", va="center", fontsize=8, color=GC[g], fontweight="bold" if g == "dating" else None, **NUM)
    ax.set_yticks(range(3), [f"{ZH[g]}（n={len(fast[g])}）" for g in MAIN]); ax.set_ylim(2.5, -.5)
    ax.set_xlim(0, .3); ax.xaxis.set_major_formatter(PCT); grid_y(ax)
    ax.set_xlabel("首屏他人评论中发帖后 1 小时内发出的比例（帖均，95% CI）")
    save(fig, f"{OUT}/fig_comments_time")


def main():
    os.makedirs(OUT, exist_ok=True)

    notes = load()
    profs = {p["userId"]: p for p in rows("profiles.jsonl")}
    for p in profs.values():
        nk = ((p.get("basic") or {}).get("nickname") or "").strip()
        if len(nk) >= 3 and re.search(r"[\w一-鿿]", nk): NICKS.add(nk)
    for n in notes:
        for c in n["cs"]:
            nk = (c.get("nick") or "").strip()
            if len(nk) >= 3 and re.search(r"[\w一-鿿]", nk): NICKS.add(nk)
            ALLTEXT.append(c.get("text") or "")
    for n in sorted(notes, key=lambda n: n["nid"]): pid(n["uid"])
    by = {g: [n for n in notes if n["group"] == g] for g in GN}
    doc = []
    W = doc.append
    gcount = " / ".join(f"{GN[g]} {len(by[g])}" for g in GN)
    ncs = sum(len(n["cs"]) for n in notes)
    W(f"""# 评论区统计（首屏，下限）

数据：data/notes.jsonl 去重后 {len(notes)} 帖（{gcount}），首屏评论 {ncs} 条（含楼中楼）。脚本 analysis/comments.py。
口径：
- 每帖只有首屏约 10 条一级评论及其楼中楼，按热度排序，不是全量。作者回复数、套话和导流计数都是**下限**；“零回复”比例相应是**上限**。
- 分组来自搜索关键词组（cards.jsonl），不是逐帖标签。相亲组 ≠ 疑似引流号帖，对照组为美食、穿搭等中性词。
- 账号一律脱敏为 A###，样例文本里的昵称、@、微信号、号码、群编号已替换。
- 效应：比例差用百分点（Newcombe 95% CI，Fisher 精确检验）；连续量用中位数差（bootstrap {B} 次 95% CI，Mann-Whitney U 检验）。全文 {{NTEST}} 个检验统一做 Benjamini-Hochberg 校正，表中 BH q。
- 每节表格后有“解读”：数字 → 人为什么会这样做 → 别的解释 → 证据层级（事实/分析/臆测）。

""")

    # 作者账号引流号评分（第 3、4 节共用）
    for n in notes:
        f = n["feat"] = analyze.features(n["raw"], profs.get(n["uid"]), n["group"])
        n["shell"] = shell.score(f, profs.get(n["uid"]))
        n["age_d"] = max((n["fetched"] - n["t"]) / 86400, 1 / 24) if n["t"] else None
    BK = ("0–1 分", "2–3 分", "4–5 分")

    def shell_dist(xs):
        c = Counter(bucket(n["shell"]) for n in xs if n["shell"] is not None)
        tot = sum(c.values())
        return f"n={tot}：" + "，".join(f"{b} {c[b]}（{c[b] / tot:.0%}）" for b in BK) if tot else "无"

    # ---------- K1 ----------
    W("## 1. K1 作者首屏零回复\n\n定义：首屏有 ≥1 条他人评论的帖子中，首屏里没有任何作者回复（is_author 且非置顶）的比例。置顶不算回复。\n\n")
    tiers = [("赞<100", lambda n: n["likes"] < 100), ("赞≥100", lambda n: n["likes"] >= 100), ("赞≥1000", lambda n: n["likes"] >= 1000)]
    elig = lambda n: any(c["layer"] == "other" for c in n["cs"])
    zero = lambda n: not any(c["layer"] == "author" for c in n["cs"])
    k1 = {}
    W("| 分档 | " + " | ".join(GN[g] for g in GN) + " |\n|---" * 1 + "|---" * len(GN) + "|\n")
    for tn, tf in tiers:
        cells = []
        for g in GN:
            xs = [n for n in by[g] if elig(n) and tf(n)]
            k = sum(zero(n) for n in xs); k1[(tn, g)] = (k, len(xs))
            cells.append(pct(k, len(xs)))
        W(f"| {tn} | " + " | ".join(cells) + " |\n")
    t1 = [prop_test(f"K1 赞≥100 {GN[g]} vs 对照组", *k1[("赞≥100", g)], *k1[("赞≥100", "control")]) for g in FOCUS]
    t1 += [prop_test(f"K1 {GN[g]} 赞≥100 vs 赞<100", *k1[("赞≥100", g)], *k1[("赞<100", g)]) for g in MAIN]
    W("\n")
    W(table(t1))
    f1 = lambda tn, g: f"{k1[(tn, g)][0] / k1[(tn, g)][1]:.0%}（n={k1[(tn, g)][1]}）" if k1[(tn, g)][1] else "-"
    W(interp(
        f"赞≥100 的帖子里，首屏看不到作者回复的：相亲组 {f1('赞≥100', 'dating')}、对立组 {f1('赞≥100', 'conflict')}、对照组 {f1('赞≥100', 'control')}。三组都是帖子越火，作者越常在首屏露面。",
        "相亲帖的发帖人要的是“私下联系”，评论区里多是求偶者贴自我介绍，发帖人常在置顶里写“评论区不一一回复，请私信”，回复发生在私信里，评论区看不到。"
        "美食、穿搭帖的作者靠评论区互动涨粉，回答“在哪家店”“链接是什么”就是他们的日常运营，所以对照组回复多。对立帖的发帖人常在吵架时选择不下场。",
        "首屏只有约 10 条、按热度排，作者的回复可能在后面几页（零回复比例是上限）；作者也可能回复后被平台折叠。疑似引流号和代运营号不回复也说得通，但这一张表分不出来。",
        "事实数据层：零回复比例本身。“相亲组作者回复少说明是疑似引流号”不成立，组间差主要是帖子用途不同，最多作为结果分析层里的背景；看疑似引流号要看第 4 节的组内比较。"))
    fig_k1(k1, tiers)

    # ---------- K2 ----------
    W("## 2. K2 作者置顶套话\n\n")
    pinned = [(n, c) for n in notes for c in n["cs"] if c["layer"] == "pinned"]
    has_pin = {g: sum(any(c["layer"] == "pinned" for c in n["cs"]) for n in by[g]) for g in GN}
    W(f"置顶评论 {len(pinned)} 条，分布在 {len({n['nid'] for n, _ in pinned})} 帖、{len({n['uid'] for n, _ in pinned})} 个作者账号。各组有置顶的帖子：" +
      "，".join(f"{GN[g]} {pct(has_pin[g], len(by[g]))}" for g in MAIN) + "。\n\n")
    W("使用率 = 该组帖子中，置顶命中该句式族的帖子占比（分母为该组全部帖子）。命中账号数按作者账号去重。\n\n")
    W("| 句式族 | 命中置顶 | 命中账号 | 相亲组 | 对立组 | 对照组 |\n|---|---|---|---|---|---|\n")
    fam_hits, t2, examples = {}, [], {}
    allfam = {**FAMILIES, **EXTRA}
    for f, p in allfam.items():
        hit = [(n, c) for n, c in pinned if re.search(p, c.get("text") or "", re.I)]
        fam_hits[f] = hit
        notes_hit = {n["nid"] for n, _ in hit}
        cells = [pct(sum(n["nid"] in notes_hit for n in by[g]), len(by[g])) for g in MAIN]
        W(f"| {f} | {len(hit)} | {len({n['uid'] for n, _ in hit})} | " + " | ".join(cells) + " |\n")
        seen_u, ex = set(), []
        for n, c in sorted(hit, key=lambda x: len(x[1].get("text") or "")):
            if n["uid"] in seen_u: continue
            seen_u.add(n["uid"]); ex.append(f"{pid(n['uid'])}（{GN.get(n['group'], n['group'])}）：{mask(c['text'])}")
        examples[f] = ex
    for label, fs in (("任一 P1–P6", FAMILIES), ("任一 P1–P6 或 X1–X4", allfam)):
        hitn = {n["nid"] for f in fs for n, _ in fam_hits[f]}
        W(f"| **{label}** | {sum(1 for n, c in pinned if n['nid'] in hitn)} | {len({n['uid'] for f in fs for n, _ in fam_hits[f]})} | "
          + " | ".join(pct(sum(n["nid"] in hitn for n in by[g]), len(by[g])) for g in MAIN) + " |\n")
        for g in FOCUS:
            t2.append(prop_test(f"K2 {label} {GN[g]} vs 对照组", sum(n["nid"] in hitn for n in by[g]), len(by[g]),
                                sum(n["nid"] in hitn for n in by["control"]), len(by["control"])))
    W("\n单个句式族命中太少，不逐族检验，只检验合并后的“任一族”。\n\n")
    W(table(t2))
    W("\n典型变体（每族最多 3 条，不同账号，按长度从短到长）：\n\n")
    for f in allfam:
        W(f"- **{f}**\n")
        for e in examples[f][:3] or ["（无命中）"]: W(f"  - {e}\n")
    anyP = {n["nid"] for f in FAMILIES for n, _ in fam_hits[f]}
    anyPX = {n["nid"] for f in allfam for n, _ in fam_hits[f]}
    W(lambda: interp(
        f"相亲组 vs 对照组：P1–P6 合并 {t2[0]['n1']} 对 {t2[0]['n2']}，差 {t2[0]['eff']:+.1f} 个百分点 [{t2[0]['lo']:+.1f}, {t2[0]['hi']:+.1f}]，BH q={t2[0]['q']:.2g}，" + ("显著；" if t2[0]["q"] < .05 else "不显著；") +
        f"P+X 合并 {t2[len(FOCUS)]['n1']} 对 {t2[len(FOCUS)]['n2']}，差 {t2[len(FOCUS)]['eff']:+.1f} 个百分点 [{t2[len(FOCUS)]['lo']:+.1f}, {t2[len(FOCUS)]['hi']:+.1f}]，BH q={t2[len(FOCUS)]['q']:.2g}，" + ("显著。" if t2[len(FOCUS)]["q"] < .05 else f"未校正 p={t2[len(FOCUS)]['p']:.3f}，BH 校正后不显著。")
        + "两个结果要一起写：差别显著，但绝对值只有几个百分点，相亲帖里绝大多数置顶不用这些套话。"
        f"用户列出的 6 族（P1–P6）合计只在 {len({n['uid'] for f in FAMILIES for n, _ in fam_hits[f]})} 个账号的置顶里出现，相亲组使用率 "
        f"{sum(n['nid'] in anyP for n in by['dating']) / len(by['dating']):.1%}；单族最多 {max(len(fam_hits[f]) for f in FAMILIES)} 个账号。加上数据里找出来的 4 族（X1–X4）后为 "
        f"{len({n['uid'] for f in allfam for n, _ in fam_hits[f]})} 个账号、相亲组 {sum(n['nid'] in anyPX for n in by['dating']) / len(by['dating']):.1%}，对照组 {sum(n['nid'] in anyPX for n in by['control'])} 帖。有置顶的帖：" + "、".join(f"{GN[g]} {has_pin[g] / len(by[g]):.0%}" for g in MAIN) + "。",
        "相亲帖发出后私信会涌进来，发帖人用置顶做“告示”：要求带自我介绍（X1）、说明评论区不回（X2）、提醒评论区有骗子（X3）、交代找到了没有（P1/X4）、声明自己不是中介（P6）。"
        "这些都是为了筛人、省回复时间、防被当成中介。读者看到置顶会把它当规则说明。对立帖的置顶多是“补充背景、请理性讨论”（P3），是在吵起来以后灭火。",
        "这些话术朴素、常见，真人自己也会想到同样的说法；同一句式出现在多个账号下，不等于同一个团队。用户见过“很多次”的模板在 1432 帖里只出现个位数，可能是这批样本的关键词和时间段没覆盖到，也可能这类模板已被平台清理。",
        "事实数据层：各族命中数和样例。不能作为疑似引流号或团伙证据（结果分析层也撑不住）：跨账号重复的句式短且普通，要配合账号侧信号和精确到整句的复用才有分量。"))
    W("\n### 2.1 聚类出的新套话族\n\n")
    known = re.compile("|".join(f"(?:{p})" for p in FAMILIES.values()), re.I)
    units = []  # (clause, uid, nid, group, full)
    for n, c in pinned:
        for s in set(clauses(c.get("text"))):
            if not known.search(s): units.append((s, n["uid"], n["nid"], n["group"]))
    vocab = sorted({g for u in units for g in bigrams(u[0])})
    idx = {g: i for i, g in enumerate(vocab)}
    M = np.zeros((len(units), len(vocab)), bool)
    for i, u in enumerate(units):
        for g in bigrams(u[0]): M[i, idx[g]] = True
    lab = fcluster(linkage(pdist(M, "jaccard"), "average"), t=0.8, criterion="distance")
    cl = defaultdict(list)
    for u, l in zip(units, lab): cl[l].append(u)
    ranked = sorted((v for v in cl.values() if len({u[1] for u in v}) >= 2), key=lambda v: (-len({u[1] for u in v}), -len(v)))
    W(f"做法：置顶评论按标点切成子句（≥4 字，去表情和数字），排除已被上面 6 族命中的子句，剩 {len(units)} 个子句；"
      "字符二元组 Jaccard 距离 + 平均连接层次聚类，切在距离 0.8；按涉及账号数排序，只留 ≥2 个账号的簇。\n\n")
    W("| # | 账号数 | 子句数 | 相亲/对立/对照 帖数 | 高频词 | 例句 |\n|---|---|---|---|---|---|\n")
    for i, v in enumerate(ranked[:10], 1):
        bg = Counter(g for u in v for g in bigrams(u[0])).most_common(4)
        gs = Counter(g for _, g in {(u[2], u[3]) for u in v})
        exs = " ／ ".join(mask(s) for s in list(dict.fromkeys(u[0] for u in v))[:3])
        W(f"| {i} | {len({u[1] for u in v})} | {len(v)} | {gs['dating']}/{gs['conflict']}/{gs['control']} | {'、'.join(g for g, _ in bg)} | {exs} |\n")
    W(interp(
        f"最大的簇只有 {len({u[1] for u in ranked[0]})} 个账号；前 10 簇基本是“私信带自我介绍”“感谢大家”“评论区滴滴/不回复”“注意甄别”“X 勿扰”这类日常客套话，还有一簇是群口令里的“X月X日前可入”。",
        "置顶空间短，大家写的都是同样几件事（规则、感谢、防骗），用词自然收敛到同一批常用短语。“月日前可入”来自站内群聊分享口令的固定格式，是 App 自动生成的文本。",
        "子句切得短，字符相似容易把意思不同的句子聚到一起；距离阈值 0.8 是经验值，换阈值簇会变。",
        "事实数据层：聚类结果和样例。没有发现新的、只在可疑账号里出现的套话族；这一节不建议作为证据进报告，最多在方法附录里说明“做过、没发现”。"))

    fig_k2(fam_hits, by)

    # ---------- K4/N6/N8 ----------
    W("## 3. K4/N6/N8 导流口令\n\n")
    W("分三类，分开计、不相加：\n- 显性导流 = 指向群或中介的可用入口（群口令 L1、拆字暗号 L3、群名/进群邀约 L4），按 CRITERIA N6/N8 归 E1/E2；\n"
      "- 个人联系方式 L2 = 评论者留自己的微信号/手机号，看文本多是求偶者自我介绍（N4：相亲正常行为），不算导流；\n"
      "- 隐性暗示 L5 = 只说“绿泡泡”“加v”、不给 ID。\n\n")
    LN = {"pinned": "置顶", "author": "作者回复", "other": "他人评论"}
    lh = defaultdict(list)
    for n in notes:
        for c in n["cs"]:
            for f in lure_hits(c.get("text")): lh[f].append((n, c))
    W("| 族 | 类型 | 命中评论 | 命中帖 | 发布账号 | 层（置顶/作者回复/他人） | 帖所在组 | 评论 IP 属地前 5 |\n|---|---|---|---|---|---|---|---|\n")
    for f, (_, kind) in LURE.items():
        h = lh[f]
        poster = {c.get("uid") or n["uid"] for n, c in h}
        lay = Counter(c["layer"] for _, c in h)
        grp = Counter(n["group"] for n in {n["nid"]: n for n, _ in h}.values())
        ip = Counter(c.get("ip") or "未显示" for _, c in h).most_common(5)
        W(f"| {f} | {kind} | {len(h)} | {len({n['nid'] for n, _ in h})} | {len(poster)} | {lay['pinned']}/{lay['author']}/{lay['other']} | "
          + "、".join(f"{GN.get(g, g)}{k}" for g, k in grp.most_common()) + " | " + "、".join(f"{a}{k}" for a, k in ip) + " |\n")
    exp = {n["nid"] for f, (_, k) in LURE.items() if k == "显性" for n, _ in lh[f]}
    imp = {n["nid"] for f, (_, k) in LURE.items() if k == "隐性" for n, _ in lh[f]}
    exp_u = {c.get("uid") or n["uid"] for f, (_, k) in LURE.items() if k == "显性" for n, c in lh[f]}
    W(f"\n合计：显性导流命中 {len(exp)} 帖（相亲组 {sum(n['nid'] in exp for n in by['dating'])}）、{len(exp_u)} 个发布账号；隐性暗示命中 {len(imp)} 帖。"
      "对照组里的命中是美食/穿搭帖的活动群、游戏群（“扫码进群”），不是相亲导流。\n\n")
    t3 = [prop_test(f"K4 显性导流帖占比 {GN[g]} vs 对照组", sum(n['nid'] in exp for n in by[g]), len(by[g]),
                    sum(n['nid'] in exp for n in by['control']), len(by['control'])) for g in FOCUS]
    W(table(t3))
    # 作者自己置顶口令 vs 第三方账号发口令（E2 vs 分工）
    own = {n["nid"] for f, (_, k) in LURE.items() if k == "显性" for n, c in lh[f] if c["layer"] != "other"}
    third = {n["nid"] for f, (_, k) in LURE.items() if k == "显性" for n, c in lh[f] if c["layer"] == "other"}
    W(f"\n作者本人发（置顶或作者回复）的显性导流：{len(own)} 帖；他人账号发：{len(third)} 帖；两者都有：{len(own & third)} 帖（以上为全样本）。\n\n")

    # 只算相亲组
    dn = {n["nid"] for n in by["dating"]}
    EXPF = [f for f, (_, k) in LURE.items() if k == "显性"]
    W("### 3.1 只算相亲组\n\n| 形态 | 命中帖 | 作者本人发 | 他人发 | 两者都有 | 置顶里的条数 |\n|---|---|---|---|---|---|\n")
    for f in EXPF + ["合计（任一显性）"]:
        h = [(n, c) for ff in (EXPF if f.startswith("合计") else [f]) for n, c in lh[ff] if n["nid"] in dn]
        o = {n["nid"] for n, c in h if c["layer"] != "other"}; t_ = {n["nid"] for n, c in h if c["layer"] == "other"}
        W(f"| {f} | {len({n['nid'] for n, _ in h})} | {len(o)} | {len(t_)} | {len(o & t_)} | {sum(c['layer'] == 'pinned' for _, c in h)} |\n")
    dexp = [n for n in by["dating"] if n["nid"] in exp]
    allexp = [n for n in notes if n["nid"] in exp]
    age_md = lambda xs: f"{np.median([n['age_d'] for n in xs if n['age_d']]):.1f} 天（n={len(xs)}）" if xs else "-"
    W(f"\n导流帖被抓时的帖龄（fetchedAt − 发帖时间）中位数：相亲组 {age_md(dexp)}，全样本 {age_md(allexp)}；"
      f"对比相亲组全部帖 {age_md(by['dating'])}。帖龄长说明这些导流评论挂了多久仍然可见（只是下限，看不到已删的）。\n\n")

    # 交叉信号：导流 × 作者引流号评分
    W("### 3.2 交叉信号：导流帖的作者引流号评分\n\nCRITERIA 第六节要求两类信号叠加。下面看评论区导流（评论区信号）和作者账号引流号评分（账号信号）是否同时出现。\n\n")
    downx = [n for n in dexp if n["nid"] in own]
    dno = [n for n in by["dating"] if n["nid"] not in exp]
    W("| 相亲组帖子 | 引流号评分分布 |\n|---|---|\n")
    W(f"| 有显性导流（任何人发） | {shell_dist(dexp)} |\n| 作者本人发导流（置顶/回复） | {shell_dist(downx)} |\n"
      f"| 只有他人发导流 | {shell_dist([n for n in dexp if n['nid'] not in own])} |\n| 没有显性导流 | {shell_dist(dno)} |\n\n")
    hi4 = lambda xs: (sum(bucket(n["shell"]) == "4–5 分" for n in xs), sum(n["shell"] is not None for n in xs))
    t3b = [prop_test("相亲组 4–5 分占比：有导流 vs 无导流", *hi4(dexp), *hi4(dno)),
           prop_test("相亲组 4–5 分占比：作者本人发导流 vs 无导流", *hi4(downx), *hi4(dno))]
    W(table(t3b))
    # 拆字暗号评论账号
    l3u = defaultdict(lambda: {"c": 0, "notes": set(), "ip": Counter()})
    for n, c in lh["L3 拆字变形（丝 安排分配✔️象）"]:
        e = l3u[c.get("uid")]; e["c"] += 1; e["notes"].add(n["nid"]); e["ip"][c.get("ip") or "未显示"] += 1
    authors = {n["uid"] for n in notes}
    allc = defaultdict(int)
    for n in notes:
        for c in n["cs"]:
            if c.get("uid") in l3u: allc[c["uid"]] += 1
    W("\n拆字暗号（L3）评论账号，能拿到的特征（这些是评论者，主页基本没抓）：\n\n| 账号 | L3 条数 | 出现帖数 | 首屏全部评论条数 | IP | 在样本里发过帖 | 有主页数据 |\n|---|---|---|---|---|---|---|\n")
    for u, e in sorted(l3u.items(), key=lambda x: -x[1]["c"]):
        W(f"| {pid(u)} | {e['c']} | {len(e['notes'])} | {allc[u]} | {'、'.join(e['ip'])} | {'是' if u in authors else '否'} | {'是' if u in profs else '否'} |\n")
    W(lambda: interp(
        f"相亲组有显性导流的 {len(dexp)} 帖，作者 4–5 分占比 {hi4(dexp)[0]}/{hi4(dexp)[1]}，无导流的 {hi4(dno)[0]}/{hi4(dno)[1]}"
        f"（差 {t3b[0]['eff']:+.1f} 个百分点 [{t3b[0]['lo']:+.1f}, {t3b[0]['hi']:+.1f}]，q={t3b[0]['q']:.2g}）；作者本人发导流的 {len(downx)} 帖，4–5 分 {hi4(downx)[0]}/{hi4(downx)[1]}"
        f"（q={t3b[1]['q']:.2g}），反而比无导流的帖低。拆字暗号的 {len(l3u)} 个账号没有一个在样本里发过帖，也没有主页数据，首屏里除了这句话没发过别的评论。",
        "评论区导流和作者疑似引流号基本是两拨人。自己置顶群口令的作者，多是有历史、有粉丝的号：群主或红娘用经营过的号发帖、顺手挂自己的群，号有信誉才有人进群。"
        "他人在帖下发口令，是借别人的热帖蹭流量，挑帖看热度，不看作者是不是疑似引流号。拆字暗号账号只当评论工具：不发帖、不经营主页、只发这一句。",
        f"作者本人发导流的只有 {len(downx)} 帖，CI 很宽；引流号评分是账号侧粗信号，经营过的中介号本来就不会命中。首屏之外的作者回复看不到。",
        "事实数据层：交叉分布。结果分析层：本样本里“评论区导流 + 作者疑似引流号”两类信号**没有**叠加，不能用导流去支持“疑似引流号相亲帖”的判定；显性导流单独作为 E1/E2 背景规模报告。拆字暗号账号的性质只能描述。"))
    codes = Counter()
    for n, c in lh["L1 群聊口令"]:
        m = re.search(r'"([^"]{2,30})"', c.get("text") or "")
        if m: codes[m.group(1)] += 1
    W("口令里的群名（括号内为出现次数）：" + "、".join(f"{k}（{v}）" for k, v in codes.most_common(20)) + "。\n\n")
    l3 = lh["L3 拆字变形（丝 安排分配✔️象）"]
    if l3:
        W(f"L3 拆字变形：{len({c.get('uid') for _, c in l3})} 个账号在 {len({n['nid'] for n, _ in l3})} 帖下发了 {len(l3)} 条，"
          f"IP：{dict(Counter(c.get('ip') or '未显示' for _, c in l3))}；平均每个账号 {len(l3) / len({c.get('uid') for _, c in l3}):.1f} 条。\n\n")
    W(interp(
        f"相亲组 {len(by['dating'])} 帖里，{sum(n['nid'] in exp for n in by['dating'])} 帖（{sum(n['nid'] in exp for n in by['dating']) / len(by['dating']):.1%}）的首屏有显性导流。"
        f"其中作者本人在置顶或回复里发的 {len(own)} 帖，其他账号发的 {len(third)} 帖。拆字暗号 L3 的 {len({c.get('uid') for _, c in l3})} 个账号 IP 几乎全在广东。",
        "导流方要把人从帖子引到群里或微信上，评论区是离目标读者最近的地方：想找对象的人会翻评论。直接写“微信”“群号”会被过滤，所以用站内群聊口令（App 能识别、过滤器不拦）、"
        "把“粉丝/对象”拆成“丝 安排分配✔️象”来躲关键词。作者自己置顶口令（E2）是把流量直接变现；他人账号在别人帖下发，是蹭热帖的流量（E1 式中介）。",
        "部分群名看起来是普通的同城交友群或兴趣群，群主不一定收费；“进群”“拉你进群”也有真人好意邀请。站内群聊口令在 2026-09-18 新规下是否违规取决于是否导流到站外，这里不判定违规。"
        "同一批广东账号的拆字暗号像同一运营方，但只凭文本和 IP 属地不能确认是同一主体。",
        "事实数据层：命中帖数、账号数、层次和 IP 分布（下限）。“同一批广东账号批量发拆字暗号”可进结果分析层，写“疑似协同”。导流背后有收费链条属于个人臆测，需要外部材料。"))
    W("各族样例（脱敏）：\n\n")
    for f in LURE:
        ex = list(dict.fromkeys(mask(c.get("text")) for _, c in lh[f]))[:3]
        W(f"- {f}：" + (" ／ ".join(ex) or "无") + "\n")
    W("\n")
    fig_k4_kinds(lh); fig_k4_ip(lh)

    # ---------- K5 ----------
    W("## 4. K5 评论/点赞比与作者回复率：组内按引流号评分档\n\n"
      "用户判定（CRITERIA K5 用法）：相亲帖为沟通而发，评论多、赞少是正常形态，所以不拿相亲组和美食等对照组比来说明“异常”。"
      "主分析在相亲组、对立组内部，按作者账号的引流号信号分档比较。评/赞用详情页的评论总数和点赞数（不是首屏），只取赞 ≥10 的帖子。\n\n")
    W("引流号评分用 analysis/shell.py 的统一定义：下列 5 条命中几条（0–5）：" + "、".join(shell.NAMES) + "（题材占比不算被抽中的这一帖）。缺主页数据的帖子不计分。分档 0–1 / 2–3 / 4–5，比较 4–5 分与 0–1 分。\n\n")
    W("| 组 | 有分的帖 | " + " | ".join(f"{k} 分" for k in range(6)) + " |\n" + "|---" * 8 + "|\n")
    for g in FOCUS + ["control"]:
        sc = Counter(n["shell"] for n in by[g] if n["shell"] is not None)
        W(f"| {GN[g]} | {sum(sc.values())} | " + " | ".join(str(sc[k]) for k in range(6)) + " |\n")
    W("\n| 组 | 分档 | 评/赞 n | 评/赞中位数 [95% CI] | 评/赞≥2 | 首屏有作者回复的帖 |\n|---|---|---|---|---|---|\n")
    t4, rat = [], {}
    for g in FOCUS:
        for b in ("0–1 分", "2–3 分", "4–5 分"):
            xs = [n for n in by[g] if bucket(n["shell"]) == b]
            r = [n["ncom"] / n["likes"] for n in xs if n["likes"] >= 10]; rat[(g, b)] = r
            el = [n for n in xs if elig(n)]
            rep = sum(any(c["layer"] == "author" for c in n["cs"]) for n in el); rat[(g, b, "rep")] = (rep, len(el))
            m, lo, hi = boot(r) if r else (np.nan,) * 3
            rat[(g, b, "med")] = (m, lo, hi)
            W(f"| {GN[g]} | {b} | {len(r)} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {pct(sum(v >= 2 for v in r), len(r))} | {pct(rep, len(el))} |\n")
        t4.append(boot_test(f"K5 评/赞中位数 {GN[g]} 4–5 分 − 0–1 分", rat[(g, '4–5 分')], rat[(g, '0–1 分')], unit="单位：比值"))
        t4.append(prop_test(f"K5 评/赞≥2 {GN[g]} 4–5 分 vs 0–1 分", sum(v >= 2 for v in rat[(g, '4–5 分')]), len(rat[(g, '4–5 分')]),
                            sum(v >= 2 for v in rat[(g, '0–1 分')]), len(rat[(g, '0–1 分')])))
        t4.append(prop_test(f"作者回复率 {GN[g]} 4–5 分 vs 0–1 分", *rat[(g, '4–5 分', 'rep')], *rat[(g, '0–1 分', 'rep')]))
    W("\n")
    W(table(t4))
    md = lambda g, b: f"{np.median(rat[(g, b)]):.2f}（n={len(rat[(g, b)])}）" if rat[(g, b)] else "-"
    rr = lambda g, b: f"{rat[(g, b, 'rep')][0] / rat[(g, b, 'rep')][1]:.0%}" if rat[(g, b, 'rep')][1] else "-"
    W(interp(
        f"相亲组内，引流号评分 4–5 的帖评/赞中位数 {md('dating', '4–5 分')}，0–1 分的 {md('dating', '0–1 分')}；首屏有作者回复的比例 {rr('dating', '4–5 分')} 对 {rr('dating', '0–1 分')}。"
        f"对立组同方向，评/赞 {md('conflict', '4–5 分')} 对 {md('conflict', '0–1 分')}，回复率 {rr('conflict', '4–5 分')} 对 {rr('conflict', '0–1 分')}，但 4–5 分只有 {len(rat[('conflict', '4–5 分')])} 帖（赞≥10）。",
        "相亲帖评论多、赞少是正常的：帖子是为了沟通，评论区是联系渠道，求偶者在下面贴自我介绍；点赞代表“觉得内容好”，相亲帖本来不靠内容取胜。所以只在相亲帖内部比。"
        "在内部，疑似引流号账号的帖子评/赞更高、作者更少在评论区回话。4.1 的回归显示：评/赞偏高主要来自赞少（粉丝少），评论数本身没多；回话少在控制后仍在，和“回复都转到私信或群里”的用法一致。",
        "引流号评分里的“粉丝<100”会直接压低点赞（没有粉丝基础，赞少），评论却主要来自搜索相亲的人，不靠粉丝，所以比值偏高可能只是粉丝少的机械结果。"
        "新号、小号的真人也常“只发一帖、性别不填、不在评论区回话”，因为怕熟人看到、只用私信。这张分档表没有控制粉丝数和帖龄，控制后的结果见 4.1。",
        "事实数据层：分档后的中位数和比例。结果分析层：“引流号信号越多，评/赞越高、作者越少回复”可以写成“与导流用途一致”，必须同时写上粉丝数这个替代解释；不能写成刷量或异常。"))
    # 4.2 控制混杂：负二项（评论数）+ logistic（作者首屏回复），按作者聚类稳健标准误
    import pandas as pd
    import statsmodels.formula.api as smf
    W("\n### 4.1 控制粉丝数、点赞、帖龄后的回归\n\n"
      "上面的分档表只是描述。这里用相亲组全部有引流号评分的帖（不筛赞≥10）：\n"
      "- 负二项回归：评论数 ~ 引流号评分档 + log(赞+1) + log(粉丝+1) + log(帖龄天) + 是否视频；\n"
      "- logistic 回归：首屏有作者回复（是/否）~ 引流号评分档 + log(总评论+1) + log(粉丝+1) + log(帖龄天)，只用首屏有他人评论的帖；\n"
      "- 两个模型都按作者账号聚类算稳健标准误。参照组为 0–1 分。倍数 = exp(系数)：负二项是评论数倍数（IRR），logistic 是回复的优势比（OR）。\n\n")
    mrows = []
    for g in FOCUS:
        d = pd.DataFrame([{"ncom": n["ncom"], "lk": np.log1p(n["likes"]), "lf": np.log1p(n["feat"]["fans"] or 0),
                           "la": np.log(n["age_d"]), "video": int(bool(n["feat"]["video"])), "band": bucket(n["shell"]),
                           "rep": int(any(c["layer"] == "author" for c in n["cs"])), "el": elig(n), "lc": np.log1p(n["ncom"]), "uid": n["uid"]}
                          for n in by[g] if n["shell"] is not None and n["age_d"]])
        d["band"] = pd.Categorical(d["band"], categories=list(BK))
        specs = [("负二项 评论数", "ncom ~ C(band) + lk + lf + la + video", d, smf.negativebinomial, "IRR"),
                 ("logistic 作者首屏回复", "rep ~ C(band) + lc + lf + la", d[d["el"]], smf.logit, "OR")]
        for mname, fml, dd, fn, kind in specs:
            try:
                res = fn(fml, dd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["uid"])[0]}, disp=0, maxiter=200)
            except Exception as e:  # 小样本（对立组）可能不收敛，如实写出
                W(f"- {GN[g]} {mname}：未收敛（{type(e).__name__}）。\n"); continue
            ci = res.conf_int()
            for term in [t for t in res.params.index if t.startswith("C(band)")] + ["lf"]:
                lab = term.replace("C(band)[T.", "").replace("]", "") + " vs 0–1 分" if term.startswith("C(") else "log(粉丝+1) 每 +1"
                tt = test(f"{GN[g]} {mname}：{lab}", float(np.exp(res.params[term])), float(np.exp(ci.loc[term, 0])), float(np.exp(ci.loc[term, 1])),
                          float(res.pvalues[term]), str(int(res.nobs)), str(dd["uid"].nunique()) + " 个作者", kind)
                mrows.append((tt, float(res.params[term])))

    def render_models():
        out = ["| 模型与项 | 帖数 | 作者数 | 系数 | 倍数 | 95% CI（倍数） | p | BH q |", "|---|---|---|---|---|---|---|---|"]
        for t, b in mrows:
            out.append(f"| {t['name']} | {t['n1']} | {t['n2']} | {b:+.3f} | {t['eff']:.2f}（{t['note']}） | [{t['lo']:.2f}, {t['hi']:.2f}] | {t['p']:.3g} | {t['q']:.3g} |")
        return "\n".join(out) + "\n"
    W(render_models)
    mget = lambda key: next((t for t, _ in mrows if key in t["name"]), None)

    def k5_reg_interp():
        a, r = mget("相亲组 负二项 评论数：4–5 分"), mget("相亲组 logistic 作者首屏回复：4–5 分")
        fmt = lambda t: f"{t['eff']:.2f} 倍 [{t['lo']:.2f}, {t['hi']:.2f}]，q={t['q']:.2g}" if t else "未估出"
        sig = lambda t: t and (t["lo"] > 1 or t["hi"] < 1)
        why_a = ("同样的点赞和粉丝基础下，疑似引流号的帖子收到的评论更多，读者更多地把它当“报名入口”留言。" if sig(a) and a["eff"] > 1 else
                 "同样的点赞、粉丝、帖龄下，疑似引流号的帖子评论数和真人号没有可分辨的差别：分档表里评/赞偏高，主要是粉丝少、赞少的机械结果，不是评论更多。")
        why_r = ("首屏回复的差别在控制后仍然存在：疑似引流号作者更少在评论区露面，和“把对话移到私信或群里”的用法一致；真人也可能因为怕熟人看到而只用私信。" if sig(r) and r["eff"] < 1 else
                 "首屏回复的差别在控制后消失，主要由评论量和粉丝数解释。")
        return interp(
            f"相亲组控制点赞、粉丝、帖龄、视频后，4–5 分作者的帖评论数是 0–1 分的 {fmt(a)}；控制总评论、粉丝、帖龄后，首屏作者回复的优势比 {fmt(r)}。",
            why_a + why_r + "所以 K5 评/赞比本身不应作为疑似引流号证据，作者回复率可以作为评论区一侧的弱信号。",
            "模型没控制的：帖子正文写了多少条件、有没有照片、发布城市、是否投过薯条。点赞本身也受是否疑似引流号影响（控制它可能吸收一部分真效应）。首屏回复仍只是首屏。",
            "结果分析层：控制混杂后的关联，写“与导流用途一致”，不写因果，不写异常。")
    W(lambda: k5_reg_interp())
    W("\n### 4.2 组间分布（只作描述，不说明异常）\n\n")
    ratio = {g: [n["ncom"] / n["likes"] for n in by[g] if n["likes"] >= 10] for g in GN}
    W("| 组 | n | 中位数 [95% CI] | P75 | 评/赞≥2 的帖 |\n|---|---|---|---|---|\n")
    for g in GN:
        x = ratio[g]
        if not x: continue
        m, lo, hi = boot(x)
        W(f"| {GN[g]} | {len(x)} | {m:.3f} [{lo:.3f}, {hi:.3f}] | {np.percentile(x, 75):.3f} | {pct(sum(v >= 2 for v in x), len(x))} |\n")
    W("\n相亲帖和对立帖的评/赞本来就高于美食、穿搭帖（帖子目的不同），这张表不能用来说明异常。\n\n")
    fig_k5(rat)
    RNG.uniform(size=sum(len(rat[(g, b)]) for g in ("dating", "conflict") for b in ("0–1 分", "2–3 分", "4–5 分")))  # 旧图抖动点用过的随机数，留着让第 5 节 bootstrap 结果不变

    # ---------- 评论时间 ----------
    W("## 5. 评论时间与评论者复现\n\n")
    W("### 5.1 发帖后 1 小时内的评论\n\n帖子级指标：首屏他人评论里，评论时间距发帖 <1 小时的比例（每帖一个值，再比组间中位数和均值）。首屏按热度排序，早评论更容易积累点赞而进首屏，所以绝对值偏高；组间比较假设这一偏差各组相同。\n\n")
    fast = {}
    for g in GN:
        v = []
        for n in by[g]:
            oc = [c for c in n["cs"] if c["layer"] == "other" and c.get("t") and n["t"]]
            if oc: v.append(sum((c["t"] / 1000 - n["t"]) < 3600 for c in oc) / len(oc))
        fast[g] = v
    W("| 组 | 帖子 n | 均值 [95% CI] | 中位数 | 有 ≥50% 评论在 1 小时内的帖 |\n|---|---|---|---|---|\n")
    fastci = {}
    for g in GN:
        if not fast[g]: continue
        m, lo, hi = fastci[g] = boot(fast[g], np.mean)
        W(f"| {GN[g]} | {len(fast[g])} | {m:.1%} [{lo:.1%}, {hi:.1%}] | {np.median(fast[g]):.1%} | {pct(sum(v >= .5 for v in fast[g]), len(fast[g]))} |\n")
    t5 = [boot_test(f"1h 评论占比均值 {GN[g]} − 对照组（百分点）", fast[g], fast["control"], f=np.mean, scale=100) for g in FOCUS]
    t5 += [prop_test(f"≥50% 评论在 1h 内的帖 {GN[g]} vs 对照组", sum(v >= .5 for v in fast[g]), len(fast[g]),
                     sum(v >= .5 for v in fast["control"]), len(fast["control"])) for g in FOCUS]
    W("\n")
    W(table(t5))
    W(interp(
        f"首屏他人评论里 1 小时内发的比例（帖均）：相亲组 {np.mean(fast['dating']):.1%}、对立组 {np.mean(fast['conflict']):.1%}、对照组 {np.mean(fast['control']):.1%}。"
        "相亲组和对立组不比对照组高，反而略低；没有看到“发帖后立刻涌入一批评论”的尖峰。",
        "相亲帖主要靠搜索被找到（有人搜“北京相亲”才看到），评论是几天里陆续来的；美食、穿搭帖靠推荐流起量，第一波曝光集中在刚发出的几小时，早评论也就多。",
        "首屏按热度排序，早评论更容易进首屏，绝对值偏高；帖子被抓时的帖龄各组不同；如果水军评论已被平台删掉，这里也看不到。",
        "事实数据层：比例本身。这条是“未发现刷评论尖峰”的反证材料，可以写进结果分析层，说明评论多不像集中刷量；不能反过来说明没有任何刷量。"))
    fig_time(fastci, fast)

    W("\n**前提假设**：首屏按热度排序。早发的评论有更长时间积累点赞，更容易进首屏，所以 1 小时内的占比被系统性抬高。"
      "组间比较成立的前提是这个偏差在各组大小相同；帖龄越长，热度排序越偏向早评论，所以下面按抓取时的帖龄分层再比一次。\n\n")
    STR = [("≤2 天", lambda a: a <= 2), ("3–30 天", lambda a: 2 < a <= 30), (">30 天", lambda a: a > 30)]
    fs = defaultdict(list)
    for n in notes:
        oc = [c for c in n["cs"] if c["layer"] == "other" and c.get("t") and n["t"]]
        if oc and n["age_d"]:
            for sn, sf in STR:
                if sf(n["age_d"]): fs[(n["group"], sn)].append(sum((c["t"] / 1000 - n["t"]) < 3600 for c in oc) / len(oc))
    W("| 帖龄 | " + " | ".join(GN[g] for g in MAIN) + " |\n|---|---|---|---|\n")
    t5s = []
    for sn, _ in STR:
        cells = []
        for g in MAIN:
            x = fs[(g, sn)]
            if x:
                m, lo, hi = boot(x, np.mean); cells.append(f"{m:.1%} [{lo:.1%}, {hi:.1%}]（n={len(x)}）")
            else: cells.append("-")
        W(f"| {sn} | " + " | ".join(cells) + " |\n")
        for g in FOCUS:
            t5s.append(boot_test(f"1h 占比 帖龄{sn} {GN[g]} − 对照组（百分点）", fs[(g, sn)], fs[("control", sn)], f=np.mean, scale=100))
    W("\n")
    W(table(t5s))
    W(lambda: interp(
        "；".join(f"{t['name'].replace('1h 占比 ', '')} {t['eff']:+.1f} [{t['lo']:+.1f}, {t['hi']:+.1f}]，q={t['q']:.2g}" for t in t5s if "相亲组" in t["name"])
        + "。三层里相亲组都不高于对照组；最新的帖（≤2 天）相亲组明显更低。对照组每层只有 20–50 帖，CI 宽。",
        "相亲帖的评论是慢慢来的：靠有人搜“城市+相亲”才看到，几天里陆续有人留自我介绍；美食、穿搭帖靠推荐流，刚发出的几小时曝光最集中。刚发出就被一批账号刷上去的情况在分层后也没看到。",
        "热度排序的偏差可能本身就和帖子类型有关：相亲帖的评论是自我介绍，点赞少，进首屏靠的不完全是热度；这一点分层也解决不了。帖龄只是抓取时的帖龄，不是评论发出时。",
        "事实数据层：分层比例。结果分析层：作为“未见刷评尖峰”的稳健性检查；分层后结论方向不变才可以写进报告。"))

    # 5.3 他人评论的整段复用（给报告“拆字暗号之外没找到大批同文评论”提供可复查依据）
    W("\n### 5.3 他人评论的整段复用\n\n做法：他人评论（不含作者、置顶），去表情、标点、空白后 ≥8 字；"
      "文本完全相同，或字符 5-gram Jaccard ≥0.8 的连成一簇（只比较共享一个出现在 ≤50 条文本里的 5-gram 的候选对）。只留跨 ≥3 个不同帖子的簇。\n\n")
    norm = lambda t: re.sub(r"\[[^\]]{1,8}\]|[^\w一-鿿]|_", "", t or "")
    items = defaultdict(list)  # norm text -> [(uid, nid, raw)]
    for n in notes:
        for c in n["cs"]:
            if c["layer"] == "other":
                s = norm(c.get("text"))
                if len(s) >= 8: items[s].append((c.get("uid"), n["nid"], c.get("text"), n["group"]))
    keys = list(items)
    grams = [{k[i:i + 5] for i in range(len(k) - 4)} for k in keys]
    inv = defaultdict(list)
    for i, gs_ in enumerate(grams):
        for gm in gs_: inv[gm].append(i)
    par = list(range(len(keys)))
    def root(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    for gm, ids in inv.items():
        if len(ids) > 50: continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                i, j = ids[a], ids[b]
                if root(i) != root(j) and len(grams[i] & grams[j]) / len(grams[i] | grams[j]) >= .8: par[root(i)] = root(j)
    clus = defaultdict(list)
    for i, k in enumerate(keys): clus[root(i)].extend(items[k])
    big = sorted((v for v in clus.values() if len({x[1] for x in v}) >= 3), key=lambda v: (-len({x[0] for x in v}), -len({x[1] for x in v})))
    W(f"他人评论（≥8 字）{sum(len(v) for v in items.values())} 条，去重后 {len(keys)} 种文本；跨 ≥3 帖的簇 {len(big)} 个，"
      f"其中涉及 ≥3 个账号的 {sum(len({x[0] for x in v}) >= 3 for v in big)} 个；最大簇 {len({x[0] for x in big[0]}) if big else 0} 个账号。\n\n")
    W("| # | 账号数 | 帖数 | 条数 | 帖所在组 | 例句（脱敏） |\n|---|---|---|---|---|---|\n")
    for i, v in enumerate(big[:15], 1):
        gr = Counter(g for _, g in {(x[1], x[3]) for x in v})
        W(f"| {i} | {len({x[0] for x in v})} | {len({x[1] for x in v})} | {len(v)} | " + "、".join(f"{GN.get(g, g)}{k}" for g, k in gr.most_common())
          + f" | {mask(v[0][2])} |\n")
    multi = [v for v in big if len({x[0] for x in v}) >= 3]
    W(interp(
        f"跨 ≥3 帖的同文/近似评论簇 {len(big)} 个，绝大多数只有 1–2 个账号（同一人或小号在多帖下贴同一段话）；≥3 个账号共用同一段文字的簇 {len(multi)} 个，最大 {len({x[0] for x in big[0]}) if big else 0} 个账号。"
        "这些多账号簇是打招呼套话、“哈哈哈”、自我介绍模板（“礼貌借楼，楼主优先”格式），另有一簇“免费介绍对象…关注私信我”是 3 个账号的红娘式拉人（导流正则没覆盖）。",
        "单账号多帖的簇是求偶者“借楼”贴自我介绍（N5，正常行为）。多个账号用同一套自我介绍格式，是互相抄模板（评论里有人说“想复制你的模板”）。"
        "红娘式拉人话术跨账号重复，和拆字暗号一样是导流方的批量操作，但规模只有 3 个账号。",
        "Jaccard 阈值 0.8 会漏掉改写较多的变体；8 字以下的短评（“蹲”“同求”）被排除，因为短句天然重复。首屏之外的评论看不到。",
        "事实数据层：簇数和最大簇账号数，可复查。报告里“拆字暗号之外没找到大批账号用同一段文字评论”以本表为依据，写成“首屏范围内未发现”。"))

    W("\n### 5.2 评论者跨帖复现（只描述）\n\n用户判定 N5：同一账号把自我介绍贴到多篇相亲帖下是追求者的正常行为，不作可疑特征。下表只描述规模。\n\n")
    cn = defaultdict(set); cg = defaultdict(set)
    for n in notes:
        for c in n["cs"]:
            if c["layer"] == "other" and c.get("uid"): cn[c["uid"]].add(n["nid"]); cg[c["uid"]].add(n["group"])
    W("| 组 | 该组帖下的评论者 | 出现在 ≥2 帖 | ≥3 帖 | ≥5 帖 |\n|---|---|---|---|---|\n")
    for g in GN:
        us = [u for u in cn if g in cg[u]]
        if us: W(f"| {GN[g]} | {len(us)} | " + " | ".join(pct(sum(len(cn[u]) >= k for u in us), len(us)) for k in (2, 3, 5)) + " |\n")
    both = sum({"dating", "control"} <= cg[u] for u in cn)
    W(f"\n全部 {len(cn)} 个评论者中，同时在相亲组和对照组帖下评论的 {both} 个。最多的一个账号出现在 {max(len(v) for v in cn.values())} 帖。\n\n")
    W("帖子发得越多，评论者重合越容易，跨组比较受各组帖子数影响，不做检验。\n\n")
    dus = [u for u in cn if "dating" in cg[u]]
    W(interp(
        f"相亲组帖下的 {len(dus)} 个评论者中，{sum(len(cn[u]) >= 3 for u in dus)} 个出现在 ≥3 帖、{sum(len(cn[u]) >= 5 for u in dus)} 个 ≥5 帖；对照组几乎没有跨帖评论者。",
        "找对象的人会搜同一批关键词，挨个在相亲帖下贴同一段自我介绍（“借楼”），广撒网提高被看到的机会。美食帖的读者看完就走，不会在多篇帖下留同样的话。",
        "少数高频账号也可能是中介在多帖下拉人（L3 拆字暗号就是这样），要看文本内容才能分开。",
        "事实数据层：描述规模。按用户判定 N5，不作可疑特征，不进打分；导流账号已在第 3 节按文本单独计数。"))

    # ---------- BH ----------
    q = multipletests([t["p"] for t in TESTS], method="fdr_bh")[1]
    for t, qq in zip(TESTS, q): t["q"] = qq
    text = "".join(s() if callable(s) else s for s in doc).replace("{NTEST}", str(len(TESTS)))
    text += ("## 局限\n\n- 首屏评论按热度排序，只是全部评论的一小部分；被删评论看不到。导流口令、套话计数都是下限，作者零回复是上限。\n"
             "- 分组按搜索关键词，不是人工标签。相亲组里混有真人帖，组间差异只能说明关键词组之间有差别。\n"
             "- 对照组只有 116 帖，置顶和导流在对照组很少，比值的 CI 很宽。\n"
             "- 正则是按已见文本写的，新变体会漏；样例和规则都应在扩到 1 万帖后复核。\n")
    open(f"{OUT}/comments.md", "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
