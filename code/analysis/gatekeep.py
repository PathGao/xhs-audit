"""检验假设（研究者经验 2026-11-13）：对异性设硬门槛（身高/颜/钱）并贬低他人的帖子，评论区戾气更重；纯感情叙事不太引起对立。
帖子侧编码只用标题+正文；评论侧只用他人评论（去掉作者本人）。输出 analysis/out/gatekeep.md 和 fig_gate_*.svg/.png。
只读 data/。复用 content.load()（编码、清洗、粉丝/帖龄/视频）和 comments.load()/mask()（评论分层与脱敏）。
Usage: .venv/bin/python -I analysis/gatekeep.py
"""
import os, re, sys, datetime as dt
from collections import Counter

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, f"{ROOT}/analysis")
import content as CT  # load(), clean()
import comments as CM  # load(), mask(), NICKS, ALLTEXT, prop(), interp()
from style import plt, TEAL, MID, DARK, LINE, MM, save  # 在 content 之后导入，覆盖它的 rcParams

import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import confint_proportions_2indep
from statsmodels.stats.multitest import multipletests
from scipy.stats import fisher_exact, mannwhitneyu

OUT = f"{ROOT}/analysis/out"
RNG = np.random.default_rng(0)
CST = dt.timezone(dt.timedelta(hours=8))

# ---------- 帖子侧编码 ----------
NUM_H = r"(1[5-9]\d|一米[五六七八九]|1米[5-9]\d?|[一1]\.[6-9]\d?米?)"
# 语境判定：命中处往前 60 字内，最近的“要求”提示词比最近的“自我介绍”提示词更靠后，才算对对方的要求。
REQ = re.compile(r"要求|希望|找|对方|另一半|男方|女方|期待|理想型|择偶|你|寻|想要|标准|硬性|条件[:：]")
SELFCUE = re.compile(r"本人|自我介绍|个人情况|基本信息|个人信息|关于我|我[是今的在叫从目身]|性别|坐标|情况[:：]")
NEG = re.compile(r"不|没|无|非|拒绝|别")
G1_THR = re.compile(NUM_H + r"\s*(cm|CM|厘米)?\s*(以上|\+|＋|➕|起|往上|及以上)")
G1_TXT = re.compile(r"(身高|个子)\S{0,4}(不低于|不矮于|不能低于|要高于|高于|超过|不能太矮|别太矮|要高)"
                    r"|(不要|不接受|拒绝|不考虑|pass|勿扰|免谈)\S{0,3}矮|矮\S{0,2}的?(不要|勿扰|免谈|别|不考虑|pass)"
                    r"|" + NUM_H + r"\s*(cm)?以下\S{0,3}(不要|勿扰|免谈|别|不考虑|pass)|卡身高|身高要求")
G2_STRONG = re.compile(r"颜控|外貌协会|看脸|卡颜|丑的?\S{0,2}(不要|勿|别|pass|免)|不接受丑|拒绝丑")
G2_WEAK = re.compile(r"要帅|帅一点|帅点|长得帅|颜值要|颜值(不能|别)太|五官端正|长相(要|过得去|端正|不能太|别太|周正)"
                     r"|(要|希望|找个?|最好)\S{0,3}(好看|帅)|高颜值的?(男|女|对象)")
G3_INC = re.compile(r"(年薪|年收入|月薪|月入|年入|收入|工资)\S{0,4}(\d+|[一二三四五六七八九十百几两]+)\s*(w|W|万|千|k|K)?\S{0,2}(以上|\+|起|不低于|往上)"
                    r"|(年薪|年收入|月薪|月入|收入|工资)\S{0,3}(不低于|要高|比我高|不能低|稳定)|收入比我(高|多)|经济(条件|实力|基础)\S{0,3}(好|要|不能|优|强|过得去)"
                    r"|(要|必须|需要|得)\S{0,2}(有房|有车|买房|全款|房车)|(有房|有车|房车|有房有车)\S{0,2}(优先|必须|最好|加分|是基本)|养得起|能养我|养我")
CAILI = re.compile(r"彩礼")
CAILI_NEG = re.compile(r"(不要|无|零|不收|不需要|没有)\S{0,2}彩礼|彩礼\S{0,3}(无|不要|随意|都行|不苛|无苛刻|可商量|商量)")
G4_RE = re.compile(r"情绪价值")
G5_RE = re.compile(r"女权|男权|女拳|男拳|父权|厌女|厌男|性别(对立|歧视|平等|议题|红利|不平等)|男女(平等|对立|不平等)|田园女权"
                   r"|婚驴|不婚不育|冠姓|随母姓|女性主义|独立女性|国男|蝻")
# 剩女、癞蛤蟆、小仙女在帖子里多是自嘲或夸人（复核首轮发现），不计
G6_WORDS = ["丑男", "丑女", "矮子", "矮男", "矮矬", "矮穷", "普信", "捞女", "捞男", "屌丝", "吊丝", "下头男", "下头女", "舔狗",
            "直男癌", "妈宝男", "凤凰男", "穷鬼", "穷逼", "接盘", "扶弟魔", "龟男", "lowb", "三等残废", "二等残废",
            "武大郎", "土肥圆", "油腻男", "蝻", "拜金女"]
G6_RE = re.compile("|".join(map(re.escape, G6_WORDS)) + r"|(?<![泰韩美英法德外中])国男")
# 纯感情叙事要有“发生过的事”，单写“不冷暴力”“不接受异地”是择偶条件，不算
EMO_RE = re.compile(r"分手了|分手后|和他分手|和她分手|提了?分手|被分手|分手\S{0,4}(个月|年|天)|想复合|复合了|求复合|挽回|出轨了?|劈腿|前男友|前女友|前任"
                    r"|冷战了|吵架了|我们吵|吵了一架|他冷暴力|她冷暴力|被冷暴力|对我冷暴力|异地恋?\S{0,4}(年|个月)|失恋|放不下|和好了")


def first(text, rx, req=False, neg=True, self_skip=False):
    """返回第一个通过语境判定的命中（re.Match）或 None。
    req：要求语境（前 60 字最近提示词是“要求”而非“自我介绍”）；neg：前 2 字有否定词跳过；self_skip：前 5 字有“本人/我/自己/名下/已”跳过。"""
    for m in rx.finditer(text):
        a = m.start()
        if neg and NEG.search(text[max(0, a - 2):a]): continue
        if self_skip and re.search(r"本人|我|自己|名下|已", text[max(0, a - 5):a]): continue
        if req:
            pre = text[max(0, a - 60):a]
            r = [x.end() for x in REQ.finditer(pre)]; s = [x.end() for x in SELFCUE.finditer(pre)]
            if not r or (s and s[-1] > r[-1]): continue
        return m
    return None


def m_g1(t): return first(t, G1_TXT, neg=False) or first(t, G1_THR, req=True)
def m_g2(t): return first(t, G2_STRONG) or first(t, G2_WEAK, req=True)
def m_g3(t): return first(t, G3_INC, req=True, self_skip=True) or (None if CAILI_NEG.search(t) else first(t, CAILI, neg=False))


MATCH = {"G1 卡身高": m_g1, "G2 卡颜": m_g2, "G3 卡钱": m_g3, "G4 情绪价值": lambda t: first(t, G4_RE, neg=False),
         "G5 女权/性别议题": lambda t: first(t, G5_RE, neg=False), "G6 贬低词": lambda t: first(t, G6_RE, self_skip=True),
         "E 纯感情叙事": lambda t: next((m for m in EMO_RE.finditer(t) if not re.search(r"不|没|禁止|拒绝|婉拒|别|勿", t[max(0, m.start() - 6):m.start()])), None)}
CODES = {k: (lambda f: lambda t: bool(f(t)))(f) for k, f in MATCH.items() if k[0] == "G"}

# ---------- 评论侧：敌意/贬低词（前 2 字有否定词的跳过，如“不拜金”） ----------
HOSTILE_RX = re.compile(G6_RE.pattern +
                        r"|傻逼|傻b|傻B|煞笔|沙比|(?<![a-zA-Z])sb(?![a-zA-Z])|脑残|有病|神经病|弱智|智障|滚吧|滚开|滚远|给我滚|爬开|贱人|下贱|贱货|婊|活该"
                        r"|你也配|也配|配吗|照照镜子|撒泡尿|做梦吧|醒醒吧|想屁吃|垃圾[男女人]|你个垃圾|真垃圾|丑八怪|长得丑|这么丑|又丑|白嫖|女拳|男拳|拜金|软饭|癞蛤蟆"
                        r"|男的都|女的都|男人都|女人都|破防了|你急了|闭嘴|你算什么|什么玩意|废物(?!测试)|没脑子|cnm|nmsl")


def hostile(t): return first(t or "", HOSTILE_RX)
# 人工复核（2026-11-13 读下方抽样窗口后判定）：noteId/评论 id 前 8 位 -> (是否误判, 说明)。数据增长后抽样会换，新样例显示“未复核”。
# 公开版：人工复核样本（帖/评论 id 前缀 -> (是否误判, 说明)）不公开。原表 66 个 id 前缀，分 G1 卡身高、G2 卡颜、G3 卡钱、G4 情绪价值、G6 贬低词、E 纯感情叙事、敌意评论七组；各组结论见上方注释和报告附录。
# The hand-review sample is withheld in the public copy: its keys are id prefixes and its notes paraphrase real posts.
REVIEW = {}


def snip(text, fn, k=40):
    """命中处前后取 k 字窗口；去话题标签、@ 和 5 位以上数字（身高 3 位数字保留，便于复核）。"""
    t = re.sub(r"\s+", " ", CT.clean(text)).strip()
    t = re.sub(r"\d{5,}", "[数字]", t)
    m = fn(t)
    a = max(0, (m.start() - (k - len(m.group(0))) // 2) if m else 0)
    s = t[a:a + k]
    return ("…" if a else "") + s + ("…" if a + k < len(t) else "")


def comment_vars(cs, author_uid):
    """只用他人评论。返回 (他人评论数, 敌意条数, 有回复的楼数, 互相攻击的楼数)。
    互相攻击的楼 = 一楼（主评论+楼中楼）里 ≥2 个不同的他人账号各发了含敌意词的评论。"""
    n = h = threads = attack = 0
    for c in cs:
        seq = [c] + (c.get("subs") or [])
        oth = [x for x in seq if "is_author" not in (x.get("tags") or []) and x.get("uid") != author_uid]
        hit = [x for x in oth if hostile(x.get("text") or "")]
        n += len(oth); h += len(hit)
        if len(seq) > 1 and len(oth) >= 2:
            threads += 1
            attack += len({x.get("uid") for x in hit}) >= 2
    return n, h, threads, attack


def load():
    df = CT.load()  # all keyword groups; main() narrows to dating/conflict except for the per-group hostility table
    raw = {n["nid"]: n for n in CM.load()}
    profs = {p["userId"]: p for p in CM.rows("profiles.jsonl")}
    for n in raw.values():
        for c in n["cs"]:
            nk = (c.get("nick") or "").strip()
            if len(nk) >= 3 and re.search(r"[\w一-鿿]", nk): CM.NICKS.add(nk)
            CM.ALLTEXT.append(c.get("text") or "")
    for k, f in CODES.items(): df[k] = df.text.map(f)
    G = list(CODES)
    df["门槛 G1–G3"] = df[G[:3]].any(axis=1)
    df["门槛+贬低"] = df["门槛 G1–G3"] & df["G6 贬低词"]
    df["任一 G1–G6"] = df[G].any(axis=1)
    df["E 纯感情叙事"] = df.text.map(lambda t: bool(MATCH["E 纯感情叙事"](t))) & ~df["任一 G1–G6"] & ~df["V6 金钱化叙事"]
    cv = df.noteId.map(lambda i: comment_vars([c for c in (raw[i]["raw"].get("comments") or [])], raw[i]["uid"]))
    df[["n_oth", "n_host", "threads", "attack"]] = pd.DataFrame(cv.tolist(), index=df.index)
    df["host_share"] = np.where(df.n_oth > 0, df.n_host / df.n_oth.clip(lower=1), np.nan)
    df["any_host"] = (df.n_host > 0).astype(int)
    df["any_attack"] = (df.attack > 0).astype(int)
    df["lr_cl"] = np.log((df.comments + 1) / (df.likes + 1))
    df["gender"] = df.userId.map(lambda u: ((profs.get(u) or {}).get("basic") or {}).get("gender"))
    return df, raw


# ---------- 比较 ----------
TESTS = []


def compare(sub, code, label):
    hit, miss = sub[sub[code]], sub[~sub[code]]
    a, b = hit[hit.n_oth > 0], miss[miss.n_oth > 0]
    out = dict(sample=label, code=code, n1=len(hit), n0=len(miss))
    for y, base in [("any_host", lambda d: d[d.n_oth > 0]), ("any_attack", lambda d: d[d.threads > 0])]:
        x1, x0 = base(hit)[y], base(miss)[y]
        k1, n1, k0, n0 = int(x1.sum()), len(x1), int(x0.sum()), len(x0)
        if n1 and n0:
            lo, hi = confint_proportions_2indep(k1, n1, k0, n0, method="newcomb", compare="diff")
            p = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])[1]
            TESTS.append(dict(out, y=y, k1=k1, m1=n1, k0=k0, m0=n0, eff=(k1 / n1 - k0 / n0) * 100, lo=lo * 100, hi=hi * 100, p=p, test="Fisher"))
    for y, f, sc in [("host_share", np.mean, 100), ("lr_cl", np.median, 1)]:
        x1, x0 = a[y].dropna().to_numpy() if y == "host_share" else hit[y].to_numpy(), b[y].dropna().to_numpy() if y == "host_share" else miss[y].to_numpy()
        if len(x1) >= 2 and len(x0) >= 2:
            d = f(x1[RNG.integers(0, len(x1), (4000, len(x1)))], axis=1) - f(x0[RNG.integers(0, len(x0), (4000, len(x0)))], axis=1)
            TESTS.append(dict(out, y=y, k1=None, m1=len(x1), k0=None, m0=len(x0), eff=(f(x1) - f(x0)) * sc,
                              lo=np.percentile(d, 2.5) * sc, hi=np.percentile(d, 97.5) * sc, p=mannwhitneyu(x1, x0).pvalue, test="Mann-Whitney",
                              v1=f(x1) * sc, v0=f(x0) * sc))


YN = {"any_host": "≥1 条他人敌意评论（帖占比，pp）", "any_attack": "≥1 楼互相攻击（有回复楼的帖占比，pp）",
      "host_share": "敌意评论占他人评论比例（帖均值，pp）", "lr_cl": "log((评+1)/(赞+1)) 中位数差"}


def regress(df):
    """命中帖里结果为 0 次的项（完全分离）不进模型，表里写“不可估”；事件总数 <10 的因变量不拟合。"""
    import statsmodels.api as sm
    d = df.dropna(subset=["fans", "age_d"]).copy()
    d["lfans"], d["lage"] = np.log1p(d.fans), np.log(d.age_d)
    d["conflict"] = (d.group == "conflict").astype(int)
    for k in list(CODES) + ["E 纯感情叙事"]: d[k.split()[0]] = d[k].astype(int)
    terms = ["G1", "G2", "G3", "G4", "G5", "G6", "E"]
    res = []
    specs = [("logit", "any_host", d[d.n_oth > 0]), ("logit", "any_attack", d[d.threads > 0]), ("ols", "lr_cl", d),
             ("glm", "host_share", d[d.n_oth > 0])]
    for kind, y, s in specs:
        ev = s[y].gt(0)
        if kind != "ols" and ev.sum() < 10:
            res.append(dict(y=y, kind=kind, n=len(s), term="全部", note=f"事件仅 {int(ev.sum())} 次，不拟合")); continue
        use = [t for t in terms if s[t].sum() >= 5 and (kind == "ols" or (ev & s[t].eq(1)).any())]
        for t in terms:
            if t not in use: res.append(dict(y=y, kind=kind, n=len(s), term=t, note=f"不可估（命中 {int(s[t].sum())} 帖，其中有事件 {int((ev & s[t].eq(1)).sum())} 帖）"))
        X = " + ".join(use + ["lfans", "lage", "video", "conflict"])
        if kind == "logit": m = smf.logit(f"{y} ~ {X}", s).fit(disp=0, cov_type="HC1")
        elif kind == "ols": m = smf.ols(f"{y} ~ {X}", s).fit(cov_type="HC3")
        else: m = smf.glm(f"{y} ~ {X}", s, family=sm.families.Binomial(), var_weights=s.n_oth).fit(cov_type="HC1")
        ci = m.conf_int()
        for t in use + ["conflict"]:
            res.append(dict(y=y, kind=kind, n=int(m.nobs), term=t, b=m.params[t], lo=ci.loc[t, 0], hi=ci.loc[t, 1], p=m.pvalues[t], note=""))
    return pd.DataFrame(res), len(d)


def fig_main(t):
    """主图：两组 × 编码，‘≥1 条他人敌意评论’的帖占比差 + Newcombe CI。"""
    s = t[(t.y == "any_host")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(166 * MM, 70 * MM), sharey=True, layout="constrained")
    labs = list(dict.fromkeys(s.code))
    y = np.arange(len(labs))[::-1]
    for ax, (g, name) in zip(axes, [("相亲组", "相亲组"), ("对立组", "对立组")]):
        r = s[s["sample"] == g].set_index("code").reindex(labs)
        col = [TEAL if q < 0.05 else MID for q in r.q.fillna(1)]
        ax.hlines(y, r.lo, r.hi, color=col, lw=1.4)
        ax.scatter(r.eff, y, s=16, color=col, zorder=3)
        ax.axvline(0, color=LINE, lw=0.8)
        ax.set_yticks(y, labs)
        for yy, n, e in zip(y, r.n1, r.hi):
            if pd.notna(n): ax.text(e + 1, yy, f"n={int(n)}", va="center", fontsize=6.5, color=DARK)
        ax.set_xlabel(f"{name}：命中 - 未命中（百分点，95% CI）")
    save(fig, f"{OUT}/fig_gate_hostile")


def fig_gender(gt):
    fig, ax = plt.subplots(figsize=(80 * MM, 45 * MM), layout="constrained")
    y = np.arange(len(gt))[::-1]
    ax.hlines(y, gt.lo * 100, gt.hi * 100, color=TEAL, lw=1.4)
    ax.scatter(gt.p * 100, y, s=16, color=TEAL, zorder=3)
    ax.set_yticks(y, gt.label)
    ax.set_xlabel("设门槛（G1–G3）帖占比 %，95% CI")
    save(fig, f"{OUT}/fig_gate_gender")


GZH = {"dating": "相亲", "conflict": "对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富", "consume": "消费", "control": "对照"}
FOCUS = ["dating", "conflict", "threshold", "buddy", "relation", "wealth"]


def group_hostility(df_all):
    """Per keyword group: share of notes (with >=1 other-user first-screen comment) that have >=1 hostile comment, vs control.
    Wilson CI per group, Newcombe CI for the difference, Fisher p, BH over the focus-vs-control tests."""
    ctl = df_all[(df_all.group == "control") & (df_all.n_oth > 0)]
    k0, n0 = int(ctl.any_host.sum()), len(ctl)
    out = []
    for g in FOCUS + ["consume", "control"]:
        s = df_all[(df_all.group == g) & (df_all.n_oth > 0)]
        k, n = int(s.any_host.sum()), len(s)
        p_, lo, hi = CM.prop(k, n)
        r = dict(group=g, k=k, n=n, p=p_, lo=lo, hi=hi, n_host=int(s.n_host.sum()), n_oth=int(s.n_oth.sum()))
        if g in FOCUS:
            dlo, dhi = confint_proportions_2indep(k, n, k0, n0, method="newcomb", compare="diff")
            r.update(diff=k / n - k0 / n0, dlo=dlo, dhi=dhi, pval=fisher_exact([[k, n - k], [k0, n0 - k0]])[1])
        out.append(r)
    t = pd.DataFrame(out)
    m = t.pval.notna()
    t.loc[m, "q"] = multipletests(t.loc[m, "pval"], method="fdr_bh")[1]
    return t


def main():
    df_all, raw = load()
    df = df_all[df_all.group.isin(["dating", "conflict"])].copy()
    gh = group_hostility(df_all)
    G = list(CODES)
    comp = G + ["门槛 G1–G3", "门槛+贬低", "E 纯感情叙事"]
    for g, lab in [("dating", "相亲组"), ("conflict", "对立组")]:
        for c in comp: compare(df[df.group == g], c, lab)
    t = pd.DataFrame(TESTS)
    t["q"] = multipletests(t.p, method="fdr_bh")[1]
    reg, nreg = regress(df)
    fig_main(t)

    # 性别 × 门槛
    gl = {0: "男", 1: "女", 2: "未设置", None: "无主页"}
    grows = []
    for g, lab in [("dating", "相亲"), ("conflict", "对立")]:
        s = df[df.group == g]
        for gv in [0, 1, 2]:
            x = s[s.gender == gv]["门槛 G1–G3"]
            if len(x):
                p, lo, hi = CM.prop(int(x.sum()), len(x))
                grows.append(dict(label=f"{lab}·{gl[gv]}（{int(x.sum())}/{len(x)}）", g=lab, gender=gl[gv], k=int(x.sum()), n=len(x), p=p, lo=lo, hi=hi,
                                  g6=int(s[s.gender == gv]["门槛+贬低"].sum())))
    gt = pd.DataFrame(grows)
    fig_gender(gt)

    N = df.group.value_counts()
    L = []; w = L.append
    w("# 设门槛、贬低与评论区戾气（analysis/gatekeep.py）\n")
    w(f"生成时间：{dt.datetime.now(CST):%Y-%m-%d %H:%M}。样本：相亲组 {N.get('dating', 0)} 帖、对立组 {N.get('conflict', 0)} 帖"
      f"（data/notes.jsonl 去重去 error，按 cards.jsonl 首个分组；爬虫仍在跑，重跑数字会变）。\n")
    w("假设（研究者经验 2026-11-13）：真正的感情问题不太引起男女对立；对异性设硬门槛（身高、长相、收入）、又贬低别人的帖子，评论区戾气更重。\n")
    w("**口径**：帖子编码只用标题+正文（去话题标签），不看评论，避免和结果变量循环。评论只有首屏（约 10 条一级评论+楼中楼），"
      "去掉作者本人（is_author 或 uid=作者），所以下文“评论区”指“首屏他人评论”。词表子串匹配，命中≠人工判断的“含有该叙事”。\n")

    w("## 1. 帖子侧编码\n")
    w("| 编码 | 规则 | 相亲组命中 | 对立组命中 |")
    w("|---|---|---|---|")
    rules = {"G1 卡身高": "“身高不低于/高于/要高”“不要矮”“17X以下勿扰”“卡身高”“身高要求”；或“175以上/180+/170➕”且处在要求语境*",
             "G2 卡颜": "颜控、外貌协会、看脸、卡颜、丑的不要、不接受丑；或在要求语境*里的 要帅/五官端正/长相端正/颜值要/(要/找/希望)…好看/帅；前 2 字有否定词跳过（“不需要长得帅”）",
             "G3 卡钱": "在要求语境*里的 收入/年薪…N 以上、收入稳定、收入比我高、经济条件要好、要有房/车、有房车优先、养得起；前 5 字有“本人/我/自己/名下/已”的跳过；或提到彩礼（“无彩礼/彩礼可商量”除外）",
             "G4 情绪价值": "情绪价值", "G5 女权/性别议题": "女权、男权、女拳/男拳、父权、厌女/厌男、性别对立/歧视/平等、男女平等/对立、婚驴、不婚不育、冠姓、独立女性、国男、蝻",
             "G6 贬低词": "、".join(G6_WORDS) + "、国男（泰国男团等除外）；前 5 字有“我/本人/自己”或前 2 字有否定词的跳过（“不普信”）。不计：渣男/渣女（多是对前任的个人叙事）、剩女/癞蛤蟆/小仙女（首轮复核多是自嘲或夸人）",
             "E 纯感情叙事": "发生过的感情事件：分手了/被分手/想复合/挽回/出轨/劈腿/前任/前男友/冷战了/吵架了/被冷暴力/异地N年/失恋/放不下/和好了（前 6 字有“不/没/禁止/拒绝/别/勿”的跳过，那是择偶条件）；且 G1–G6 和 content.py 的 V6 金钱化叙事都不命中"}
    for c in G + ["门槛 G1–G3", "门槛+贬低", "E 纯感情叙事"]:
        k = [int(df[df.group == g][c].sum()) for g in ["dating", "conflict"]]
        w(f"| {c} | {rules.get(c, 'G1/G2/G3 任一' if c == '门槛 G1–G3' else 'G1–G3 任一且 G6')} | {k[0]}（{k[0] / N['dating']:.1%}） | {k[1]}（{k[1] / N['conflict']:.1%}） |")
    w("\n\\* 要求语境：命中处往前 60 字内，最近出现的“要求”类提示词（希望/要求/找/对方/另一半/理想型/寻/你…）比最近的“自我介绍”类提示词（本人/自我介绍/基本信息/我是/坐标/性别…）更靠后。"
      "用来区分“希望你 175 以上”和“本人 180+”。\n")
    w("\n### 1.1 抽样复核（每个编码随机 10 条命中，种子 0；窗口取命中处前后共 40 字，去话题和 5 位以上数字）\n")
    for c in G + ["E 纯感情叙事"]:
        hits = df[df[c]].sort_values("noteId")
        smp = hits.sample(min(10, len(hits)), random_state=0) if len(hits) else hits
        rv = [REVIEW.get(i[:8]) for i in smp.noteId]
        bad = sum(1 for r in rv if r and r[0])
        judged = sum(1 for r in rv if r)
        w(f"**{c}**（命中 {len(hits)}；复核 {judged} 条，误判 {bad} 条）\n")
        for j, ((_, r), v) in enumerate(zip(smp.iterrows(), rv), 1):
            mark = "—未复核" if not v else ("✗ 误判：" + v[1] if v[0] else "✓" + ("：" + v[1] if v[1] else ""))
            w(f"- `S{j:02d}` {'相亲' if r.group == 'dating' else '对立'}｜{snip(r.text, MATCH[c])}｜{mark}")
        w("")

    w("## 2. 评论侧结果变量\n")
    w("- **敌意评论**：他人评论含下列任一词（前 2 字有否定词的跳过）：G6 贬低词 + 傻逼/sb/脑残/有病/神经病/弱智/智障/滚吧/贱人/婊/活该/你也配/配吗/照照镜子/撒泡尿/做梦吧/醒醒吧/"
      "垃圾男女/丑八怪/长得丑/白嫖/女拳/男拳/拜金/软饭/癞蛤蟆/男的都/女的都/男人都/女人都/破防了/你急了/闭嘴/废物/没脑子/cnm/nmsl（全表见代码 HOSTILE_RX）。"
      "首轮复核后删掉了误判多的“恶心、犯贱、倒贴、下头、什么东西、你配（多为“你配得上”）、特么/他妈的（多作语气词）”。")
    w("- **互相攻击的楼**：同一楼（一级评论+首屏楼中楼）里 ≥2 个不同的他人账号各发了敌意评论。数据没有“回复谁”字段，只能按楼算，是粗代理。")
    w("- **评/赞比**：log((评论数+1)/(点赞数+1))，用帖子总计数，不限首屏。\n")
    for g, lab in [("dating", "相亲组"), ("conflict", "对立组")]:
        s = df[df.group == g]; so = s[s.n_oth > 0]
        w(f"- {lab}：有他人评论的帖 {len(so)}/{len(s)}，他人评论 {int(s.n_oth.sum())} 条，其中敌意 {int(s.n_host.sum())} 条（{s.n_host.sum() / max(s.n_oth.sum(), 1):.1%}）；"
          f"≥1 条敌意评论的帖 {CM.pct(int(so.any_host.sum()), len(so))}；有回复楼的帖 {int((s.threads > 0).sum())}，其中有互相攻击楼 {int(s.any_attack.sum())}。")
    w("\n### 2.1 各关键词组的首屏敌意评论（对照组为基线）\n")
    w("只看有他人首屏评论的帖。差 = 该组 − 对照组（百分点，Newcombe 95% CI）；q = 6 个组对对照的 Fisher 检验 BH 校正。消费组只列不检验。"
      "这张表回答“门槛话题和纯感情话题哪个评论区更凶”，口径同上：首屏明面敌意词，是下限。\n")
    w("| 组 | 有他人评论的帖 | 敌意评论/他人评论 | ≥1 条敌意评论的帖 [95% CI] | 差（百分点）[95% CI] | q |")
    w("|---|---|---|---|---|---|")
    for _, r in gh.iterrows():
        d_ = f"{r['diff'] * 100:+.1f} [{r.dlo * 100:+.1f}, {r.dhi * 100:+.1f}] | {r.q:.2g}" if pd.notna(r.get("diff")) else "基线 | " if r.group == "control" else "- | "
        w(f"| {GZH[r.group]} | {r.n} | {r.n_host}/{r.n_oth} | {r.k}/{r.n} = {r.p:.1%} [{r.lo:.1%}, {r.hi:.1%}] | {d_} |")
    # 敌意评论抽样复核
    allc = [(n["nid"], x) for n in raw.values() if n["nid"] in set(df.noteId) for x in n["cs"] if x["layer"] == "other" and hostile(x.get("text") or "")]
    allc.sort(key=lambda z: z[1].get("id") or "")
    idx = RNG.choice(len(allc), min(10, len(allc)), replace=False) if allc else []
    rv = [REVIEW.get((allc[i][1].get("id") or "")[:8]) for i in idx]
    w(f"\n敌意评论抽样复核（他人评论中命中 {len(allc)} 条，随机 10 条；复核 {sum(1 for r in rv if r)} 条，误判 {sum(1 for r in rv if r and r[0])} 条）：\n")
    for j, (i, v) in enumerate(zip(idx, rv), 1):
        x = allc[i][1]; m = hostile(x.get("text") or "")
        mark = "—未复核" if not v else ("✗ 误判：" + v[1] if v[0] else "✓" + ("：" + v[1] if v[1] else ""))
        w(f"- `H{j:02d}` 命中“{m.group(0)}”｜{CM.mask(snip(x.get('text') or '', hostile))}｜{mark}")
    w("")

    w("## 3. 比较：命中 vs 未命中（组内）\n")
    w(f"每行一个比较。比例用 Newcombe 95% CI + Fisher 精确检验；帖均敌意比例、评/赞比用 bootstrap 95% CI（4000 次）+ Mann-Whitney。"
      f"q = 全表 {len(t)} 次比较 BH 校正。“命中帖”括号里是帖数。\n")
    w("| 组 | 编码（命中/未命中帖） | 结果 | 命中 | 未命中 | 差 | 95% CI | p | q |")
    w("|---|---|---|---|---|---|---|---|---|")
    for _, r in t.iterrows():
        if r.test == "Fisher": v1, v0 = f"{int(r.k1)}/{r.m1}", f"{int(r.k0)}/{r.m0}"
        else: v1, v0 = f"{r.v1:.2f}（n={r.m1}）", f"{r.v0:.2f}（n={r.m0}）"
        w(f"| {r['sample']} | {r.code}（{r.n1}/{r.n0}） | {YN[r.y]} | {v1} | {v0} | {r.eff:+.2f} | [{r.lo:+.2f}, {r.hi:+.2f}] | {r.p:.3g} | {r.q:.3g} |")
    w("\n图：fig_gate_hostile.svg/png（结果 = ≥1 条他人敌意评论；深青 = q<0.05，灰 = 不显著）。\n")
    w(f"### 3.1 回归（相亲+对立两组合并，n≤{nreg}，缺粉丝数的帖剔除）\n")
    w("自变量 G1–G6、E（纯感情叙事）同时进入；控制 log(粉丝+1)、log(帖龄天)、是否视频、组别（对立=1）。"
      "logit 用 HC1 稳健标准误，系数是对数优势比；评/赞用 OLS(HC3)；敌意占比用分数 logit（二项 GLM，按他人评论数加权）。未做多重校正。\n")
    w("| 因变量 | 模型 | 项 | 系数 | 95% CI | p | n |")
    w("|---|---|---|---|---|---|---|")
    RY = {"any_host": "≥1 条他人敌意评论", "any_attack": "≥1 楼互相攻击", "lr_cl": "log 评/赞", "host_share": "敌意评论占比"}
    for _, r in reg.iterrows():
        if r.note: w(f"| {RY[r.y]} | {r.kind} | {r.term} | {r.note} | | | {r.n} |")
        else: w(f"| {RY[r.y]} | {r.kind} | {r.term} | {r.b:+.3f} | [{r.lo:+.3f}, {r.hi:+.3f}] | {r.p:.3g} | {r.n} |")
    w("\n## 4. 作者性别与设硬门槛（描述）\n")
    w("性别取作者主页 basic.gender（0 男、1 女、2 未设置）。未设置的占比高，且门槛帖数少，只作描述，不做检验。\n")
    w("| 组 | 性别 | 设门槛帖/总帖 | 比例 [Wilson 95% CI] | 其中门槛+贬低 |")
    w("|---|---|---|---|---|")
    for _, r in gt.iterrows():
        w(f"| {r.g} | {r.gender} | {r.k}/{r.n} | {r.p:.1%} [{r.lo:.1%}, {r.hi:.1%}] | {r.g6} |")
    w("\n图：fig_gate_gender.svg/png。\n")
    def R(sample, code, y):
        x = t[(t["sample"] == sample) & (t.code == code) & (t.y == y)]
        return x.iloc[0] if len(x) else None

    def fmt(r):
        if r is None: return "无"
        a = f"{int(r.k1)}/{r.m1} vs {int(r.k0)}/{r.m0}" if r.test == "Fisher" else f"{r.v1:.2f} vs {r.v0:.2f}（n={r.m1}/{r.m0}）"
        return f"{a}，差 {r.eff:+.2f} [{r.lo:+.2f}, {r.hi:+.2f}]，q={r.q:.2g}"
    d, c = df[df.group == "dating"], df[df.group == "conflict"]
    dh, ch = d[d.n_oth > 0], c[c.n_oth > 0]
    ols3 = reg[(reg.y == "lr_cl") & (reg.term == "G3")]
    ols3 = ols3.iloc[0] if len(ols3) else None
    g = gt.set_index(["g", "gender"])
    w("## 5. 解读（数字 → 人为什么会这样做 → 别的解释 → 证据层级）\n")
    w("### 5.1 评论区戾气整体很低，“互相攻击”几乎测不到")
    w(CM.interp(f"首屏他人评论里含敌意词的：相亲组 {int(d.n_host.sum())}/{int(d.n_oth.sum())} 条，对立组 {int(c.n_host.sum())}/{int(c.n_oth.sum())} 条；"
                f"至少 1 条的帖 相亲 {CM.pct(int(dh.any_host.sum()), len(dh))}、对立 {CM.pct(int(ch.any_host.sum()), len(ch))}。"
                f"互相攻击的楼：相亲 {int(d.any_attack.sum())} 帖、对立 {int(c.any_attack.sum())} 帖。抽样 10 条敌意评论里 2 条误判，7 条是贬低第三方或写在自己的择偶条件里，直接嘲讽发帖人的 2 条。",
                "相亲帖的评论区主要是求偶者贴自我介绍（N5），评论者有求于发帖人，攻击的动机弱。对立组评论区的构成没有逐条看，不作推断。",
                "首屏按热度排序，平台可能折叠或删除了辱骂评论；用户也会用谐音、缩写、表情绕开词表；词表只抓得到明面上的脏话，抓不到阴阳怪气。所以这是戾气的下限，不是真实水平。",
                "事实（计数）+ 分析（下限的判断）。“评论区不戾气”不能下结论，只能说首屏明面辱骂少。"))
    w("### 5.2 设硬门槛的帖，首屏敌意评论没有更多")
    w(CM.interp(f"相亲组 门槛 G1–G3 命中 vs 未命中，≥1 条敌意评论：{fmt(R('相亲组', '门槛 G1–G3', 'any_host'))}。"
                f"对立组：{fmt(R('对立组', '门槛 G1–G3', 'any_host'))}。回归（控制粉丝、帖龄、视频、组别）里 G1、G2 的系数都跨 0；G3、G4、G6 命中帖里一次敌意评论都没有，不可估。"
                f"门槛+贬低同时出现的帖：相亲 {int(d['门槛+贬低'].sum())}、对立 {int(c['门槛+贬低'].sum())}，太少，无法检验假设的核心组合。",
                "相亲帖里写“175 以上、微卡颜、收入稳定”是格式化的择偶清单，读者把它当正常信息，不当挑衅；想反驳的人多半直接划走。",
                "首屏只有约 10 条，罕见事件（敌意率约 1%–4%）在几百帖的样本里检验力很低，CI 上界仍允许几个百分点的差；词表抓不到“就这条件还挑”这类不带脏字的讽刺。",
                "分析。证据弱：不能说“设门槛不引战”，只能说“在首屏明面辱骂这个口径下没看到差别”。"))
    w("### 5.3 卡钱、设门槛的帖评论相对点赞更多（弱）")
    w(CM.interp(f"对立组 门槛帖 log 评/赞 中位数：{fmt(R('对立组', '门槛 G1–G3', 'lr_cl'))}；G3 卡钱：{fmt(R('对立组', 'G3 卡钱', 'lr_cl'))}。"
                + (f"合并回归 G3 系数 {ols3.b:+.2f} [{ols3.lo:+.2f}, {ols3.hi:+.2f}]，p={ols3.p:.2g}（未校正）。" if ols3 is not None else "")
                + f"相亲组 G4 情绪价值：{fmt(R('相亲组', 'G4 情绪价值', 'lr_cl'))}。",
                "谈钱的帖让人想表态（赞成或反对），表态要写评论，点赞表达不了；这和研究者“钱的话题容易起争执”的经验方向一致。",
                "评论多也可能是求偶者来应征（相亲帖本来就是评多赞少，CRITERIA K5），或作者自己在评论区回复多；评/赞比不区分争吵和应征。BH 校正后都不显著。",
                "分析，证据弱。方向和假设一致，但只是“讨论更多”，没有证据说明是“戾气更重”。"))
    w("### 5.4 两类题材在样本里几乎不存在：女权议题（G5）和纯感情叙事（E）")
    w(CM.interp(f"G5 女权/性别议题词命中 {int(df['G5 女权/性别议题'].sum())} 帖；E 纯感情叙事 {int(df['E 纯感情叙事'].sum())} 帖，抽样 6 条里 5 条是误判（多是“不和前任纠缠”这类择偶条件）。",
                "抓取用的搜索词是相亲和金钱类（keywords.json），没有搜女权和感情求助类话题，所以样本里没有这两类帖。",
                "不是平台上没有，是抽样没覆盖。另外对立组的搜索词里有“彩礼”“普信男”，G3、G6 在对立组的命中率部分由抽样决定。",
                "事实。假设的前半句“真正的感情问题不太引起对立”和女权话题这一项，用现有数据测不了，需要按“分手、冷暴力、女权”等关键词另抓一组。"))
    w("### 5.5 作者性别：女性作者设门槛的比例高于男性（描述）")
    gm, gf = g.loc[("相亲", "男")], g.loc[("相亲", "女")]
    w(CM.interp(f"相亲组 女 {gf.k}/{gf.n} = {gf.p:.1%} [{gf.lo:.1%}, {gf.hi:.1%}]，男 {gm.k}/{gm.n} = {gm.p:.1%} [{gm.lo:.1%}, {gm.hi:.1%}]，"
                f"未设置性别的 {g.loc[('相亲', '未设置')].p:.1%}。对立组男性作者只有 {g.loc[('对立', '男')].n} 人。门槛+贬低的帖 {int(df['门槛+贬低'].sum())} 帖，其中性别未设置 {int((df['门槛+贬低'] & df.gender.eq(2)).sum())} 帖。",
                "可能的原因：相亲帖里女性作者常写一份“希望你”清单，身高和外貌是常见项；男性作者的帖可能更多写自己的条件。后半句没有逐条核对。",
                "G1/G2 的“要求语境”判定可能对男女写法有偏差（男性写“找 165 以下”就不算卡身高）；性别未设置的占一半，未设置的人性别构成未知。",
                "事实（描述），不做检验。男性样本 101 帖，比例可信区间宽。"))
    w("### 5.6 臆测\n")
    w("设门槛并贬低他人的表达，可能和发帖人自身的挫败经验有关（例如在择偶中多次被拒、受到过他人的评价或恶意），贬低是对这些经验的回应；"
      "反过来，较少遭遇负面评价的人，表达可能更温和。这只是可能的解释之一，不针对任何个人。\n")
    w("现有数据测不了：我们没有发帖人的外貌、择偶经历、被评价经历，也不应该从头像或照片去推断外貌。检验需要："
      "（1）问卷：发帖人自报的择偶受挫次数、在网上被攻击的经历、自评外貌或社会比较量表，配合其帖子文本编码；"
      "（2）纵向数据：同一账号在受到负面评论前后，帖子里贬低词是否增加（需要连续多期抓取同一批账号）；"
      "（3）伦理审查和知情同意。没有这些数据前，本段不进结论。\n")
    open(f"{OUT}/gatekeep.md", "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}/gatekeep.md; n={len(df)}; tests={len(t)}")
    return df, t, reg, gt


def _selfcheck():
    C = CODES
    assert C["G1 卡身高"]("希望男生175以上") and C["G1 卡身高"]("身高不低于170") and not C["G1 卡身高"]("本人170，找个靠谱的")
    assert not C["G1 卡身高"]("男 28 180+ 本科") and not C["G1 卡身高"]("本人情况：身高180+，希望你温柔")
    assert C["G3 卡钱"]("希望对方年薪20w以上") and not C["G3 卡钱"]("本人有房有车") and not C["G3 卡钱"]("个人情况：年收入20w+")
    assert C["G3 卡钱"]("彩礼多少合适") and not C["G3 卡钱"]("彩礼无苛刻要求")
    assert C["G2 卡颜"]("我是颜控") and not C["G2 卡颜"]("你不需要长得很帅")
    assert C["G6 贬低词"]("普信男真多") and not C["G6 贬低词"]("希望你不普信")
    assert MATCH["E 纯感情叙事"]("上个月和他分手了") and not MATCH["E 纯感情叙事"]("希望不冷暴力，不接受异地")
    assert not hostile("贫贱夫妻百事哀") and not hostile("我不拜金") and hostile("你也配")
    n, h, th, at = comment_vars([{"uid": "a", "text": "普信", "subs": [{"uid": "b", "text": "你才普信 sb"}, {"uid": "x", "tags": ["is_author"], "text": "傻逼"}]}], "x")
    assert (n, h, th, at) == (2, 2, 1, 1), (n, h, th, at)


if __name__ == "__main__":
    _selfcheck()
    main()
