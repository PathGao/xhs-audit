# v8 cross-model check of the women-vs-men main line (analysis/cross_v8.py -> data/cross_v8.jsonl). Ids: "v8.x.<...>".
# Sample: every men's on-topic post + the same number of women's on-topic posts (random within keyword group, in
# proportion to the women's group mix). Sample frame and author gender are those of the stored Haiku pass.
# Items (same definitions as regs/sym.py):
#   same: pay.man / prove.man / judge.woman / pursue.man   (relationship script; denominator: posts where the model filled the role)
#   ask:  ask.pay / ask.prove / ask.pursue (author argues the OTHER sex should hold it), ask.judge (author argues OWN side chooses)
#   gripe.pay (men: author complains about / opposes the man paying)
#   ask/gripe denominator: posts where the model filled the role and the stance judgment kept its quote.
#   Haiku claim = data/claim_v8.jsonl (on Haiku's script); Sonnet claim = re-judged on Sonnet's own script.
# Per item: v8.x.<item>.<h|s>.<f|m|d>   h = Haiku, s = Sonnet; d = women minus men (Newcombe 95% interval)
#           v8.x.<item>.shift.<f|m>     Sonnet share minus Haiku share, same posts (paired bootstrap 95% interval)
#           v8.x.<item>.dd              Sonnet's women-men gap minus Haiku's (paired bootstrap 95% interval)
#           v8.x.<item>.kappa.<f|m>     Cohen kappa Haiku vs Sonnet on the per-post value (k = raw agreement)
#             same items: the 4-valued slot (男/女/双方/未涉及); ask/gripe: the yes/no indicator on posts both models could judge
def register(reg, H, why):
    import json, math, os
    root = os.environ.get("XHS_ROOT", ".")
    path = f"{root}/data/cross_v8.jsonl"
    if not os.path.exists(path): return
    import numpy as np
    from collections import Counter
    P = H["P"]
    H["FAM_EXTRA"].append(("v8.x.", "27 v8：男女对照换 Sonnet 复判"))
    rows = [json.loads(l) for l in open(path) if l.strip()]
    OPP = {"女": "男", "男": "女"}
    GS = {"f": "女", "m": "男"}
    B, SEED = 2000, 20261128

    def same(slot, val):
        def f(r, m):
            v = r[m]["script"][slot]
            return None if v == "未涉及" else v == val
        return f

    def stance(slot, who, st):
        def f(r, m):
            if r[m]["script"][slot] == "未涉及": return None
            c = (r["claim_haiku" if m == "haiku" else "claim_sonnet"] or {}).get(slot)
            if c is None or c["stance"] == "丢弃": return None
            want = OPP[r["gender"]] if who == "other" else r["gender"]
            return c["who"] == want and c["stance"] == st
        return f

    ITEMS = [("pay.man", "出钱的是男方", same("s_pay", "男"), "s_pay"), ("prove.man", "先证明自己的是男方", same("s_prove", "男"), "s_prove"),
             ("judge.woman", "评判者是女方", same("s_judge", "女"), "s_judge"), ("pursue.man", "主动的是男方", same("s_pursue", "男"), "s_pursue"),
             ("ask.pay", "作者主张对方出钱", stance("s_pay", "other", "主张"), None),
             ("ask.prove", "作者主张对方先证明自己", stance("s_prove", "other", "主张"), None),
             ("ask.pursue", "作者主张对方主动", stance("s_pursue", "other", "主张"), None),
             ("ask.judge", "作者主张由自己一方来挑", stance("s_judge", "self", "主张"), None),
             ("gripe.pay", "作者抱怨或反对自己一方出钱", stance("s_pay", "self", "抱怨或反对"), None)]

    def sub(g): return [r for r in rows if r["gender"] == g]

    def share(xs, ind, m):
        v = [a for a in (ind(r, m) for r in xs) if a is not None]
        return P(sum(v), len(v))

    def diff(a, b):
        if not a["n"] or not b["n"]: return dict(v=float("nan"), n=min(a["n"], b["n"]))
        d = a["v"] - b["v"]
        lo = d - math.sqrt((a["v"] - a["lo"]) ** 2 + (b["hi"] - b["v"]) ** 2)
        hi = d + math.sqrt((a["hi"] - a["v"]) ** 2 + (b["v"] - b["lo"]) ** 2)
        return dict(v=d, lo=lo, hi=hi, n=min(a["n"], b["n"]))

    def arr(xs, ind):
        """per post: (haiku indicator, sonnet indicator) as float with nan for 'not in denominator'."""
        a = np.array([[np.nan if (v := ind(r, m)) is None else float(v) for m in ("haiku", "sonnet")] for r in xs])
        return a.reshape(-1, 2)

    def rate(a):  # a: (..., n, 2) -> per model share, ignoring nan
        return np.nansum(a, -2) / np.sum(~np.isnan(a), -2)

    def boot(fn, *arrs):
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(B):
            bs.append(fn(*[x[rng.integers(0, len(x), len(x))] for x in arrs]))
        bs = np.array(bs); bs = bs[~np.isnan(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (float("nan"),) * 2
        return float(lo), float(hi)

    def shift(g, ind):
        a = arr(sub(g), ind)
        f = lambda x: (lambda r: r[1] - r[0])(rate(x))
        lo, hi = boot(f, a)
        both = int(np.sum(~np.isnan(a).any(1)))
        return dict(v=float(f(a)), lo=lo, hi=hi, n=both)

    def dd(ind):
        af, am = arr(sub("女"), ind), arr(sub("男"), ind)
        f = lambda x, y: (lambda rf, rm: (rf[1] - rm[1]) - (rf[0] - rm[0]))(rate(x), rate(y))
        lo, hi = boot(f, af, am)
        return dict(v=float(f(af, am)), lo=lo, hi=hi, n=min(len(af), len(am)))

    def kappa(a, b):
        n = len(a)
        if not n: return dict(v=float("nan"), n=0, k=float("nan"))
        po = sum(x == y for x, y in zip(a, b)) / n
        ca, cb = Counter(a), Counter(b)
        pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
        return dict(v=(po - pe) / (1 - pe) if pe < 1 else float("nan"), n=n, k=po)

    def kap(g, ind, slot):
        xs = sub(g)
        if slot: return kappa([r["haiku"]["script"][slot] for r in xs], [r["sonnet"]["script"][slot] for r in xs])
        pairs = [(ind(r, "haiku"), ind(r, "sonnet")) for r in xs]
        pairs = [p for p in pairs if None not in p]
        return kappa([p[0] for p in pairs], [p[1] for p in pairs])

    for item, lab, ind, slot in ITEMS:
        p = f"v8.x.{item}."
        how = "分母：该模型写到这一角色的帖" if slot else "分母：该模型写到这一角色、且态度判断保留了证据句的帖"
        for m, zm in (("haiku", "Haiku"), ("sonnet", "Sonnet")):
            t = m[0]
            f = lambda ind=ind, m=m: share(sub("女"), ind, m)
            mm = lambda ind=ind, m=m: share(sub("男"), ind, m)
            reg(p + f"{t}.f", "pct", f"男女对照复判样本，{zm} 判，女作者切题帖：{lab}（{how}；模型判断）", f)
            reg(p + f"{t}.m", "pct", f"男女对照复判样本，{zm} 判，男作者切题帖：{lab}（{how}；模型判断）", mm)
            reg(p + f"{t}.d", "pp", f"男女对照复判样本，{zm} 判：{lab}，女作者帖减男作者帖（Newcombe 95% 区间）", lambda f=f, mm=mm: diff(f(), mm()))
        for gs, g in GS.items():
            reg(p + f"shift.{gs}", "pp", f"男女对照复判样本，{g}作者帖：{lab}，Sonnet 减 Haiku（同一批帖，按帖自助法 95% 区间；n = 两个模型都能判的帖）",
                lambda g=g, ind=ind: shift(g, ind))
            reg(p + f"kappa.{gs}", "x", f"男女对照复判样本，{g}作者帖：{lab}，Haiku 与 Sonnet 的一致程度（Cohen κ；k 存原始一致率；"
                                        f"{'按四个取值男/女/双方/未涉及比' if slot else '只看两个模型都能判的帖，比是/否'}）",
                lambda g=g, ind=ind, slot=slot: kap(g, ind, slot))
        reg(p + "dd", "pp", f"男女对照复判样本：{lab}，Sonnet 的女减男差距减 Haiku 的女减男差距（按帖自助法 95% 区间）", lambda ind=ind: dd(ind))

    for gs, g in GS.items():
        reg(f"v8.x.n.{gs}", "n", f"男女对照复判样本里{g}作者切题帖篇数（Sonnet 判成功）", lambda g=g: dict(v=len(sub(g))))
        reg(f"v8.x.on.{gs}", "pct", f"男女对照复判样本，{g}作者帖里 Sonnet 也判为切题的比例（样本按 Haiku 切题抽）",
            lambda g=g: P(sum(r["sonnet"]["on_topic"] == "是" for r in sub(g)), len(sub(g))))
        reg(f"v8.x.ag.{gs}", "pct", f"男女对照复判样本，{g}作者帖里 Sonnet 从文字读出的作者性别与样本性别一致的比例（分母：Sonnet 判出男或女的帖）",
            lambda g=g: (lambda xs: P(sum(r["sonnet"]["author_gender"] == g for r in xs), len(xs)))([r for r in sub(g) if r["sonnet"]["author_gender"] in ("女", "男")]))
    reg("v8.x.n", "n", "男女对照复判样本篇数（全部男作者切题帖加同样数量的女作者切题帖，Sonnet 判成功）", lambda: dict(v=len(rows)))

    def dropped():
        k = n = 0
        for r in rows:
            for c in (r["claim_sonnet"] or {}).values(): n += 1; k += c["stance"] == "丢弃"
        return P(k, n)
    reg("v8.x.claim.dropped", "pct", "Sonnet 作者态度判断里证据句不在原文、被丢弃的比例（分母：Sonnet 的全部角色判断）", dropped)
    why("v8.x.", "全部男作者切题帖加同样数量、按大类分层随机抽的女作者切题帖，用和 v4、claim_v8 相同的提示词换 Sonnet 再判一遍；"
                 "Haiku 的数取同一批帖。看两件事：同向（男女都默认男方出钱、男方先证明）和“主张对方承担”的男女差，换一个模型还在不在。"
                 "κ 说明两个模型逐帖判得多一致，不说明谁判得对。模型判断，未经人工核对。")
