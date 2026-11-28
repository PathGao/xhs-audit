# Symmetry tests between women's and men's posts. Ids: "sym.<scope>.<item>.<f|m|d>".
# Two readings of "the same":
#   same  = both genders' posts put the same sex in the role (e.g. "man pays" in women's and in men's posts): a shared default.
#           Items pay.man / prove.man / judge.woman / pursue.man, from the v4 relationship script (who the post assumes).
#   ask   = the author argues the OTHER sex should hold the role (women: "the man should pay"; men: "the woman should pay"),
#           and for judging, that the author's OWN side should choose. From data/claim_v8.jsonl (analysis/claim_v8.py): the
#           author's stance on each filled role. This replaces v2.1's mirror items (pay.other etc.), which re-counted the
#           script: in women's posts "the other pays" and "the man pays" were the same number by definition.
#   gripe = the author complains about / opposes the author's OWN side holding the role (men: "the man has to pay").
# Denominator of ask/gripe: posts that fill the role and whose stance judgment kept its quote (dropped judgments excluded).
# Scopes: all, the six groups, seek (purpose = 找对象, six groups pooled). sym.std.<item>.*: men's rate re-weighted to the
# women's (purpose x group) mix, to see how much of the women-men gap comes from what the posts are for.
# d = women minus men, in percentage points, Newcombe (Wilson hybrid) 95% interval.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/labels_v4_notes.jsonl"): return
    import json, math
    from collections import defaultdict
    from functools import cache
    import topics_v4 as K
    P = H["P"]
    H["FAM_EXTRA"].append(("sym.", "17 对称检验：同一件事，女作者帖和男作者帖比"))
    ZH = {"all": "六组合计", "dating": "相亲组", "conflict": "两性对立组", "threshold": "门槛组", "buddy": "搭子组", "relation": "纯感情组",
          "wealth": "炫富组", "seek": "六组合计里发帖目的为找对象的帖"}
    OPP = {"女": "男", "男": "女"}
    CLAIM = f"{root}/data/claim_v8.jsonl"

    def xs(scope, g):
        if scope == "seek": return K.notes(gender=g, cond=lambda x: K.on(x) and x["purpose"] == "找对象")
        return K.notes(group=None if scope == "all" else scope, gender=g, cond=K.on)

    def diff(a, b):
        if not a["n"] or not b["n"]: return dict(v=float("nan"), n=min(a["n"], b["n"]))
        d = a["v"] - b["v"]
        lo = d - math.sqrt((a["v"] - a["lo"]) ** 2 + (b["hi"] - b["v"]) ** 2)
        hi = d + math.sqrt((a["hi"] - a["v"]) ** 2 + (b["v"] - b["lo"]) ** 2)
        return dict(v=d, lo=lo, hi=hi, n=min(a["n"], b["n"]))

    @cache
    def claims():
        if not os.path.exists(CLAIM): return {}
        with open(CLAIM) as f: return {r["noteId"]: r["roles"] for r in (json.loads(l) for l in f if l.strip())}

    # ---- per-post indicator functions: x -> None (not in denominator) / True / False
    def same(slot, val):
        return lambda x: None if x["script"][slot] == "未涉及" else x["script"][slot] == val

    def stance(slot, who, st):
        """who: 'other' = opposite sex of the author, 'self' = the author's sex."""
        def f(x):
            if x["script"][slot] == "未涉及": return None
            c = claims().get(x["nid"], {}).get(slot)
            if c is None or c["stance"] == "丢弃": return None
            want = OPP[x["gender"]] if who == "other" else x["gender"]
            return c["who"] == want and c["stance"] == st
        return f

    SAME = [("pay.man", "出钱的是男方", "s_pay", "男"), ("prove.man", "先证明自己的是男方", "s_prove", "男"),
            ("judge.woman", "评判者是女方", "s_judge", "女"), ("pursue.man", "主动的是男方", "s_pursue", "男")]
    ASK = [("ask.pay", "作者主张对方出钱", "s_pay", "other"), ("ask.prove", "作者主张对方先证明自己", "s_prove", "other"),
           ("ask.pursue", "作者主张对方主动", "s_pursue", "other"), ("ask.judge", "作者主张由自己一方来挑", "s_judge", "self")]
    GRIPE = [("gripe.pay", "作者抱怨或反对自己一方出钱", "s_pay"), ("gripe.prove", "作者抱怨或反对自己一方先证明", "s_prove"),
             ("gripe.pursue", "作者抱怨或反对自己一方主动", "s_pursue")]
    ITEMS = [(i, l, same(s, v), f"{s}={v}") for i, l, s, v in SAME] + \
            [(i, l, stance(s, w, "主张"), f"{s} 由{'对方' if w == 'other' else '自己一方'}承担且作者主张") for i, l, s, w in ASK] + \
            [(i, l, stance(s, "self", "抱怨或反对"), f"{s} 由自己一方承担且作者抱怨或反对") for i, l, s in GRIPE]

    def share(scope, g, ind):
        v = [ind(x) for x in xs(scope, g)]
        v = [a for a in v if a is not None]
        return P(sum(v), len(v))

    def three(scope, item, lab, ind, how):
        zs, p = ZH[scope], f"sym.{scope}.{item}."
        f = lambda: share(scope, "女", ind)
        m = lambda: share(scope, "男", ind)
        reg(p + "f", "pct", f"{zs}女作者切题帖：{lab}（{how}；分母：写到这一角色的帖）", f)
        reg(p + "m", "pct", f"{zs}男作者切题帖：{lab}（{how}；分母：写到这一角色的帖）", m)
        reg(p + "d", "pp", f"{zs}：{lab}，女作者帖减男作者帖（Newcombe 95% 区间）", lambda: diff(f(), m()))
        return f, m

    # mirrored premise pairs: (item, label, women's type no., men's type no.) — women endorse "man X" vs men endorse "woman X"
    PREM = [
        ("pt.pay", "认同对方承担恋爱开销", 1, 2),
        ("pt.looks", "认同对方的外貌条件须达标", 6, 7),
        ("pt.pursue", "认同对方主动追求", 12, 13),
        ("pt.emo", "认同对方提供情绪价值", 14, 15),
        ("pt.care", "认同对方承担家务照料", 17, 16),
        ("pt.prove", "认同对方先自证、接受审视", 24, 25),
    ]
    types = [t["name"] for t in json.load(open(f"{root}/analysis/labels_work/premise_types.json"))["types"] if t["name"] != "其他"]
    have_claim = os.path.exists(CLAIM)
    raw = {}
    for scope in ZH:
        for item, lab, ind, how in ITEMS:
            if item.startswith(("ask.", "gripe.")) and not have_claim: continue
            raw[(scope, item)] = three(scope, item, lab, ind, how)
        if scope == "seek":
            for item, lab, ind, how in ITEMS:
                if (scope, item) not in raw: continue
                (fa, ma), (fs, ms) = raw[("all", item)], raw[("seek", item)]
                reg(f"sym.seek.{item}.cut", "pp", f"只看找对象的帖后，“{lab}”女减男的差距缩小了多少（六组合计的差的绝对值减找对象帖的差的绝对值；正 = 缩小，负 = 拉大）",
                    lambda fa=fa, ma=ma, fs=fs, ms=ms: dict(v=abs(fa()["v"] - ma()["v"]) - abs(fs()["v"] - ms()["v"]), n=min(fs()["n"], ms()["n"])))
        if scope in ("seek",): continue
        for item, lab, cond in (("hidden", "作者小号评分 4–5", lambda x: x["hidden"]), ("ag", "引流嫌疑为强或中", lambda x: x["tier"] in ("强", "中"))):
            f = lambda scope=scope, cond=cond: P(sum(bool(cond(x)) for x in xs(scope, "女")), len(xs(scope, "女")))
            m = lambda scope=scope, cond=cond: P(sum(bool(cond(x)) for x in xs(scope, "男")), len(xs(scope, "男")))
            p = f"sym.{scope}.{item}."
            reg(p + "f", "pct", f"{ZH[scope]}女作者切题帖：{lab}", f)
            reg(p + "m", "pct", f"{ZH[scope]}男作者切题帖：{lab}", m)
            reg(p + "d", "pp", f"{ZH[scope]}：{lab}，女作者帖减男作者帖（Newcombe 95% 区间）", lambda f=f, m=m: diff(f(), m()))
        if scope != "all": continue
        # purpose mix by author gender (what the posts are for), denominator = all on-topic posts of that gender
        for key, pur in (("seek", "找对象"), ("vent", "吐槽"), ("talk", "科普或讨论"), ("show", "晒"), ("help", "求助"), ("teach", "教方法")):
            f = lambda pur=pur: P(sum(x["purpose"] == pur for x in xs("all", "女")), len(xs("all", "女")))
            m = lambda pur=pur: P(sum(x["purpose"] == pur for x in xs("all", "男")), len(xs("all", "男")))
            p = f"sym.all.pur.{key}."
            reg(p + "f", "pct", f"六组合计女作者切题帖：发帖目的为“{pur}”的比例", f)
            reg(p + "m", "pct", f"六组合计男作者切题帖：发帖目的为“{pur}”的比例", m)
            reg(p + "d", "pp", f"六组合计：发帖目的为“{pur}”，女作者帖减男作者帖（Newcombe 95% 区间）", lambda f=f, m=m: diff(f(), m()))
        for item, lab, tf, tm in PREM:
            f = lambda tf=tf: P(*K.premise_share(xs("all", "女"), types[tf - 1]))
            m = lambda tm=tm: P(*K.premise_share(xs("all", "男"), types[tm - 1]))
            p = f"sym.all.{item}."
            reg(p + "f", "pct", f"六组合计女作者：认同“{types[tf - 1]}”（分母：有核对过的潜台词的帖）", f)
            reg(p + "m", "pct", f"六组合计男作者：认同“{types[tm - 1]}”（分母：有核对过的潜台词的帖）", m)
            reg(p + "d", "pp", f"六组合计：{lab}，女作者（对男方）减男作者（对女方）", lambda f=f, m=m: diff(f(), m()))

    # ---- stance mix among posts holding the shared default (six groups): sym.all.st.<role>.<f|m>.<claim|gripe|desc|unk>
    if have_claim:
        ST = {"claim": "主张", "gripe": "抱怨或反对", "desc": "只是描述", "unk": "看不出"}
        DEF = [("pay", "s_pay", "男", "出钱的是男方"), ("prove", "s_prove", "男", "先证明自己的是男方"),
               ("pursue", "s_pursue", "男", "主动的是男方"), ("judge", "s_judge", "女", "评判者是女方")]
        for key, slot, val, lab in DEF:
            for g, gs in (("女", "f"), ("男", "m")):
                def base(slot=slot, val=val, g=g):
                    out = []
                    for x in xs("all", g):
                        if x["script"][slot] != val: continue
                        c = claims().get(x["nid"], {}).get(slot)
                        if c is not None and c["stance"] != "丢弃": out.append(c["stance"])
                    return out
                for sk, sv in ST.items():
                    reg(f"sym.all.st.{key}.{gs}.{sk}", "pct", f"六组合计{g}作者帖里默认“{lab}”的帖中，作者态度为“{sv}”的比例（模型判断）",
                        lambda base=base, sv=sv: (lambda b: P(sum(a == sv for a in b), len(b)))(base()))

        @cache
        def drop_count():
            k = n = 0
            for r in claims().values():
                for c in r.values(): n += 1; k += c["stance"] == "丢弃"
            return P(k, n)
        reg("sym.claim.dropped", "pct", "作者态度判断里证据句不在原文、被丢弃的比例（分母：全部角色判断）", drop_count)
        reg("sym.claim.posts", "n", "做了作者态度判断的切题帖篇数（女或男作者、至少写到一个角色）", lambda: dict(v=len(claims()), n=len(claims())))

    # ---- men's rate standardised to the women's (purpose x group) mix: sym.std.<item>.<m|d|cov|cut>
    import numpy as np
    B, SEED = 2000, 20261128

    def cells(g, ind):
        out = defaultdict(list)
        for x in xs("all", g):
            a = ind(x)
            if a is not None: out[(x["purpose"], x["group"])].append(int(a))
        return out

    def std(ind):
        fc, mc = cells("女", ind), cells("男", ind)
        nf = sum(len(v) for v in fc.values())
        cov = [c for c in fc if c in mc]
        w = {c: len(fc[c]) / nf for c in cov}
        W = sum(w.values())
        est = sum(w[c] * np.mean(mc[c]) for c in cov) / W
        rng = np.random.default_rng(SEED)
        bs = np.zeros(B)
        for c in cov:
            a = np.array(mc[c]); bs += w[c] * a[rng.integers(0, len(a), (B, len(a)))].mean(1)
        bs /= W
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(v=float(est), lo=float(lo), hi=float(hi), n=sum(len(mc[c]) for c in cov), cov=W)

    for item, lab, ind, how in ITEMS:
        if ("all", item) not in raw or item.startswith("gripe."): continue
        fa, ma = raw[("all", item)]
        s = cache(lambda ind=ind: std(ind))
        p = f"sym.std.{item}."
        reg(p + "m", "pct", f"男作者帖“{lab}”按女作者帖的（发帖目的×大类）结构加权后的比例（层内 bootstrap 95% 区间）", lambda s=s: {k: v for k, v in s().items() if k != "cov"})
        reg(p + "d", "pp", f"“{lab}”女作者帖减加权后的男作者帖", lambda fa=fa, s=s: diff(fa(), {k: v for k, v in s().items() if k != "cov"}))
        reg(p + "cov", "pct", f"加权时男作者帖覆盖到的女作者帖比例（男作者没有帖的格子不计）", lambda s=s: dict(v=s()["cov"], n=s()["n"]))
        reg(p + "cut", "pp", f"按用途加权后“{lab}”女减男的差距缩小了多少（原始差的绝对值减加权后差的绝对值；正 = 缩小，负 = 拉大）",
            lambda fa=fa, ma=ma, s=s: dict(v=abs(fa()["v"] - ma()["v"]) - abs(fa()["v"] - s()["v"]), n=s()["n"]))

    why("sym.", "“同向”比的是男女作者的帖是否把同一性别放在同一角色上（共同的默认，来自关系剧本）；“主张对方承担”（ask）比的是作者本人是否认为对方应当承担，"
                "评判一项是作者是否主张由自己一方来挑；“抱怨”（gripe）是作者对自己一方承担这件事不满或反对。ask 和 gripe 来自 claim_v8（Haiku 判作者态度，证据句须在原文里）。"
                "seek 只看发帖目的为找对象的帖；std 把男作者帖按女作者帖的（发帖目的×大类）结构加权。"
                "差值是女作者帖减男作者帖，区间不含 0 才算有差别；男作者那一边不到 30 篇时只看方向。")
