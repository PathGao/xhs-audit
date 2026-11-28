# v9 pool: share of the opposite-sex national population that meets a post's quantifiable partner requirements
# (height, education), from the requirements extracted into data/gap_v1.jsonl (analysis/gap_compare.py) and the
# national benchmarks in report/drafts/city_benchmarks.json. Rules and assumptions: analysis/pool_v9.py.
# Ids: "v9.pool.*". Population = v6.gap.* own-scope posts (本人择偶 / 代他人征婚) with at least one requirement.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/gap_v1.jsonl"): return
    from functools import cache
    import topics_v3 as K3
    import topics_v4 as K
    import gap_compare as C
    import gap_extract as GX
    import pool_v9 as PV
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v9.pool.", "30 v9：按要求合格的异性大约占多少"))
    G = {"f": "女", "m": "男"}
    LAB = {"f": "女作者（对男方）", "m": "男作者（对女方）"}

    @cache
    def wants(gk):
        """want dicts of own-scope posts by authors of gender gk that state at least one requirement."""
        K3.init(H)
        t, g = K.table(), C.rows()
        return [r["want"] for n, r in g.items() if n in t and GX.in_scope(t[n]) and r["own"] and r["want"] and t[n]["gender"] == G[gk]]

    @cache
    def res(gk, dsd=0.0):
        return [x for x in (PV.post(G[gk], w, dsd) for w in wants(gk)) if x]

    def q(vals, qq):
        return dict(v=C.quantile(vals, qq) if vals else nan, n=len(vals))

    QZ = {"p25": "下四分位", "med": "中位数", "p75": "上四分位"}
    QV = {"p25": .25, "med": .5, "p75": .75}

    for sx, z in (("m", "男"), ("f", "女")):
        reg(f"v9.pool.sd.{sx}", "x", f"假设的全国 18–44 岁{z}性身高标准差（厘米；基准文件没有，本报告的假设，敏感性看 ±1 厘米）", (lambda s=z: lambda: dict(v=PV.SD[s]))())
        reg(f"v9.pool.ext.edu.dz.{sx}", "pct", f"全国 25–34 岁{z}性大专及以上比例（2020 年人口普查，由年鉴原表人数计算）",
            (lambda s=z: lambda: dict(v=C.ext(f"25-34岁人口中大专及以上比例({s})") / 100))())

    for gk in ("f", "m"):
        p, lab = f"v9.pool.{gk}.", LAB[gk]
        reg(p + "n.want", "n", f"{lab}：写了至少一项要求的帖数（本人择偶或代他人征婚）", lambda gk=gk: dict(v=len(wants(gk))))
        reg(p + "n", "n", f"{lab}：要求里有身高或学历、能算合格比例的帖数", lambda gk=gk: dict(v=len(res(gk))))
        reg(p + "share", "pct", f"{lab}：写了要求的帖里，有身高或学历、能算合格比例的比例", lambda gk=gk: P(len(res(gk)), len(wants(gk))))
        # all quantifiable conditions multiplied
        for k in QZ:
            reg(p + f"all.{k}", "pct", f"{lab}：每篇帖按身高 × 学历（独立相乘）算出的合格异性比例的{QZ[k]}（分母：能算的帖）",
                (lambda gk=gk, k=k: lambda: q([x["p"] for x in res(gk)], QV[k]))())
        for d, zd in ((-1.0, "sdlo"), (1.0, "sdhi")):
            reg(p + f"all.med.{zd}", "pct", f"{lab}：同上中位数，身高标准差取假设值{'减' if d < 0 else '加'} 1 厘米",
                (lambda gk=gk, d=d: lambda: q([x["p"] for x in res(gk, d)], .5))())
        for cut, zc in ((.1, "lt10"), (.05, "lt5"), (.5, "lt50")):
            reg(p + f"all.{zc}", "pct", f"{lab}：算出的合格异性比例不到 {round(cut * 100)}% 的帖占比（分母：能算的帖）",
                (lambda gk=gk, cut=cut: lambda: P(sum(x["p"] < cut for x in res(gk)), len(res(gk))))())
        reg(p + "unq", "pct", f"{lab}：能算的帖里，还要求了收入、房、车、本地户口或体重之一（没法量化、没乘进去，这些帖的合格比例是上限）的比例",
            lambda gk=gk: P(sum(x["unq"] for x in res(gk)), len(res(gk))))
        reg(p + "ub", "pct", f"{lab}：能算的帖里，学历要求是 985/211 或博士、只能用本科及以上或硕士及以上代替（合格比例是上限）的比例",
            lambda gk=gk: P(sum(x["ub"] for x in res(gk)), len(res(gk))))
        # height only
        hs = lambda gk=gk, d=0.0: [x["ph"] for x in res(gk, d) if x["ph"] is not None]
        reg(p + "h.n", "n", f"{lab}：写了身高下限的帖数", lambda hs=hs: dict(v=len(hs())))
        for k in QZ:
            reg(p + f"h.{k}", "pct", f"{lab}：只算身高一项时，合格异性比例的{QZ[k]}（分母：写了身高下限的帖）", (lambda hs=hs, k=k: lambda: q(hs(), QV[k]))())
        for d, zd in ((-1.0, "sdlo"), (1.0, "sdhi")):
            reg(p + f"h.med.{zd}", "pct", f"{lab}：只算身高时的中位数，身高标准差取假设值{'减' if d < 0 else '加'} 1 厘米",
                (lambda hs=hs, d=d: lambda: q(hs(d=d), .5))())
        reg(p + "h.lt50", "pct", f"{lab}：身高下限高于对方性别全国平均身高（只算身高时合格比例不到一半）的帖占比",
            lambda hs=hs: P(sum(v < .5 for v in hs()), len(hs())))
        reg(p + "h.lt10", "pct", f"{lab}：只算身高时，合格异性比例不到 10% 的帖占比", lambda hs=hs: P(sum(v < .1 for v in hs()), len(hs())))
        # education only
        es = lambda gk=gk: [x["pe"] for x in res(gk) if x["pe"] is not None]
        reg(p + "e.n", "n", f"{lab}：写了学历下限的帖数", lambda es=es: dict(v=len(es())))
        reg(p + "e.med", "pct", f"{lab}：只算学历一项时，合格异性比例的中位数（分母：写了学历下限的帖）", lambda es=es: q(es(), .5))
        # both height and education
        he = lambda gk=gk: [x["p"] for x in res(gk) if x["ph"] is not None and x["pe"] is not None]
        reg(p + "he.n", "n", f"{lab}：身高、学历两项都写了的帖数", lambda he=he: dict(v=len(he())))
        reg(p + "he.med", "pct", f"{lab}：身高、学历两项都写了的帖里，相乘后合格异性比例的中位数", lambda he=he: q(he(), .5))

    # fixed requirement combinations (height lower bound, education tier index into gap_compare.EDU)
    COMBOS = {"f": [("h175", 175, None), ("h180", 180, None), ("h178", 178, None), ("h170", 170, None), ("e_ba", None, 2),
                    ("h175_ba", 175, 2), ("h178_ba", 178, 2), ("h170_ba", 170, 2), ("h180_ba", 180, 2), ("h175_ma", 175, 4)],
              "m": [("e_ba", None, 2), ("h160", 160, None), ("h158", 158, None), ("h165", 165, None), ("h160_ba", 160, 2)]}
    TZ = {2: "本科及以上", 4: "硕士及以上"}
    for gk, cs in COMBOS.items():
        for key, h, tier in cs:
            p = f"v9.pool.{gk}.c.{key}."
            zk = "＋".join(([f"身高 {h} 及以上"] if h else []) + ([TZ[tier]] if tier is not None else [])) + ("（只此一项）" if not (h and tier is not None) else "")
            match = (lambda h=h, tier=tier: lambda w: w.get("height") == h and w.get("edu") == tier)()
            reg(p + "n", "n", f"{LAB[gk]}：身高、学历要求恰好是“{zk}”的帖数（其他不可量化要求不限）",
                (lambda gk=gk, match=match: lambda: dict(v=sum(match(w) for w in wants(gk))))())
            reg(p + "share", "pct", f"{LAB[gk]}：能算的帖里，身高、学历要求恰好是“{zk}”的比例",
                (lambda gk=gk, match=match: lambda: P(sum(match(w) for w in wants(gk) if PV.post(G[gk], w)), len(res(gk))))())
            reg(p + "p", "pct", f"{LAB[gk]}：要求“{zk}”时，全国同龄异性里合格的比例（身高标准差取假设值）",
                (lambda gk=gk, h=h, tier=tier: lambda: dict(v=PV.combo(G[gk], h, tier)))())
            for d, zd in ((-1.0, "sdlo"), (1.0, "sdhi")):
                reg(p + zd, "pct", f"同上，身高标准差取假设值{'减' if d < 0 else '加'} 1 厘米",
                    (lambda gk=gk, h=h, tier=tier, d=d: lambda: dict(v=PV.combo(G[gk], h, tier, d)))())

    why("v9.pool.", "按帖子写的身高下限和学历下限，算全国同龄异性里有多少人满足：身高按全国 18–44 岁同性别平均身高和一个假设的标准差（男 6.5、女 6.0 厘米）"
                    "当正态分布算，学历用 2020 年普查 25–34 岁分性别比例，两项按独立相乘。年龄只当作限定人群，不乘；收入、房、车、户口、体重没有可用分布，不乘，"
                    "写了这些的帖合格比例是上限。身高和学历在人群里正相关，独立相乘通常低估两项都满足的比例。条件由模型从原文抽出（结果分析，未经人工核对），"
                    "换算是规则。这是“按帖子写的条件，全国同龄人里有多少满足”，不是“作者能不能找到”。")
