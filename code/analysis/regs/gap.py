# v6 gap: the author's own stated conditions vs the conditions asked of the partner, compared field by field by rules
# (analysis/gap_compare.py) on facts extracted by Haiku with verbatim quotes (analysis/gap_extract.py, data/gap_v1.jsonl).
# Ids: "v6.gap.*". Population: on-topic dating + threshold + relation「征婚外溢」 posts whose conditions belong to the
# author or the person being introduced (scope 本人择偶 / 代他人征婚). Gender = topics_v4 gender.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/gap_v1.jsonl"): return
    from collections import Counter
    from functools import cache
    import topics_v3 as K3
    import topics_v4 as K
    import gap_compare as C
    import gap_extract as GX
    import label_haiku as LH
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v6.gap.", "14 v6：自身条件与要求的逐项对比"))
    G = {"f": "女", "m": "男"}
    GZ = {"f": "女作者", "m": "男作者", "a": "全部作者（含性别看不出）"}
    # Adult height means, 18-44: 《中国居民营养与慢性病状况报告（2020年）》, read from report/drafts/city_benchmarks.json
    # (source page is a government-site reprint); the constants are the same values, used only if the file is missing.
    BASE_M = C.ext("18-44岁男性平均身高") or 169.7
    BASE_F = C.ext("18-44岁女性平均身高") or 158.0
    BASE = BASE_M - BASE_F

    @cache
    def pop():
        """in-scope posts with an extraction row: list of (topics_v4 row, gap row)."""
        K3.init(H)
        t, g = K.table(), C.rows()
        return [(t[n], g[n]) for n in g if n in t and GX.in_scope(t[n])]

    def own(gk, sub=None):
        xs = [(x, r) for x, r in pop() if r["own"]]
        if gk != "a": xs = [(x, r) for x, r in xs if x["gender"] == G[gk]]
        if sub: xs = [(x, r) for x, r in xs if (x["group"], x["sub"]) == sub]
        return xs

    comp = lambda xs: [(x, r) for x, r in xs if r["n_comp"] > 0]
    S = lambda xs, c: P(sum(bool(c(r)) for x, r in xs), len(xs))

    def med(vals, q=.5):
        return dict(v=C.quantile(vals, q) if vals else nan, n=len(vals))

    def share_of(xs, side, f, test):
        b = [r[side][f] for x, r in xs if f in r[side]]
        return P(sum(bool(test(v)) for v in b), len(b))

    reg("v6.gap.n.scope", "n", "抽取范围：相亲、门槛两类的切题帖，加纯感情类「征婚外溢」小组（有抽取结果的篇数）", lambda: dict(v=len(pop())))
    reg("v6.gap.own", "pct", "抽取范围里，帖中的择偶条件属于作者本人或被代发介绍的人（本人择偶或代他人征婚）的比例",
        lambda: S(pop(), lambda r: r["own"]))
    reg("v6.gap.own.proxy", "pct", "上一项里属于“代他人征婚”的比例", lambda: S(own("a"), lambda r: r["scope"] == "代他人征婚"))

    def dropped():
        d = C.drops()
        return sum(v for (s, f, why_), v in d.items() if why_ == "quote")
    reg("v6.gap.drop.quote", "pct", "模型抽出的值里，所附原文摘录在帖子原文里找不到、按规则丢弃的比例（按值计；分母：本人/代发帖抽出的全部非空值）",
        lambda: P(dropped(), C.raw_values()))
    reg("v6.gap.drop.range", "n", "数值超出合理范围（身高 140–210 厘米、年龄 16–70 岁、年收入 0.5–2000 万元、体重 35–150 公斤）被丢弃的个数",
        lambda: dict(v=sum(v for (s, f, w), v in C.drops().items() if w == "range")))

    for gk in ("f", "m", "a"):
        p, lab = f"v6.gap.{gk}.", GZ[gk]
        xs = lambda gk=gk: own(gk)
        reg(p + "n", "n", f"{lab}：择偶条件属于本人或被介绍的人的帖数", lambda xs=xs: dict(v=len(xs())))
        reg(p + "want.any", "pct", f"{lab}：写了至少一项对对方的具体要求（九项字段任一，原文核对过）", lambda xs=xs: S(xs(), lambda r: r["want"]))
        reg(p + "self.any", "pct", f"{lab}：写了至少一项自身条件（九项字段任一，原文核对过）", lambda xs=xs: S(xs(), lambda r: r["self"]))
        reg(p + "wantonly", "pct", f"{lab}：写了对对方的具体要求、但九项字段里一项自身条件都没写的比例（分母：写了要求的帖）",
            lambda xs=xs: S([(x, r) for x, r in xs() if r["want"]], lambda r: not r["self"]))
        for f in C.ALL:
            z = C.ZH[f]
            reg(p + f"want.{f}", "pct", f"{lab}：对对方的“{z}”提了具体要求的比例", (lambda xs=xs, f=f: lambda: S(xs(), lambda r: f in r["want"]))())
            reg(p + f"self.{f}", "pct", f"{lab}：写了自身“{z}”的比例", (lambda xs=xs, f=f: lambda: S(xs(), lambda r: f in r["self"]))())
            reg(p + f"selfalso.{f}", "pct", f"{lab}：对对方的“{z}”提了要求的帖里，同时写了自身“{z}”的比例",
                (lambda xs=xs, f=f: lambda: S([(x, r) for x, r in xs() if f in r["want"]], lambda r: f in r["self"]))())
        # ordered fields only (edu, income, house, car, hukou)
        reg(p + "comp.n", "n", f"{lab}：至少一项学历、收入、房、车、户口能两边对上的帖数", lambda xs=xs: dict(v=len(comp(xs()))))
        reg(p + "comp.share", "pct", f"{lab}：至少一项学历、收入、房、车、户口能两边对上的比例", lambda xs=xs: S(xs(), lambda r: r["n_comp"] > 0))
        reg(p + "hi.any", "pct", f"{lab}：能对上的帖里，至少一项要求高于自身的比例", lambda xs=xs: S(comp(xs()), lambda r: r["n_hi"] > 0))
        reg(p + "hi.major", "pct", f"{lab}：能对上的帖里，要求高于自身的项数多于低于自身的项数的比例", lambda xs=xs: S(comp(xs()), lambda r: r["n_hi"] > r["n_lo"]))
        reg(p + "lo.any", "pct", f"{lab}：能对上的帖里，至少一项要求低于自身的比例", lambda xs=xs: S(comp(xs()), lambda r: r["n_lo"] > 0))
        reg(p + "eq.all", "pct", f"{lab}：能对上的帖里，每一项都持平的比例", lambda xs=xs: S(comp(xs()), lambda r: r["n_eq"] == r["n_comp"]))
        for f in C.ORD:
            z = C.ZH[f]
            fc = lambda xs=xs, f=f: [(x, r) for x, r in xs() if f in r["verdict"]]
            reg(p + f"{f}.n", "n", f"{lab}：“{z}”两边都写了的帖数", lambda fc=fc: dict(v=len(fc())))
            for v, k in (("高于", "hi"), ("持平", "eq"), ("低于", "lo")):
                reg(p + f"{f}.{k}", "pct", f"{lab}：“{z}”两边都写了的帖里，要求{v}自身的比例",
                    (lambda fc=fc, f=f, v=v: lambda: S(fc(), lambda r: r["verdict"][f] == v))())
        # height and age: differences, not "higher"
        dh = lambda xs=xs: [r["dh"] for x, r in xs() if r["dh"] is not None]
        da = lambda xs=xs: [r["da"] for x, r in xs() if r["da"] is not None]
        for q, k in ((.25, "p25"), (.5, "med"), (.75, "p75")):
            reg(p + f"dh.{k}", "n", f"{lab}：要求对方身高下限 − 自身身高（厘米）的{ {'p25': '下四分位', 'med': '中位数', 'p75': '上四分位'}[k] }（两边都写了的帖）",
                (lambda dh=dh, q=q: lambda: med(dh(), q))())
            reg(p + f"da.{k}", "x", f"{lab}：要求对方年龄（区间中点）− 自身年龄（岁）的{ {'p25': '下四分位', 'med': '中位数', 'p75': '上四分位'}[k] }（两边都写了的帖）",
                (lambda da=da, q=q: lambda: med(da(), q))())
        reg(p + "dh.n", "n", f"{lab}：身高两边都写了的帖数", lambda dh=dh: dict(v=len(dh())))
        reg(p + "da.n", "n", f"{lab}：年龄两边都写了的帖数", lambda da=da: dict(v=len(da())))
        if gk in ("f", "m"):
            sign = 1 if gk == "f" else -1  # women: partner expected taller by BASE; men: partner expected shorter by BASE
            reg(p + "dh.over", "pct", f"{lab}：要求的身高差超出全国成年男女平均身高差的比例（女作者：要求对方比自己高出多于基线；男作者：要求对方比自己矮得少于基线）",
                (lambda dh=dh, sign=sign: lambda: P(sum(d > sign * BASE for d in dh()), len(dh())))())
            reg(p + "da.older", "pct", f"{lab}：要求对方（区间中点）比自己大的比例", (lambda da=da: lambda: P(sum(d > 0 for d in da()), len(da())))())
            reg(p + "da.younger", "pct", f"{lab}：要求对方（区间中点）比自己小的比例", (lambda da=da: lambda: P(sum(d < 0 for d in da()), len(da())))())
        # portraits: what the author says about self, what the author asks for
        for side, zs in (("self", "自身"), ("want", "要求")):
            pp = p + f"pf.{side}."
            reg(pp + "height", "n", f"{lab}：{zs}身高的中位数（厘米；要求一侧为下限）", (lambda xs=xs, side=side: lambda: med([r[side]["height"] for x, r in xs() if "height" in r[side]]))())
            reg(pp + "edu.ba", "pct", f"{lab}：写了{zs}学历的帖里，本科及以上（要求一侧为下限）的比例", (lambda xs=xs, side=side: lambda: share_of(xs(), side, "edu", lambda v: v >= 2))())
            reg(pp + "edu.ma", "pct", f"{lab}：写了{zs}学历的帖里，硕士及以上的比例", (lambda xs=xs, side=side: lambda: share_of(xs(), side, "edu", lambda v: v >= 4))())
            reg(pp + "edu.n", "n", f"{lab}：写了{zs}学历的帖数", (lambda xs=xs, side=side: lambda: dict(v=sum("edu" in r[side] for x, r in xs())))())
            reg(pp + "income", "x", f"{lab}：{zs}年收入的中位数（万元；要求一侧为下限）", (lambda xs=xs, side=side: lambda: med([r[side]["income"] for x, r in xs() if "income" in r[side]]))())
            for f, zf in (("house", "房"), ("car", "车"), ("hukou", "本地户口或本地人")):
                reg(pp + f, "pct", f"{lab}：写到{zs}“{zf}”的帖里，{'有' if side == 'self' else '要求有'}的比例", (lambda xs=xs, side=side, f=f: lambda: share_of(xs(), side, f, lambda v: v == 1))())
                reg(pp + f + ".n", "n", f"{lab}：写到{zs}“{zf}”的帖数", (lambda xs=xs, side=side, f=f: lambda: dict(v=sum(f in r[side] for x, r in xs())))())
        reg(p + "pf.self.age", "x", f"{lab}：自身年龄的中位数（岁）", lambda xs=xs: med([r["self"]["age"] for x, r in xs() if "age" in r["self"]]))
        reg(p + "pf.want.city", "pct", f"{lab}：写到对对方城市的要求的帖里，要求同城或指定城市的比例",
            lambda xs=xs: share_of(xs(), "want", "city", lambda v: v == "要求同城或指定城市"))
        # most common combinations of requested fields
        for key, fs in (("h", ("height",)), ("h_a", ("height", "age")), ("h_e", ("height", "edu")), ("h_a_e", ("height", "age", "edu")),
                        ("money", ("income", "house", "car"))):
            zk = "＋".join(C.ZH[f] for f in fs)
            test = (lambda fs=fs: (lambda r: all(f in r["want"] for f in fs)))() if key != "money" else (lambda r: any(f in r["want"] for f in ("income", "house", "car")))
            reg(p + f"combo.{key}", "pct", f"{lab}：写了要求的帖里，要求中{'至少有收入、房、车之一' if key == 'money' else '同时有' + zk}的比例",
                (lambda xs=xs, test=test: lambda: S([(x, r) for x, r in xs() if r["want"]], test))())
        reg(p + "combo.honly", "pct", f"{lab}：写了要求的帖里，九项字段中只要求了身高的比例",
            lambda xs=xs: S([(x, r) for x, r in xs() if r["want"]], lambda r: set(r["want"]) == {"height"}))

    reg("v6.gap.base.h_m", "x", "全国 18–44 岁男性平均身高（厘米），国家卫生健康委《中国居民营养与慢性病状况报告（2020年）》", lambda: dict(v=BASE_M))
    reg("v6.gap.base.h_f", "x", "全国 18–44 岁女性平均身高（厘米），同上", lambda: dict(v=BASE_F))
    reg("v6.gap.base.h_d", "x", "全国 18–44 岁男女平均身高差（厘米，男 − 女），同上", lambda: dict(v=BASE))

    # self-reported conditions vs city / national averages (report/drafts/city_benchmarks.json, see city_benchmarks.md).
    # Income: the private-unit average wage of the poster's city is the main line, the non-private average the upper
    # reference; cities without a private-unit figure (武汉, 长沙, 厦门, 天津) are left out. Education: national 25-34
    # census shares by sex are the main line; the city census share (all ages) is a reference only.
    for gk in ("f", "m"):
        p, lab = f"v6.gap.{gk}.bm.", GZ[gk]
        mean_h = BASE_F if gk == "f" else BASE_M
        hs = lambda gk=gk: [r["self"]["height"] for x, r in own(gk) if "height" in r["self"]]
        reg(p + "h.above", "pct", f"{lab}：自报身高高于全国 18–44 岁同性别平均身高的比例（分母：写了自身身高的帖）",
            (lambda hs=hs, mean_h=mean_h: lambda: P(sum(h > mean_h for h in hs()), len(hs())))())
        reg(p + "h.diff", "x", f"{lab}：自报身高中位数 − 全国 18–44 岁同性别平均身高（厘米）",
            (lambda hs=hs, mean_h=mean_h: lambda: dict(v=(C.quantile(hs(), .5) - mean_h) if hs() else nan, n=len(hs())))())
        if not C.bench_items(): continue
        sx = "男" if gk == "m" else "女"
        # education vs national 25-34 of the same sex
        eds = lambda gk=gk: [r["self"]["edu"] for x, r in own(gk) if "edu" in r["self"]]
        reg(p + "edu.ba", "pct", f"{lab}：写了学历的帖里，自报本科及以上（含 985/211、海外名校本科）的比例",
            (lambda eds=eds: lambda: P(sum(e >= 2 for e in eds()), len(eds())))())
        reg(p + "edu.ma", "pct", f"{lab}：写了学历的帖里，自报硕士及以上的比例", (lambda eds=eds: lambda: P(sum(e >= 4 for e in eds()), len(eds())))())
        reg(f"v6.gap.ext.edu.ba.{gk}", "pct", f"全国 25–34 岁{sx}性本科及以上比例（2020 年人口普查，由年鉴原表人数计算）",
            (lambda sx=sx: lambda: dict(v=C.ext(f"25-34岁人口中本科及以上比例({sx})") / 100))())
        reg(f"v6.gap.ext.edu.ma.{gk}", "pct", f"全国 25–34 岁{sx}性硕士及以上比例（同上）",
            (lambda sx=sx: lambda: dict(v=C.ext(f"25-34岁人口中硕士及以上比例({sx})") / 100))())
        reg(f"v6.gap.ext.marry.{gk}", "x", f"2020 年城市人口{sx}性平均初婚年龄（岁，人口普查；2020 年受疫情影响偏高）",
            (lambda sx=sx: lambda: dict(v=C.ext(f"平均初婚年龄(城市, {sx})")))())
        # city match
        withb = lambda gk=gk: [(r, C.place_bench(r["place"])) for x, r in own(gk) if r["place"]]
        withb2 = lambda withb=withb: [(r, b) for r, b in withb() if b]
        reg(p + "matched", "pct", f"{lab}：有所在地（正文写的城市，没有就用 IP 属地）的帖里，所在地落在 16 个基准城市之一的比例",
            (lambda withb=withb: lambda: P(sum(b is not None for r, b in withb()), len(withb())))())
        reg(p + "ipshare", "pct", f"{lab}：落在基准城市的帖里，所在地来自 IP 属地（不是正文）的比例",
            (lambda withb2=withb2: lambda: P(sum(r["place_src"] == "IP属地" for r, b in withb2()), len(withb2())))())
        # income vs city wages
        pairs = lambda withb2=withb2: [(r["self"]["income"] * 1e4, b) for r, b in withb2() if "income" in r["self"] and "priv" in b]
        reg(p + "inc.n", "n", f"{lab}：写了自身收入、所在城市有私营单位平均工资的帖数", lambda pairs=pairs: dict(v=len(pairs())))
        reg(p + "inc.noline", "n", f"{lab}：写了自身收入、落在基准城市、但该城市没有私营单位平均工资而剔除的帖数（武汉、长沙、厦门、天津）",
            lambda withb2=withb2: dict(v=sum("income" in r["self"] and "priv" not in b for r, b in withb2())))
        reg(p + "inc.priv.above", "pct", f"{lab}：自报年收入高于所在城市城镇私营单位平均工资的比例（分母：写了收入且城市有该口径）",
            (lambda pairs=pairs: lambda: P(sum(a > b["priv"] for a, b in pairs()), len(pairs())))())
        reg(p + "inc.nonpriv.above", "pct", f"{lab}：自报年收入高于所在城市城镇非私营单位平均工资的比例（同一分母）",
            (lambda pairs=pairs: lambda: P(sum(a > b["nonpriv"] for a, b in pairs() if "nonpriv" in b), sum("nonpriv" in b for a, b in pairs())))())
        reg(p + "inc.priv.ratio", "x", f"{lab}：自报年收入 ÷ 所在城市私营单位平均工资 的中位数", (lambda pairs=pairs: lambda: med([a / b["priv"] for a, b in pairs()]))())
        reg(p + "inc.reprint", "pct", f"{lab}：上面比较里，城市工资来自媒体转引年鉴（北京、上海）的帖所占比例",
            (lambda pairs=pairs: lambda: P(sum(b["reprint"] for a, b in pairs()), len(pairs())))())
        # income vs national wages (all posts with income, more posts)
        incs = lambda gk=gk: [r["self"]["income"] * 1e4 for x, r in own(gk) if "income" in r["self"]]
        reg(p + "inc.cn.priv.above", "pct", f"{lab}：自报年收入高于全国城镇私营单位平均工资的比例（分母：写了收入的帖）",
            (lambda incs=incs: lambda: P(sum(a > C.ext(C.M_PRIV) for a in incs()), len(incs())))())
        reg(p + "inc.cn.nonpriv.above", "pct", f"{lab}：自报年收入高于全国城镇非私营单位平均工资的比例（同一分母）",
            (lambda incs=incs: lambda: P(sum(a > C.ext(C.M_NONPRIV) for a in incs()), len(incs())))())
        # city census college share: reference only
        ed = lambda withb2=withb2: [(r["self"]["edu"], b["college"]) for r, b in withb2() if "edu" in r["self"] and "college" in b]
        reg(p + "edu.college", "pct", f"{lab}：落在基准城市、写了学历的帖里，自报大专及以上的比例", (lambda ed=ed: lambda: P(sum(e >= 1 for e, c in ed()), len(ed())))())
        reg(p + "edu.city", "pct", f"同一批帖所在城市 2020 年普查大专及以上人口比例（全年龄常住人口）的平均（{lab}）",
            (lambda ed=ed: lambda: dict(v=(sum(c for e, c in ed()) / len(ed())) if ed() else nan, n=len(ed())))())
    if C.bench_items():
        reg("v6.gap.ext.wage.priv.cn", "yuan", "全国城镇私营单位就业人员年平均工资（2025 年，国家统计局）", lambda: dict(v=C.ext(C.M_PRIV)))
        reg("v6.gap.ext.wage.nonpriv.cn", "yuan", "全国城镇非私营单位就业人员年平均工资（2025 年，国家统计局）", lambda: dict(v=C.ext(C.M_NONPRIV)))

    # sub-groups (analysis/subtypes.py)
    SUBS = [("dating", "f2m", "相亲「女找男征婚」"), ("dating", "m2f", "相亲「男找女征婚」"), ("dating", "seek", "相亲「方向不明的征婚」"),
            ("dating", "talk", "相亲「经历、经验和讨论」"), ("dating", "agent", "相亲「中介代发和引流」"), ("threshold", "set", "门槛「设门槛」"),
            ("threshold", "self", "门槛「被门槛卡住的人自述」"), ("threshold", "talk", "门槛「谈门槛」"), ("relation", "seek", "纯感情「征婚外溢」")]
    for g, s, lab in SUBS:
        p = f"v6.gap.sub.{g}.{s}."
        xs = lambda g=g, s=s: own("a", (g, s))
        reg(p + "n", "n", f"{lab}：择偶条件属于本人或被介绍的人的帖数", lambda xs=xs: dict(v=len(xs())))
        reg(p + "wantonly", "pct", f"{lab}：写了要求但一项自身条件都没写的比例（分母：写了要求的帖）",
            lambda xs=xs: S([(x, r) for x, r in xs() if r["want"]], lambda r: not r["self"]))
        reg(p + "comp.n", "n", f"{lab}：学历、收入、房、车、户口至少一项能两边对上的帖数", lambda xs=xs: dict(v=len(comp(xs()))))
        reg(p + "hi.any", "pct", f"{lab}：能对上的帖里，至少一项要求高于自身的比例", lambda xs=xs: S(comp(xs()), lambda r: r["n_hi"] > 0))
        reg(p + "hi.major", "pct", f"{lab}：能对上的帖里，高于自身的项数多于低于自身的项数的比例", lambda xs=xs: S(comp(xs()), lambda r: r["n_hi"] > r["n_lo"]))
        reg(p + "dh.med", "n", f"{lab}：要求对方身高下限 − 自身身高的中位数（厘米）", lambda xs=xs: med([r["dh"] for x, r in xs() if r["dh"] is not None]))

    # rule result vs the model's d4_gap judgement
    def d4_set(which):
        """[(rule_high, model_high)] over posts where the rule has ≥1 comparable field and the model rated d4_gap.
        which: 'haiku_all' (full v4 labels, in-scope posts), 'haiku_x' / 'sonnet_x' (the 300-post cross sample, any group)."""
        g = C.rows()
        if which == "haiku_all":
            return [(r["n_hi"] > r["n_lo"], x["dims"]["d4_gap"] >= 2) for x, r in own("a") if r["n_comp"] > 0 and x["dims"]["d4_gap"] is not None]
        a = LH.latest(f"{LH.WORK}/raw_v4_notes.jsonl"); c = LH.latest(f"{LH.WORK}/cross_v4_notes.jsonl")
        cid2nid = {cid: x["noteId"] for cid, x, rr in GX.V.note_items()}
        src = a if which == "haiku_x" else c
        out = []
        for i in c:
            if i not in a: continue
            r = g.get(cid2nid[i])
            sc = src[i]["label"]["d4_gap"]["score"]
            if r and r["own"] and r["n_comp"] > 0 and sc != "NA": out.append((r["n_hi"] > r["n_lo"], int(sc) >= 2))
        return out
    for which, zw in (("haiku_all", "Haiku 全量标签（抽取范围内）"), ("haiku_x", "Haiku，随机 300 篇交叉样本"), ("sonnet_x", "Sonnet，随机 300 篇交叉样本")):
        p = f"v6.gap.d4.{which}."
        reg(p + "agree", "pct", f"规则（学历、收入、房、车、户口里高于自身的项多于低于的项）与 {zw} 判 d4_gap≥2 是否一致的比例（分母：两边都能判的帖）",
            (lambda which=which: lambda: P(*(lambda xs: (sum(a == b for a, b in xs), len(xs)))(d4_set(which))))())
        reg(p + "model_hi", "pct", f"同一批帖里，{zw} 判 d4_gap≥2 的比例", (lambda which=which: lambda: P(*(lambda xs: (sum(b for a, b in xs), len(xs)))(d4_set(which))))())
        reg(p + "rule_hi", "pct", f"同一批帖里，规则判要求整体高于自身的比例", (lambda which=which: lambda: P(*(lambda xs: (sum(a for a, b in xs), len(xs)))(d4_set(which))))())

    why("v6.gap.", "数字来自两步：Haiku 只从帖子原文抽出作者写的自身条件和对对方的要求（每个值附原文摘录，摘录不在原文里的值丢弃），"
                   "再由规则逐项比高低。“高于自身”只用学历、收入、房、车、户口这些不受男女生理差异影响的项；身高、年龄只报对方减自己的差。"
                   "抽取是模型做的，结果分析，未经人工核对；比较是规则做的。样本小于 30 篇的组只看方向。")
