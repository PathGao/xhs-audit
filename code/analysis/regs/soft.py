# v8 soft: soft conditions asked of the partner and soft self-descriptions, on the chapter 11 posts. Items are extracted
# by Haiku with verbatim quotes (analysis/soft_extract.py, data/soft_v1.jsonl); quote checks and every count here are rules.
# Ids: "v8.soft.*". Population = chapter 11's: on-topic dating + threshold + relation「征婚外溢」 posts whose conditions
# belong to the author or the person introduced (gap scope 本人择偶 / 代他人征婚). Gender = topics_v4 gender.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/soft_v1.jsonl") or not os.path.exists(f"{root}/data/gap_v1.jsonl"): return
    from functools import cache
    import topics_v3 as K3
    import topics_v4 as K
    import gap_compare as C
    import gap_extract as GX
    import soft_extract as SX
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v8.soft.", "22 v8：软条件的要求和自述"))
    G = {"f": "女", "m": "男"}
    GZ = {"f": "女作者", "m": "男作者"}
    CODE = dict(zip(["looks", "body", "style", "temper", "character", "care", "ambition", "work", "family", "love", "habit", "other"], SX.CATS))
    # soft categories that overlap a hard field: "wrote about oneself" also counts the hard self field (lenient variant)
    HARD_OF = {"身材体型": ("height", "weight"), "工作与经济": ("income", "house", "car")}

    @cache
    def pop():
        """list of (topics_v4 row, gap row, soft row) for chapter 11 own-scope posts that have a soft extraction."""
        K3.init(H)
        t, g, s = K.table(), C.rows(), SX.rows()
        return [(t[n], g[n], s[n]) for n in g if n in t and n in s and GX.in_scope(t[n]) and g[n]["own"]]

    def xs(gk):
        return [(x, h, s) for x, h, s in pop() if x["gender"] == G[gk]]

    def S(rows, c):
        return P(sum(bool(c(h, s)) for x, h, s in rows), len(rows))

    def mean(vals):
        return dict(v=sum(vals) / len(vals) if vals else nan, n=len(vals))

    def med(vals):
        return dict(v=C.quantile(vals, .5) if vals else nan, n=len(vals))

    def wrote(h, s, cat, lenient):
        return cat in s["scat"] or (lenient and any(f in h["self"] for f in HARD_OF.get(cat, ())))

    def missing(h, s, lenient):
        """wanted soft categories with nothing written about oneself in that category."""
        return [c for c in s["wcat"] if not wrote(h, s, c, lenient)]

    def pooled_miss(rows, lenient):
        k = n = 0
        for x, h, s in rows:
            n += len(s["wcat"]); k += len(missing(h, s, lenient))
        return P(k, n)

    def pooled_soft(rows):
        """soft share of all distinct asked conditions: soft categories / (soft categories + hard fields)."""
        a = sum(len(s["wcat"]) for x, h, s in rows); b = sum(len(h["want"]) for x, h, s in rows)
        return P(a, a + b)

    def tone_share(rows, t):
        k = sum(sum(tt == t for c, tt, q in s["self"]) for x, h, s in rows)
        n = sum(len(s["self"]) for x, h, s in rows)
        return P(k, n)

    def dropped():
        d = SX.drops()
        return sum(v for k, v in d.items() if k in ("want", "self"))

    reg("v8.soft.n.rows", "n", "软条件抽取：第 11 章那批帖里有抽取结果的篇数（含泛谈、没写条件的帖）", lambda: dict(v=len(SX.rows())))
    reg("v8.soft.drop.quote", "pct", "模型抽出的软条件条目里，所附原文摘录在帖子原文里找不到（或摘的是话题标签）、按规则丢弃的比例（按条计，全部有抽取结果的帖）",
        lambda: P(dropped(), sum(r["n_raw"] for r in SX.rows().values())))
    reg("v8.soft.drop.looks", "n", "自我描述里摘录含“颜控/卡颜”、按规则判为对对方外貌的要求而不算自述、丢弃的条数",
        lambda: dict(v=SX.drops().get("self_looks_want", 0)))

    for gk in ("f", "m"):
        p, lab = f"v8.soft.{gk}.", GZ[gk]
        rs = lambda gk=gk: xs(gk)
        ws = lambda gk=gk: [(x, h, s) for x, h, s in xs(gk) if s["wcat"]]
        reg(p + "n", "n", f"{lab}：第 11 章口径（条件属于本人或被介绍的人）且有软条件抽取结果的帖数", lambda rs=rs: dict(v=len(rs())))
        reg(p + "want.any", "pct", f"{lab}：至少提了一条对对方的软要求（原文核对过）的比例", lambda rs=rs: S(rs(), lambda h, s: s["want"]))
        reg(p + "self.any", "pct", f"{lab}：至少写了一条对自己的软描述（原文核对过）的比例", lambda rs=rs: S(rs(), lambda h, s: s["self"]))
        reg(p + "want.mean", "x", f"{lab}：每篇对对方的软要求条数，平均（分母：全部帖，没提的算 0）", lambda rs=rs: mean([len(s["want"]) for x, h, s in rs()]))
        reg(p + "want.med", "x", f"{lab}：每篇对对方的软要求条数，中位数（分母：全部帖）", lambda rs=rs: med([len(s["want"]) for x, h, s in rs()]))
        reg(p + "self.mean", "x", f"{lab}：每篇对自己的软描述条数，平均（分母：全部帖）", lambda rs=rs: mean([len(s["self"]) for x, h, s in rs()]))
        reg(p + "self.med", "x", f"{lab}：每篇对自己的软描述条数，中位数（分母：全部帖）", lambda rs=rs: med([len(s["self"]) for x, h, s in rs()]))
        reg(p + "wcat.mean", "x", f"{lab}：提了软要求的帖，平均涉及几个软类目（12 类去重）", lambda ws=ws: mean([len(s["wcat"]) for x, h, s in ws()]))
        reg(p + "hard.mean", "x", f"{lab}：同一批帖（提了软要求的），平均提了几项硬要求（第 11 章九项字段）", lambda ws=ws: mean([len(h["want"]) for x, h, s in ws()]))
        reg(p + "noself", "pct", f"{lab}：提了软要求的帖里，一条软自述都没写的比例", lambda ws=ws: S(ws(), lambda h, s: not s["self"]))
        reg(p + "noself.all", "pct", f"{lab}：提了软要求的帖里，软自述和九项硬自述都没写的比例", lambda ws=ws: S(ws(), lambda h, s: not s["self"] and not h["self"]))
        reg(p + "miss.any", "pct", f"{lab}：提了软要求的帖里，至少有一个要求了的软类目、自己在这一类一条都没写的比例（严格：只看软自述）",
            lambda ws=ws: S(ws(), lambda h, s: missing(h, s, False)))
        reg(p + "miss.all", "pct", f"{lab}：提了软要求的帖里，要求了的软类目自己一类都没写的比例（严格）", lambda ws=ws: S(ws(), lambda h, s: len(missing(h, s, False)) == len(s["wcat"])))
        reg(p + "miss.pool", "pct", f"{lab}：把每篇“要求了的软类目”合在一起，自己在这一类没写的比例（严格：只看软自述；按帖×类目计）",
            lambda ws=ws: pooled_miss(ws(), False))
        reg(p + "miss.pool.len", "pct", f"{lab}：同上，宽松：身材体型一类算上自报身高体重，工作与经济一类算上自报收入、房、车",
            lambda ws=ws: pooled_miss(ws(), True))
        reg(p + "softshare", "pct", f"{lab}：全部帖合计，对对方提的条件里软类目所占的比例（软类目去重后计数 ÷ 软类目数 + 硬字段数）", lambda rs=rs: pooled_soft(rs()))
        reg(p + "softgt", "pct", f"{lab}：至少提了一项要求（软或硬）的帖里，软类目数多于硬字段数的比例",
            lambda rs=rs: S([(x, h, s) for x, h, s in rs() if s["wcat"] or h["want"]], lambda h, s: len(s["wcat"]) > len(h["want"])))
        reg(p + "softonly", "pct", f"{lab}：至少提了一项要求的帖里，只提软要求、一项硬要求都没有的比例",
            lambda rs=rs: S([(x, h, s) for x, h, s in rs() if s["wcat"] or h["want"]], lambda h, s: s["wcat"] and not h["want"]))
        reg(p + "tone.pos", "pct", f"{lab}：软自述条目里，模型判为“长处”（夸自己或说自己好的地方）的比例（按条）", lambda rs=rs: tone_share(rs(), "长处"))
        reg(p + "tone.neg", "pct", f"{lab}：软自述条目里，模型判为“短处或自嘲”的比例（按条）", lambda rs=rs: tone_share(rs(), "短处或自嘲"))
        reg(p + "tone.neu", "pct", f"{lab}：软自述条目里，模型判为“中性陈述”的比例（按条）", lambda rs=rs: tone_share(rs(), "中性陈述"))
        reg(p + "neg.any", "pct", f"{lab}：写了软自述的帖里，至少一条是“短处或自嘲”的比例",
            lambda rs=rs: S([(x, h, s) for x, h, s in rs() if s["self"]], lambda h, s: any(t == "短处或自嘲" for c, t, q in s["self"])))
        for code, cat in CODE.items():
            q = p + f"cat.{code}."
            reg(q + "want", "pct", f"{lab}：对对方提了“{cat}”类软要求的比例（分母：全部帖）",
                (lambda rs=rs, cat=cat: lambda: S(rs(), lambda h, s: cat in s["wcat"]))())
            reg(q + "self", "pct", f"{lab}：写了自己“{cat}”类软描述的比例（分母：全部帖）",
                (lambda rs=rs, cat=cat: lambda: S(rs(), lambda h, s: cat in s["scat"]))())
            reg(q + "miss", "pct", f"{lab}：对对方提了“{cat}”类要求的帖里，自己这一类一条都没写的比例（严格：只看软自述）",
                (lambda rs=rs, cat=cat: lambda: S([(x, h, s) for x, h, s in rs() if cat in s["wcat"]], lambda h, s: cat not in s["scat"]))())
            if cat in HARD_OF:
                reg(q + "miss.len", "pct", f"{lab}：同上，宽松：自报了{'身高或体重' if cat == '身材体型' else '收入、房或车'}也算写了",
                    (lambda rs=rs, cat=cat: lambda: S([(x, h, s) for x, h, s in rs() if cat in s["wcat"]], lambda h, s: not wrote(h, s, cat, True)))())

    why("v8.soft.", "软条件（颜值、身材、性格、人品、情绪价值等）没有刻度，没法比高低。这里只数两件事：对对方提了哪些类、自己在同一类写了什么。"
        "条目由 Haiku 从原文抽出并附摘录，摘录不在原文里的丢弃；类目和“长处/短处”由模型判断，未经人工核对。"
        "“自己这一类没写”不等于“自己这一类不行”：照片里可能有，作者也可能觉得不必写。")
