# 模型打标（Claude Haiku，analysis/label_haiku.py 打标，analysis/labels.py 分析）。ids 前缀 "lb."。
import os, sys

SECTION = ("lb.", "19 模型打标")


def register(reg, H, why):
    sys.path.insert(0, os.path.join(H["ROOT"], "analysis"))
    _m = {}
    H["FAM_EXTRA"].append(SECTION)

    def LB():
        if not _m:
            import labels
            _m["m"] = labels
        return _m["m"]

    def pct(d): return dict(v=d["v"], k=d["k"], n=d["n"], lo=d["lo"], hi=d["hi"])
    def orx(o): return dict(v=o["v"], lo=o["lo"], hi=o["hi"], n=o["n"])
    def kap(kind, key): return lambda: dict(v=LB().reliability()[kind]["res"][key]["kappa"], n=LB().reliability()[kind]["res"][key]["n"])
    def acc(kind, key): return lambda: pct(LB().hand()[kind][key]["acc"])
    def lex(i, k): return lambda: pct(LB().lex_vs_model()[i][k])

    # 覆盖与费用
    reg("lb.n.notes", "n", "有模型标签的笔记数（全部 8 组）", lambda: dict(v=int(LB().notes().labelled.sum())))
    reg("lb.n.comments", "n", "有模型标签的首屏他人评论条数（每组最多 300 篇帖的分层样本）", lambda: dict(v=int(LB().comments().in_sample.sum())))
    reg("lb.cost", "x", "打标总费用估计（美元，按返回 usage 和标价算，含信度检验和重试）", lambda: dict(v=round(LB().cost()[1]["usd"], 2)))

    # 信度：两遍独立打标（A 手册原文，B 改写手册 + 选项打乱），400 篇笔记 / 80 篇帖的评论
    for key, name in [("post_type", "帖子类型"), ("host_any", "性别敌意（有/无）"), ("generalize", "一概而论"), ("money", "提到钱"), ("hard_req", "硬门槛")]:
        reg(f"lb.kappa.{key}", "x", f"两遍独立打标的 Cohen's κ：笔记的{name}（400 篇随机笔记）", kap("notes", key))
    for key, name in [("stance", "立场"), ("host_any", "敌意（有/无）")]:
        reg(f"lb.kappa.c.{key}", "x", f"两遍独立打标的 Cohen's κ：评论的{name}（80 篇帖的全部首屏他人评论）", kap("comments", key))
    # 人工核对
    for key, name in [("post_type", "帖子类型"), ("host_any", "性别敌意（有/无）"), ("money", "提到钱"), ("hard_req", "硬门槛")]:
        reg(f"lb.acc.{key}", "pct", f"人工盲标 60 篇笔记，模型与人工一致的比例：{name}", acc("notes", key))
    for key, name in [("stance", "立场"), ("host_any", "敌意（有/无）")]:
        reg(f"lb.acc.c.{key}", "pct", f"人工盲标 80 条评论，模型与人工一致的比例：{name}", acc("comments", key))
    # 模型 vs 人工复核过的敌意评论
    def rv(k):
        def f():
            u = LB().review_check()["uniq"]
            return pct(LB().P(u["tp"], u["tp"] + (u["fp"] if k == "prec" else u["fn"])))
        return f
    reg("lb.rev.prec", "pct", "人工复核过敌意的评论里（118 条，去重），模型判敌意的有多少人工也判敌意（不加权）", rv("prec"))
    reg("lb.rev.rec", "pct", "同上，人工判敌意的评论里模型也判敌意的比例（不加权）", rv("rec"))
    reg("lb.rev.wrec", "pct", "按词表命中/未命中的抽样比例加权到全部他人评论后，模型敌意的召回率（粗估，N 样本敌意只有个位数）",
        lambda: dict(v=LB().review_check()["w_rec"]))

    # 词表 vs 模型（模型为参照）
    L = ["host", "gen", "money", "height", "looks", "income", "chost"]
    names = ["帖子正文性别敌意词表", "V5 异性群体指代词表", "V6 金钱词或金额", "G1 卡身高", "G2 卡颜", "G3 卡钱", "评论敌意词表 HOSTILE_RX"]
    for i, (s, nm) in enumerate(zip(L, names)):
        reg(f"lb.lex.{s}.prec", "pct", f"{nm}命中的里面，模型也判“是”的比例（以模型为参照的精确率）", lex(i, "prec"))
        reg(f"lb.lex.{s}.rec", "pct", f"模型判“是”的里面，{nm}也命中的比例（以模型为参照的召回率）", lex(i, "rec"))

    # 帖子类型
    reg("lb.dating.genuine", "pct", "相亲组笔记被模型判为“真诚个人征婚”的比例", lambda: pct(LB().type_share("dating", "真诚个人征婚")))
    reg("lb.dating.agency", "pct", "相亲组笔记被模型判为“中介或红娘”的比例", lambda: pct(LB().type_share("dating", "中介或红娘")))
    reg("lb.dating.lead", "pct", "相亲组笔记被模型判为“引流或广告”的比例", lambda: pct(LB().type_share("dating", "引流或广告")))
    reg("lb.dating.agencylead", "pct", "相亲组笔记被模型判为中介或红娘、引流或广告的合计比例", lambda: pct(LB().type_share("dating", ["中介或红娘", "引流或广告"])))
    for g in ["conflict", "threshold", "buddy", "relation", "wealth", "consume", "control"]:
        reg(f"lb.agencylead.{g}", "pct", f"{H['ZH'][g]}组笔记被模型判为中介/引流的比例", (lambda g: lambda: pct(LB().type_share(g, ["中介或红娘", "引流或广告"])))(g))
    reg("lb.conflict.bait", "pct", "两性对立组笔记被模型判为“对立引战”的比例", lambda: pct(LB().type_share("conflict", "对立引战")))
    reg("lb.conflict.help", "pct", "两性对立组笔记被模型判为“情感求助或倾诉”的比例", lambda: pct(LB().type_share("conflict", "情感求助或倾诉")))
    reg("lb.control.bait", "pct", "对照组笔记被模型判为“对立引战”的比例", lambda: pct(LB().type_share("control", "对立引战")))

    # 敌意
    for g in H["G"]:
        reg(f"lb.host.{g}", "pct", f"{H['ZH'][g]}组笔记本身被模型判为有性别敌意（轻或强）的比例", (lambda g: lambda: pct(LB().host_share(g)))(g))
        reg(f"lb.chost.{g}", "pct", f"{H['ZH'][g]}组首屏他人评论被模型判为有敌意（轻或强）的条数占比（分层样本）",
            (lambda g: lambda: pct(LB().com_share(g, "hostility", {"轻", "强"})))(g))
    reg("lb.host.mh", "x", "同一搜索词内女作者 vs 男作者：笔记本身有性别敌意的 Mantel–Haenszel 合并优势比（>1 = 女作者更多）", lambda: orx(LB().host_mh()))
    reg("lb.recv.mh", "x", "同一搜索词内女作者 vs 男作者：首屏收到 ≥1 条模型判敌意评论的 Mantel–Haenszel 合并优势比", lambda: orx(LB().recv_mh()))

    # 评论立场
    for g in ["dating", "conflict", "control"]:
        reg(f"lb.stance.attack.{g}", "pct", f"{H['ZH'][g]}组首屏他人评论里立场为攻击或嘲讽的比例", (lambda g: lambda: pct(LB().com_share(g, "stance", {"攻击", "嘲讽"})))(g))
        reg(f"lb.stance.support.{g}", "pct", f"{H['ZH'][g]}组首屏他人评论里立场为支持的比例", (lambda g: lambda: pct(LB().com_share(g, "stance", {"支持"})))(g))
        reg(f"lb.stance.lure.{g}", "pct", f"{H['ZH'][g]}组首屏他人评论里立场为导流站外的比例", (lambda g: lambda: pct(LB().com_share(g, "stance", {"导流站外"})))(g))
    reg("lb.pitch.dating", "pct", "相亲组首屏他人评论里自荐（报条件或想认识作者）的比例", lambda: pct(LB().com_share("dating", "self_pitch", [True])))

    # 小号评分 vs 模型的中介/引流
    for b, s in [("0–1", "01"), ("2–3", "23"), ("4–5", "45")]:
        reg(f"lb.band{s}.lead", "pct", f"相亲组小号评分 {b} 分的作者里，有帖被模型判为中介/引流的比例（按作者）", (lambda b: lambda: pct(LB().band_lead(b)))(b))
    reg("lb.band.or", "x", "相亲组：评分 4–5 分 vs 0–3 分的作者被模型判为中介/引流的 Fisher 优势比", lambda: dict(v=LB().band_test()["v"]))

    reg("lb.rev.wprec", "pct", "按词表命中/未命中的抽样比例加权到全部他人评论后，模型敌意的精确率（粗估，靠 N 样本里 3 条误判外推）",
        lambda: dict(v=LB().review_check()["w_prec"]))
    reg("lb.agency.indating", "pct", "全部被模型判为“中介或红娘”的笔记里，属于相亲组的比例", lambda: pct(LB().agency_in_dating()))
    reg("lb.fans.lead", "n", "被模型判为中介/引流的笔记，作者粉丝数中位数", lambda: dict(v=LB().fans_median(True)))
    reg("lb.fans.other", "n", "其余笔记的作者粉丝数中位数", lambda: dict(v=LB().fans_median(False)))

    why("lb.", "模型标签是判断，不是真值。两遍打标和人工核对量出了它的误差；和词表比的时候也是拿模型当参照，不是真正的精确率和召回率。")
    why("lb.cost", "一万多篇笔记加两千多篇帖的评论，还各跑了两个手册版本，总共四美元左右。贵的是人工核对，不是模型。")
    why("lb.kappa.", "同一篇帖换一种说法再问一遍，帖子类型、钱、门槛这些标签基本不变。敌意标签变得多：敌意本来就少，又多在“算不算阴阳怪气”的边上，换个问法就会翻。")
    why("lb.acc.", "笔记标签和人工大体一致，分歧在边界上：讲自己感情的帖算“倾诉”还是“日常分享”。评论立场一致率低，主要是模型把“dd”、借楼自荐这类短回复判成“支持”，人工判“无关”。")
    why("lb.acc.c.host_any", "一致率高是因为敌意评论少，80 条里人工只判了 3 条，这个数说明不了模型抓敌意的本事。")
    why("lb.rev.", "在人工读过的评论上，模型比词表准得多：它能分清“我破防了”是说自己难过，“拜金勿扰”是择偶条件。")
    why("lb.rev.wprec", "但放到全部评论上，模型会多判：没命中词表的九万多条评论里，模型偶尔把玩笑和吐槽判成敌意，乘上基数就多了。所以模型给的敌意比例偏高，适合比较组间高低，不适合当绝对水平。")
    why("lb.lex.", "身高、金钱的词表和模型大体一致，词表命中的多数模型也认。敌意和“一概而论”的词表和模型几乎对不上：词表命中的多数模型不认，模型认的词表多数没抓到。")
    why("lb.lex.income", "卡钱词表里含“彩礼”，模型的“收入门槛”只看对伴侣的收入和房车要求，两边定义本来就不同。")
    why("lb.dating.", "搜“相亲”出来的帖，四分之三读起来像真人在找对象，明着的中介和引流号是少数。但中介和引流号常用真人征婚的口吻发帖，单看文字分不出的会被算进“真诚”，所以这是下限。")
    why("lb.agencylead.", "其他组被判引流的帖也不少，但多是种草带货、推 App，和相亲中介不是一回事。")
    why("lb.agency.indating", "自称红娘、替人征婚的帖本来就少，一半以上在相亲组。")
    why("lb.fans.", "被判中介/引流的帖，作者粉丝明显更多。做生意的账号要攒粉丝，不会是空壳小号。")
    why("lb.conflict.", "搜两性对立的词，出来的帖多数是讲自己的感情和家事，以挑事为主的只有几十分之一。挑起争论的是话题，不一定是发帖人。")
    why("lb.host.", "帖子本身带性别敌意的很少，而且几乎都是轻的：贬称、阴阳怪气。两性对立组最多，对照组几乎没有。")
    why("lb.chost.", "评论里的敌意也是少数，几乎都是轻的。炫富组评论最冲：别人晒钱，评论区酸的人多。")
    why("lb.host.mh", "同一个话题下，女作者和男作者发帖带敌意的机会差不多。")
    why("lb.recv.mh", "同一个话题下，女作者的帖收到敌意评论反而略少。词表测不出这个差别。但模型的敌意标签误差大，又只有一次检验，只能当线索。")
    why("lb.stance.", "首屏评论大多是支持、提问或闲聊，直接攻击发帖人的很少。两性对立组和炫富组的攻击和嘲讽比别的组多一些。")
    why("lb.pitch.dating", "相亲帖下面三条评论里就有一条是别人报自己的条件。评论区本身也在当相亲角用。")
    why("lb.band", "评分高的作者没有更多被判成中介或引流，反而更少。和之前看导流入口的检查一样：评分抓的是“粉丝少、新号、不回复、不填性别”，做生意的号恰恰粉丝多；真人用小号找对象反而会得高分。")
