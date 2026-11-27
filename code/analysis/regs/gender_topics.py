# 女性作者多的话题与戾气（analysis/gender_topics.py）。ids 前缀 "gt."。
import os, sys

SECTION = ("gt.", "16 女性作者多的话题与戾气")


def register(reg, H, why):
    sys.path.insert(0, os.path.join(H["ROOT"], "analysis"))
    _gt = {}
    H["FAM_EXTRA"].append(SECTION)

    def GT():
        if not _gt:
            import gender_topics
            _gt["m"] = gender_topics
        return _gt["m"]

    def lex(key): return lambda: GT().lexicon()[key]

    def orx(o): return dict(v=o["v"], lo=o["lo"], hi=o["hi"], n=o["n"])

    def host(sex):
        def f():
            df, *_ = GT().load()
            e = df[(df.n_oth > 0) & (df.gender == sex)]
            return H["P"](int(e.any_host.sum()), len(e))
        return f

    def unset():
        df, *_ = GT().load()
        return H["P"](int((df.gender == 2).sum()), len(df))

    def cov():
        *_, c = GT().load()
        return H["P"](c["setg"], c["n"])

    reg("gt.unset", "pct", "作者主页没有公开性别的帖占比（全部帖；1=女、0=男已和主页性别图标逐个核对）", unset)
    reg("gt.commenter", "pct", "首屏他人评论中，评论者有主页且填了性别的比例（评论记录本身没有性别字段）", cov)
    reg("gt.lex.prec", "pct", "敌意词表（gatekeep HOSTILE_RX）随机 40 条命中里，人工判为真敌意（攻击人或贬低第三方/群体）的比例", lex("prec"))
    reg("gt.lex.attack", "pct", "同一 40 条命中里，直接攻击发帖人或其他评论者的比例", lex("attack"))
    reg("gt.lex.miss", "pct", "随机 40 条未命中里，人工判为敌意的比例（漏判）", lex("miss"))
    reg("gt.lex.recall", "pct", "粗估词表召回率：命中里的真敌意 ÷（命中里的真敌意 + 未命中里漏掉的），区间用漏判比例的 Wilson 端点", lex("recall"))
    reg("gt.lex.strict", "pct", "试做的更严词表（只留脏话和“也配”类句式）随机 40 条命中里真敌意的比例", lex("strict"))
    reg("gt.lex.clean", "pct", "清洗词表（去掉复核中多为误判的词和与搜索词重名的词）在已复核样本里的精确率（事后估计，偏乐观）", lex("clean"))
    reg("gt.n.kw", "n", "进入搜索词层面分析的搜索词数（≥20 位填了性别的作者、≥20 篇有他人首屏评论的帖）", lambda: dict(v=len(GT().kw_table()[1])))
    reg("gt.rho.all", "x", "搜索词层面：女性作者比例与“≥1 条敌意评论的帖占比”的 Spearman ρ（bootstrap 95% CI）",
        lambda: orx(GT().kw_rho()[("rate", "all")]))
    reg("gt.rho.within", "x", "同上，但先各减去本组均值（只比同一组里的搜索词）", lambda: orx(GT().kw_rho()[("rate", "within")]))
    reg("gt.or.fs", "x", "帖子层面 logit：搜索词女性作者比例（去掉本帖作者）每 +10pp，首屏有敌意评论的优势比（组固定效应 + 赞、评、帖龄、首屏评论数、视频、作者性别，按搜索词聚类）",
        lambda: orx(GT().orci(GT().models()[("main", "logit", "fe")], "fs10")))
    reg("gt.or.fs.clean", "x", "同 gt.or.fs，但结果改用清洗词表", lambda: orx(GT().orci(GT().models()[("clean", "logit", "fe")], "fs10")))
    reg("gt.or.fs.drop3", "x", "同 gt.or.fs，但去掉谈男性外貌的 3 个搜索词（丑男、矮男、男生 身高 自卑）", lambda: orx(GT().robust()["drop3"]))
    reg("gt.or.female", "x", "同一搜索词内：女性作者的帖 vs 男性作者的帖，首屏有敌意评论的 Mantel–Haenszel 合并优势比", lambda: orx(GT().author_mh()["any_host"]))
    reg("gt.host.female", "pct", "女性作者的帖首屏至少 1 条他人敌意评论的比例（全部 8 组，分母=有他人首屏评论的帖）", host(1))
    reg("gt.host.male", "pct", "男性作者的帖首屏至少 1 条他人敌意评论的比例（同上）", host(0))
    reg("gt.attack.n", "n", "同一楼里 ≥2 个不同他人账号各发敌意评论的帖数（全部 8 组）", lambda: dict(v=int(GT().load()[0].any_attack.sum())))

    why("gt.", "女性作者比例是话题的代理，不是读者性别；敌意是词表命中，精确率约三成，召回率很低，所有数字都只是方向参考。")
    why("gt.unset", "四成作者不公开性别。相亲类小号常故意不填，所以“女性比例”只能在填了性别的人里算，填与不填的人可能不一样。")
    why("gt.commenter", "评论者几乎都没有性别数据：评论记录不带性别，只有恰好也在样本里发帖的人才有主页。所以拿不到读者性别。")
    why("gt.lex.prec", "大多数命中不是骂人：有人写“我破防了”是说自己难过，有人在相亲自我介绍里写“拜金勿扰”，有人自嘲“穷鬼”“矮子”。")
    why("gt.lex.attack", "真冲着发帖人去的很少。评论里的狠话多是骂不在场的前任或某类人，帮发帖人出气。")
    why("gt.lex.miss", "没命中的评论里也有阴阳怪气和指责，只是不带词表里的字。")
    why("gt.lex.recall", "漏判比例看着小，但未命中的评论有九万多条，乘起来远多于命中的。词表只抓到敌意的一小部分。")
    why("gt.lex.strict", "把词表收紧也没用：误判从“破防了”换成了“匹配吗”“水滚开”。中文短评论靠字面匹配判断语气，天花板很低。")
    why("gt.lex.clean", "去掉明显误判的词以后看着准了，但这是看完样本再改的词表，没在新样本上检验过。")
    why("gt.n.kw", "帖子太少的搜索词比例不稳，不进这一步。")
    why("gt.rho.all", "女性作者多的话题，敌意词反而略少。主要因为“丑男”“矮男”这类谈男性外貌的话题女性作者少，评论里又常出现词表里的字。")
    why("gt.rho.within", "只在同一组里比也是同一方向，说明不全是组别构成造成的。")
    why("gt.or.fs", "控制热度和帖龄以后，方向不变：话题的女性作者越多，首屏出现敌意词越少。")
    why("gt.or.fs.clean", "换成去掉误判词的词表，方向和大小都差不多。")
    why("gt.or.fs.drop3", "去掉三个谈男性外貌的词，关联变弱、区间跨 1。负相关主要靠这三个话题撑着。")
    why("gt.or.female", "同一个话题下，女作者和男作者的帖收到敌意词的机会差不多，测不出差别。")
    why("gt.host.female", "女作者的帖里大约每 40 篇有 1 篇首屏出现敌意词。")
    why("gt.host.male", "男作者的帖比例几乎一样。")
    why("gt.attack.n", "“来回互怼”在首屏几乎看不到：一万篇帖里只有个位数，而且多半是词表误判，无法当争吵指标。")
