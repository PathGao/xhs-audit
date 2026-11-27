# What the money in two-sex conflict posts is about, how big, and how money posts do on engagement. Ids are "mt.".
# Computation lives in analysis/money.py on the same note table as numbers.py (gate()[0]).
def register(reg, H, why):
    import money as M  # analysis/ is on sys.path (numbers.py)
    P, ZH = H["P"], H["ZH"]
    H["FAM_EXTRA"].append(("mt.", "8b 对立帖里的钱：用途、大小、互动"))
    df = lambda: H["gate"]()[0]
    kw = lambda: {x["noteId"]: x["kw"] for x in H["feats"]()}
    new = lambda: (lambda s, k: s[s.noteId.map(k).isin(H["NEW_KW"])])(M.money_posts(df()), kw())
    SHORT = {"彩礼嫁妆": "bride", "收入存款": "income", "房子": "house", "日常给钱": "daily", "礼物": "gift", "谁来买单": "pay"}

    for t, s in SHORT.items():
        reg(f"mt.topic.{s}", "pct", f"对立组谈钱的帖（命中 V6）里，提到“{t}”（{M.TOPICS[t]}）的比例；一帖可算多类",
            (lambda t: lambda: P(*M.topic_share(M.money_posts(df()), t)))(t))
        reg(f"mt.topic.{s}.newkw", "pct", f"同上，只看 5 个不带钱的新搜索词（上嫁等）搜到的谈钱帖",
            (lambda t: lambda: P(*M.topic_share(new(), t)))(t))
    why("mt.topic.", "整组的用途分布跟着搜索词走（“彩礼”“零花钱”本身就是搜索词）。不带钱的新词搜到的帖，谈到钱时多半在说对方收入和房子：说“上嫁”时，钱是用来衡量对方条件的尺子。")
    reg("mt.big", "pct", "对立组写出具体金额的帖里，最大金额 ≥10 万元的比例", lambda: P(*M.amount_big(df())))
    why("mt.big", "写出来的数多是年薪、彩礼、房子这种大额，不是一顿饭、一个红包。争的是成家的账，不是日常小钱。")
    for y, zh in (("likes", "点赞"), ("comments", "评论")):
        reg(f"mt.eng.{y}", "x", f"对立组内：谈钱帖的{zh}是不谈钱帖的倍数（OLS log({zh}+1)，控制粉丝、帖龄、视频，按作者聚类，e^β）",
            (lambda y: lambda: M.engagement(df(), y))(y))
        reg(f"mt.eng.{y}.kw", "x", f"同上，再加搜索词固定效应（只在同一个搜索词搜到的帖之间比）",
            (lambda y: lambda: M.engagement(df(), y, kw()))(y))
    why("mt.eng.", "谈钱的帖并没有更多人点赞或评论，反而略少。“钱最能挑起争吵”这个直觉在互动数据里看不到；"
                   "看不到曝光量，所以也可能是谈钱帖被推得少。")
