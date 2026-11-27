# Platform & structure numbers (search rank, search-page notices, IP region, posting hour, comment-section shape, content form).
# All computation lives in analysis/structure.py (same note table as numbers.py: cm_notes/feats). Ids are "st.".
def register(reg, H, why):
    import structure as S  # analysis/ is on sys.path (numbers.py)
    ZH = H["ZH"]
    H["FAM_EXTRA"].append(("st.", "18 搜索、地区、时间与评论区结构"))
    q = lambda k: S.bh(H)[k][1]

    def P(d, qk=None):
        out = {k: d[k] for k in ("v", "k", "n", "lo", "hi") if k in d}
        if qk: out["q"] = q(qk)
        return out

    # ---------------- search rank
    for g in ("dating", "conflict", "control"):
        reg(f"st.rank.likes_top.{g}", "n", f"{ZH[g]}词搜索结果前 20 名的点赞中位数（第一轮搜索，每词 220 张卡片，按帖去重取最好名次）",
            lambda g=g: dict(v=S.rank(H)["cards"][g]["likes_top"], n=S.rank(H)["cards"][g]["n_top"], q=q(f"rank.likes.{g}")))
        reg(f"st.rank.likes_rest.{g}", "n", f"{ZH[g]}词搜索结果第 101 名以后的点赞中位数",
            lambda g=g: dict(v=S.rank(H)["cards"][g]["likes_rest"], n=S.rank(H)["cards"][g]["n_rest"]))
        reg(f"st.rank.age_top.{g}", "days", f"{ZH[g]}词搜索结果前 20 名的帖龄中位数（搜索时距发帖，按笔记 ID 时间戳）",
            lambda g=g: dict(v=S.rank(H)["cards"][g]["age_top"], n=S.rank(H)["cards"][g]["n_top"], q=q(f"rank.age.{g}")))
        reg(f"st.rank.age_rest.{g}", "days", f"{ZH[g]}词搜索结果第 101 名以后的帖龄中位数",
            lambda g=g: dict(v=S.rank(H)["cards"][g]["age_rest"], n=S.rank(H)["cards"][g]["n_rest"]))
    reg("st.rank.b45.top", "pct", "相亲词搜索前 20 名里（已打开的帖）作者小号评分 4–5 分的比例", lambda: P(S.rank(H)["dating"]["top"]["b45"], "rank.b45"))
    reg("st.rank.b45.rest", "pct", "相亲词搜索第 21 名以后（已打开的帖）作者小号评分 4–5 分的比例", lambda: P(S.rank(H)["dating"]["rest"]["b45"]))
    reg("st.rank.lead.top", "pct", "相亲词搜索前 20 名里（已打开的帖）首屏评论有显性导流入口的比例", lambda: P(S.rank(H)["dating"]["top"]["lead"], "rank.lead"))
    reg("st.rank.lead.rest", "pct", "相亲词搜索第 21 名以后（已打开的帖）首屏评论有显性导流入口的比例", lambda: P(S.rank(H)["dating"]["rest"]["lead"]))
    why("st.rank.", "搜索默认排序把点赞多、发得近的帖往前放，这和多数平台“热度+新鲜度”的做法一致。但小号评分高的帖和带导流入口的帖并没有被压到后面，"
                    "前 20 名和后面差不多。也就是说，排序在意的是互动，不看账号像不像小号。排名还受审计号所在地、浏览历史和搜索时刻影响，只代表这一个账号那一天看到的。")

    # ---------------- search-page notices
    reg("st.notice.kw", "pct", "记录了搜索页提示的搜索词里，出现安全提示的比例（相亲组的词没有记录）",
        lambda: S.wilson(S.notice(H)["kw_yes"], S.notice(H)["kw_total"]))
    reg("st.notice.lead.yes", "pct", "门槛+搭子组：出安全提示的搜索词下，帖子首屏有显性导流入口的比例", lambda: P(S.notice(H)["lead_True"], "notice.lead"))
    reg("st.notice.lead.no", "pct", "门槛+搭子组：不出提示的搜索词下，帖子首屏有显性导流入口的比例", lambda: P(S.notice(H)["lead_False"]))
    reg("st.notice.b45.yes", "pct", "门槛+搭子组：出安全提示的搜索词下，作者小号评分 4–5 分的比例", lambda: P(S.notice(H)["b45_True"], "notice.b45"))
    reg("st.notice.b45.no", "pct", "门槛+搭子组：不出提示的搜索词下，作者小号评分 4–5 分的比例", lambda: P(S.notice(H)["b45_False"]))
    reg("st.notice.kwmed.yes", "pct", "门槛+搭子组，以搜索词为单位：出提示的词导流帖比例的中位数（n=词数，Mann–Whitney p 见 q 字段外的 p）",
        lambda: dict(v=S.notice(H)["kw_lead_med"][True], n=S.notice(H)["kw_n"][True], p=S.notice(H)["p_lead_kw"]))
    reg("st.notice.kwmed.no", "pct", "门槛+搭子组，以搜索词为单位：不出提示的词导流帖比例的中位数",
        lambda: dict(v=S.notice(H)["kw_lead_med"][False], n=S.notice(H)["kw_n"][False]))
    why("st.notice.", "平台在“找对象+条件”“同城/旅游搭子”“豪宅”“男友送车”这类词上挂“谨防诈骗”“注意个人安全”。这些都是要和陌生人见面、谈钱的场景，"
                      "平台按搜索词的风险类型挂提示，不是按帖子挂。挂了提示的词下，导流入口和高分小号确实更多，说明提示放的位置大体对。"
                      "但这只能说明位置和风险同向，说明不了提示有没有用。提示词只有 6 个、样本小，按词算时差别勉强显著。")

    # ---------------- IP region
    for g in ("dating", "buddy", "conflict", "control"):
        reg(f"st.ip.bj.{g}", "pct", f"{ZH[g]}组帖子作者 IP 属地为北京的比例（主页属地，缺则用笔记页）", lambda g=g: P(S.region(H)["group"][g]["bj"]))
    reg("st.ip.bj.dating_generic", "pct", "相亲组里不带城市名的搜索词（相亲、征婚、找对象…）搜到的帖，作者 IP 为北京的比例", lambda: P(S.region(H)["kw"]["dating_generic"], "ip.dating"))
    reg("st.ip.bj.dating_othercity", "pct", "相亲组里“外地城市+相亲”（不含北京相亲）搜到的帖，作者 IP 为北京的比例", lambda: P(S.region(H)["kw"]["dating_othercity"]))
    reg("st.ip.bj.ctrl_place", "pct", "对照组“美食探店”“咖啡探店”搜到的帖，作者 IP 为北京的比例", lambda: P(S.region(H)["kw"]["ctrl_place"], "ip.ctrl"))
    reg("st.ip.bj.ctrl_home", "pct", "对照组其余 11 个词（家常菜、通勤穿搭…）搜到的帖，作者 IP 为北京的比例", lambda: P(S.region(H)["kw"]["ctrl_home"]))
    why("st.ip.bj.", "北京只占全国人口很小一块，但凡是“跟地点有关”的词（不带城市的相亲词、探店），搜出来的作者里北京人特别多；指定了外地城市，北京几乎消失；"
                     "做菜、穿搭这种和地点无关的词，北京占比回落。最可能的解释是搜索按搜索者所在地推“同城”内容，而审计号的所在地多半在北京（未核实）。"
                     "所以各组的地区分布反映的是平台怎么给这个账号推内容，不是发帖人群的真实分布。IP 属地是省级标签，也不是身份证明。")
    reg("st.city.claimed", "pct", "相亲组帖子正文/标题提到城市名的比例", lambda: P(S.region(H)["claimed"]))
    reg("st.city.mismatch", "pct", "提到城市的相亲帖里，作者 IP 省份不在所提城市中的比例（城市名 vs 省名比较，沿用 analyze.py，偏高）", lambda: P(S.region(H)["mismatch"]))
    reg("st.city.mismatch.01", "pct", "同上，只看小号评分 0–1 分的作者", lambda: P(S.region(H)["mismatch_0–1"], "city.mismatch"))
    reg("st.city.mismatch.45", "pct", "同上，只看小号评分 4–5 分的作者", lambda: P(S.region(H)["mismatch_4–5"]))
    why("st.city.", "相亲帖写的城市常常是“想找哪里的人”，不是“我在哪里”：在外地读书工作、想回老家找对象的人很多；IP 只到省，城市名和省名本来就对不上。"
                    "不一致的比例在低分和高分作者里几乎一样，所以“IP 和自称城市不符”不能当小号或引流号的信号。")

    # ---------------- late-night posting
    for g in ("dating", "buddy", "relation", "control"):
        reg(f"st.late.{g}", "pct", f"{ZH[g]}组帖子在北京时间 0–5 点发出的比例", lambda g=g: P(S.late(H)[g], f"late.{g}" if g != "control" else None))
    reg("st.late.dating.01", "pct", "相亲组内，小号评分 0–1 分作者的帖 0–5 点发出的比例", lambda: P(S.late(H)["dating_0–1"], "late.band"))
    reg("st.late.dating.45", "pct", "相亲组内，小号评分 4–5 分作者的帖 0–5 点发出的比例", lambda: P(S.late(H)["dating_4–5"]))
    why("st.late.", "找对象、找搭子、想感情问题，很多是夜里一个人时才动手写的；做菜、探店、穿搭博主多在白天和傍晚按节奏更新。"
                    "相亲组里高分和低分作者深夜发帖一样多，说明深夜发帖是“这类话题的人”的习惯，不是批量账号的排班痕迹。")

    # ---------------- comment-section structure
    for g in ("dating", "conflict", "relation", "control"):
        reg(f"st.top1.{g}", "pct", f"{ZH[g]}帖：最热的一条他人评论占首屏他人评论总点赞的比例，帖均（≥5 条他人评论且点赞合计 ≥10 的帖；CI 为正态近似）",
            lambda g=g: S.threads(H)["top1"][g])
        reg(f"st.deep.{g}", "pct", f"{ZH[g]}帖：首屏他人一级评论里，楼中楼回复 ≥3 条的比例（按评论计）", lambda g=g: P(S.threads(H)["deep"][g]))
        reg(f"st.authin.{g}", "pct", f"{ZH[g]}帖：首屏他人一级评论里，作者在楼中楼回过话的比例（按评论计）", lambda g=g: P(S.threads(H)["author_in"][g]))
    for g in ("dating", "conflict", "relation"):
        for k, nm in (("top1", "最热评论点赞占比"), ("deep", "≥3 回复评论占比")):
            reg(f"st.adj.{k}.{g}", "pp", f"{ZH[g]}帖{nm}减对照帖（百分点，OLS 控制首屏评论条数、总评论、点赞、帖龄，按作者聚类）",
                lambda g=g, k=k: dict(S.threads(H)["adj"][(k, g)], q=q(f"{k}.{g}")))
    why("st.top1.", "对照帖（美食、穿搭）的评论区像“围观”：一条说中大家心思的评论会被集中点赞。相亲帖的评论多是各自的自我介绍或打招呼，大家不给别人的自介点赞，赞就散开了。")
    why("st.deep.", "楼中楼回复多，说明有人在一条评论下来回接话。两性对立和纯感情帖的楼更深，符合“观点帖招来讨论甚至争论”；相亲帖的楼很浅，评论是对作者说的，不是彼此对话。"
                    "回复多不等于吵架：首屏看不到语气，我们的敌意词表人工核对精度只有约 28%，所以这里不判断是不是在吵。")
    why("st.authin.", "对照组博主有经营账号的习惯，会在楼里回粉丝；相亲帖作者多转私信，评论区里不接话，和第 7 节“作者一条没回”是同一现象的另一面。")
    why("st.adj.", "控制了评论多少、点赞多少、帖子发了多久之后，组间差别方向不变，说明不是“相亲帖评论少”造成的机械差别。")

    # ---------------- accounts commenting under many authors
    W = lambda: S.wide(H)
    reg("st.wide.n", "n", "在 ≥5 位不同作者的帖下留过首屏他人评论的账号数（全部组合计）", lambda: dict(v=W()["n_wide"], n=W()["n_commenters"]))
    for g in ("dating", "conflict", "threshold", "relation", "control"):
        reg(f"st.wide.eq.{g}", "pct", f"{ZH[g]}组随机抽 800 帖（200 次），样本内在 ≥5 位不同作者帖下留言的账号写的评论占比（区间为抽样 2.5–97.5 百分位）",
            lambda g=g: W()["eq"][g])
    reg("st.wide.all.dating", "pct", "全数据：相亲帖首屏他人评论里，由 ≥5 作者账号写的比例", lambda: P(W()["all"]["dating"]))
    reg("st.wide.eq.ratio", "x", "等量抽样下“≥5 作者账号评论占比”：相亲组 ÷ 对照组", lambda: dict(v=W()["eq_ratio"]))
    reg("st.wide.lead", "pct", "相亲帖下 ≥5 作者账号写的评论里，含显性导流入口的比例", lambda: P(W()["lead_wide"]))
    reg("st.wide.lead.other", "pct", "相亲帖下其他账号写的评论里，含显性导流入口的比例", lambda: P(W()["lead_other"]))
    why("st.wide.", "同样看 800 帖，相亲帖下“到处留言”的账号多得多。最直接的解释是找对象的人挨个在相亲帖下贴自我介绍（借楼），广撒网。"
                    "如果这些账号是协同引流的，它们的评论应更常带导流入口；实际上它们和普通评论者一样低。所以这是求偶行为的结构，不是协同引流的证据（与 N5 判定一致）。")

    # ---------------- content form
    F = lambda: S.form(H)
    for g in ("dating", "conflict", "buddy", "control"):
        reg(f"st.form.video.{g}", "pct", f"{ZH[g]}组视频帖比例", lambda g=g: P(F()[g]["video"], f"form.video.{g}" if g != "control" else None))
        reg(f"st.form.img.{g}", "n", f"{ZH[g]}组图文帖的图片数中位数", lambda g=g: dict(v=F()[g]["img"], n=len(F()[g]["_img"])))
        reg(f"st.form.title.{g}", "n", f"{ZH[g]}组标题字数中位数", lambda g=g: dict(v=F()[g]["title"], n=len(F()[g]["_title"])))
        reg(f"st.form.tags.{g}", "n", f"{ZH[g]}组话题标签数中位数", lambda g=g: dict(v=F()[g]["tags"], n=len(F()[g]["_tags"])))
    why("st.form.", "对照组是会经营内容的博主：多图、拍视频、标题写满、标签打满，为的是被推荐。相亲和两性话题的帖多是一张图或纯文字，标题短、标签少，"
                    "是普通人“说一件事、找一个人”的发法，不是为流量做的内容。这也意味着这些帖主要靠搜索被找到，而不是靠推荐流。")
