# v9 comment-section checks on existing labels only (analysis/cmt_v9.py, no model calls).
# E6 "v9.doubt.*": posts stating a high own condition vs not, share of first-screen comments labelled 质疑真假,
#   women and men authors separately. Population: own-scope (本人择偶 / 代他人征婚) posts of analysis/gap_compare.py.
# E9 "v9.likew.*": first-screen top-level comments by stance, the stance's share of likes vs its share of comments.
# Every rate is a note-level mean; every interval a note-cluster bootstrap (2000 draws, fixed seed).
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not (os.path.exists(f"{root}/data/gap_v1.jsonl") and os.path.exists(f"{root}/data/labels_v3_comments.jsonl")): return
    import cmt_v9 as V
    V.init(H)
    H["FAM_EXTRA"].append(("v9.doubt.", "28 v9：自报高条件被质疑"))
    H["FAM_EXTRA"].append(("v9.likew.", "29 v9：评论点赞投给了谁"))
    GZ = {"f": "女作者", "m": "男作者"}

    # ------------------------------------------------------------ E6
    p = "v9.doubt."
    pop = lambda gk: [x for x in V.doubt_pop() if x[0]["gender"] == V.GEN[gk]]
    for gk in ("f", "m"):
        reg(p + f"n.{gk}", "n", f"{GZ[gk]}：本人或代他人征婚、有已打标签首屏评论的帖数", (lambda gk=gk: lambda: dict(v=len(pop(gk))))())
        reg(p + f"c.{gk}", "n", f"{GZ[gk]}：上面这些帖的已打标签首屏评论条数（含楼中楼）", (lambda gk=gk: lambda: dict(v=V.doubt_all()[f"c.{gk}"]))())
        reg(p + f"base.{gk}", "pct", f"{GZ[gk]}：这些帖首屏评论里“质疑真假”的比例（每篇先算比例再按篇平均）", (lambda gk=gk: lambda: V.doubt_all()[gk])())
        reg(p + f"base.x.{gk}", "pct", f"{GZ[gk]}：同上，分母去掉应征、借楼自荐、引流三类评论", (lambda gk=gk: lambda: V.doubt_all()["x" + gk])())
        h = V.BASE_H[V.GEN[gk]] + V.H_MARGIN
        reg(p + f"th.h.{gk}", "x", f"{GZ[gk]}：“身高明显高于同性别平均”的线（厘米）：全国 18–44 岁同性别平均身高加 5 厘米", (lambda h=h: lambda: dict(v=h))())
        inc = lambda gk=gk: [r for x, r, f, cs in pop(gk) if "inc" in f]
        reg(p + f"inc.city.{gk}", "pct", f"{GZ[gk]}：写了自身收入的帖里，按所在城市私营单位平均工资比较的比例（其余所在城市没有该口径，按全国私营单位平均工资比较）",
            (lambda inc=inc: lambda: H["P"](sum(V.inc_line_src(r) == "city" for r in inc()), len(inc())))())
    reg(p + "base.d", "pp", "“质疑真假”比例 男作者 − 女作者（本人或代他人征婚帖，按篇平均，区间按帖重抽）", lambda: V.doubt_all()["d"])
    reg(p + "base.ds", "pp", "同上，先在每个关键词大类内相减，再按男作者帖的大类构成加权", lambda: V.doubt_all()["ds"])

    KEYS = {
        "any": "四项（收入、学历、房、身高）里至少一项高 vs 一项都不高（含都没写）",
        "any2": "四项里至少一项高 vs 写了其中至少一项但都不高",
        "inc": "自报年收入高于所在城市私营单位平均工资（城市无该口径时用全国）vs 其余",
        "edu": "自报硕士及以上 vs 其余",
        "house": "自报有房 vs 其余",
        "height": "自报身高达到同性别平均加 5 厘米 vs 其余",
    }
    for key, lab in KEYS.items():
        q = f"{p}{key}."
        g = lambda k, key=key: (lambda: V.doubt(key)[k])
        for gk in ("f", "m"):
            z = GZ[gk]
            reg(q + f"nhi.{gk}", "n", f"{z}，{lab}：高条件一侧的帖数", (lambda key=key, gk=gk: lambda: dict(v=V.doubt(key)[f"nhi.{gk}"]))())
            reg(q + f"nlo.{gk}", "n", f"{z}，{lab}：对照一侧的帖数", (lambda key=key, gk=gk: lambda: dict(v=V.doubt(key)[f"nlo.{gk}"]))())
            reg(q + f"hi.{gk}", "pct", f"{z}，{lab}：高条件一侧首屏评论里“质疑真假”的比例（按篇平均）", g(f"hi.{gk}"))
            reg(q + f"lo.{gk}", "pct", f"{z}，{lab}：对照一侧首屏评论里“质疑真假”的比例（按篇平均）", g(f"lo.{gk}"))
            reg(q + f"d.{gk}", "pp", f"{z}，{lab}：“质疑真假”比例 高条件 − 对照（区间按帖重抽）", g(f"d.{gk}"))
            reg(q + f"ds.{gk}", "pp", f"{z}，{lab}：同上，先在每个关键词大类内相减，再按高条件帖的大类构成加权", g(f"ds.{gk}"))
            reg(q + f"xhi.{gk}", "pct", f"{z}，{lab}：高条件一侧“质疑真假”比例，分母去掉应征、借楼自荐、引流", g(f"xhi.{gk}"))
            reg(q + f"xlo.{gk}", "pct", f"{z}，{lab}：对照一侧“质疑真假”比例，分母去掉应征、借楼自荐、引流", g(f"xlo.{gk}"))
            reg(q + f"dx.{gk}", "pp", f"{z}，{lab}：高条件 − 对照，分母去掉应征、借楼自荐、引流后重算", g(f"dx.{gk}"))
            reg(q + f"da.{gk}", "pp", f"{z}，{lab}：高条件 − 对照，去掉引流嫌疑强或中的帖后重算", g(f"da.{gk}"))
        reg(q + "did", "pp", f"{lab}：（男作者 高条件 − 对照）−（女作者 高条件 − 对照），区间按帖重抽", g("did"))
    why(p, "自身条件由 Haiku 从帖子原文抽出（附原文摘录、摘录不在原文里的值丢弃，同第 11 章），“高不高”由规则判："
           "年收入高于所在城市城镇私营单位平均工资（城市没有该口径时用全国），学历硕士及以上，写了有房，身高达到全国 18–44 岁同性别平均加 5 厘米。"
           "“质疑真假”是 v3 评论标签的 act 一项，模型判断，未经人工核对。评论按帖成团：每篇先算比例再按篇平均，区间按帖重抽（2000 次，固定种子）。"
           "“控制大类”= 在相亲、门槛、纯感情征婚外溢各自内部相减再加权。男作者某侧不到 30 篇只看方向。")

    # ------------------------------------------------------------ E9
    p = "v9.likew."
    SZ = {"sa": "站作者", "so": "站对方", "ns": "不站队（含各打五十）"}
    GROUPS = [("all", "全部切题帖"), ("dating", "相亲"), ("conflict", "两性对立"), ("threshold", "门槛"), ("buddy", "搭子"), ("relation", "纯感情"), ("wealth", "炫富")]
    for grp, gl in GROUPS:
        q = f"{p}{grp}."
        g = lambda k, grp=grp: (lambda: V.likew(grp)[k])
        for gk in ("f", "m"):
            z = f"{gl}，{GZ[gk]}"
            reg(q + f"n.{gk}", "n", f"{z}：有至少两条已打标签首屏一级评论、且其中有赞的帖数", (lambda grp=grp, gk=gk: lambda: dict(v=V.likew(grp)[f"n.{gk}"]))())
            reg(q + f"c.{gk}", "n", f"{z}：这些帖的已打标签首屏一级评论条数", (lambda grp=grp, gk=gk: lambda: dict(v=V.likew(grp)[f"c.{gk}"]))())
            reg(q + f"l.{gk}", "n", f"{z}：这些评论的点赞总数", (lambda grp=grp, gk=gk: lambda: dict(v=V.likew(grp)[f"l.{gk}"]))())
            for s, sz in SZ.items():
                reg(q + f"{s}.like.{gk}", "pct", f"{z}：“{sz}”评论拿到的赞占该帖首屏一级评论总赞数的比例（按篇平均）", g(f"{s}.like.{gk}"))
                reg(q + f"{s}.cnt.{gk}", "pct", f"{z}：“{sz}”评论占该帖首屏一级评论条数的比例（同一批帖，按篇平均）", g(f"{s}.cnt.{gk}"))
                reg(q + f"{s}.gap.{gk}", "pp", f"{z}：“{sz}”的赞占比 − 条数占比（每篇相减再按篇平均；正 = 这类评论平均每条拿的赞多于该帖其他评论）", g(f"{s}.gap.{gk}"))
                if grp == "all":
                    reg(q + f"{s}.pool.like.{gk}", "pct", f"{z}：“{sz}”评论的赞占全部帖首屏一级评论总赞数的比例（所有帖合在一起算，高赞帖权重大）", g(f"{s}.pool.like.{gk}"))
                    reg(q + f"{s}.pool.cnt.{gk}", "pct", f"{z}：“{sz}”评论占全部帖首屏一级评论条数的比例（合在一起算）", g(f"{s}.pool.cnt.{gk}"))
        for s, sz in SZ.items():
            reg(q + f"{s}.gap.d", "pp", f"{gl}：“{sz}”的赞占比 − 条数占比，男作者帖 − 女作者帖（区间按帖重抽）", g(f"{s}.gap.d"))
            if grp == "all":
                reg(q + f"{s}.gap.ds", "pp", f"{gl}：同上，先在每个关键词大类内相减，再按男作者帖的大类构成加权", g(f"{s}.gap.ds"))
    q = f"{p}dx."
    g = lambda k: (lambda: V.likew("all", False)[k])
    for gk in ("f", "m"):
        reg(q + f"n.{gk}", "n", f"去掉应征、借楼自荐、引流评论后，{GZ[gk]}帖还剩至少两条有赞评论的帖数", (lambda gk=gk: lambda: dict(v=V.likew("all", False)[f"n.{gk}"]))())
        for s, sz in SZ.items():
            reg(q + f"{s}.gap.{gk}", "pp", f"去掉应征、借楼自荐、引流评论后，{GZ[gk]}帖“{sz}”的赞占比 − 条数占比（按篇平均）", g(f"{s}.gap.{gk}"))
    for s, sz in SZ.items():
        reg(q + f"{s}.gap.ds", "pp", f"去掉应征、借楼自荐、引流评论后，“{sz}”赞占比 − 条数占比 男作者帖 − 女作者帖（按大类加权）", g(f"{s}.gap.ds"))
    why(p, "只用首屏一级评论（楼中楼不算，页面每条一级评论下只露一条）。立场是 v3 评论标签的 stance，模型判断，未经人工核对；各打五十并进不站队。"
           "点赞数取自抓取时页面显示的数，“1.4万”按 14000 算。每篇帖先算某类立场评论拿到的赞占全帖首屏一级评论总赞的比例，和它占条数的比例，"
           "两者相减，再按篇平均；只算至少两条评论、且有赞的帖。区间按帖重抽（2000 次，固定种子）。"
           "首屏本身按热度排序，这里比的是挤进首屏的评论之间怎么分赞，不是全部评论。")
