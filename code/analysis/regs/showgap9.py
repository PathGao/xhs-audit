# v9 showgap (analysis/showgap_v9.py -> data/showgap_v9.jsonl). Ids: "v9.sg.*".
# Population: v3 on-topic notes with show_partner or gap_story or purpose 求评判般配 (all six groups).
# Haiku reads each note: which couple is compared, which side is higher on eight dimensions (each with a verbatim quote,
# dropped when the quote is not in the text), and the author's attitude. Direction is rebuilt by rule from kept dimensions.
# Gender = topics_v4 rule (profile, else stated in text); f / m / a (all, incl. unknown).
# Gap types (notes with at least one kept dimension):
#   xchg  man higher on money or family AND woman higher on looks or youth (the exchange pattern)
#   rev   woman higher on money or family AND man higher on looks or youth (reverse)
#   mres  man higher on money or family, not xchg      fres  woman higher on money or family, not rev
#   oth   a gap on other dimensions only
# Comments: v3 comment act, pooled over first-screen comments of the notes in each type.
def register(reg, H, why):
    import json, math, os
    root = os.environ.get("XHS_ROOT", ".")
    path = f"{root}/data/showgap_v9.jsonl"
    if not os.path.exists(path): return
    from collections import Counter
    from functools import cache
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v9.sg.", "34 v9：晒出来的差距是哪一种"))
    F = {}
    reg0 = reg

    def reg(id_, u, d, fn):
        F[id_] = fn; reg0(id_, u, d, fn)

    rows = [json.loads(l) for l in open(path) if l.strip()]
    GZ = {"f": ("女作者", "女"), "m": ("男作者", "男"), "a": ("全部作者（含性别看不出）", None)}
    DIMS = {"money": "钱与收入", "family": "家境", "edu_job": "学历职业", "looks": "外貌", "height": "身高",
            "younger": "年龄更年轻", "personality": "性格情绪", "other": "其他"}
    GRP = {"conflict": "两性对立", "wealth": "炫富", "dating": "相亲", "threshold": "门槛", "relation": "纯感情", "buddy": "搭子"}
    ATT = {"brag": "炫耀", "worry": "担心", "ask": "求评价", "gripe": "吐槽", "neutral": "中性"}
    TYPES = {"xchg": "男方钱或家境高、女方外貌或年龄占优（交换）", "rev": "女方钱或家境高、男方外貌或年龄占优（反向交换）",
             "mres": "男方钱或家境高、没有交换", "fres": "女方钱或家境高、没有反向交换", "oth": "只在别的维度有差距", "none": "没有差距"}
    ACT = {"envy": "羡慕", "fake": "质疑真假", "mock": "嘲讽", "fight": "男女对骂"}

    side = lambda r, k, s: r["dims"][k]["side"] == s
    gap = lambda r: r["higher"] != "没有差距"
    res = lambda r, s: side(r, "money", s) or side(r, "family", s)
    yl = lambda r, s: side(r, "looks", s) or side(r, "younger", s)

    def gtype(r):
        if not gap(r): return "none"
        if res(r, "男方") and yl(r, "女方"): return "xchg"
        if res(r, "女方") and yl(r, "男方"): return "rev"
        if res(r, "男方"): return "mres"
        if res(r, "女方"): return "fres"
        return "oth"

    def sub(gk, cond=None):
        g = GZ[gk][1]
        return [r for r in rows if (g is None or r["gender"] == g) and (cond is None or cond(r))]

    S = lambda xs, c: P(sum(bool(c(r)) for r in xs), len(xs))
    own = lambda r: r["couple"] in ("作者和自己的对象或配偶", "作者和相亲对象、追求者或前任")

    def diff(a, b):  # Newcombe hybrid interval for a difference of two independent proportions
        if not a["n"] or not b["n"]: return dict(v=nan, n=min(a["n"], b["n"]))
        d = a["v"] - b["v"]
        return dict(v=d, lo=d - math.sqrt((a["v"] - a["lo"]) ** 2 + (b["hi"] - b["v"]) ** 2),
                    hi=d + math.sqrt((a["hi"] - a["v"]) ** 2 + (b["v"] - b["lo"]) ** 2), n=min(a["n"], b["n"]))

    @cache
    def cm():
        import topics_v3 as K3
        K3.init(H)
        return K3.comments()

    # ---------------------------------------------------------------- scope and quality
    reg("v9.sg.n", "n", "晒对象、比差距、求评判般配的切题帖（v3 切题，且 show_partner 或 gap_story 为真、或发帖目的为求评判般配；六组都算）中有抽取结果的篇数",
        lambda: dict(v=len(rows)))
    for gk in ("f", "m"):
        reg(f"v9.sg.{gk}.n", "n", f"上述帖子里{GZ[gk][0]}的篇数", (lambda gk=gk: lambda: dict(v=len(sub(gk))))())
    reg("v9.sg.u.n", "n", "上述帖子里作者性别看不出的篇数", lambda: dict(v=sum(r["gender"] not in ("女", "男") for r in rows)))
    for g, z in GRP.items():
        reg(f"v9.sg.grp.{g}", "pct", f"上述帖子里属于{z}组的比例", (lambda g=g: lambda: S(rows, lambda r: r["group"] == g))())
        reg(f"v9.sg.grp.{g}.gap", "pct", f"{z}组的上述帖子里，模型判出至少一项男女差距的比例",
            (lambda g=g: lambda: S([r for r in rows if r["group"] == g], gap))())
    reg("v9.sg.drop", "pct", "模型判了男方或女方高出的维度和非中性态度里，所附原文摘录在帖子原文里找不到、按规则丢弃的比例（按判断计）",
        lambda: P(sum(r["n_dropped"] for r in rows), sum(r["n_judged"] for r in rows)))
    reg("v9.sg.agree", "pct", "模型自己给的总方向（男方高出/女方高出/各有高低/没有差距）与按保留下来的维度用规则重建的方向一致的比例",
        lambda: S(rows, lambda r: r["higher_model"] == r["higher"]))

    for gk in ("f", "m", "a"):
        p, lab = f"v9.sg.{gk}.", GZ[gk][0]
        xs = lambda gk=gk: sub(gk)
        gx = lambda gk=gk: sub(gk, gap)
        # couple
        for k, z in (("own", "作者和自己的对象或配偶"), ("date", "作者和相亲对象、追求者或前任"), ("other", "别人的一对（朋友、亲戚、网友、名人）"),
                     ("general", "泛谈男女，没有具体的一对")):
            reg(p + f"couple.{k}", "pct", f"{lab}：被比较的一对是“{z}”的比例（分母：本节全部帖）", (lambda xs=xs, z=z: lambda: S(xs(), lambda r: r["couple"] == z))())
        # direction
        reg(p + "gap", "pct", f"{lab}：模型判出至少一项男女差距（原文核对过）的比例", lambda xs=xs: S(xs(), gap))
        reg(p + "gap.n", "n", f"{lab}：判出至少一项男女差距的帖数（下面各项比例的分母）", lambda gx=gx: dict(v=len(gx())))
        for k, z in (("m", "男方高出"), ("f", "女方高出"), ("mix", "各有高低")):
            reg(p + f"dir.{k}", "pct", f"{lab}：有差距的帖里，方向为“{z}”的比例（按保留维度规则重建）", (lambda gx=gx, z=z: lambda: S(gx(), lambda r: r["higher"] == z))())
        for k, z in DIMS.items():
            for s, sz in (("m", "男方"), ("f", "女方")):
                reg(p + f"{k}.{s}", "pct", f"{lab}：有差距的帖里，“{z}”一项{sz}高出的比例", (lambda gx=gx, k=k, sz=sz: lambda: S(gx(), lambda r: side(r, k, sz)))())
        reg(p + "res.m", "pct", f"{lab}：有差距的帖里，男方在钱与收入或家境上高出的比例", lambda gx=gx: S(gx(), lambda r: res(r, "男方")))
        reg(p + "res.f", "pct", f"{lab}：有差距的帖里，女方在钱与收入或家境上高出的比例", lambda gx=gx: S(gx(), lambda r: res(r, "女方")))
        reg(p + "yl.m", "pct", f"{lab}：有差距的帖里，男方在外貌或年龄更年轻上占优的比例", lambda gx=gx: S(gx(), lambda r: yl(r, "男方")))
        reg(p + "yl.f", "pct", f"{lab}：有差距的帖里，女方在外貌或年龄更年轻上占优的比例", lambda gx=gx: S(gx(), lambda r: yl(r, "女方")))
        for t, z in TYPES.items():
            if t == "none": continue
            reg(p + f"t.{t}", "pct", f"{lab}：有差距的帖里，差距类型为“{z}”的比例", (lambda gx=gx, t=t: lambda: S(gx(), lambda r: gtype(r) == t))())
        # exchange among money/family gaps: of notes where the man is higher on money/family, share where the woman is higher on looks/youth
        reg(p + "xchg.given", "pct", f"{lab}：男方在钱或家境上高出的帖里，同时写了女方在外貌或年龄上占优的比例",
            lambda gx=gx: S([r for r in gx() if res(r, "男方")], lambda r: yl(r, "女方")))
        reg(p + "rev.given", "pct", f"{lab}：女方在钱或家境上高出的帖里，同时写了男方在外貌或年龄上占优的比例",
            lambda gx=gx: S([r for r in gx() if res(r, "女方")], lambda r: yl(r, "男方")))
        # author's own side, only couples that include the author
        if gk in ("f", "m"):
            me = "女方" if gk == "f" else "男方"
            ox = lambda gk=gk: sub(gk, lambda r: gap(r) and own(r))
            reg(p + "own.n", "n", f"{lab}：被比较的一对包括作者本人（对象、配偶、相亲对象、追求者或前任）且有差距的帖数", lambda ox=ox: dict(v=len(ox())))
            reg(p + "own.other", "pct", f"{lab}：上一项的帖里，方向为对方高出（作者是{'女方' if gk == 'f' else '男方'}，对方高出 = {'男方' if gk == 'f' else '女方'}高出）的比例",
                (lambda ox=ox, me=me: lambda: S(ox(), lambda r: r["higher"] == ("男方高出" if me == "女方" else "女方高出")))())
            reg(p + "own.self", "pct", f"{lab}：上一项的帖里，方向为作者自己一方高出的比例",
                (lambda ox=ox, me=me: lambda: S(ox(), lambda r: r["higher"] == me + "高出"))())
            reg(p + "own.mix", "pct", f"{lab}：上一项的帖里，各有高低的比例", lambda ox=ox: S(ox(), lambda r: r["higher"] == "各有高低"))
            reg(p + "own.res.other", "pct", f"{lab}：上一项的帖里，对方在钱或家境上高出的比例",
                (lambda ox=ox, me=me: lambda: S(ox(), lambda r: res(r, "男方" if me == "女方" else "女方")))())
            reg(p + "own.res.self", "pct", f"{lab}：上一项的帖里，作者自己一方在钱或家境上高出的比例", (lambda ox=ox, me=me: lambda: S(ox(), lambda r: res(r, me)))())
        # attitude
        for k, z in ATT.items():
            reg(p + f"att.{k}", "pct", f"{lab}：有差距的帖里，作者对差距的态度为“{z}”的比例（摘录不在原文的态度按丢弃计入分母）",
                (lambda gx=gx, z=z: lambda: S(gx(), lambda r: r["attitude"] == z))())

    for t, z in (("t.xchg", "交换组合"), ("t.rev", "反向交换组合"), ("res.m", "男方钱或家境高出"), ("res.f", "女方钱或家境高出"),
                 ("dir.m", "男方高出"), ("dir.f", "女方高出")):
        reg(f"v9.sg.d.{t}", "pp", f"有差距的帖里“{z}”的比例：女作者 − 男作者（两组独立，Newcombe 95% 区间）",
            (lambda t=t: lambda: diff(F[f"v9.sg.f.{t}"](), F[f"v9.sg.m.{t}"]()))())

    # ---------------------------------------------------------------- attitude by gap type, comments by gap type
    for t, z in TYPES.items():
        p = f"v9.sg.t.{t}."
        xs = lambda t=t: [r for r in rows if gtype(r) == t]
        reg(p + "n", "n", f"差距类型“{z}”的帖数（全部作者）", lambda xs=xs: dict(v=len(xs())))
        reg(p + "f", "pct", f"差距类型“{z}”的帖里，女作者的比例", lambda xs=xs: S(xs(), lambda r: r["gender"] == "女"))
        for k, za in ATT.items():
            reg(p + f"att.{k}", "pct", f"差距类型“{z}”的帖里，作者态度为“{za}”的比例", (lambda xs=xs, za=za: lambda: S(xs(), lambda r: r["attitude"] == za))())
        cs = lambda xs=xs: [c for r in xs() for c in cm().get(r["noteId"], [])]
        reg(p + "c.n", "n", f"差距类型“{z}”的帖下的首屏评论条数（别人的评论，v3 逐条标注）", lambda cs=cs: dict(v=len(cs())))
        for k, za in ACT.items():
            reg(p + f"c.{k}", "pct", f"差距类型“{z}”的帖下的首屏评论里，用途为“{za}”的比例（按条合计）",
                (lambda cs=cs, za=za: lambda: (lambda c: P(sum(x["act"] == za for x in c), len(c)))(cs()))())
