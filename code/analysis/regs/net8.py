# v8 C7: account groups linked by rules (analysis/net_v8.py). Ids: "v8.net.*".
# Authors = one row per author of a v4 note (six keyword groups, on-topic or not), first note by fetch time.
# "in" = the author's account sits in a group (connected component of >= 2 accounts); "out" = it does not.
# .mh = Mantel-Haenszel risk ratio in vs out, stratified by keyword group (Greenland-Robins 95% interval).
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/img_hashes.jsonl") or not os.path.exists(f"{root}/data/labels_v4_notes.jsonl"): return
    from collections import Counter
    from functools import cache
    import topics_v3 as K3
    import net_v8 as N
    P = H["P"]
    H["FAM_EXTRA"].append(("v8.net.", "26 v8：跨账号复用连成的账号群"))
    ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富"}
    TZ = {"img": "同一张图片", "body": "正文共用分句", "cmt": "同一段复制评论", "entry": "同一个进群口令或联系方式"}

    @cache
    def A(hub=N.HUB):
        K3.init(H)
        return N.authors(hub)

    def comps():
        A()
        return N.components()[1]

    def inout(xs, f, side):
        k1, n1, k0, n0 = N.split(xs, f)
        return P(k1, n1) if side == "in" else P(k0, n0)

    def rr(xs, f):
        k1, n1, k0, n0 = N.split(xs, f)
        if not (k1 and k0 and n1 and n0): return dict(v=float("nan"), n=n1 + n0)
        r, lo, hi = N.SC.risk_ratio(k1, n1, k0, n0)
        return dict(v=r, lo=lo, hi=hi, n=n1 + n0)

    # ---- graph
    for t in N.TYPES:
        reg(f"v8.net.pairs.{t}", "n", f"按“{TZ[t]}”连上的账号对数（含评论者账号）", lambda t=t: (A(), dict(v=len(N.edges(t))))[1])
        reg(f"v8.net.acc.{t}", "n", f"被“{TZ[t]}”连上的账号数（含评论者账号）", lambda t=t: (A(), dict(v=len({x for e in N.edges(t) for x in e})))[1])
    reg("v8.net.groups", "n", "账号群个数（四种连线合起来的连通分量，至少 2 个账号）", lambda: dict(v=len(comps())))
    reg("v8.net.groups.acc", "n", "落在账号群里的账号数（含评论者账号）", lambda: dict(v=sum(len(m) for m in comps())))
    for key, lab, lo, hi in (("2", "2 个账号", 2, 2), ("3", "3 个账号", 3, 3), ("4_9", "4–9 个账号", 4, 9), ("10p", "10 个及以上账号", 10, 10 ** 9)):
        reg(f"v8.net.size.{key}", "n", f"大小为 {lab} 的账号群个数", lambda lo=lo, hi=hi: dict(v=sum(lo <= len(m) <= hi for m in comps())))
    reg("v8.net.size.max", "n", "最大账号群的账号数", lambda: dict(v=len(comps()[0])))

    # ---- comment-side groups (no sampled author inside)
    @cache
    def cg():
        A()
        return N.comment_groups()
    reg("v8.net.cg.n", "n", "不含任何样本作者的账号群个数（只靠评论连起来）", lambda: dict(v=len(cg())))
    reg("v8.net.cg.acc", "n", "这些只靠评论连起来的账号群里的账号数", lambda: dict(v=sum(len(m) for m, ns in cg())))
    reg("v8.net.cg.top.acc", "n", "最大的评论账号群的账号数", lambda: dict(v=len(cg()[0][0])))
    reg("v8.net.cg.top.notes", "n", "最大的评论账号群的复制评论出现在多少篇帖下", lambda: dict(v=len(cg()[0][1])))

    def cg_rel():
        t3 = K3.table()
        ns = [n for n in cg()[0][1] if n in t3]
        return P(sum(t3[n]["group"] == "relation" for n in ns), len(ns))
    reg("v8.net.cg.top.relation", "pct", "最大的评论账号群所评论的帖里，纯感情组帖的比例（分母：属于六组的帖）", cg_rel)

    # ---- authors
    reg("v8.net.a.n", "n", "作者数（六组 v4 帖的作者，每人只算第一篇）", lambda: dict(v=len(A())))
    reg("v8.net.a.in", "pct", "作者账号落在账号群里的比例", lambda: P(sum(N.grouped(r) for r in A()), len(A())))
    reg("v8.net.a.groups", "n", "含 2 位及以上样本作者的账号群个数", lambda: (A(), dict(v=len(N.author_groups(2))))[1])
    reg("v8.net.a.groups.acc", "n", "这些账号群里的样本作者数", lambda: (A(), dict(v=sum(len(rs) for c, m, rs in N.author_groups(2))))[1])
    reg("v8.net.a.own.share", "pct", "群内作者里，靠自己的图片或正文（而不是评论、口令）连进群的比例", lambda: P(sum(N.grouped(r, "own") for r in A()), sum(N.grouped(r) for r in A())))
    for t in ("img", "body"):
        reg(f"v8.net.a.in.{t}", "pct", f"作者账号被“{TZ[t]}”连上的比例", lambda t=t: P(sum(N.grouped(r, t) for r in A()), len(A())))

    ITEMS = [  # (key, label, predicate, base filter)
        ("hid", "小号评分 4–5", N.hidden, None),
        ("ag", "引流嫌疑为强或中", N.agency, None),
        ("strong", "引流嫌疑为强（有显性证据）", lambda r: r["tier"] == "强", None),
        ("templ", "模型判文字像模板号或中介", lambda r: r["templ"], None),
        ("lead", "首屏评论里有进群入口（不论谁发）", lambda r: r["lead"], lambda r: r["lead"] is not None),
        ("own", "作者本人在评论区挂群", lambda r: r["own_lead"], lambda r: r["own_lead"] is not None),
        ("warm", "起号轨迹（先发生活帖再转相亲交友）", lambda r: r["traj"] == "起号轨迹", lambda r: r["traj"] in ("起号轨迹", "一上来就发", "其他")),
        ("first", "一上来就发（主页第一篇就是相亲交友类）", lambda r: r["traj"] == "一上来就发", lambda r: r["traj"] in ("起号轨迹", "一上来就发", "其他")),
        ("fem", "作者是女性（分母：性别能判断的作者）", lambda r: r["gender"] == "女", lambda r: r["gender"] in ("女", "男")),
        ("on", "这篇帖切题", lambda r: r["on4"], None),
        ("p.seek", "发帖目的为找对象", lambda r: r["purpose"] == "找对象", None),
        ("p.buddy", "发帖目的为找朋友或搭子", lambda r: r["purpose"] == "找朋友或搭子", None),
        ("p.show", "发帖目的为晒", lambda r: r["purpose"] == "晒", None),
        ("p.ad", "发帖目的为引流或广告", lambda r: r["purpose"] == "引流或广告", None),
    ]
    for key, lab, f, base in ITEMS:
        xs = lambda base=base: [r for r in A() if base is None or base(r)]
        reg(f"v8.net.{key}.in", "pct", f"群内作者：{lab}", lambda f=f, xs=xs: inout(xs(), f, "in"))
        reg(f"v8.net.{key}.out", "pct", f"群外作者：{lab}", lambda f=f, xs=xs: inout(xs(), f, "out"))
        reg(f"v8.net.{key}.rr", "x", f"{lab}：群内 ÷ 群外（Katz 95% 区间）", lambda f=f, xs=xs: rr(xs(), f))
        reg(f"v8.net.{key}.mh", "x", f"{lab}：群内 ÷ 群外，按六个关键词大类分层（Mantel-Haenszel，95% 区间）", lambda f=f, xs=xs: N.mh_rr(xs(), f))

    # coverage: how much of each signal sits in groups
    reg("v8.net.hid.cover", "pct", "小号评分 4–5 的作者里，账号落在账号群里的比例", lambda: P(sum(N.grouped(r) for r in A() if N.hidden(r)), sum(N.hidden(r) for r in A())))
    reg("v8.net.lo.cover", "pct", "小号评分 0–3 的作者里，账号落在账号群里的比例", lambda: P(sum(N.grouped(r) for r in A() if not N.hidden(r)), sum(not N.hidden(r) for r in A())))
    reg("v8.net.templ.cover", "pct", "模型判文字像模板的作者里，账号落在账号群里的比例", lambda: P(sum(N.grouped(r) for r in A() if r["templ"]), sum(bool(r["templ"]) for r in A())))
    reg("v8.net.hid.ingrp.share", "pct", "群内作者里小号评分 4–5 的不到一半：群内 0–3 分作者的比例", lambda: P(sum(not N.hidden(r) for r in A() if N.grouped(r)), sum(N.grouped(r) for r in A())))

    # do high scorers sit together?
    @cache
    def pt():
        A()
        return N.pair_test()
    reg("v8.net.pair.obs", "n", "含 2 位及以上 4–5 分作者的账号群个数（观测）", lambda: dict(v=pt()[0]))
    reg("v8.net.pair.exp", "x", "同一数字在置换下的平均值（在群内作者中按关键词大类打乱 4–5 分标签，2000 次）", lambda: dict(v=pt()[1], n=2000))
    reg("v8.net.pair.p", "pct", "置换中不少于观测值的比例（单侧 p 值）", lambda: dict(v=pt()[2], n=2000))

    # by gender
    for gk, gz in (("f", "女"), ("m", "男")):
        for key, lab, f in (("hid", "小号评分 4–5", N.hidden), ("ag", "引流嫌疑为强或中", N.agency), ("lead", "首屏评论里有进群入口", lambda r: r["lead"])):
            xs = lambda gz=gz: [r for r in A() if r["gender"] == gz]
            reg(f"v8.net.{key}.{gk}.in", "pct", f"{gz}作者，群内：{lab}", lambda f=f, xs=xs: inout(xs(), f, "in"))
            reg(f"v8.net.{key}.{gk}.out", "pct", f"{gz}作者，群外：{lab}", lambda f=f, xs=xs: inout(xs(), f, "out"))
            reg(f"v8.net.{key}.{gk}.mh", "x", f"{gz}作者：{lab}，群内 ÷ 群外，按大类分层（MH）", lambda f=f, xs=xs: N.mh_rr(xs(), f))
        reg(f"v8.net.a.in.{gk}", "pct", f"{gz}作者账号落在账号群里的比例", lambda gz=gz: P(sum(N.grouped(r) for r in A() if r["gender"] == gz), sum(r["gender"] == gz for r in A())))

    # by keyword group
    for g, z in ZH.items():
        xs = lambda g=g: [r for r in A() if r["group"] == g]
        reg(f"v8.net.grp.{g}.in", "pct", f"{z}组作者账号落在账号群里的比例", lambda xs=xs: P(sum(N.grouped(r) for r in xs()), len(xs())))
        reg(f"v8.net.hid.{g}.in", "pct", f"{z}组群内作者：小号评分 4–5", lambda xs=xs: inout(xs(), N.hidden, "in"))
        reg(f"v8.net.hid.{g}.out", "pct", f"{z}组群外作者：小号评分 4–5", lambda xs=xs: inout(xs(), N.hidden, "out"))
        reg(f"v8.net.lead.{g}.in", "pct", f"{z}组群内作者：首屏评论里有进群入口", lambda xs=xs: inout(xs(), lambda r: r["lead"], "in"))
        reg(f"v8.net.lead.{g}.out", "pct", f"{z}组群外作者：首屏评论里有进群入口", lambda xs=xs: inout(xs(), lambda r: r["lead"], "out"))

    # sensitivity of the main ratio (score 4-5, MH)
    reg("v8.net.sens.hub10.mh", "x", "敏感性：共享 10 个账号以上就算通用素材（主口径 20）时，小号评分 4–5 群内 ÷ 群外（MH）", lambda: N.mh_rr(A(10), N.hidden))
    reg("v8.net.sens.hub50.mh", "x", "敏感性：通用素材门槛放到 50 个账号时，小号评分 4–5 群内 ÷ 群外（MH）", lambda: N.mh_rr(A(50), N.hidden))
    reg("v8.net.sens.on.mh", "x", "敏感性：只算第一篇切题的作者，小号评分 4–5 群内 ÷ 群外（MH）", lambda: N.mh_rr([r for r in A() if r["on4"]], N.hidden))
    reg("v8.net.sens.img.mh", "x", "敏感性：只按“同一张图片”算在群里，小号评分 4–5 群内 ÷ 群外（MH）", lambda: N.mh_rr(A(), N.hidden, kind="img"))
    reg("v8.net.sens.body.mh", "x", "敏感性：只按“正文共用分句”算在群里，小号评分 4–5 群内 ÷ 群外（MH）", lambda: N.mh_rr(A(), N.hidden, kind="body"))
    reg("v8.net.sens.noboast.mh", "x", "敏感性：去掉“不是炫耀”式自谦模板帖的作者，小号评分 4–5 群内 ÷ 群外（MH）", lambda: N.mh_rr([r for r in A() if not r["boast"]], N.hidden))

    # the largest author groups (by number of sampled authors). Described by counts only.
    @cache
    def top():
        A()
        return N.top_groups(6)
    for i in range(6):
        p = f"v8.net.top{i + 1}."
        g = lambda i=i: top()[i]
        reg(p + "acc", "n", f"作者最多的第 {i + 1} 个账号群：账号数", lambda g=g: dict(v=len(g()[1])))
        reg(p + "authors", "n", f"作者最多的第 {i + 1} 个账号群：样本作者数", lambda g=g: dict(v=len(g()[2])))
        for t in ("img", "body"):
            reg(p + t, "n", f"作者最多的第 {i + 1} 个账号群：群内“{TZ[t]}”连线数", lambda g=g, t=t: dict(v=N.link_types(g()[1])[t]))
        reg(p + "main", "pct", f"作者最多的第 {i + 1} 个账号群：作者最集中的那个关键词大类的占比", lambda g=g: P(Counter(r["group"] for r in g()[2]).most_common(1)[0][1], len(g()[2])))
        for key, lab, f in (("f", "女作者", lambda r: r["gender"] == "女"), ("unk", "性别看不出", lambda r: r["gender"] == "不清楚"), ("hid", "小号评分 4–5", N.hidden), ("ag", "引流嫌疑为强或中", N.agency),
                            ("boast", "“不是炫耀”式自谦模板", lambda r: r["boast"]), ("seek", "目的为找对象", lambda r: r["purpose"] == "找对象"),
                            ("show", "目的为晒", lambda r: r["purpose"] == "晒"), ("ad", "目的为引流或广告", lambda r: r["purpose"] == "引流或广告"),
                            ("on", "切题", lambda r: r["on4"])):
            reg(p + key, "pct", f"作者最多的第 {i + 1} 个账号群：{lab}的作者占比", lambda g=g, f=f: P(sum(bool(f(r)) for r in g()[2]), len(g()[2])))

    why("v8.net.", "把跨账号复用（同一张图、正文共用分句、同一段复制评论、同一个进群口令或联系方式）连成图，连通的账号算一个账号群。"
                   "研究者认为新空号多是中介或起号；若是成批运作，高分号应更常落在群里，而且高分号之间会抱团。"
                   "群内 ÷ 群外按六个关键词大类分层，去掉“群多在高分大类”带来的差别；区间不含 1 才算有差别。")
