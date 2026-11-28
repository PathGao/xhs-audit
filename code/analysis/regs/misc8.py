# v8 misc (analysis/misc_v8.py), existing labels and rules only, no model calls.
#   v8.duty.* (C4): which sex the author's endorsed premises put a burden on, own sex vs the other sex, by author gender.
#   v8.attr.* (C5): first-screen comments that pin the matter on a sex (gender_attrib), by post author gender × group.
#   v8.hcut.* (C6): distribution of the requested partner height lower bound, heaping and the own-height prediction.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not (os.path.exists(f"{root}/data/premises_v4.jsonl") and os.path.exists(f"{root}/data/labels_v3_comments.jsonl")): return
    import numpy as np
    from collections import Counter
    from functools import cache
    import misc_v8 as X
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v8.duty.", "23 v8：男女给自己设的义务"))
    H["FAM_EXTRA"].append(("v8.attr.", "24 v8：评论把事归到哪个性别"))
    H["FAM_EXTRA"].append(("v8.hcut.", "25 v8：身高门槛的取值分布"))
    GZ = {"f": "女", "m": "男"}
    LAB = {"f": "女作者", "m": "男作者"}
    once = cache(lambda: X.init(H))

    # ---------------------------------------------------------------- C4 duties
    def flags(gk, which, mirror=True, theme=None):
        once()
        o, t = X.own_other(GZ[gk], mirror, theme)
        return o if which == "own" else t

    def share(v):
        return P(int(sum(v)), len(v))

    def bdiff(a, b):  # two independent 0/1 lists: mean(a) − mean(b), note bootstrap
        return X.boot_diff((a, [1] * len(a)), (b, [1] * len(b)))

    for gk in ("f", "m"):
        p, lab = f"v8.duty.{gk}.", LAB[gk]
        own_z, oth_z = ("女方", "男方") if gk == "f" else ("男方", "女方")
        reg(p + "n", "n", f"{lab}切题帖里，有经过原文核对的潜台词的帖数（本节各比例的分母）", (lambda gk=gk: lambda: (once(), dict(v=len(X.prem_notes(GZ[gk]))))[1])())
        for mirror, sfx, zs in ((True, "", "六组镜像义务（开销、外貌、主动、情绪价值、家务、先自证）"),
                                (False, ".full", "六组镜像义务加三项无镜像义务（男方房车收入、男方学历职业户籍、女方经济独立）")):
            reg(p + "own" + sfx, "pct", f"{lab}：认同至少一条把义务放在自己这一性别（{own_z}）身上的潜台词的帖的比例；义务按潜台词类型定，{zs}",
                (lambda gk=gk, m=mirror: lambda: share(flags(gk, "own", m)))())
            reg(p + "other" + sfx, "pct", f"{lab}：认同至少一条把义务放在对方性别（{oth_z}）身上的潜台词的帖的比例；{zs}",
                (lambda gk=gk, m=mirror: lambda: share(flags(gk, "other", m)))())
            reg(p + "d" + sfx, "pp", f"{lab}：义务放在自己性别 − 放在对方性别（同一批帖，配对，按帖 bootstrap）；{zs}",
                (lambda gk=gk, m=mirror: lambda: X.boot_paired(flags(gk, "own", m), flags(gk, "other", m)))())
        reg(p + "prem.own", "pct", f"{lab}：认同的“义务”类潜台词（九类全算）里，义务落在自己性别身上的条数比例（按条合计，按帖聚类 bootstrap）",
            (lambda gk=gk: lambda: (once(), (lambda a: X.boot_ratio(a[:, 0], a[:, 1]))(X.duty_prem_counts(GZ[gk])))[1])())
        for k, z in (("own", f"自己这一性别（{own_z}）"), ("other", f"对方（{oth_z}）"), ("both", "双方"), ("none", "无关性别")):
            col = {"own": 0, "other": 1, "both": 2, "none": 3}[k]
            reg(p + f"about.{k}", "pct", f"{lab}：认同的潜台词里，模型标的“说的是谁”为{z}的条数比例（按条合计，按帖聚类 bootstrap；“说的是谁”含权利和要求，不只义务）",
                (lambda gk=gk, col=col: lambda: (once(), (lambda a: X.boot_ratio(a[:, col], a[:, 4]))(X.about_counts(GZ[gk])))[1])())
        for th, zt, *_ in X.DUTY:
            q = f"v8.duty.{th}.{gk}."
            reg(q + "own", "pct", f"{lab}：认同“{own_z}{zt.split('（')[0]}”类潜台词的帖的比例（与 v4.pt 同口径）",
                (lambda gk=gk, th=th: lambda: share(flags(gk, "own", True, th)))())
            reg(q + "other", "pct", f"{lab}：认同“{oth_z}{zt.split('（')[0]}”类潜台词的帖的比例（与 v4.pt 同口径）",
                (lambda gk=gk, th=th: lambda: share(flags(gk, "other", True, th)))())
            reg(q + "d", "pp", f"{lab}：“{zt.split('（')[0]}”义务放在自己性别 − 放在对方性别（配对，按帖 bootstrap）",
                (lambda gk=gk, th=th: lambda: X.boot_paired(flags(gk, "own", True, th), flags(gk, "other", True, th)))())
    reg("v8.duty.own.d", "pp", "义务放在自己性别身上的帖的比例：女作者 − 男作者（六组镜像义务，按帖 bootstrap）",
        lambda: bdiff(flags("f", "own"), flags("m", "own")))
    reg("v8.duty.onman.d", "pp", "把义务放在男方身上的帖的比例：女作者帖 − 男作者帖（六组镜像义务，按帖 bootstrap）",
        lambda: bdiff(flags("f", "other"), flags("m", "own")))
    reg("v8.duty.onwoman.d", "pp", "把义务放在女方身上的帖的比例：女作者帖 − 男作者帖（六组镜像义务，按帖 bootstrap）",
        lambda: bdiff(flags("f", "own"), flags("m", "other")))
    reg("v8.duty.pay.own.d", "pp", "认同“自己这一性别该承担恋爱开销”的帖的比例：女作者（女方）− 男作者（男方）（按帖 bootstrap）",
        lambda: bdiff(flags("f", "own", True, "pay"), flags("m", "own", True, "pay")))
    why("v8.duty.", "潜台词由模型读帖抽出（只留摘录能在原文找到的），再由模型归成 25 类；哪一类算“给某一性别的义务”是本节按类型名定的规则："
                    "六组有男女镜像（开销、外貌、主动、情绪价值、家务、先自证），另三类没有镜像。只算作者认同的。模型判断，未经人工核对。"
                    "模型另标的“说的是谁”把权利（如“女方有权筛选”）和义务混在一起，所以只作参照。男作者帖少，某类只有个位数时只看方向。")

    # ---------------------------------------------------------------- C5 comment gender attribution
    GRP = {"all": "六组合计", "dating": "相亲组", "conflict": "两性对立组", "threshold": "门槛组", "buddy": "搭子组", "relation": "纯感情组", "wealth": "炫富组"}
    attr_ = lambda gk, grp, num, den: (once(), X.attr(GZ[gk], None if grp == "all" else grp, num, den))[1]
    att = lambda a: a[:, 1] + a[:, 2]
    opp = lambda gk: (lambda a: a[:, 1]) if gk == "f" else (lambda a: a[:, 2])
    hopp = lambda gk: (lambda a: a[:, 4]) if gk == "f" else (lambda a: a[:, 5])
    hatt = lambda a: a[:, 4] + a[:, 5]

    def arr(gk, grp):
        once()
        return X.comment_rows(GZ[gk], None if grp == "all" else grp)

    for grp, zg in GRP.items():
        for gk in ("f", "m"):
            p, lab = f"v8.attr.{grp}.{gk}.", f"{zg}{LAB[gk]}帖"
            reg(p + "notes", "n", f"{lab}：有首屏他人评论标签的帖数", (lambda gk=gk, grp=grp: lambda: dict(v=len(arr(gk, grp))))())
            reg(p + "n", "n", f"{lab}：首屏他人评论条数", (lambda gk=gk, grp=grp: lambda: dict(v=int(arr(gk, grp)[:, 0].sum()) if len(arr(gk, grp)) else 0))())
            reg(p + "man", "pct", f"{lab}：首屏评论里把事归到男性身上（指男）的比例（按条合计，按帖聚类 bootstrap）",
                (lambda gk=gk, grp=grp: lambda: attr_(gk, grp, "m", "n"))())
            reg(p + "woman", "pct", f"{lab}：首屏评论里把事归到女性身上（指女）的比例（按条合计，按帖聚类 bootstrap）",
                (lambda gk=gk, grp=grp: lambda: attr_(gk, grp, "f", "n"))())
            reg(p + "nattr", "n", f"{lab}：把事归到某一性别的首屏评论条数", (lambda gk=gk, grp=grp: lambda: dict(v=int(att(arr(gk, grp)).sum()) if len(arr(gk, grp)) else 0))())
            reg(p + "opp", "pct", f"{lab}：归到某一性别的评论里，归到作者的异性身上的比例（女作者帖=指男，男作者帖=指女；按帖聚类 bootstrap）",
                (lambda gk=gk, grp=grp: lambda: attr_(gk, grp, opp(gk), att))())
            reg(p + "host", "pct", f"{lab}：归到某一性别的评论里，带敌意（轻或强）的比例（按帖聚类 bootstrap）",
                (lambda gk=gk, grp=grp: lambda: attr_(gk, grp, hatt, att))())
        q = f"v8.attr.{grp}."
        reg(q + "opp.d", "pp", f"{zg}：归到作者异性的比例，女作者帖 − 男作者帖（按帖 bootstrap）",
            (lambda grp=grp: lambda: (lambda a, b: X.boot_diff((opp("f")(a), att(a)), (opp("m")(b), att(b))))(arr("f", grp), arr("m", grp)))())
        reg(q + "man.d", "pp", f"{zg}：评论指男的比例，女作者帖 − 男作者帖（按帖 bootstrap）",
            (lambda grp=grp: lambda: (lambda a, b: X.boot_diff((a[:, 1], a[:, 0]), (b[:, 1], b[:, 0])))(arr("f", grp), arr("m", grp)))())
        reg(q + "woman.d", "pp", f"{zg}：评论指女的比例，女作者帖 − 男作者帖（按帖 bootstrap）",
            (lambda grp=grp: lambda: (lambda a, b: X.boot_diff((a[:, 2], a[:, 0]), (b[:, 2], b[:, 0])))(arr("f", grp), arr("m", grp)))())
    for gk in ("f", "m"):
        p, lab = f"v8.attr.all.{gk}.", f"六组合计{LAB[gk]}帖"
        reg(p + "hn", "n", f"{lab}：带敌意且归到某一性别的首屏评论条数", (lambda gk=gk: lambda: dict(v=int(hatt(arr(gk, "all")).sum())))())
        reg(p + "hopp", "pct", f"{lab}：带敌意且归到某一性别的评论里，归到作者异性身上的比例（按帖聚类 bootstrap）",
            (lambda gk=gk: lambda: attr_(gk, "all", hopp(gk), hatt))())
        reg(p + "hattr", "pct", f"{lab}：带敌意的首屏评论里，同时把事归到某一性别的比例（按帖聚类 bootstrap）",
            (lambda gk=gk: lambda: attr_(gk, "all", hatt, "host"))())
        reg(p + "hostall", "pct", f"{lab}：首屏评论带敌意（轻或强）的比例（按帖聚类 bootstrap）",
            (lambda gk=gk: lambda: attr_(gk, "all", "host", "n"))())
    reg("v8.attr.all.hopp.d", "pp", "带敌意的性别归因里归到作者异性的比例，女作者帖 − 男作者帖（按帖 bootstrap）",
        lambda: (lambda a, b: X.boot_diff((hopp("f")(a), hatt(a)), (hopp("m")(b), hatt(b))))(arr("f", "all"), arr("m", "all")))
    why("v8.attr.", "评论的“归到哪个性别”和敌意由模型逐条判（只含他人评论），未经人工核对。同一帖下的评论不独立，比例按条合计，"
                    "区间按帖重抽（bootstrap，2000 次，固定种子）。评论者性别拿不到，说不清是男读者还是女读者在归因。")

    # ---------------------------------------------------------------- C6 height thresholds
    if not os.path.exists(f"{root}/data/gap_v1.jsonl"): return
    BASE = lambda: (once(), X.base_gap())[1]
    VALS = {"f": (160, 165, 168, 170, 172, 173, 175, 178, 180, 185), "m": (150, 155, 158, 160, 163, 165, 170)}
    hc = lambda gk: (once(), X.hcut(GZ[gk]))[1]
    hp = lambda gk: (once(), X.hpairs(GZ[gk]))[1]
    pr = lambda gk, s: X.predicted(GZ[gk], s)
    cnt = lambda v, test: P(sum(bool(test(h)) for h in v), len(v))
    r5 = lambda v: 5 * round(v / 5)

    for gk in ("f", "m"):
        p, lab = f"v8.hcut.{gk}.", LAB[gk]
        tgt = "男方" if gk == "f" else "女方"
        reg(p + "n", "n", f"{lab}：写了{tgt}身高下限的帖数（本人择偶或代他人征婚，抽取值经原文核对）", (lambda gk=gk: lambda: dict(v=len(hc(gk))))())
        reg(p + "med", "n", f"{lab}：要求的{tgt}身高下限中位数（厘米）", (lambda gk=gk: lambda: dict(v=float(np.median(hc(gk))), n=len(hc(gk))))())
        reg(p + "mode", "n", f"{lab}：要求的{tgt}身高下限里出现最多的取值（厘米）",
            (lambda gk=gk: lambda: dict(v=float(Counter(hc(gk)).most_common(1)[0][0]), n=len(hc(gk))))())
        for v in VALS[gk]:
            reg(p + f"at{v}", "pct", f"{lab}：要求的{tgt}身高下限恰好是 {v} 厘米的比例", (lambda gk=gk, v=v: lambda: cnt(hc(gk), lambda h: h == v))())
        reg(p + "mult5", "pct", f"{lab}：要求的{tgt}身高下限落在 5 的整数倍上的比例", (lambda gk=gk: lambda: cnt(hc(gk), lambda h: h % 5 == 0))())
        reg(p + "top4", "pct", f"{lab}：要求的{tgt}身高下限落在最常见的 4 个取值上的比例",
            (lambda gk=gk: lambda: (lambda v, top: cnt(v, lambda h: h in top))(hc(gk), {a for a, _ in Counter(hc(gk)).most_common(4)}))())
        reg(p + "ge180", "pct", f"{lab}：要求的{tgt}身高下限在 180 厘米及以上的比例", (lambda gk=gk: lambda: cnt(hc(gk), lambda h: h >= 180))())
        reg(p + "ge175", "pct", f"{lab}：要求的{tgt}身高下限在 175 厘米及以上的比例", (lambda gk=gk: lambda: cnt(hc(gk), lambda h: h >= 175))())
        # own height vs request
        pq = f"v8.hcut.{gk}.pair."
        sgn = "+" if gk == "f" else "−"
        reg(pq + "n", "n", f"{lab}：自身身高和{tgt}身高下限都写了的帖数", (lambda gk=gk: lambda: dict(v=len(hp(gk))))())
        reg(pq + "slope", "x", f"{lab}：{tgt}身高下限对自身身高的直线拟合斜率（自己每高 1 厘米，要求的下限高多少厘米；按帖 bootstrap）",
            (lambda gk=gk: lambda: X.slope(hp(gk)))())
        reg(pq + "pred.med", "x", f"{lab}：预测值（自身身高 {sgn} 全国男女平均身高差）的中位数（厘米）",
            (lambda gk=gk: lambda: dict(v=float(np.median([pr(gk, s) for s, w in hp(gk)])), n=len(hp(gk))))())
        reg(pq + "act.med", "n", f"{lab}：同一批帖实际要求的{tgt}身高下限中位数（厘米）",
            (lambda gk=gk: lambda: dict(v=float(np.median([w for s, w in hp(gk)])), n=len(hp(gk))))())
        reg(pq + "act.mult5", "pct", f"{lab}：同一批帖实际要求落在 5 的整数倍上的比例", (lambda gk=gk: lambda: cnt([w for s, w in hp(gk)], lambda h: h % 5 == 0))())
        reg(pq + "pred.mult5", "pct", f"{lab}：同一批帖预测值四舍五入到整厘米后落在 5 的整数倍上的比例",
            (lambda gk=gk: lambda: cnt([round(pr(gk, s)) for s, w in hp(gk)], lambda h: h % 5 == 0))())
        reg(pq + "self.mult5", "pct", f"{lab}：同一批帖自报身高落在 5 的整数倍上的比例", (lambda gk=gk: lambda: cnt([s for s, w in hp(gk)], lambda h: h % 5 == 0))())
        reg(pq + "near2", "pct", f"{lab}：实际要求与预测值相差不超过 2 厘米的比例",
            (lambda gk=gk: lambda: cnt(hp(gk), lambda sw: abs(pr(gk, sw[0]) - sw[1]) <= 2))())
        reg(pq + "r5", "pct", f"{lab}：实际要求恰好等于“预测值取最近的 5 的倍数”的比例（假设人人按自己身高推算再取整到 5）",
            (lambda gk=gk: lambda: cnt(hp(gk), lambda sw: r5(pr(gk, sw[0])) == sw[1]))())
        reg(pq + "modehit", "pct", f"{lab}：实际要求恰好等于全体最常见取值的比例（假设人人写同一个数）",
            (lambda gk=gk: lambda: (lambda md: cnt(hp(gk), lambda sw: sw[1] == md))(Counter(hc(gk)).most_common(1)[0][0]))())
        for v in VALS[gk]:
            if (gk, v) not in (("f", 175), ("f", 180), ("m", 160)): continue
            reg(pq + f"act.at{v}", "pct", f"{lab}：同一批帖实际要求恰好是 {v} 厘米的比例", (lambda gk=gk, v=v: lambda: cnt([w for s, w in hp(gk)], lambda h: h == v))())
            reg(pq + f"pred.at{v}", "pct", f"{lab}：同一批帖预测值四舍五入后恰好是 {v} 厘米的比例",
                (lambda gk=gk, v=v: lambda: cnt([round(pr(gk, s)) for s, w in hp(gk)], lambda h: h == v))())
    # women by own-height band
    for lo, hi, k, z in ((0, 160, "lt160", "160 以下"), (160, 165, "160", "160–164"), (165, 170, "165", "165–169"), (170, 999, "ge170", "170 及以上")):
        p = f"v8.hcut.f.band.{k}."
        ws = lambda lo=lo, hi=hi: [w for s, w in hp("f") if lo <= s < hi]
        reg(p + "n", "n", f"女作者自身身高 {z} 厘米、写了男方身高下限的帖数", lambda ws=ws: dict(v=len(ws())))
        reg(p + "med", "n", f"女作者自身身高 {z} 厘米：要求的男方身高下限中位数（厘米）", lambda ws=ws: dict(v=float(np.median(ws())) if ws() else nan, n=len(ws())))
        reg(p + "at175", "pct", f"女作者自身身高 {z} 厘米：要求恰好 175 的比例", lambda ws=ws: cnt(ws(), lambda h: h == 175))
        reg(p + "at180", "pct", f"女作者自身身高 {z} 厘米：要求恰好 180 的比例", lambda ws=ws: cnt(ws(), lambda h: h == 180))
        reg(p + "mode", "n", f"女作者自身身高 {z} 厘米：要求里出现最多的取值（厘米）",
            lambda ws=ws: dict(v=float(Counter(ws()).most_common(1)[0][0]) if ws() else nan, n=len(ws())))
    why("v8.hcut.", "身高下限由模型从原文抽出（附原文摘录、摘录不在原文的丢弃），取值分布和比较是规则。预测值 = 作者自身身高加上（女作者）或减去（男作者）"
                    "全国 18–44 岁男女平均身高差（《中国居民营养与慢性病状况报告（2020年）》）。斜率接近 1 说明门槛跟着自己的身高走，接近 0 说明不管自己多高都写同一个数。"
                    "男作者写女方身高下限的帖很少，只看方向。")
