# v9 misc (analysis/misc_v9.py), existing labels and rules only, no model calls.
#   v9.coh.* (E8): same-direction script items and author claims by the author's own birth cohort (本人择偶 posts with a verified age).
#   v9.rep.* (E11): authors of 找对象 posts who posted dating posts more than once (profile note list, title rules).
#   v9.v14.* (E12): authors whose earliest visible note shows a partner / asks if they match / stresses a gap, vs other authors.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not all(os.path.exists(f"{root}/data/{f}") for f in ("gap_v1.jsonl", "claim_v8.jsonl", "labels_v4_notes.jsonl", "profiles.jsonl")): return
    import math
    import statistics as S
    from functools import cache
    import misc_v9 as X
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v9.coh.", "31 v9：年龄段"))
    H["FAM_EXTRA"].append(("v9.rep.", "32 v9：反复发征婚帖"))
    H["FAM_EXTRA"].append(("v9.v14.", "33 v9：V14 换口径"))
    GZ = {"f": "女", "m": "男"}
    LAB = {"f": "女作者", "m": "男作者"}
    once = cache(lambda: X.init(H))

    def diff(a, b):  # Newcombe-style difference of two estimates with intervals
        if not a["n"] or not b["n"] or a["v"] != a["v"] or b["v"] != b["v"]: return dict(v=nan, n=min(a["n"], b["n"]))
        d = a["v"] - b["v"]
        lo = d - math.sqrt((a["v"] - a["lo"]) ** 2 + (b["hi"] - b["v"]) ** 2)
        hi = d + math.sqrt((a["hi"] - a["v"]) ** 2 + (b["v"] - b["lo"]) ** 2)
        return dict(v=d, lo=lo, hi=hi, n=min(a["n"], b["n"]))

    # ---------------------------------------------------------------- E8 cohorts
    CZ = {k: z for k, z, *_ in X.COH}
    SAMEZ = {"pay": "出钱的是男方", "prove": "先证明自己的是男方", "judge": "评判者是女方", "pursue": "主动的是男方"}
    ASKZ = {"pay": "作者主张对方出钱", "prove": "作者主张对方先证明自己", "pursue": "作者主张对方主动", "judge": "作者主张由自己一方来挑"}

    def xs(gk, coh):
        once()
        if coh == "noage": return X.cohort_notes(GZ[gk], aged=False)
        return X.cohort_notes(GZ[gk], None if coh == "all" else coh)

    def r8(gk, coh, kind, item):
        return P(*X.rate(xs(gk, coh), X.same if kind == "same" else X.ask, item))

    reg("v9.coh.aged", "n", "本人择偶的切题帖（女或男作者）里，写了自己年龄或出生年、且摘录在原文里的帖数",
        lambda: dict(v=len(xs("f", "all")) + len(xs("m", "all"))))
    reg("v9.coh.src.year", "pct", "写了年龄的本人择偶帖里，出生年是直接写出的（其余由“发帖年 − 年龄”推出）的比例",
        lambda: (once(), (lambda v: P(sum(s == "出生年" for b, s in v), len(v)))([X.birth_years()[x["nid"]] for g in "fm" for x in xs(g, "all")]))[1])
    reg("v9.coh.dating", "pct", "写了年龄的本人择偶帖里，属于相亲组的比例（其余多为门槛组和纯感情组的找对象帖）",
        lambda: (lambda v: P(sum(x["group"] == "dating" for x in v), len(v)))(xs("f", "all") + xs("m", "all")))
    reg("v9.coh.threshold", "pct", "写了年龄的本人择偶帖里，属于门槛组的比例",
        lambda: (lambda v: P(sum(x["group"] == "threshold" for x in v), len(v)))(xs("f", "all") + xs("m", "all")))
    for gk in ("f", "m"):
        lab = LAB[gk]
        reg(f"v9.coh.{gk}.share", "pct", f"{lab}本人择偶的切题帖里，写了年龄或出生年的比例",
            (lambda gk=gk: lambda: P(len(xs(gk, "all")), len(xs(gk, "all")) + len(xs(gk, "noage"))))())
        reg(f"v9.coh.{gk}.medyear", "n", f"{lab}：写了年龄的本人择偶帖里，作者出生年的中位数",
            (lambda gk=gk: lambda: dict(v=float(S.median([X.birth_years()[x["nid"]][0] for x in xs(gk, "all")])), n=len(xs(gk, "all"))))())
        for coh, cz in list(CZ.items()) + [("all", "写了年龄的全部"), ("noage", "没写年龄的")]:
            p = f"v9.coh.{gk}.{coh}."
            reg(p + "n", "n", f"{lab}本人择偶的切题帖：{cz}{'作者' if coh not in ('all', 'noage') else ''}帖数",
                (lambda gk=gk, coh=coh: lambda: dict(v=len(xs(gk, coh))))())
            for item in X.SAME:
                reg(p + f"same.{item}", "pct", f"{lab}本人择偶帖，{cz}：{SAMEZ[item]}（同向，口径同 sym.*.{item}.man；分母：写到这一角色的帖）",
                    (lambda gk=gk, coh=coh, item=item: lambda: r8(gk, coh, "same", item))())
                reg(p + f"ask.{item}", "pct", f"{lab}本人择偶帖，{cz}：{ASKZ[item]}（口径同 sym.*.ask.{item}；分母：写到这一角色且证据句在原文的帖）",
                    (lambda gk=gk, coh=coh, item=item: lambda: r8(gk, coh, "ask", item))())
        for kind in ("same", "ask"):
            for item in X.SAME:
                z = SAMEZ[item] if kind == "same" else ASKZ[item]
                reg(f"v9.coh.{gk}.d.{kind}.{item}", "pp", f"{lab}本人择偶帖：{z}，00 后减 95–99（Newcombe 95% 区间）",
                    (lambda gk=gk, kind=kind, item=item: lambda: diff(r8(gk, "00", kind, item), r8(gk, "95", kind, item)))())
    why("v9.coh.", "年龄或出生年由模型从帖子原文抽出（gap_v1，摘录须在原文），分段是规则：出生年早于 1995 为 95 前，1995–1999，2000 及以后为 00 后；"
                   "只写年龄的按“发帖年 − 年龄”推算，可能差一岁。只用作者本人择偶的帖，写了年龄的帖多在相亲组。同向和主张对方承担的口径与 sym.* 相同，"
                   "关系剧本和作者态度是模型判断，未经人工核对。某格不到 30 篇只看方向。")

    # ---------------------------------------------------------------- E11 reposting
    @cache
    def rep(variant):
        once()
        if variant == "strict": return X.repost_rows(rx=X.SEEK_STRICT)
        return X.repost_rows(drop_ag=variant == "nag")

    rows_g = lambda gk, var: [a for a in rep(var) if a["gender"] == GZ[gk]]
    rate_k = lambda gk, var, k=2: (lambda r: P(sum(a["k"] >= k for a in r), len(r)))(rows_g(gk, var))
    for gk in ("f", "m"):
        p, lab = f"v9.rep.{gk}.", LAB[gk]
        reg(p + "n", "n", f"发过找对象帖、拿到主页的{lab}人数", (lambda gk=gk: lambda: dict(v=len(rows_g(gk, "main"))))())
        reg(p + "nvis", "n", f"{lab}：主页能看到的笔记篇数中位数", (lambda gk=gk: lambda: dict(v=float(S.median([a["nvis"] for a in rows_g(gk, "main")])), n=len(rows_g(gk, "main"))))())
        reg(p + "cut", "pct", f"{lab}：主页列表到 30 篇以上、可能没看全的比例（这些人的重发次数偏低估）",
            (lambda gk=gk: lambda: (lambda r: P(sum(a["cut"] for a in r), len(r)))(rows_g(gk, "main")))())
        reg(p + "rate", "pct", f"{lab}：主页里征婚/找对象类帖至少 2 篇（抽到的找对象帖算 1 篇，其余按标题词表 trajectory.DATING）的比例",
            (lambda gk=gk: lambda: rate_k(gk, "main"))())
        reg(p + "k3", "pct", f"{lab}：主页里征婚/找对象类帖至少 3 篇的比例", (lambda gk=gk: lambda: rate_k(gk, "main", 3))())
        reg(p + "kmed", "n", f"{lab}：重发者（至少 2 篇）的征婚/找对象类帖篇数中位数",
            (lambda gk=gk: lambda: (lambda v: dict(v=float(S.median(v)) if v else nan, n=len(v)))([a["k"] for a in rows_g(gk, "main") if a["k"] >= 2]))())
        reg(p + "gap", "days", f"{lab}：重发者相邻两篇征婚/找对象类帖间隔的中位数（每人先取自己的中位间隔，再取全体中位数；按人 bootstrap）",
            (lambda gk=gk: lambda: X.boot_median([a["gap"] for a in rows_g(gk, "main")]))())
        reg(p + "gap7", "pct", f"{lab}：重发者里，自己的中位间隔不超过 7 天的比例",
            (lambda gk=gk: lambda: (lambda v: P(sum(g <= 7 for g in v), len(v)))([a["gap"] for a in rows_g(gk, "main") if a["gap"] is not None]))())
        reg(p + "span", "days", f"{lab}：重发者第一篇到最后一篇征婚/找对象类帖相隔天数的中位数（按人 bootstrap）",
            (lambda gk=gk: lambda: X.boot_median([a["span"] for a in rows_g(gk, "main")]))())
        reg(p + "same", "pct", f"{lab}：主页里另有一篇和抽到的找对象帖标题完全相同（去掉符号后，至少 4 个字）的比例",
            (lambda gk=gk: lambda: (lambda r: P(sum(a["same"] for a in r), len(r)))(rows_g(gk, "main")))())
        reg(p + "strict", "pct", f"{lab}：换严格词表（只认相亲、征婚、找对象、脱单、交友等找人词，不认单独的“对象”“男朋友”“单身”）后，征婚/找对象类帖至少 2 篇的比例",
            (lambda gk=gk: lambda: rate_k(gk, "strict"))())
        reg(p + "nag.n", "n", f"剔除引流嫌疑强或中的作者后，{lab}人数", (lambda gk=gk: lambda: dict(v=len(rows_g(gk, "nag"))))())
        reg(p + "nag.rate", "pct", f"剔除引流嫌疑强或中的作者后，{lab}征婚/找对象类帖至少 2 篇的比例", (lambda gk=gk: lambda: rate_k(gk, "nag"))())
        reg(p + "nag.gap", "days", f"剔除引流嫌疑强或中的作者后，{lab}重发者中位间隔（按人 bootstrap）",
            (lambda gk=gk: lambda: X.boot_median([a["gap"] for a in rows_g(gk, "nag")]))())
    for key, var, k, z in (("rate", "main", 2, "至少 2 篇"), ("k3", "main", 3, "至少 3 篇"), ("strict", "strict", 2, "严格词表至少 2 篇"), ("nag.rate", "nag", 2, "剔除引流嫌疑强或中后至少 2 篇")):
        reg(f"v9.rep.d.{key}", "pp", f"征婚/找对象类帖{z}的比例，女作者减男作者（Newcombe 95% 区间）",
            (lambda var=var, k=k: lambda: diff(rate_k("f", var, k), rate_k("m", var, k)))())
    reg("v9.rep.d.same", "pp", "同标题重发的比例，女作者减男作者（Newcombe 95% 区间）",
        lambda: diff(*[(lambda r: P(sum(a["same"] for a in r), len(r)))(rows_g(g, "main")) for g in ("f", "m")]))
    why("v9.rep.", "全是规则：作者范围是抽到的切题帖里有一篇被判为“找对象”的作者（发帖目的由模型判，其余是规则）。主页列表只有标题和笔记 id，"
                   "征婚/找对象类按标题词表数，抽到的那篇不看标题直接算 1 篇；时间取自笔记 id。主页一次最多看到约 30 或 60 篇，删掉的帖看不到，"
                   "所以重发次数只会少数不会多数。")

    # ---------------------------------------------------------------- E12 V14 re-test
    @cache
    def v14(few):
        once()
        return X.v14_rows(3 if few else None)

    SIG = {"lead": "首屏评论里有进群入口（评论区挂群）", "own_lead": "作者本人在评论区挂群", "copied": "首屏有跨帖复制的评论",
           "tier": "引流嫌疑为强或中", "nc": "引流嫌疑强或中（不把晒对象算进判据）", "strong": "引流嫌疑为强（有显性证据）", "hidden": "作者小号评分 4–5"}

    def grp(few, show, key):
        r = [a for a in v14(few) if a["show"] == show and a[key] is not None]
        return P(sum(bool(a[key]) for a in r), len(r))

    for few, pre, zf in ((False, "v9.v14.", "主页列表看得全（不到 30 篇）的作者"), (True, "v9.v14.few.", "主页只有 1–3 篇的作者")):
        reg(pre + "n", "n", f"{zf}人数（切题帖作者，性别为女或男）", (lambda few=few: lambda: dict(v=len(v14(few))))())
        reg(pre + "show.n", "n", f"{zf}里，主页最早一篇是晒对象、求评价般配或比差距的人数", (lambda few=few: lambda: dict(v=sum(a["show"] for a in v14(few))))())
        reg(pre + "show.share", "pct", f"{zf}里，主页最早一篇是晒对象、求评价般配或比差距的比例",
            (lambda few=few: lambda: (lambda r: P(sum(a["show"] for a in r), len(r)))(v14(few)))())
        for gk in ("f", "m"):
            reg(pre + f"show.{gk}", "pct", f"{zf}里的{LAB[gk]}：主页最早一篇是晒对象、求评价般配或比差距的比例",
                (lambda few=few, gk=gk: lambda: (lambda r: P(sum(a["show"] for a in r), len(r)))([a for a in v14(few) if a["gender"] == GZ[gk]]))())
        for key, z in SIG.items():
            if few and key in ("own_lead", "strong"): continue
            reg(pre + f"show.{key}", "pct", f"{zf}，最早一篇是晒对象类的：{z}的比例（看他们被抽到的切题帖）",
                (lambda few=few, key=key: lambda: grp(few, True, key))())
            reg(pre + f"other.{key}", "pct", f"{zf}，其他作者：{z}的比例", (lambda few=few, key=key: lambda: grp(few, False, key))())
            reg(pre + f"std.{key}", "pct", f"{zf}，其他作者按“晒对象类作者”的大类构成加权后：{z}的比例（层内 bootstrap）",
                (lambda few=few, key=key: lambda: X.std_other(v14(few), key))())
            reg(pre + f"d.{key}", "pp", f"{zf}：{z}，最早一篇晒对象类的作者减加权后的其他作者",
                (lambda few=few, key=key: lambda: diff(grp(few, True, key), X.std_other(v14(few), key)))())
    for g, z in (("conflict", "两性对立组"), ("wealth", "炫富组"), ("dating", "相亲组")):
        reg(f"v9.v14.show.grp.{g}", "pct", f"主页最早一篇是晒对象类的作者里，被抽到的帖属于{z}的比例",
            (lambda g=g: lambda: (lambda r: P(sum(a["group"] == g for a in r), len(r)))([a for a in v14(False) if a["show"]]))())
    why("v9.v14.", "“最早一篇是晒对象类”是规则加标签：主页最早一篇的标题含“我男朋友/我对象/我老公”“般配”“差距”“高攀”等词（含“找、相亲、分配、在哪”等找人词的不算），"
                   "或者最早一篇正好是被抽到的帖、且模型判它在晒对象或求评判般配。主页列表以约 30 篇为一页，到 30 篇的号看不到更早的帖，不计入。"
                   "引流信号都量在被抽到的切题帖上：挂群和复制评论是规则，引流嫌疑等级由规则叠加模型标签。原“强或中”的判据里含“晒对象或比差距”，"
                   "对晒对象类作者有利于判中，所以另给一版不含这一项的。其他作者按大类加权，因为复制评论多集中在相亲、搭子帖。")
