# Sub-groups inside each keyword category (analysis/subtypes.py), each analysed with the same questions:
# size and author gender, account signals, relationship script, attitude dimensions, implied premises, comments.
# Ids: "v5.<group>.<sub>.<metric>".
def register(reg, H, why):
    import json, os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/labels_v4_notes.jsonl"): return
    import topics_v4 as K
    import subtypes as ST
    import label_v4 as V4
    P = H["P"]
    H["FAM_EXTRA"].append(("v5.", "13 v5：每个关键词大类里按用途分的小组"))
    S = lambda xs, c: P(sum(bool(c(x)) for x in xs), len(xs))
    types = []
    tp = f"{root}/analysis/labels_work/premise_types.json"
    if os.path.exists(tp): types = [t["name"] for t in json.load(open(tp))["types"] if t["name"] != "其他"]
    ACTS = {"pitch": "应征楼主", "broadcast": "借楼广播自荐", "lure": "引流", "mock": "嘲讽", "comfort": "安慰", "lower": "劝作者降标准",
            "back": "给作者撑腰", "envy": "羡慕", "fake": "质疑真假", "flex": "跟晒攀比", "fight": "男女对骂", "advise": "建议"}
    for g, rules in ST.SUB.items():
        allg = lambda g=g: K.notes(group=g)
        for key, name, _ in rules:
            xs = lambda g=g, key=key: [x for x in K.notes(group=g) if x["sub"] == key]
            p, lab = f"v5.{g}.{key}.", f"{g}「{name}」"
            reg(p + "n", "n", f"{lab}篇数", lambda xs=xs: dict(v=len(xs())))
            reg(p + "share", "pct", f"{lab}占本大类的比例", lambda xs=xs, allg=allg: P(len(xs()), len(allg())))
            reg(p + "female", "pct", f"{lab}：能看出性别的作者里女性的比例", lambda xs=xs: P(sum(x["gender"] == "女" for x in xs()), sum(x["gender"] in ("女", "男") for x in xs())))
            reg(p + "hidden", "pct", f"{lab}：作者小号评分 4–5", lambda xs=xs: S(xs(), lambda x: x["hidden"]))
            reg(p + "ag", "pct", f"{lab}：引流嫌疑为强或中", lambda xs=xs: S(xs(), lambda x: x["tier"] in ("强", "中")))
            for s, (v, zv) in {"s_judge": ("女", "f"), "s_prove": ("男", "m"), "s_pay": ("男", "m"), "s_pursue": ("男", "m")}.items():
                reg(p + f"{s}.{zv}", "pct", f"{lab}：关系脚本里“{V4.SLOTS[s]}”由{v}承担（分母：写到这一项的帖）",
                    (lambda xs=xs, s=s, v=v: lambda: P(*K.slot_share(xs(), s, v)))())
                reg(p + f"{s}.n", "n", f"{lab}：关系脚本写到“{V4.SLOTS[s]}”的帖数",
                    (lambda xs=xs, s=s: lambda: dict(v=sum(x["script"][s] != "未涉及" for x in xs())))())
            for k, (dn, scale, d) in V4.DIMS.items():
                st = lambda xs=xs, k=k: K.dim_stats(xs(), k)
                reg(p + f"{k}.mean", "x", f"{lab}：“{dn}”平均分（只算能打分的帖）", (lambda st=st: lambda: dict(v=st().get("mean", float("nan")), n=st()["n"]))())
                reg(p + f"{k}.rated", "pct", f"{lab}：“{dn}”能打分的比例", (lambda st=st, xs=xs: lambda: P(st()["n"], len(xs())))())
                if scale is V4.BI:
                    reg(p + f"{k}.pos", "pct", f"{lab}：“{dn}”为正（偏男方一侧）的比例，分母为能打分的帖", (lambda st=st: lambda: P(st().get("pos", 0), st()["n"]))())
                else:
                    reg(p + f"{k}.hi", "pct", f"{lab}：“{dn}”≥2 的比例，分母为能打分的帖", (lambda st=st: lambda: P(st().get("hi", 0), st()["n"]))())
            for i, t in enumerate(types, 1):
                reg(p + f"pt{i:02d}", "pct", f"{lab}：作者认同潜台词类型“{t}”的比例（分母：有核对过的潜台词的帖）",
                    (lambda xs=xs, t=t: lambda: P(*K.premise_share(xs(), t)))())
            reg(p + "c.n", "n", f"{lab}：已打标签的首屏评论数", lambda xs=xs: dict(v=K.comment_share(xs(), lambda c: True)[1]))
            for a, za in ACTS.items():
                reg(p + f"c.{a}", "pct", f"{lab}：首屏评论里“{za}”的比例（按条）", (lambda xs=xs, za=za: lambda: P(*K.comment_share(xs(), lambda c: c["act"] == za)))())
            reg(p + "c.gattr", "pct", f"{lab}：首屏评论把个人的事归到性别上", lambda xs=xs: P(*K.comment_share(xs(), lambda c: c["gender_attrib"] != "无")))
            reg(p + "c.host", "pct", f"{lab}：首屏评论带敌意", lambda xs=xs: P(*K.comment_share(xs(), lambda c: c["hostility"] != "无")))
    why("v5.", "小组按帖子的实际用途划分，规则只用已有标签（analysis/subtypes.py），第一条命中的规则决定归属。小组小于 30 篇时比例只看方向。")
