# v4 analysis (analysis/topics_v4.py; codebook analysis/label_v4.py; premise typology analysis/premise_types.py).
# Ids: "v4.<scope>.<gender>.<metric>". scope = all | dating | conflict | threshold | buddy | relation | wealth;
# gender = f (女作者) | m (男作者) | a (全部). Only on-topic notes (v4 on_topic = 是).
def register(reg, H, why):
    import json, os
    if not os.path.exists(os.path.join(os.environ.get("XHS_ROOT", "."), "data/labels_v4_notes.jsonl")): return
    import topics_v4 as K
    P = H["P"]
    H["FAM_EXTRA"].append(("v4.", "12 v4：价值中立的九个维度、关系脚本、潜台词类型，按组和作者性别"))
    ZH = {"all": "六组合计", "dating": "相亲组", "conflict": "两性对立组", "threshold": "门槛组", "buddy": "搭子组", "relation": "纯感情组", "wealth": "炫富组"}
    GZ = {"f": "女", "m": "男", "a": None}
    import label_v4 as V4

    def xs_of(scope, g, drop=False):
        return lambda: K.notes(group=None if scope == "all" else scope, gender=GZ[g], cond=K.on, drop_agency=drop)

    for scope, zs in ZH.items():
        for g, zg in (("f", "女作者"), ("m", "男作者"), ("a", "全部作者")):
            xs = xs_of(scope, g)
            p, lab = f"v4.{scope}.{g}.", f"{zs}{zg}的切题帖"
            reg(p + "n", "n", f"{lab}篇数", lambda xs=xs: dict(v=len(xs())))
            for k, (name, scale, d) in V4.DIMS.items():
                st = lambda xs=xs, k=k: K.dim_stats(xs(), k)
                reg(p + f"{k}.rated", "pct", f"{lab}：“{name}”能打分（不是 NA）的比例", (lambda st=st, xs=xs: lambda: P(st()["n"], len(xs())))())
                reg(p + f"{k}.mean", "x", f"{lab}：“{name}”的平均分（只算能打分的帖；双极 -2..+2，单极 0..4）",
                    (lambda st=st: lambda: dict(v=st().get("mean", float("nan")), n=st()["n"]))())
                if scale is V4.BI:
                    reg(p + f"{k}.pos", "pct", f"{lab}：“{name}”为正（偏向男方一侧，见维度定义）的比例，分母为能打分的帖",
                        (lambda st=st: lambda: P(st().get("pos", 0), st()["n"]))())
                    reg(p + f"{k}.neg", "pct", f"{lab}：“{name}”为负（偏向女方一侧）的比例，分母为能打分的帖",
                        (lambda st=st: lambda: P(st().get("neg", 0), st()["n"]))())
                else:
                    reg(p + f"{k}.hi", "pct", f"{lab}：“{name}”≥2 分的比例，分母为能打分的帖", (lambda st=st: lambda: P(st().get("hi", 0), st()["n"]))())
            for s, zs2 in V4.SLOTS.items():
                for v in ("男", "女", "双方"):
                    reg(p + f"{s}.{ {'男': 'm', '女': 'f', '双方': 'b'}[v] }", "pct",
                        f"{lab}：关系脚本里“{zs2}”由{v}承担的比例（分母：这一项写到了的帖）",
                        (lambda xs=xs, s=s, v=v: lambda: P(*K.slot_share(xs(), s, v)))())
    # sensitivity: women's posts without strong agency/lead signals
    for k, (name, scale, d) in V4.DIMS.items():
        xs = xs_of("all", "f", drop=True)
        st = lambda xs=xs, k=k: K.dim_stats(xs(), k)
        reg(f"v4.all.f.noag.{k}.mean", "x", f"六组合计女作者切题帖，去掉引流嫌疑为“强”的帖后：“{name}”平均分",
            (lambda st=st: lambda: dict(v=st().get("mean", float("nan")), n=st()["n"]))())
    why("v4.", "维度和脚本由模型读帖判断，只描述帖子文字默认了什么，不评价好坏；每个分数都要附原文证据，拿不准就判 NA。"
               "未经人工核对。模型自己判两遍、换 Sonnet 再判一遍的一致程度见 v4.rel 和 v4.cross。")

    # premise types (typology induced from the data; see labels_work/premise_types.json)
    tpath = os.path.join(os.environ.get("XHS_ROOT", "."), "analysis/labels_work/premise_types.json")
    if os.path.exists(tpath):
        types = [t for t in json.load(open(tpath))["types"] if t["name"] != "其他"]
        for i, t in enumerate(types, 1):
            for scope in ("all", "dating", "conflict", "threshold", "wealth", "relation", "buddy"):
                for g, zg in (("f", "女作者"), ("m", "男作者")):
                    xs = xs_of(scope, g)
                    reg(f"v4.pt{i:02d}.{scope}.{g}", "pct", f"潜台词类型“{t['name']}”（{t['definition']}）：{ZH[scope]}{zg}的切题帖里，作者认同这类潜台词的比例（分母：有经过原文核对的潜台词的帖）",
                        (lambda xs=xs, nm=t["name"]: lambda: P(*K.premise_share(xs(), nm)))())
        why("v4.pt", "潜台词类型由 Opus 从按组分层抽样的潜台词里归纳，名字只描述默认了什么；再由 Haiku 把每条潜台词归类。"
                     "只用摘录原文能在帖子里找到的潜台词。")

    # model consistency for v4: Haiku twice, and Haiku vs Sonnet
    def agree(tag, field):
        def f():
            import labels as LB, label_haiku as LH
            a = LH.latest(f"{LH.WORK}/raw_v4_notes.jsonl"); b = LH.latest(f"{LH.WORK}/{tag}_v4_notes.jsonl")
            ids = [i for i in b if i in a]
            if not ids: return dict(v=float("nan"), n=0, k=float("nan"))
            k, po, n = LB.kappa([field(a[i]["label"]) for i in ids], [field(b[i]["label"]) for i in ids])
            return dict(v=k, n=n, k=po)
        return f
    FIELDS = {**{k: (lambda k: lambda l: l[k]["score"])(k) for k in V4.DIMS},
              **{s: (lambda s: lambda l: l["script"][s])(s) for s in V4.SLOTS},
              "on": lambda l: l["on_topic"], "gender": lambda l: l["author_gender"],
              **{f"{k}.na": (lambda k: lambda l: l[k]["score"] == "NA")(k) for k in V4.DIMS},
              **{f"{k}.sign": (lambda k: lambda l: "NA" if l[k]["score"] == "NA" else (int(l[k]["score"]) > 0) - (int(l[k]["score"]) < 0))(k) for k in V4.DIMS}}
    for tag, zt in (("rel", "Haiku 自己判两遍"), ("cross", "Haiku 对 Sonnet")):
        for name, fld in FIELDS.items():
            reg(f"v4.{tag}.{name}", "x", f"{zt}的一致程度（Cohen κ；k 存原始一致率）：{name}", agree(tag, fld))
    why("v4.rel.", "同一模型同一手册对随机 300 篇独立判两遍；v4.cross 是同一批帖再用 Sonnet 判一遍。κ 说明结论换一次判断、换一个模型还成不成立，不说明判得对。"
                   ".sign 只看方向（正、零、负、NA），.na 只看能不能打分。")


def _register_cmp(reg, H, why):
    """Aggregate shares on the same 300 posts, Haiku vs Sonnet: do conclusions hold when the judge changes?"""
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/analysis/labels_work/cross_v4_notes.jsonl"): return
    P = H["P"]

    def pair():
        import label_haiku as LH
        a = LH.latest(f"{LH.WORK}/raw_v4_notes.jsonl"); c = LH.latest(f"{LH.WORK}/cross_v4_notes.jsonl")
        ids = [i for i in c if i in a]
        return [a[i]["label"] for i in ids], [c[i]["label"] for i in ids]

    def slot(which, s, v):
        def f():
            lab = pair()[which]
            xs = [l["script"][s] for l in lab if l["script"][s] != "未涉及"]
            return P(sum(x == v for x in xs), len(xs))
        return f

    def dim(which, k, test):
        def f():
            lab = pair()[which]
            xs = [int(l[k]["score"]) for l in lab if l[k]["score"] != "NA"]
            return P(sum(test(x) for x in xs), len(xs))
        return f
    ITEMS = {"judge_f": ("关系脚本：谁评判=女", lambda w: slot(w, "s_judge", "女")),
             "prove_m": ("关系脚本：谁先证明自己=男", lambda w: slot(w, "s_prove", "男")),
             "pay_m": ("关系脚本：谁出钱=男", lambda w: slot(w, "s_pay", "男")),
             "pursue_m": ("关系脚本：谁主动=男", lambda w: slot(w, "s_pursue", "男")),
             "d1_pos": ("付出方向为正（默认男方多付出）", lambda w: dim(w, "d1_pay", lambda x: x > 0)),
             "d2_pos": ("谁该主动为正（默认男方主动）", lambda w: dim(w, "d2_pursue", lambda x: x > 0)),
             "d3_hi": ("交换框架 ≥2", lambda w: dim(w, "d3_exchange", lambda x: x >= 2)),
             "d4_hi": ("要求与自身的落差 ≥2", lambda w: dim(w, "d4_gap", lambda x: x >= 2)),
             "d5_hi": ("索取语气 ≥2", lambda w: dim(w, "d5_entitle", lambda x: x >= 2)),
             "d6_hi": ("对异性整体的敌意 ≥2", lambda w: dim(w, "d6_hostile", lambda x: x >= 2)),
             "d8_pos": ("地位方向为正（要求对方地位高于自己）", lambda w: dim(w, "d8_status", lambda x: x > 0)),
             "d9_hi": ("群体对立框架 ≥2", lambda w: dim(w, "d9_conflict", lambda x: x >= 2))}
    for key, (zh, mk) in ITEMS.items():
        reg(f"v4.cmp.{key}.haiku", "pct", f"同一批随机 300 篇，Haiku 判：{zh}（分母：这一项能判的帖）", mk(0))
        reg(f"v4.cmp.{key}.sonnet", "pct", f"同一批随机 300 篇，Sonnet 判：{zh}（分母：这一项能判的帖）", mk(1))
    why("v4.cmp.", "同一批帖换一个模型判，看整体比例还在不在。关系脚本和付出方向两边接近；要求落差、索取语气、地位方向、交换框架 Haiku 判得明显更重，这几项的强弱对模型敏感。")


_orig_register = register


def register(reg, H, why):
    _orig_register(reg, H, why)
    _register_cmp(reg, H, why)


_orig_register2 = register


def register(reg, H, why):
    _orig_register2(reg, H, why)
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/premises_v4.jsonl"): return
    P = H["P"]

    def drop():
        import premise_types as PT
        return P(len(PT.premises()) - len(PT.verified()), len(PT.premises()))
    reg("v4.prem.drop", "pct", "潜台词里摘的原文在帖子里找不到、被丢掉的比例（模型脑补的程度）", drop)
    reg("v4.prem.n", "n", "经过原文核对保留下来的潜台词条数", lambda: dict(v=len(__import__("premise_types").verified())))
