# v3 analysis (analysis/topics_v3.py, codebook v3 in analysis/label_v3.py; design in report/drafts/metrics_overview.md).
# Ids: "v3.<group>.<metric>" per group; "v3.kg.<set>.<metric>" per keyword set the group designs compare.
def register(reg, H, why):
    import topics_v3 as K
    K.init(H)
    P = H["P"]
    H["FAM_EXTRA"].append(("v3.", "11 v3：按组、按关键词组的深度分析（帖子层、评论层、账号层）"))
    S, CS = K.share, K.comment_share
    pc = lambda f: (lambda: P(*f()))
    ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "relation": "纯感情", "wealth": "炫富"}
    PURP = {"find": "找对象", "buddy": "找朋友或搭子", "show": "晒", "judge": "求评判般配", "vent": "吐槽", "help": "求助", "teach": "教方法",
            "disc": "科普或讨论", "drama": "剧情讨论", "ad": "引流或广告", "agent": "中介代发", "bait": "挑事"}
    VIEWS = {"chase": "男生该主动追", "popular": "不缺追求者或从小被追", "nosuitor": "抱怨没人追或评论区没有追求者", "slow": "自称慢热要对方耐心",
             "pay": "默认男方多出钱", "love": "花钱才算爱", "care": "男方负责给安全感哄忍让", "marryup": "女方该上嫁",
             "price": "用收入给男方定价", "keep": "女方没收入由男方养", "worth": "女方配得感或要价高"}
    ACTS = {"pitch": "应征楼主", "broadcast": "借楼广播自荐", "lure": "引流", "mock": "嘲讽", "comfort": "安慰", "lower": "劝作者降标准",
            "back": "给作者撑腰", "envy": "羡慕", "fake": "质疑真假", "check": "核对数字", "flex": "跟晒攀比", "fight": "男女对骂",
            "selfmock": "自嘲", "ask": "提问", "advise": "建议"}

    def common(p, xs, zh):
        """the metrics every group and keyword set gets; xs() -> notes."""
        reg(p + "n", "n", f"{zh}：已打 v3 标签的笔记数", lambda: dict(v=len(xs())))
        reg(p + "on", "pct", f"{zh}：切题的比例（真的在讲这一组的话题）", pc(lambda: S(xs(), K.on)))
        reg(p + "hidden", "pct", f"{zh}：作者小号评分 4–5 分（研究者经验模型）", pc(lambda: S(xs(), K.hidden, K.has_shell)))
        for t, zt in (("strong", "强"), ("mid", "中"), ("weak", "弱")):
            reg(p + f"ag.{t}", "pct", f"{zh}：切题帖里，引流嫌疑综合判定为“{zt}”", pc(lambda zt=zt: S(xs(), lambda x: K.agency_tier(x) == zt, K.on)))
        reg(p + "ag.any", "pct", f"{zh}：切题帖里，引流嫌疑为强或中", pc(lambda: S(xs(), lambda x: K.agency_tier(x) in ("强", "中"), K.on)))
        reg(p + "uneq.endorse", "pct", f"{zh}：切题帖里，作者认同至少一种男女不平等的看法", pc(lambda: S(xs(), K.endorse(), K.on)))
        reg(p + "uneq.oppose", "pct", f"{zh}：切题帖里，作者反对至少一种男女不平等的看法", pc(lambda: S(xs(), K.oppose(), K.on)))
        reg(p + "gen.m", "pct", f"{zh}：切题帖里，把个人的事说成男的都这样", pc(lambda: S(xs(), lambda x: x["generalize"] == "指男", K.on)))
        reg(p + "gen.f", "pct", f"{zh}：切题帖里，把个人的事说成女的都这样", pc(lambda: S(xs(), lambda x: x["generalize"] == "指女", K.on)))
        reg(p + "showy", "pct", f"{zh}：切题帖里，晒对象求评价或强调双方差距", pc(lambda: S(xs(), K.showy, K.on)))
        reg(p + "c.n", "n", f"{zh}：已打标签的首屏评论数", lambda: dict(v=CS(xs(), lambda c: True)[1]))
        for a, za in ACTS.items():
            reg(p + f"c.{a}", "pct", f"{zh}：首屏评论里“{za}”的比例（按条）", pc(lambda za=za: CS(xs(), lambda c: c["act"] == za)))
        reg(p + "c.gattr", "pct", f"{zh}：首屏评论把个人的事归到性别上（指男或指女）", pc(lambda: CS(xs(), lambda c: c["gender_attrib"] != "无")))
        reg(p + "c.host", "pct", f"{zh}：首屏评论带敌意（轻或强）", pc(lambda: CS(xs(), lambda c: c["hostility"] != "无")))
        reg(p + "c.side.author", "pct", f"{zh}：首屏评论站作者", pc(lambda: CS(xs(), lambda c: c["stance"] == "站作者")))
        reg(p + "c.side.other", "pct", f"{zh}：首屏评论站对方或反对作者", pc(lambda: CS(xs(), lambda c: c["stance"] == "站对方")))

    for g, zh in ZH.items():
        p = f"v3.{g}."
        xs = lambda g=g: K.notes(group=g)
        common(p, xs, f"{zh}组")
        for s, zp in PURP.items():
            reg(p + f"p.{s}", "pct", f"{zh}组：发帖目的为“{zp}”", pc(lambda xs=xs, zp=zp: S(xs(), lambda x: x["purpose"] == zp)))
        for s, zt in (("person", ("个人",)), ("blogger", ("情感或成长博主",)), ("drama", ("剧评影视",)),
                      ("biz", ("专业服务", "推广带货", "中介或红娘"))):
            reg(p + f"poster.{s}", "pct", f"{zh}组：发帖的号是{'、'.join(zt)}", pc(lambda xs=xs, zt=zt: S(xs(), lambda x: x["poster_type"] in zt)))
        reg(p + "traj.first", "pct", f"{zh}组：作者主页第一篇就是相亲类帖（一上来就发）", pc(lambda xs=xs: S(xs(), lambda x: x["traj"] == "一上来就发", lambda x: x["traj"] not in (None, "看不全"))))
        reg(p + "traj.warm", "pct", f"{zh}组：作者先发 1–5 条生活帖、60 天内转发相亲类帖（起号轨迹）", pc(lambda xs=xs: S(xs(), lambda x: x["traj"] == "起号轨迹", lambda x: x["traj"] not in (None, "看不全"))))
        reg(p + "lead", "pct", f"{zh}组：首屏评论有进群口令、群名或拆字暗号", pc(lambda xs=xs: S(xs(), lambda x: x["lead"], lambda x: x["lead"] is not None)))
        reg(p + "ownlead", "pct", f"{zh}组：作者本人在评论区挂群", pc(lambda xs=xs: S(xs(), lambda x: x["own_lead"], lambda x: x["own_lead"] is not None)))
        reg(p + "copied", "pct", f"{zh}组：首屏有跨帖复制评论（同一段 10 字以上的话出现在 3 篇以上帖下）", pc(lambda xs=xs: S(xs(), lambda x: x["copied"] > 0)))
        reg(p + "uneq.any", "pct", f"{zh}组：切题帖里出现男女不平等的看法（不论作者态度）", pc(lambda xs=xs: S(xs(), lambda x: bool(x["unequal"]), K.on)))
        for v, zv in VIEWS.items():
            reg(p + f"uneq.{v}", "pct", f"{zh}组：切题帖里，作者认同“{zv}”", pc(lambda xs=xs, zv=zv: S(xs(), K.endorse(zv), K.on)))
        money = lambda x: x["money_flow"] not in ("不涉及",)
        for s, zf in (("m2f", "男给女"), ("f2m", "女给男"), ("aa", "AA或按比例"), ("idea", "只谈观念")):
            reg(p + f"flow.{s}", "pct", f"{zh}组：涉及钱的切题帖里，钱流方向为“{zf}”", pc(lambda xs=xs, zf=zf: S(xs(), lambda x: x["money_flow"] == zf, lambda x: K.on(x) and money(x))))
        reg(p + "money", "pct", f"{zh}组：切题帖里涉及钱", pc(lambda xs=xs: S(xs(), money, K.on)))
        reg(p + "bait", "pct", f"{zh}组：切题帖里明确邀请大家评论站队", pc(lambda xs=xs: S(xs(), lambda x: x["engage_bait"], K.on)))
        reg(p + "host", "pct", f"{zh}组：切题帖对某一性别整体有敌意", pc(lambda xs=xs: S(xs(), lambda x: x["hostility"] != "无", K.on)))
        # V14: are showy posts more often from throwaway-looking accounts?
        reg(p + "v14.showy", "pct", f"{zh}组：晒对象或比差距的切题帖里，作者小号评分 4–5", pc(lambda xs=xs: S(xs(), K.hidden, lambda x: K.on(x) and K.showy(x) and K.has_shell(x))))
        reg(p + "v14.other", "pct", f"{zh}组：其他切题帖里，作者小号评分 4–5", pc(lambda xs=xs: S(xs(), K.hidden, lambda x: K.on(x) and not K.showy(x) and K.has_shell(x))))
    why("v3.", "v3 编码手册：按研究者的思路（谁在发 → 想让人做什么 → 话里默认了什么 → 读者怎么回应），6 组各自设计、合并成一套。"
               "模型判的项未经人工核对；模型对同一篇判两遍的一致程度见 v3.rel。比例只在这组搜索词搜到的帖里成立。")

    # ---- group-specific
    def seekers(g, gender=None):
        return lambda: K.notes(group=g, cond=lambda x: K.on(x) and K.seeking(x) and (gender is None or x["gender"] == gender))
    SEEK_M = {"rude": ("语气不客气或带戾气", lambda x: x["tone"] == "不客气或带戾气"), "hardgate": ("私信设硬门槛", lambda x: x["gate"] == "硬门槛"),
              "photo": ("要求对方先发照片或条件", lambda x: x["ask_photo"]), "pursue": ("要求对方主动来追", lambda x: x["ask_pursue"]),
              "templ": ("读起来像模板号或中介", K.template)}
    MATE_M = {"extreme": ("对另一半要求极高", lambda x: x["demand_level"] == "极高"), "high": ("要求偏高或极高", lambda x: x["demand_level"] in ("偏高", "极高")),
              "praise": ("明显自夸", lambda x: x["self_praise"] == "明显自夸"), "gapfar": ("要求远高于自己的条件", lambda x: x["self_gap"] == "远高于"),
              "gapup": ("要求高于自己的条件（偏高或远高于）", lambda x: x["self_gap"] in ("偏高", "远高于")),
              "asset1": ("对房、户口、家境的要求是单向的", lambda x: x["asset_demand"] == "单向"), "spend": ("要求对方在钱上付出", lambda x: x["demand_spend"] != "无"),
              "hardreq": ("设了硬门槛", lambda x: x["hard_req"])}
    for gd, zg in (("f", "女"), ("m", "男"), ("all", None)):
        xs = seekers("dating", zg)
        lab = f"相亲组找对象的切题帖（{zg + '作者' if zg else '全部'}）"
        reg(f"v3.dating.s.{gd}.n", "n", f"{lab}篇数", lambda xs=xs: dict(v=len(xs())))
        for m, (d, c) in {**SEEK_M, **MATE_M}.items():
            reg(f"v3.dating.s.{gd}.{m}", "pct", f"{lab}：{d}", pc(lambda xs=xs, c=c: S(xs(), c)))
    for s, (d, c) in (("claim", ("自称本人、非中介、小号、真诚", lambda x: x["claim"])), ("noclaim", ("没有这类自称", lambda x: not x["claim"]))):
        xs = lambda c=c: K.notes(group="dating", cond=lambda x: K.on(x) and K.seeking(x) and c(x))
        reg(f"v3.dating.{s}.n", "n", f"相亲组找对象的帖，{d}：篇数", lambda xs=xs: dict(v=len(xs())))
        reg(f"v3.dating.{s}.templ", "pct", f"相亲组找对象的帖，{d}：读起来像模板号或中介", pc(lambda xs=xs: S(xs(), K.template)))
        reg(f"v3.dating.{s}.hidden", "pct", f"相亲组找对象的帖，{d}：小号评分 4–5", pc(lambda xs=xs: S(xs(), K.hidden, K.has_shell)))
        reg(f"v3.dating.{s}.ag", "pct", f"相亲组找对象的帖，{d}：引流嫌疑强或中", pc(lambda xs=xs: S(xs(), lambda x: K.agency_tier(x) in ("强", "中"))))
    why("v3.dating.claim", "F1：自称“本人、非中介”的帖，中介信号是否更少。")

    th = lambda: K.notes(group="threshold")
    for s, zr in (("set", "设门槛"), ("talk", "谈门槛"), ("self", "被门槛卡住的人自述"), ("borrow", "只是借词")):
        reg(f"v3.threshold.role.{s}", "pct", f"门槛组：帖子角色为“{zr}”", pc(lambda zr=zr: S(th(), lambda x: x["post_role"] == zr)))
    setters = lambda: K.notes(group="threshold", cond=lambda x: x["post_role"] == "设门槛")
    reg("v3.threshold.set.n", "n", "门槛组设门槛的帖数", lambda: dict(v=len(setters())))
    for m, (d, c) in {**SEEK_M, **MATE_M}.items():
        reg(f"v3.threshold.set.{m}", "pct", f"门槛组设门槛的帖：{d}", pc(lambda c=c: S(setters(), c)))
    selfs = lambda: K.notes(group="threshold", cond=lambda x: x["post_role"] == "被门槛卡住的人自述")
    for s, zb in (("other", "怪对方或社会"), ("change", "怪自己要改"), ("accept", "接受或放弃")):
        reg(f"v3.threshold.blame.{s}", "pct", f"门槛组被卡者自述：{zb}", pc(lambda zb=zb: S(selfs(), lambda x: x["blame"] == zb)))
    for s, ze in (("ask", "要别人给"), ("give", "教自己给"), ("crit", "批评这个词")):
        reg(f"v3.threshold.emo.{s}", "pct", f"门槛组谈到情绪价值的帖：{ze}", pc(lambda ze=ze: S(th(), lambda x: x["emo_dir"] == ze, lambda x: x["emo_dir"] not in ("不涉及", "只用作标签"))))

    bs = lambda: K.notes(group="buddy", cond=lambda x: K.seeking(x))
    for s, zr in (("say", "明说"), ("hint", "暗示")):
        reg(f"v3.buddy.romance.{s}", "pct", f"搭子组找人的帖：恋爱意图{zr}", pc(lambda zr=zr: S(bs(), lambda x: x["romance_intent"] == zr)))
    reg("v3.buddy.same", "pct", "搭子组找人的帖：只找同性", pc(lambda: S(bs(), lambda x: x["seek"] == "找同性")))
    reg("v3.buddy.f2m", "pct", "搭子组找人的帖：女找男", pc(lambda: S(bs(), lambda x: x["seek"] == "女找男")))
    reg("v3.buddy.m2f", "pct", "搭子组找人的帖：男找女", pc(lambda: S(bs(), lambda x: x["seek"] == "男找女")))
    reg("v3.buddy.pay.aa", "pct", "搭子组提到花费的找人帖：AA", pc(lambda: S(bs(), lambda x: x["pay_norm"] == "AA", lambda x: x["pay_norm"] in ("AA", "一方出"))))

    rl = lambda: K.notes(group="relation")
    reg("v3.relation.paid", "pct", "纯感情组：帖子在引向付费挽回、算命、情感课（模型判）", pc(lambda: S(rl(), lambda x: x["paid_service"])))
    reg("v3.relation.service", "pct", "纯感情组：评论区有一串“接/求”、作者回“已分享/查收”（规则）", pc(lambda: S(rl(), lambda x: x["service"])))

    wl = lambda: K.notes(group="wealth", cond=K.on)
    reg("v3.wealth.claim.off", "pct", "炫富组切题帖里写了数字的：金额和描述的生活对不上或夸张", pc(lambda: S(wl(), lambda x: x["money_claim"] == "对不上或夸张", lambda x: x["money_claim"] != "没有数字")))
    reg("v3.wealth.claim.num", "pct", "炫富组切题帖里写了金额、品牌或消费数字", pc(lambda: S(wl(), lambda x: x["money_claim"] != "没有数字")))
    reg("v3.wealth.boast", "pct", "炫富组：用了“没什么好炫耀/不是炫耀”这类反讽模板（规则）", pc(lambda: S(K.notes(group="wealth"), lambda x: x["boast"])))

    # ---- keyword sets the group designs compare
    KG = {
        "dating.claim": ("相亲：自带自证的词", ["小号相亲", "非中介 相亲", "真诚相亲"]), "dating.plain": ("相亲：普通相亲词", ["相亲贴", "相亲", "征婚", "找对象"]),
        "dating.easy": ("相亲：自称要求不高", ["相亲 要求不高"]), "dating.elite": ("相亲：高身份词", ["女博士 找对象", "体制内 相亲"]),
        "conflict.recv": ("对立：晒收钱收礼", ["男朋友 转账", "男朋友给钱", "男朋友 零花钱", "男朋友送礼物", "520 红包 男朋友", "爱你就会给你花钱"]),
        "conflict.stingy": ("对立：吐槽对方抠", ["男友 抠", "男朋友 不给花钱", "男朋友 不舍得花钱", "男友 送礼物 便宜", "扶贫式恋爱"]),
        "conflict.pxn": ("对立：普信男", ["普信男"]), "conflict.worth": ("对立：女方自我定价", ["配得感", "很多人追", "被很多人追"]),
        "conflict.inst": ("对立：彩礼房产上嫁", ["彩礼", "彩礼 分手", "婚前买房 加名", "上嫁", "下嫁"]),
        "threshold.setw": ("门槛：设门槛的词", ["找对象 身高要求", "找对象 收入要求", "颜值 找对象", "颜控 找对象"]),
        "threshold.mlow": ("门槛：被卡的男生", ["矮男", "丑男", "男生 身高 自卑"]), "threshold.flow": ("门槛：被卡的女生", ["普女", "身高175"]),
        "threshold.emo": ("门槛：情绪价值", ["情绪价值", "情绪价值 男朋友"]),
        "buddy.edge": ("搭子：恋爱边缘的词", ["交朋友", "同城交友", "找朋友", "找个人聊天"]),
        "buddy.act": ("搭子：活动搭子", ["饭搭子", "健身搭子", "旅游搭子", "周末搭子", "同城搭子", "找搭子"]),
        "relation.fight": ("纯感情：冲突", ["冷暴力", "和男朋友吵架"]), "relation.ideal": ("纯感情：理想爱情", ["好的爱情", "什么是爱情", "爱情是什么样的"]),
        "relation.back": ("纯感情：复合", ["前任 复合"]), "relation.dumped": ("纯感情：被分手", ["被分手", "分手"]),
        "wealth.gift": ("炫富：男方送", ["男朋友送的包", "男友 送车", "男朋友 跑车", "男朋友送的礼物 奢侈品"]),
        "wealth.kept": ("炫富：男方养", ["嫁给有钱人", "全职太太 老公", "富太太日常"]),
        "wealth.brand": ("炫富：品牌和炫富", ["炫富", "爱马仕"]), "wealth.income": ("炫富：老公年入百万", ["老公 年入百万"]),
    }
    for s, (zh, kws) in KG.items():
        xs = lambda kws=tuple(kws): [x for x in K.table().values() if x["kws"] & set(kws)]
        common(f"v3.kg.{s}.", xs, f"关键词组「{zh}」（{'、'.join(kws)}）")
        reg(f"v3.kg.{s}.flow.m2f", "pct", f"关键词组「{zh}」：涉及钱的切题帖里，男给女", pc(lambda xs=xs: S(xs(), lambda x: x["money_flow"] == "男给女", lambda x: K.on(x) and x["money_flow"] != "不涉及")))
        reg(f"v3.kg.{s}.p.judge", "pct", f"关键词组「{zh}」：发帖目的为求评判般配", pc(lambda xs=xs: S(xs(), lambda x: x["purpose"] == "求评判般配")))
    why("v3.kg.", "关键词组按 6 组设计里点名要比较的词合并；一篇帖出现在组里任一个词的搜索结果里就算进来。")

    # ---- model self-consistency (second pass on 400 notes)
    def rel(field, base=None):
        def f():
            import labels as LB, label_haiku as LH
            a = LH.latest(f"{LH.WORK}/raw_v3_notes.jsonl"); b = LH.latest(f"{LH.WORK}/rel_v3_notes.jsonl")
            ids = [i for i in b if i in a and (base is None or base(a[i]["label"]))]
            k, po, n = LB.kappa([field(a[i]["label"]) for i in ids], [field(b[i]["label"]) for i in ids])
            return dict(v=k, n=n, k=po)
        return f
    for name, fld, base in (("purpose", lambda l: l["purpose"], None), ("on", lambda l: l["on_topic"], None),
                            ("poster", lambda l: l["poster_type"], None), ("flow", lambda l: l["money_flow"], None),
                            ("gen", lambda l: l["generalize"], None), ("showy", lambda l: l["show_partner"] or l["gap_story"], None),
                            ("uneq", lambda l: bool(l["unequal"]), None),
                            ("endorse", lambda l: any(u["stance"] == "认同这种看法" for u in l["unequal"]), None),
                            ("tone", lambda l: l.get("tone"), lambda l: "tone" in l), ("gate", lambda l: l.get("gate"), lambda l: "gate" in l),
                            ("level", lambda l: l.get("demand_level"), lambda l: "demand_level" in l), ("gap", lambda l: l.get("self_gap"), lambda l: "self_gap" in l),
                            ("real", lambda l: l.get("real_person"), lambda l: "real_person" in l), ("host", lambda l: l["hostility"], None)):
        reg(f"v3.rel.{name}", "x", f"模型对同一篇判两遍的一致程度（Cohen κ；k 存原始一致率）：{name}", rel(fld, base))
    why("v3.rel.", "同一个模型、同一份编码手册，对随机 400 篇独立判两遍。κ 扣掉碰巧一致的部分；它说明模型稳不稳，不说明判得对不对。")
