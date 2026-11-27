# 男女作者差异（analysis/gender_diff.py）。ids 前缀 "gd."。性别 = 作者主页 basic.gender：1 女、0 男、2 未公开。
# 比较默认是“填了女”对“填了男”；回归控制组别等，帖级按作者聚类；主表 29 项检验做 BH 校正（gd.n.tests / gd.n.sig）。
import os, sys


def register(reg, H, why):
    sys.path.insert(0, os.path.join(H["ROOT"], "analysis"))
    _m = {}

    def GD():
        if not _m:
            import gender_diff
            _m["m"] = gender_diff
        return _m["m"]

    def p(x): return {k: x[k] for k in ("v", "k", "n", "lo", "hi")}
    def e(x): return {k: x[k] for k in ("v", "n", "lo", "hi")}
    def call(fn, *keys, f=p):
        def g():
            r = getattr(GD(), fn)()
            for k in keys: r = r[k]
            return f(r)
        return g

    H["FAM_EXTRA"].append(("gd.", "17 男女差异"))

    # 构成与“未公开”的人是谁
    for g in ("dating", "conflict", "control"):
        reg(f"gd.fshare.{g}", "pct", f"{H['ZH'][g]}组填了性别的作者中女性的比例（按作者第一篇）",
            (lambda g: lambda: p(next(r for r in GD().composition()[0] if r["group"] == g)["fshare"]))(g))
    reg("gd.male.all", "pct", "全部有主页的作者中主页性别为男的比例（按作者）", call("composition", 1, "m"))
    reg("gd.claim.prec", "pct", "相亲帖正文自报性别规则（本人女/女找男/找男朋友、标题“02年…女生”等）在填了性别的作者上与主页性别一致的比例", call("claims", "prec"))
    reg("gd.claim.cov.f", "pct", "相亲组女性作者的帖里，正文能读出自报性别的比例（规则覆盖率）", call("claims", "cov_f"))
    reg("gd.claim.cov.m", "pct", "相亲组男性作者的帖里，正文能读出自报性别的比例", call("claims", "cov_m"))
    reg("gd.claim.unset.cov", "pct", "相亲组未公开性别作者的帖里，正文能读出自报性别的比例", call("claims", "unset_cov"))
    reg("gd.claim.unset.f", "pct", "相亲组未公开性别作者的帖里，在能读出自报性别的帖中自报女性的比例", call("claims", "unset_f"))
    reg("gd.claim.set.f", "pct", "相亲组填了性别的作者的帖中女性作者的比例（按帖，对照 gd.claim.unset.f）", call("claims", "set_f"))

    # 主表规模
    reg("gd.n.tests", "n", "女 vs 男 主表检验数（BH 校正的家族大小）", lambda: dict(v=len(GD().tests())))
    reg("gd.n.sig", "n", "主表中 BH 校正后 q<0.05 的检验数", lambda: dict(v=int((GD().tests().q < .05).sum())))

    # 互动
    for y, zh in (("likes", "点赞"), ("comments", "评论"), ("collects", "收藏")):
        reg(f"gd.{y}.all", "x", f"女性作者帖的{zh}是男性作者帖的倍数（OLS log({zh}+1)，控制组别、粉丝、帖龄、视频、图片数，按作者聚类，e^β）",
            call("engagement", (y, "all"), f=e))
    for y, zh in (("likes", "点赞"), ("comments", "评论")):
        reg(f"gd.{y}.dating", "x", f"相亲组内：女性作者帖的{zh}是男性作者帖的倍数（同上，去掉组别）", call("engagement", (y, "dating"), f=e))
    reg("gd.likes.conflict", "x", "两性对立组内：女性作者帖的点赞是男性作者帖的倍数", call("engagement", ("likes", "conflict"), f=e))
    reg("gd.comments.conflict", "x", "两性对立组内：女性作者帖的评论是男性作者帖的倍数", call("engagement", ("comments", "conflict"), f=e))

    # 回话
    reg("gd.reply.or", "x", "首屏能看到作者回话的优势比，女 vs 男（logit，控制组别、评论数、粉丝、帖龄；只用首屏有他人评论的帖）", call("reply", "all", f=e))
    reg("gd.reply.f", "pct", "女性作者的帖首屏能看到作者回话的比例（分母=首屏有他人评论的帖）", call("reply", "f"))
    reg("gd.reply.m", "pct", "男性作者的帖首屏能看到作者回话的比例（同上）", call("reply", "m"))

    # 账号形状（按作者）
    reg("gd.acc.fans.f", "n", "女性作者粉丝数中位数（按作者）", lambda: dict(v=GD().account()["fans"][1]))
    reg("gd.acc.fans.m", "n", "男性作者粉丝数中位数（按作者）", lambda: dict(v=GD().account()["fans"][0]))
    reg("gd.acc.follows.f", "n", "女性作者关注数中位数（按作者）", lambda: dict(v=GD().account()["follows"][1]))
    reg("gd.acc.follows.m", "n", "男性作者关注数中位数（按作者）", lambda: dict(v=GD().account()["follows"][0]))
    reg("gd.acc.fans.x", "x", "粉丝数女/男倍数（OLS log(粉丝+1) ~ 女 + 组别，按作者，e^β）", call("account", "m_lf", f=e))
    reg("gd.acc.follows.x", "x", "关注数女/男倍数（同上）", call("account", "m_lfo", f=e))
    reg("gd.acc.age.x", "x", "账号注册天数女/男倍数（同上）", call("account", "m_lage_u", f=e))
    for k, zh in ((1, "f"), (0, "m"), ("u", "u")):
        lab = {"f": "女性", "m": "男性", "u": "未公开性别"}[zh]
        reg(f"gd.acc.s4hi.{zh}", "pct", f"{lab}作者在 4 项小号信号（不含“性别未设置”）中命中 ≥3 项的比例（按作者，全部组）", call("account", "s4hi", k))
        reg(f"gd.acc.s4hi.dating.{zh}", "pct", f"相亲组{lab}作者 4 项小号信号命中 ≥3 项的比例", call("account", "dating_s4hi", k))
        reg(f"gd.acc.fans50.{zh}", "pct", f"{lab}作者粉丝和关注都不到 50 的比例（按作者，全部组）", call("account", "sig_fans50", k))
    reg("gd.acc.s4hi.or", "x", "4 项小号信号 ≥3 项的优势比，女 vs 男（logit，控制组别，按作者）", call("account", "m_s4hi", f=e))
    reg("gd.acc.fans50.or", "x", "粉丝关注都 <50 的优势比，女 vs 男（同上）", call("account", "m_sig_fans50", f=e))
    reg("gd.acc.noreply.or", "x", "“有评论但作者没回”的优势比，女 vs 男（同上）", call("account", "m_sig_noreply", f=e))

    # 删帖
    for k, zh, lab in ((1, "f", "女性"), (0, "m", "男性"), (2, "u", "未公开性别")):
        reg(f"gd.del14.{zh}", "pct", f"{lab}作者的帖复查时帖龄 ≤14 天已不见的比例（分母=可判定的 alive+gone，复查覆盖约一半）", call("deletion", k))
    reg("gd.del14.or", "x", "≤14 天已不见的优势比，女 vs 男（logit，控制组别，按作者聚类）", call("deletion", "m", f=e))

    # 谈钱、抬身价、概括异性
    reg("gd.t3.or", "x", "写出具体金额（T3）的优势比，女 vs 男（logit，控制组别、正文长度，按作者聚类，全部组）", call("money", "t3", f=e))
    reg("gd.v6.or", "x", "谈钱词（V6）的优势比，女 vs 男（同上）", call("money", "v6", f=e))
    for k, zh in ((1, "f"), (0, "m")):
        lab = "女性" if k else "男性"
        reg(f"gd.v6.dating.{zh}", "pct", f"相亲组{lab}作者的帖命中谈钱词（V6）的比例", call("money", ("v6", "dating"), k))
        reg(f"gd.t3.dating.{zh}", "pct", f"相亲组{lab}作者的帖写出具体金额（T3）的比例", call("money", ("t3", "dating"), k))
        reg(f"gd.v6.conflict.{zh}", "pct", f"两性对立组{lab}作者的帖命中谈钱词（V6）的比例", call("money", ("v6", "conflict"), k))
        reg(f"gd.v5.{zh}", "pct", f"{lab}作者的帖用“男的都”“普信女”等概括整个异性群体（V5）的比例（全部组）", call("generalize", k))
    reg("gd.t3.dating.or", "x", "相亲组内：写出具体金额的优势比，女 vs 男（logit，控制正文长度）", call("dating_codes", "t3", f=e))
    reg("gd.v6.dating.or", "x", "相亲组内：谈钱词的优势比，女 vs 男（同上）", call("dating_codes", "v6", f=e))
    reg("gd.v5.or", "x", "概括整个异性群体（V5）的优势比，女 vs 男（logit，控制组别、正文长度）", call("generalize", "m", f=e))

    # 相亲门槛
    for s, zh in (("height", "身高"), ("looks", "外貌")):
        for k, z in ((1, "f"), (0, "m"), (2, "u")):
            lab = {1: "女性", 0: "男性", 2: "未公开性别"}[k]
            reg(f"gd.gate.{s}.{z}", "pct", f"相亲组{lab}作者的帖对另一半提出{zh}要求的比例（gatekeep G 编码）", call("thresholds", s, k))
        reg(f"gd.gate.{s}.or", "x", f"相亲组内：对另一半提{zh}要求的优势比，女 vs 男（logit，控制正文长度）", call("dating_codes", s, f=e))
    for k, z in ((1, "f"), (0, "m")):
        lab = "女性" if k else "男性"
        reg(f"gd.gate.income.{z}", "pct", f"相亲组{lab}作者的帖对另一半提出收入/房车/彩礼要求的比例", call("thresholds", "income", k))
    for k, z in ((1, "f"), (0, "m"), (2, "u")):
        lab = {1: "女性", 0: "男性", 2: "未公开性别"}[k]
        reg(f"gd.hcut.{z}", "n", f"相亲组{lab}作者写出的身高门槛数字中位数（厘米；G1 命中处及其后 15 字第一个 150–199 的数；n=写出数字的帖）",
            (lambda k: lambda: (lambda h: dict(v=h["med"], n=h["n"]))(GD().thresholds()[("hcut", k)]))(k))
    reg("gd.hcut.f.ge180", "pct", "相亲组女性作者写出的身高门槛中 ≥180 厘米的比例", call("thresholds", ("hcut", 1), "ge180"))
    reg("gd.hcut.f.ge175", "pct", "相亲组女性作者写出的身高门槛中 ≥175 厘米的比例", call("thresholds", ("hcut", 1), "ge175"))
    reg("gd.gate.height.claimf", "pct", "相亲组正文自报女性的帖（含未公开性别作者）对另一半提身高要求的比例", call("thresholds", "claimF_height"))
    reg("gd.gate.height.claimm", "pct", "相亲组正文自报男性的帖（含未公开性别作者）对另一半提身高要求的比例", call("thresholds", "claimM_height"))

    # 帖子形态
    for k, z in ((1, "f"), (0, "m")):
        reg(f"gd.video.{z}", "pct", f"{'女性' if k else '男性'}作者的帖是视频的比例（全部组）", call("form", "video_r", k))
    reg("gd.video.or", "x", "视频帖的优势比，女 vs 男（logit，控制组别，按作者聚类）", call("form", "video", f=e))
    reg("gd.body.x", "x", "正文长度女/男倍数（OLS log(字数+1) ~ 女 + 组别，按作者聚类，e^β）", call("form", "body", f=e))
    reg("gd.late.or", "x", "凌晨 0–5 点发帖的优势比，女 vs 男（logit，控制组别）", call("form", "late", f=e))

    # ---------------- 人话解读
    why("gd.", "性别是作者自己在主页填的，四成人不填；男作者每组只有一两百人。下面都是“填了女”和“填了男”的人之间的差别，不代表全体男女。")
    why("gd.fshare.", "这些话题的作者八成是女性，对照组（美食穿搭）也一样。这更像平台用户本身的构成，不是两性话题特别吸引女性。")
    why("gd.male.all", "男作者本来就少，所以男作者那一侧的数字区间都更宽。")
    why("gd.claim.prec", "在知道性别的人身上，这条规则一次没认错。相亲帖开头常写“02年女生找男朋友”，性别写得很直白。")
    why("gd.claim.cov.", "只有四分之一的帖能读出性别，但男女被读出的机会差不多，所以拿读出来的部分估比例不会明显偏向一方。")
    why("gd.claim.unset.f", "不填性别的相亲作者，正文里自报的九成是女性，比填了性别的人还高一些。合理解释：女性发相亲帖更在意隐私，开小号、不填性别，但正文还是要说清自己是谁才能找到人。这说明“性别未设置”在相亲帖里很可能是真人在自我保护，不只是引流号的特征。")
    why("gd.n.", "比了很多项，单看 p 值会有碰巧显著的。BH 校正后仍显著的才写进正文。")
    why("gd.likes.", "同样粉丝、同样帖龄，女作者的帖点赞更多。可能是读者大多是女性、更容易给同类经历点赞；也可能是女作者的帖图更多、写得更长。没有曝光数据，分不清是读者偏好还是推荐多给了曝光。")
    why("gd.likes.dating", "相亲组差得最多。女性相亲帖是被“挑”的一方：想找女朋友的男性读者会点赞、留言表示兴趣。")
    why("gd.comments.dating", "女性相亲帖的评论也多出七成。可能是想认识的人在评论区打招呼，男性发帖则少有人主动来问。我们没有逐条读这些评论，这只是一种解释。")
    why("gd.comments.all", "放到所有话题，评论的男女差别很小，区间几乎碰到 1。评论差别主要来自相亲帖。")
    why("gd.collects.all", "收藏几乎一样。收藏是“以后有用”，看的是内容有没有干货，和作者性别关系不大。")
    why("gd.likes.conflict", "在吵架类话题里女作者也多拿赞，读者多是女性，容易站在女作者的立场。")
    why("gd.comments.conflict", "对立帖评论男女一样多，争论的热度不看作者是谁。")
    why("gd.reply.", "女作者略多回评论，但校正后刚过线，相亲组内看不出差别。回不回评论更多看人和话题，不看性别。")
    why("gd.acc.", "女作者的账号更“老”：粉丝、关注更多，注册更早，旧帖更多。很多女性平时就在刷小红书、关注别人；男性更像为某件事临时来发一帖。所以男作者的号更常“看着像小号”，这是使用习惯，不是作假。")
    why("gd.acc.follows.", "关注数差得最多，接近两倍。关注别人是“用户”行为，不是“发帖人”行为，说明女作者更多是平台的日常使用者。")
    why("gd.acc.s4hi.u", "不填性别的人小号特征最多。不填性别本身就是“这个号不常打理”的一部分。")
    why("gd.acc.s4hi.dating.", "相亲组里三类人都比全样本更像小号，未公开性别的人最高。为相亲专门开号的人很多，男女都有。")
    why("gd.acc.noreply.or", "“作者没回”在男女之间没有差别，这一项不随性别变。")
    why("gd.del14.", "新帖两周内不见的比例男女一样。帖子消失和作者性别无关，更可能和内容、账号有关。复查只覆盖约一半笔记。")
    why("gd.t3.or", "全样本里男作者更常写出具体数字的钱，女作者谈钱词一样多但少写数字。")
    why("gd.v6.or", "谈钱的词男女用得一样多。“对立帖谈钱多”不是某一性别特有的。")
    why("gd.v6.dating.", "相亲帖里男作者谈钱是女作者的两倍。抽读发现男作者多在写自己的收入、存款、房车，是在“亮条件”：男方在婚恋市场上常被看经济条件，所以先摆出来。")
    why("gd.t3.dating.", "男作者写出具体金额的比例约是女作者的三倍，多是“年薪 20w”这种自我介绍，不是向对方要钱。")
    why("gd.v6.conflict.", "在两性对立话题里，男女作者谈钱的比例差不多，都在一半左右，钱是这个话题本身的核心。")
    why("gd.v5.", "用“男的都”“女的都”概括整个异性的帖极少，男女都不到 1%。区间跨过 1，不能说哪一方更爱概括。")
    why("gd.gate.height.", "相亲帖里，女作者卡身高的比例约是男作者的四倍。社会上普遍期待“男高女低”，女性写明身高要求是在提前筛人，省掉见面才发现不合适的时间。")
    why("gd.gate.height.u", "未公开性别的作者卡身高的比例和女作者几乎一样，和“他们多半是女性”的判断一致。")
    why("gd.gate.looks.", "女作者也更常写外貌要求，但多是“五官端正”“微卡颜”这种弱要求。")
    why("gd.gate.income.", "直接要求对方收入、房车的帖很少，女作者只有约 3%，男作者一篇都没有。“相亲帖里女方都在要钱”在这份数据里不成立。")
    why("gd.hcut.f", "女作者写出的身高门槛多数是 175，四分之三在 175 及以上。175 像一条大家默认的整数线，写起来顺手，也足够筛掉一部分人。")
    why("gd.hcut.f.ge180", "要求 180 以上的约四分之一，多数人没有卡得那么高。")
    why("gd.hcut.m", "男作者写身高数字的只有个位数，多是 160 左右，要求的是“不要太矮”，样本太少不做比较。")
    why("gd.gate.height.claimf", "把正文自报为女性的帖都算上，卡身高比例更高。会在正文写明“我是女生找男朋友”的帖，往往就是条件写得很全的征友帖。")
    why("gd.video.", "男作者发视频的比例约是女作者的两倍。女作者更多是图文：多放几张图，写更长的字。")
    why("gd.body.x", "女作者正文长约两成。图文帖里讲经历、列条件要用字。")
    why("gd.late.or", "深夜发帖男女没有差别。")
