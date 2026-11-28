# v8 reply: C1 how authors of personal dating posts answer applicants in the first-screen comments ("v8.rp.*"), and
# C2 whether applicants meet the poster's written requirements ("v8.ap.*"). Rules and model tone labels live in
# analysis/reply_v8.py. Suffix f = female-author posts (applicants mostly men), m = male-author posts (applicants mostly women).
# Comments cluster within posts: differences carry a post-cluster bootstrap interval; single rates carry Wilson intervals.
def register(reg, H, why):
    import os
    from functools import cache
    root = os.environ.get("XHS_ROOT", ".")
    if not (os.path.exists(f"{root}/data/gap_v1.jsonl") and os.path.exists(f"{root}/data/labels_v3_comments.jsonl")): return
    import numpy as np
    import topics_v3 as K3
    import topics_v4 as K
    import reply_v8 as RP
    P = H["P"]
    nan = float("nan")
    H["FAM_EXTRA"].append(("v8.rp.", "20 v8：作者怎么回应征者"))
    H["FAM_EXTRA"].append(("v8.ap.", "21 v8：应征者达不达标"))
    GZ = {"f": "女作者", "m": "男作者"}
    GG = {"f": "女", "m": "男"}
    AP = {"f": "女作者帖下的应征者（多为男性）", "m": "男作者帖下的应征者（多为女性）"}
    B, SEED = 2000, 20261128

    @cache
    def init():
        K3.init(H)
        RP.set_table(K.table())
        return True

    def posts(g): init(); return [p for p in RP.posts().values() if p["gender"] == GG[g]]
    def pitch(g): init(); return RP.pitches(GG[g])
    def seen(xs): return [c for c in xs if c["state"] != "看不全"]
    def rr(xs): xs = seen(xs); return P(sum(c["state"] == "回了" for c in xs), len(xs))

    def boot_diff(a, b, f):
        """f(b) − f(a), comments resampled by post (cluster bootstrap)."""
        if not a or not b: return dict(v=nan, n=len(a) + len(b))
        rng = np.random.default_rng(SEED)

        def by(xs):
            d = {}
            for x in xs: d.setdefault(x["nid"], []).append(x)
            return list(d.values())
        ca, cb = by(a), by(b)
        pt = f(b) - f(a)
        bs = []
        for _ in range(B):
            ra = [x for i in rng.integers(0, len(ca), len(ca)) for x in ca[i]]
            rb = [x for i in rng.integers(0, len(cb), len(cb)) for x in cb[i]]
            bs.append(f(rb) - f(ra))
        bs = np.array([v for v in bs if not np.isnan(v)])
        return dict(v=pt, n=len(a) + len(b), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))

    def bypost(xs, f, key=lambda x: x["nid"]):
        d = {}
        for x in xs: d.setdefault(key(x), []).append(x)
        return {k: f(v) for k, v in d.items()}

    def rate_f(xs):
        xs = seen(xs)
        return sum(c["state"] == "回了" for c in xs) / len(xs) if xs else nan

    GRP = {"cond": "写了自身条件", "greet": "只发短句或招呼", "other": "其他（写了话但没写条件）"}
    GRPV = {"cond": "写了自身条件", "greet": "只打招呼", "other": "其他"}

    # ------------------------------------------------------------ C1 population and reply rates
    for g in ("f", "m"):
        reg(f"v8.rp.posts.{g}", "n", f"{GZ[g]}的本人或代他人征婚帖篇数（切题相亲、门槛组和纯感情组征婚外溢，gap_v1 范围=本人择偶或代他人征婚）", (lambda g=g: lambda: dict(v=len(posts(g))))())
        reg(f"v8.rp.gate.{g}", "pct", f"{GZ[g]}征婚帖里，正文给应征者立规矩的比例（规则：只发你好不回、带照片、自我介绍、不符合不回等）",
            (lambda g=g: lambda: P(sum(p["gate"] for p in posts(g)), len(posts(g))))())
        reg(f"v8.rp.pitch.n.{g}", "n", f"{GZ[g]}征婚帖首屏的应征一级评论条数（v3 评论标签=应征楼主，去掉自报与作者同性别的）", (lambda g=g: lambda: dict(v=len(pitch(g))))())
        reg(f"v8.rp.seen.{g}", "pct", f"{GZ[g]}帖的应征评论里，能看清作者回没回的比例（没有楼中楼，或只有一条楼中楼，或露出的那条是作者的）",
            (lambda g=g: lambda: P(len(seen(pitch(g))), len(pitch(g))))())
        reg(f"v8.rp.rr.{g}", "pct", f"{GZ[g]}回了应征评论的比例（分母=能看清的应征评论；回了=露出的那条楼中楼是作者的）", (lambda g=g: lambda: rr(pitch(g)))())
        reg(f"v8.rp.anypost.{g}", "pct", f"{GZ[g]}征婚帖里，至少回了一条应征评论的帖的比例（分母=有能看清的应征评论的帖）",
            (lambda g=g: lambda: (lambda d: P(sum(d.values()), len(d)))(bypost(seen(pitch(g)), lambda cs: any(c["state"] == "回了" for c in cs))))())
        for k, zn in GRP.items():
            reg(f"v8.rp.grp.{k}.{g}", "pct", f"{GZ[g]}帖的应征评论里“{zn}”的比例（规则分组）",
                (lambda g=g, k=k: lambda: P(sum(c["group"] == GRPV[k] for c in pitch(g)), len(pitch(g))))())
            reg(f"v8.rp.rr.{k}.{g}", "pct", f"{GZ[g]}回了“{zn}”应征评论的比例（分母=这一组里能看清的）",
                (lambda g=g, k=k: lambda: rr([c for c in pitch(g) if c["group"] == GRPV[k]]))())
            for gate, gz in ((True, "gate"), (False, "nogate")):
                if k == "other": continue
                reg(f"v8.rp.rr.{k}.{gz}.{g}", "pct", f"{GZ[g]}{'正文立了规矩' if gate else '正文没立规矩'}的帖，回了“{zn}”应征评论的比例",
                    (lambda g=g, k=k, gate=gate: lambda: rr([c for c in pitch(g) if c["group"] == GRPV[k] and c["gate"] == gate]))())
        reg(f"v8.rp.rr.dcg.{g}", "pp", f"{GZ[g]}：回复率 写了自身条件 − 只发短句或招呼（按帖重抽 2000 次的区间）",
            (lambda g=g: lambda: boot_diff([c for c in pitch(g) if c["group"] == "只打招呼"], [c for c in pitch(g) if c["group"] == "写了自身条件"], rate_f))())
    reg("v8.rp.rr.d", "pp", "应征评论回复率 男作者 − 女作者（按帖重抽 2000 次的区间）", lambda: boot_diff(pitch("f"), pitch("m"), rate_f))

    # ------------------------------------------------------------ C1 tone of the author's replies (model)
    TK = {"warm": "热情友好", "normal": "正常回应", "cold": "冷淡敷衍", "refuse": "客气拒绝", "rude": "不客气", "ad": "引流或广告", "na": "看不出"}
    DK = {"photo": "要对方发照片", "intro": "要对方自我介绍或报条件", "dm": "叫对方私信"}

    def replies(g, to):
        init()
        tn = RP.tone()
        xs = [c for c in RP.tops() if c["gender"] == GG[g] and c["state"] == "回了"]
        if to == "p": ids = {c["cid"] for c in pitch(g)}; xs = [c for c in xs if c["cid"] in ids]
        elif to == "o": xs = [c for c in xs if c["act"] not in ("应征楼主", "借楼广播自荐")]
        return [(c, tn[c["reply_id"]]) for c in xs if c["reply_id"] in tn]

    TO = {"p": "回应征评论", "o": "回应征和借楼自荐以外的评论"}
    for g in ("f", "m"):
        for to, tz in TO.items():
            reg(f"v8.rp.tone.n.{to}.{g}", "n", f"{GZ[g]}{tz}的回复里，有模型语气标签的条数", (lambda g=g, to=to: lambda: dict(v=len(replies(g, to))))())
            for k, zn in TK.items():
                reg(f"v8.rp.tone.{k}.{to}.{g}", "pct", f"{GZ[g]}{tz}的回复里，模型判语气为“{zn}”的比例（模型判断，未经人工核对）",
                    (lambda g=g, to=to, zn=zn: lambda: (lambda xs: P(sum(l["tone"] == zn for _, l in xs), len(xs)))(replies(g, to)))())
            for k, zn in DK.items():
                reg(f"v8.rp.dem.{k}.{to}.{g}", "pct", f"{GZ[g]}{tz}的回复里，模型判“{zn}”的比例（模型判断，未经人工核对）",
                    (lambda g=g, to=to, zn=zn: lambda: (lambda xs: P(sum(l["demand"] == zn for _, l in xs), len(xs)))(replies(g, to)))())
            reg(f"v8.rp.blunt.{to}.{g}", "pct", f"{GZ[g]}{tz}的回复里，命中直白拒绝或呛人词表的比例（规则：不符合、不考虑、别来、看清楚、普信、照照镜子等）",
                (lambda g=g, to=to: lambda: (lambda xs: P(sum(bool(RP.BLUNT.search(RP.norm(c["reply"]))) for c, _ in xs), len(xs)))(replies(g, to)))())
        for k in ("cond", "greet"):
            for tk in ("rude", "warm", "normal"):
                reg(f"v8.rp.tone.{tk}.p.{k}.{g}", "pct", f"{GZ[g]}回“{GRP[k]}”应征评论的回复里，模型判“{TK[tk]}”的比例（模型判断，未经人工核对）",
                    (lambda g=g, k=k, tk=tk: lambda: (lambda xs: P(sum(l["tone"] == TK[tk] for _, l in xs), len(xs)))([(c, l) for c, l in replies(g, "p") if c["group"] == GRPV[k]]))())
        for gate, gz in ((True, "gate"), (False, "nogate")):
            reg(f"v8.rp.tone.rude.p.{gz}.{g}", "pct", f"{GZ[g]}{'正文立了规矩' if gate else '正文没立规矩'}的帖，回应征评论被模型判“不客气”的比例（模型判断，未经人工核对）",
                (lambda g=g, gate=gate: lambda: (lambda xs: P(sum(l["tone"] == "不客气" for _, l in xs), len(xs)))([(c, l) for c, l in replies(g, "p") if c["gate"] == gate]))())
    reg("v8.rp.tone.qok", "pct", "模型给的语气引文在作者回复原文（去标识后）里一字不差出现的比例（全部有标签的回复）",
        lambda: (init() and (lambda d: P(sum(l["quote_ok"] for l in d.values()), len(d)))(RP.tone())))
    reg("v8.rp.tone.calls", "n", "语气标签的模型调用次数（Haiku，每条作者回复一次）",
        lambda: dict(v=len(RP.L.rows(RP.TONE_PATH)) if os.path.exists(RP.TONE_PATH) else 0))
    reg("v8.rp.tone.usd", "x", "语气标签的模型花费（美元，按实时调用价格）",
        lambda: dict(v=RP.cost(RP.L.rows(RP.TONE_PATH)) if os.path.exists(RP.TONE_PATH) else 0.0))

    # ------------------------------------------------------------ C2 applicants' own conditions vs the post's requirements
    def aps(g, act=None):
        init()
        xs = RP.opposite(GG[g])
        return [a for a in xs if act is None or a["act"] == act]

    FK = {"height": "身高", "age": "出生年或年龄", "edu": "学历", "place": "所在城市或区县", "weight": "体重", "job": "职业或收入", "asset": "房或车"}
    for g in ("f", "m"):
        reg(f"v8.ap.n.{g}", "n", f"{AP[g]}条数：应征楼主或借楼广播自荐的评论（一级和楼中楼），去掉自报与作者同性别的", (lambda g=g: lambda: dict(v=len(aps(g))))())
        reg(f"v8.ap.same.{g}", "pct", f"{GZ[g]}帖下应征或借楼自荐评论里，自报与作者同性别的比例（已剔除）",
            (lambda g=g: lambda: (init() and (lambda xs: P(sum(a["sg"] == GG[g] for a in xs), len(xs)))([a for a in RP.applicants() if a["gender"] == GG[g]])))())
        reg(f"v8.ap.sg.{g}", "pct", f"{AP[g]}里自己写明是异性（相对作者）的比例；其余没写性别，按异性算",
            (lambda g=g: lambda: P(sum(a["sg"] == RP.OPP[GG[g]] for a in aps(g)), len(aps(g))))())
        reg(f"v8.ap.pitch.{g}", "pct", f"{AP[g]}里冲着作者来的（应征楼主）的比例，其余是借楼广播自荐", (lambda g=g: lambda: P(sum(a["act"] == "应征楼主" for a in aps(g)), len(aps(g))))())
        reg(f"v8.ap.w.any.{g}", "pct", f"{AP[g]}里至少写了一项自身条件的比例（规则抽取）", (lambda g=g: lambda: P(sum(bool(a["facts"]) for a in aps(g)), len(aps(g))))())
        for k, zn in FK.items():
            reg(f"v8.ap.w.{k}.{g}", "pct", f"{AP[g]}里写了{zn}的比例（规则抽取）", (lambda g=g, k=k: lambda: P(sum(k in a["facts"] for a in aps(g)), len(aps(g))))())
        reg(f"v8.ap.h.med.{g}", "n", f"{AP[g]}自报身高的中位数（厘米）",
            (lambda g=g: lambda: (lambda v: dict(v=float(np.median(v)) if v else nan, n=len(v)))([a["facts"]["height"] for a in aps(g) if "height" in a["facts"]]))())
        reg(f"v8.ap.age.med.{g}", "n", f"{AP[g]}自报年龄的中位数（岁，出生年按帖子发布年份折算）",
            (lambda g=g: lambda: (lambda v: dict(v=float(np.median(v)) if v else nan, n=len(v)))([a["facts"]["age"] for a in aps(g) if "age" in a["facts"]]))())
        for k, zn in (("height", "身高下限"), ("age", "年龄范围"), ("edu", "学历下限"), ("city", "同城或指定城市")):
            reg(f"v8.ap.want.{k}.{g}", "pct", f"{GZ[g]}征婚帖里写了{zn}的比例（gap_v1 抽取、引文核对后）",
                (lambda g=g, k=k: lambda: P(sum(k in p["wantx"] for p in posts(g)), len(posts(g))))())

    CORE = ("height", "age", "edu")

    def ok_all(xs, keys=CORE):
        m = [(a, {k: v for k, v in RP.meets(a).items() if k in keys}) for a in xs]
        m = [(a, d) for a, d in m if d]
        return m

    def all_rate(xs, keys=CORE):
        m = ok_all(xs, keys)
        return sum(all(d.values()) for _, d in m) / len(m) if m else nan

    for g in ("f", "m"):
        reg(f"v8.ap.cmp.{g}", "pct", f"{AP[g]}里能和帖子要求比的比例（帖子写了身高、年龄或学历要求，应征者也写了同一项）",
            (lambda g=g: lambda: P(len(ok_all(aps(g))), len(aps(g))))())
        reg(f"v8.ap.meet.{g}", "pct", f"{AP[g]}里，身高、年龄、学历凡是能比的项都达到帖子要求的比例（分母=至少有一项能比）",
            (lambda g=g: lambda: (lambda m: P(sum(all(d.values()) for _, d in m), len(m)))(ok_all(aps(g))))())
        reg(f"v8.ap.meet.pitch.{g}", "pct", f"同上，只算冲着作者来的应征楼主评论",
            (lambda g=g: lambda: (lambda m: P(sum(all(d.values()) for _, d in m), len(m)))(ok_all(aps(g, "应征楼主"))))())
        reg(f"v8.ap.meet.city.{g}", "pct", f"{AP[g]}里，帖子要求同城或指定城市时，评论 IP 属地与帖子 IP 属地相同的比例（省级，近似）",
            (lambda g=g: lambda: (lambda m: P(sum(d["city"] for _, d in m), len(m)))(ok_all(aps(g), ("city",))))())
        reg(f"v8.ap.meet.pm.{g}", "pct", f"{AP[g]}的达标比例先按帖平均（每篇帖权重一样）：身高、年龄、学历能比的项都达标",
            (lambda g=g: lambda: (lambda d: dict(v=float(np.mean(list(d.values()))) if d else nan, n=len(d)))(
                bypost(ok_all(aps(g)), lambda m: np.mean([all(dd.values()) for _, dd in m]), key=lambda x: x[0]["nid"])))())
        for k, zn in (("height", "身高达到帖子写的下限"), ("age", "年龄落在帖子要求的范围里"), ("edu", "学历达到帖子写的下限")):
            reg(f"v8.ap.meet.{k}.{g}", "pct", f"{AP[g]}里{zn}的比例（分母=帖子有这项要求、应征者也写了这项）",
                (lambda g=g, k=k: lambda: (lambda m: P(sum(d[k] for _, d in m), len(m)))(ok_all(aps(g), (k,))))())
    reg("v8.ap.meet.d", "pp", "身高、年龄、学历能比的项都达标的比例：男作者帖下应征者 − 女作者帖下应征者（按帖重抽 2000 次的区间）",
        lambda: boot_diff([a for a, _ in ok_all(aps("f"))], [a for a, _ in ok_all(aps("m"))], all_rate))

    why("v8.rp.", "作者回不回、怎么回应征的人：征婚帖的评论区像一个收件箱。来的人多、作者只回其中一小部分，回的多半是能接上话的那几条。")
    why("v8.ap.", "应征者自己达不达标：拿应征者在评论里自报的身高、年龄、学历，对照这篇帖写下的要求。来的人里有多少本身就不在作者写的范围里。")
