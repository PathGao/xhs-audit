# What kind of post and account gets more engagement in these topics, by author gender. Ids are "v7.gr.".
# Sample = reward.py's: topics_v4.table() on-topic notes with author gender 女/男 and known age, joined to cm_notes() and
# topics_v3.table(). Estimator = heat.py / reward.py: OLS log(y+1), author-clustered SE, e^beta, fitted separately for
# female and male authors (authors have one gender, so the two fits are independent and the male/female ratio uses
# se = sqrt(se_f^2 + se_m^2)). Post features control log fans + log age + video + C(group); account features are read on
# notes <=14 days old (as heat.py), with and without the fans control. Correlation only: engagement mixes feed
# distribution and reader preference, and the sample comes from keyword search, not the recommendation feed.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/labels_v4_notes.jsonl") or not os.path.exists(f"{root}/data/labels_v3_notes.jsonl"): return
    import re
    import numpy as np, pandas as pd, statsmodels.formula.api as smf
    import topics_v3 as K3
    import topics_v4 as K
    from functools import cache
    P, shell, ts = H["P"], H["shell"], H["analyze"].ts
    K3.init(H)
    H["FAM_EXTRA"].append(("v7.gr.", "18 v7：什么样的号和帖容易起量"))

    # Self-introduction fields: rule regexes over title + body, one point per field family present.
    FIELDS = {
        "age": r"\d{2}\s*[年岁后]|\d{2}(?:年生|届)",
        "height": r"(?<!\d)1[4-9]\d(?!\d)\s*(?:cm|CM|Cm|厘米|/)|身高",
        "weight": r"(?<!\d)\d{2,3}(?!\d)\s*(?:kg|KG|Kg|斤|公斤)|体重",
        "edu": r"本科|硕士|博士|研究生|大专|985|211|学历|毕业|在读|海归|留学",
        "job": r"工作|职业|体制内|国企|央企|公务员|编制|老师|教师|医生|护士|程序员|工程师|自由职业|上班|创业",
        "place": r"坐标|base|Base|BASE|定居|老家|籍贯|户口|本地人|" + H["analyze"].CITIES,
        "money": r"年薪|月薪|收入|存款|工资|有房|有车|房车",
        "char": r"(?<![A-Za-z])[EI][NS][TF][JP](?![A-Za-z])|性格|星座|爱好|兴趣",
        "look": r"颜值|长相|外貌|身材",
        "marital": r"未婚|离异|单身|未育|婚史",
    }
    FRX = {k: re.compile(v) for k, v in FIELDS.items()}
    QRX = re.compile(r"[?？]|吗|呢|怎么|如何|为什么|为啥|是不是|有没有|该不该|能不能|要不要|值不值|哪个")
    PURPOSE = {"找对象": "seek", "找朋友或搭子": "seek", "求助": "help", "吐槽": "vent", "晒": "show", "求评判般配": "judge",
               "教方法": "teach", "科普或讨论": "talk", "引流或广告": "ad", "中介代发": "ad"}
    OTHER_SEX = {"女": 0, "男": 1}

    @cache
    def data():
        T, T3 = K.table(), K3.table()
        ns, _ = H["cm_notes"]()
        pr, cc = H["profiles_last"](), K3.comments()
        out = []
        for n in ns:
            x = T.get(n["nid"])
            if x is None or not x["on4"] or x["gender"] not in OTHER_SEX or not n["age_d"]: continue
            b, f, raw = T3.get(n["nid"], {}), n["feat"], n["raw"]["note"]
            title, desc = raw.get("title") or "", raw.get("desc") or ""
            text = title + "\n" + desc
            sg = shell.signals(f, pr.get(n["uid"]))
            pts = sorted(ts(p["id"]) for p in (pr.get(n["uid"]) or {}).get("notes") or [] if p.get("id") and p["id"] != n["nid"])
            me = ts(n["nid"])
            prior30 = sum(me - 30 * 86400 <= t < me for t in pts)
            cs = cc.get(n["nid"], [])
            hr = int((n["t"] + 8 * 3600) // 3600 % 24) if n["t"] else None  # Beijing time
            ot = shell.other_topic_share(f, pr.get(n["uid"]))
            d9 = x["dims"]["d9_conflict"]
            row = dict(
                ly=np.log1p(n["likes"]), lc=np.log1p(f["collects"] or 0), lm=np.log1p(n["ncom"]),
                lf=np.log1p(f["fans"] or 0), la=np.log(n["age_d"]), age=n["age_d"], video=int(bool(f["video"])),
                group=x["group"], sub=x["sub"], male=OTHER_SEX[x["gender"]], uid=n["uid"], tier=x["tier"],
                purpose=PURPOSE.get(b.get("purpose"), "other"),
                tlen=len(title) / 10, tq=int(bool(QRX.search(title))), tnum=int(bool(re.search(r"\d", title))),
                tfld=sum(bool(r.search(title)) for r in FRX.values()), bfld=sum(bool(r.search(text)) for r in FRX.values()),
                blen=len(desc) / 100, nreq=len(b.get("req_items") or []),
                showp=int(bool(b.get("show_partner")) or b.get("purpose") == "求评判般配"), gap=int(bool(b.get("gap_story"))),
                d9hi=int(d9 is not None and d9 >= 2), ncl=len(cs), fight=int(any(c["act"] == "男女对骂" for c in cs)),
                hour=None if hr is None else ("night" if hr < 7 else "morning" if hr < 12 else "afternoon" if hr < 18 else "evening"),
                shell=n["shell"], b45=int(n["shell"] is not None and n["shell"] >= 4),
                old=None if sg is None else int(not sg[1]),
                focus=None if sg is None else ("only" if ot is None else "focus" if ot >= .8 else "mixed"),
                freq=None if sg is None else ("f0" if prior30 == 0 else "f13" if prior30 <= 3 else "f4"),
                new=None if not f.get("uid_age_d") else int(f["uid_age_d"] < 180),
                purposeseek=int(b.get("purpose") in ("找对象", "找朋友或搭子")),
            )
            out.append(row)
        d = pd.DataFrame(out)
        for col, lv in (("purpose", ["seek", "help", "vent", "show", "judge", "teach", "ad", "other"]),
                        ("group", ["dating", "conflict", "threshold", "buddy", "wealth"]),
                        ("hour", ["night", "morning", "evening"]), ("focus", ["only", "focus"]), ("freq", ["f13", "f4"])):
            for v in lv: d[f"{col}_{v}"] = (d[col] == v).astype(int)
        for g in ("dating", "conflict", "threshold", "buddy", "relation", "wealth"):
            for s in d[d.group == g]["sub"].unique():
                if s != "off": d[f"sub_{g}_{s}"] = ((d.group == g) & (d["sub"] == s)).astype(int)
        return d

    SUBSET = {
        "": lambda d: d,
        ".noag": lambda d: d[d.tier != "强"],
        ".seek": lambda d: d[d.purposeseek == 1],
        ".hasc": lambda d: d[d.ncl >= 1],
        ".hour": lambda d: d[d.hour.notna()],
        ".d14": lambda d: d[(d.age <= 14) & d.old.notna()],
        ".d14b": lambda d: d[(d.age <= 14) & d.shell.notna() & ((d.shell >= 4) | (d.shell <= 1))],
        ".d14n": lambda d: d[(d.age <= 14) & d.new.notna()],
        ".d14all": lambda d: d[d.age <= 14],
    }
    for g in ("dating", "conflict", "threshold", "buddy", "relation", "wealth"):
        SUBSET[f".g{g}"] = (lambda g: lambda d: d[(d.group == g) & (d["sub"] != "off")])(g)
    CTRL = "lf + la + video + C(group)"
    SEXV = {"f": 0, "m": 1}

    @cache
    def fit(y, rhs, sub, sex):
        d = SUBSET[sub](data())
        d = d[d.male == SEXV[sex]]
        terms = [t for t in rhs.split(" + ") if t not in d.columns or d[t].nunique() > 1]  # drop dummies empty for this sex
        return smf.ols(f"{y} ~ {' + '.join(terms)}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["uid"])[0]})

    def one(y, rhs, sub, sex, var, scale):
        r = fit(y, rhs, sub, sex)
        if var not in r.params.index: return float("nan"), float("nan"), int(r.nobs)
        return float(r.params[var]) * scale, float(r.bse[var]) * scale, int(r.nobs)

    def eff(y, rhs, var, sex, sub="", scale=1.0):
        """e^(scale*beta) of var for female (f) or male (m) authors, or male/female ratio (int)."""
        def go():
            if sex == "int":
                (bf, sf, nf), (bm, sm, nm) = one(y, rhs, sub, "f", var, scale), one(y, rhs, sub, "m", var, scale)
                b, se, n = bm - bf, (sf ** 2 + sm ** 2) ** .5, nf + nm
            else:
                b, se, n = one(y, rhs, sub, sex, var, scale)
            from scipy.stats import norm
            return dict(v=float(np.exp(b)), lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)), p=float(2 * norm.sf(abs(b / se))), n=n)
        return go

    def pooled_male(y, sub=""):
        def go():
            d = SUBSET[sub](data())
            r = smf.ols(f"{y} ~ male + {CTRL}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["uid"])[0]})
            b, (lo, hi) = r.params["male"], r.conf_int().loc["male"]
            return dict(v=float(np.exp(b)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(r.pvalues["male"]), n=int(r.nobs))
        return go

    def cnt(sub, cond, sex):
        def go():
            d = SUBSET[sub](data())
            d = d[d.male == SEXV[sex]]
            return P(int(cond(d).sum()), len(d))
        return go

    SEX = {"f": "女作者", "m": "男作者", "int": "男作者倍数 ÷ 女作者倍数"}
    Y = {"ly": ("likes", "点赞"), "lc": ("collects", "收藏"), "lm": ("comments", "评论数")}
    ALLSEX = ("f", "m", "int")
    MDESC = "OLS log(y+1)，男女作者分开拟合，按作者聚类，e^β"

    def family(fid, label, rhs, var, sub="", scale=1.0, ctrl=CTRL, ys=("ly", "lc", "lm"), cond=None, cdesc=None):
        full = f"{rhs} + {ctrl}" if ctrl else rhs
        for y in ys:
            yk, yz = Y[y]
            for sx in ALLSEX:
                reg(f"v7.gr.{fid}.{yk}.{sx}", "x", f"{SEX[sx]}：{label}，{yz}倍数（{MDESC}；控制 {ctrl or '无'}；样本 {sub or '全部'}）",
                    eff(y, full, var, sx, sub, scale))
        if cond is not None:
            for sx in ("f", "m"):
                reg(f"v7.gr.{fid}.cnt.{sx}", "pct", f"{SEX[sx]}：{cdesc}的帖占比（分母：该性别在本模型样本里的帖）", cnt(sub, cond, sx))

    # ---- sample
    for sub, sd in (("", "全部"), (".d14", "发帖 ≤14 天且有主页数据"), (".seek", "找对象或找搭子的帖"), (".noag", "剔除引流嫌疑强"), (".hasc", "有已打标签首屏评论")):
        k = sub.lstrip(".") or "all"
        for sx in ("f", "m"):
            reg(f"v7.gr.n.{k}.{sx}", "n", f"起量回归样本（{sd}）里{SEX[sx]}的帖数", (lambda sub=sub, sx=sx: lambda: dict(v=int((SUBSET[sub](data()).male == SEXV[sx]).sum())))())
    reg("v7.gr.n.all", "n", "起量回归样本：切题、作者性别能判断、帖龄已知的帖数", lambda: dict(v=len(data())))
    for sx in ("f", "m"):
        for q, qd in ((.5, "中位数"), (.9, "90 分位")):
            reg(f"v7.gr.likes.q{int(q * 100)}.{sx}", "n", f"{SEX[sx]}帖点赞的{qd}（起量回归样本）",
                (lambda sx=sx, q=q: lambda: dict(v=int(round(float(np.expm1(data()[data().male == SEXV[sx]].ly.quantile(q)))))))())
        reg(f"v7.gr.fans.q50.{sx}", "n", f"{SEX[sx]}帖作者粉丝数中位数（起量回归样本，按帖）",
            (lambda sx=sx: lambda: dict(v=int(round(float(np.expm1(data()[data().male == SEXV[sx]].lf.median()))))))())

    # ---- author gender (pooled)
    for y, (yk, yz) in Y.items():
        reg(f"v7.gr.male.{yk}", "x", f"男作者的帖{yz}是女作者的倍数（OLS log({yz}+1)，男女合在一起，控制 log 粉丝、log 帖龄、视频、大类，按作者聚类，e^β）", pooled_male(y))
        reg(f"v7.gr.male.{yk}.d14", "x", f"同上，只看发帖 ≤14 天的帖", pooled_male(y, ".d14all"))

    # ---- post features (all notes, standard controls)
    family("fans2", "粉丝数翻一倍", "lf", "lf", scale=np.log(2), ctrl="la + video + C(group)")
    family("video", "视频帖（对图文帖）", "video", "video", ctrl="lf + la + C(group)", cond=lambda d: d.video == 1, cdesc="视频")
    family("tlen", "标题每多 10 个字", "tlen", "tlen")
    family("tq", "标题是问句（对非问句）", "tq", "tq", cond=lambda d: d.tq == 1, cdesc="标题是问句")
    family("tnum", "标题里有数字", "tnum", "tnum", cond=lambda d: d.tnum == 1, cdesc="标题有数字")
    family("tfld", "标题里每多一项自我介绍字段", "tfld", "tfld")
    family("bfld", "帖里每多写一项自我介绍字段", "bfld", "bfld")
    family("blen", "正文每多 100 字", "blen", "blen")
    family("showp", "晒对象或求评价般配（对其他帖）", "showp", "showp", cond=lambda d: d.showp == 1, cdesc="晒对象或求评价")
    family("gap", "强调双方条件差距", "gap", "gap", cond=lambda d: d.gap == 1, cdesc="强调双方差距")
    family("d9", "群体对立框架 ≥2（把个人的事说成男女两群对立，对其余帖）", "d9hi", "d9hi", cond=lambda d: d.d9hi == 1, cdesc="群体对立框架 ≥2")
    family("fight", "首屏评论里至少一条男女对骂（对没有的帖）", "fight", "fight", sub=".hasc", cond=lambda d: d.fight == 1, cdesc="首屏有男女对骂")
    # seek posts only: self-description and partner requirements
    family("seek.bfld", "找对象或找搭子的帖里，每多写一项自我介绍字段", "bfld", "bfld", sub=".seek")
    family("seek.nreq", "找对象或找搭子的帖里，每多卡一项对方条件（模型判）", "nreq", "nreq", sub=".seek")
    for sx in ("f", "m"):
        for k in ("bfld", "nreq"):
            reg(f"v7.gr.seek.{k}.mean.{sx}", "x", f"{SEX[sx]}找对象或找搭子的帖：{'自我介绍字段' if k == 'bfld' else '卡对方条件'}平均项数",
                (lambda sx=sx, k=k: lambda: dict(v=float(SUBSET[".seek"](data()).query(f"male == {SEXV[sx]}")[k].mean())))())
        reg(f"v7.gr.bfld.mean.{sx}", "x", f"{SEX[sx]}全部帖：自我介绍字段平均项数", (lambda sx=sx: lambda: dict(v=float(data().query(f"male == {SEXV[sx]}").bfld.mean())))())
    # categorical: purpose (ref 科普或讨论), group (ref 纯感情), hour (ref 12–17 点)
    PUR = {"seek": "找对象或找搭子", "help": "求助", "vent": "吐槽", "show": "晒", "judge": "求评判般配", "teach": "教方法", "ad": "引流广告或代发", "other": "其他"}
    rhs = " + ".join(f"purpose_{k}" for k in PUR)
    for k, z in PUR.items():
        family(f"pur.{k}", f"发帖目的“{z}”（对“科普或讨论”，模型判）", rhs, f"purpose_{k}", cond=(lambda k: lambda d: d.purpose == k)(k), cdesc=f"目的“{z}”")
    GRP = {"dating": "相亲", "conflict": "两性对立", "threshold": "门槛", "buddy": "搭子", "wealth": "炫富"}
    rhs = " + ".join(f"group_{k}" for k in GRP)
    for k, z in GRP.items():
        family(f"grp.{k}", f"关键词大类“{z}”（对“纯感情”）", rhs, f"group_{k}", ctrl="lf + la + video", cond=(lambda k: lambda d: d.group == k)(k), cdesc=f"大类“{z}”")
    HR = {"night": "0–6 点", "morning": "7–11 点", "evening": "18–23 点"}
    rhs = " + ".join(f"hour_{k}" for k in HR)
    for k, z in HR.items():
        family(f"hour.{k}", f"北京时间 {z} 发帖（对 12–17 点）", rhs, f"hour_{k}", sub=".hour", cond=(lambda k: lambda d: d.hour == k)(k), cdesc=f"{z}发帖")
    # sub-groups inside each category: each sub vs the rest of the same category (off-topic sub excluded)
    import subtypes as ST
    for g, rules in ST.SUB.items():
        for key, name, _ in rules:
            if key == "off": continue
            col = f"sub_{g}_{key}"
            for y in ("ly", "lm"):
                for sx in ALLSEX:
                    def go(sx=sx, g=g, col=col, y=y):
                        if col not in data().columns: return dict(v=float("nan"))
                        return eff(y, f"{col} + lf + la + video", col, sx, f".g{g}")()
                    reg(f"v7.gr.sub.{g}.{key}.{Y[y][0]}.{sx}", "x",
                        f"{SEX[sx]}：{H['ZH'][g]}「{name}」对同大类其他切题小组，{Y[y][1]}倍数（{MDESC}；控制 log 粉丝、log 帖龄、视频）", go)
            for sx in ("f", "m"):
                reg(f"v7.gr.sub.{g}.{key}.cnt.{sx}", "n", f"{SEX[sx]}：{H['ZH'][g]}「{name}」篇数（起量回归样本）",
                    (lambda sx=sx, g=g, key=key: lambda: dict(v=int(((data().group == g) & (data()["sub"] == key) & (data().male == SEXV[sx])).sum())))())

    # joint model: the main post features entered together, likes and collects, to see which survive each other
    JOINT = {"video": "视频帖", "tlen": "标题每多 10 字", "tq": "标题是问句", "blen": "正文每多 100 字", "bfld": "每多一项自我介绍字段",
             "showp": "晒对象或求评价", "d9hi": "群体对立框架 ≥2", **{f"purpose_{k}": f"目的“{z}”" for k, z in PUR.items()}}
    jr = " + ".join(JOINT) + " + lf + la + C(group)"
    for v, z in JOINT.items():
        for y in ("ly", "lc"):
            for sx in ALLSEX:
                reg(f"v7.gr.joint.{v}.{Y[y][0]}.{sx}", "x", f"{SEX[sx]}：联合模型里“{z}”的{Y[y][1]}倍数（视频、标题长度、问句、正文长度、自我介绍字段、晒对象、对立框架、发帖目的同时进模型，控制 log 粉丝、log 帖龄、大类；{MDESC}）",
                    eff(y, jr, v, sx))

    # robustness: drop strong-agency notes, likes only
    for fid, rhs_, var in (("bfld", "bfld", "bfld"), ("showp", "showp", "showp"), ("video", "video", "video"), ("tq", "tq", "tq"), ("d9", "d9hi", "d9hi")):
        ctrl = "lf + la + C(group)" if fid == "video" else CTRL
        for sx in ALLSEX:
            reg(f"v7.gr.{fid}.likes.{sx}.noag", "x", f"稳健性（剔除引流嫌疑强）：{SEX[sx]} {fid} 点赞倍数", eff("ly", f"{rhs_} + {ctrl}", var, sx, ".noag"))

    prhs = " + ".join(f"purpose_{k}" for k in PUR) + " + " + CTRL
    for k in ("teach", "show", "seek"):
        for y in ("ly", "lm"):
            for sx in ALLSEX:
                reg(f"v7.gr.pur.{k}.{Y[y][0]}.{sx}.noag", "x", f"稳健性（剔除引流嫌疑强）：{SEX[sx]}发帖目的“{PUR[k]}”{Y[y][1]}倍数", eff(y, prhs, f"purpose_{k}", sx, ".noag"))

    # ---- account features, notes <=14 days old (heat.py window), with and without the fans control
    C14 = "la + video + C(group)"
    ACC = [("b45", "小号评分 4–5（对 0–1）", "b45", ".d14b", lambda d: d.b45 == 1, "小号评分 4–5"),
           ("old", "主页有比该帖早半年以上的旧帖（老号）", "old", ".d14", lambda d: d.old == 1, "主页有半年前旧帖"),
           ("new", "注册不到 180 天的号（按用户 id 时间戳）", "new", ".d14n", lambda d: d.new == 1, "注册不到 180 天")]
    for fid, label, var, sub, cond, cdesc in ACC:
        family(f"acc.{fid}", label + "，发帖 ≤14 天", var, var, sub=sub, ctrl=C14, cond=cond, cdesc=cdesc)
        family(f"acc.{fid}.fans", label + "，发帖 ≤14 天，再控制粉丝数", var, var, sub=sub, ctrl="lf + " + C14, ys=("ly", "lm"))
    FOC = {"only": "主页没有别的帖", "focus": "主页其他帖八成以上是两性题材"}
    rhs = " + ".join(f"focus_{k}" for k in FOC)
    for k, z in FOC.items():
        family(f"acc.focus.{k}", f"{z}（对“两性题材不到八成”），发帖 ≤14 天", rhs, f"focus_{k}", sub=".d14", ctrl=C14, cond=(lambda k: lambda d: d.focus == k)(k), cdesc=z)
        family(f"acc.focus.{k}.fans", f"{z}，发帖 ≤14 天，再控制粉丝数", rhs, f"focus_{k}", sub=".d14", ctrl="lf + " + C14, ys=("ly", "lm"))
    FRQ = {"f13": "发帖前 30 天主页另有 1–3 篇", "f4": "发帖前 30 天主页另有 4 篇以上"}
    rhs = " + ".join(f"freq_{k}" for k in FRQ)
    for k, z in FRQ.items():
        family(f"acc.freq.{k}", f"{z}（对 30 天内没发别的），发帖 ≤14 天", rhs, f"freq_{k}", sub=".d14", ctrl=C14, cond=(lambda k: lambda d: d.freq == k)(k), cdesc=z)
        family(f"acc.freq.{k}.fans", f"{z}，发帖 ≤14 天，再控制粉丝数", rhs, f"freq_{k}", sub=".d14", ctrl="lf + " + C14, ys=("ly", "lm"))
    family("acc.fans2", "粉丝数翻一倍，发帖 ≤14 天", "lf", "lf", sub=".d14all", scale=np.log(2), ctrl=C14)

    why("v7.gr.", "粉丝数、帖龄、视频、大类拉平后，比较同一性别作者里不同写法和不同账号的帖。点赞、收藏、评论同时受推荐分发和读者偏好影响，"
                  "这里分不开，只是相关。样本来自关键词搜索，不代表推荐流。账号特征只看发帖 ≤14 天的帖，因为粉丝数和账号状态是抓取时的值，老帖的互动可能早于这些状态。")
