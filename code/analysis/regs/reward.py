# Which relationship script gets more engagement, among authors with the same follower count. Ids are "v6.rw.".
# Notes: topics_v4.table() on-topic notes with author gender 女/男, joined to cm_notes() (likes, comments, feat.collects,
# feat.fans, age_d, uid). Slots are flipped by author gender: "other side bears it" = pursue/pay/prove by the opposite
# gender, judge by the author's own gender. asym = number of such slots (0-4); nfill = slots the note writes at all.
# OLS on log(y+1) ~ asym*male + nfill*male + log fans + log age + video + C(group), author-clustered SE, e^beta.
# Same estimator as heat.py. Correlation only: engagement mixes feed distribution and reader preference.
def register(reg, H, why):
    import os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/labels_v4_notes.jsonl"): return
    import numpy as np, pandas as pd, statsmodels.formula.api as smf
    import topics_v4 as K
    from functools import cache
    P = H["P"]
    H["FAM_EXTRA"].append(("v6.rw.", "16 v6：哪种关系剧本拿到更多互动"))
    OTHER = {"女": "男", "男": "女"}

    @cache
    def data():
        T = K.table()
        ns, _ = H["cm_notes"]()
        out = []
        for n in ns:
            x = T.get(n["nid"])
            if x is None or not x["on4"] or x["gender"] not in OTHER or not n["age_d"]: continue
            me, ot, s = x["gender"], OTHER[x["gender"]], x["script"]
            row = {"pursue": int(s["s_pursue"] == ot), "pay": int(s["s_pay"] == ot), "prove": int(s["s_prove"] == ot), "judge": int(s["s_judge"] == me)}
            row.update(asym=sum(row.values()), nfill=sum(v != "未涉及" for v in s.values()), male=int(me == "男"),
                       ly=np.log1p(n["likes"]), lc=np.log1p(n["feat"]["collects"] or 0), lm=np.log1p(n["ncom"]),
                       lf=np.log1p(n["feat"]["fans"] or 0), la=np.log(n["age_d"]), age=n["age_d"],
                       video=int(bool(n["feat"]["video"])), group=x["group"], tier=x["tier"], uid=n["uid"])
            out.append(row)
        return pd.DataFrame(out)

    SUBSET = {"": lambda d: d, ".d30": lambda d: d[d.age <= 30], ".noag": lambda d: d[d.tier != "强"]}
    CTRL = "lf + la + video + C(group)"

    @cache
    def fit(y, terms, sub):
        d = SUBSET[sub](data())
        return smf.ols(f"{y} ~ {terms} + {CTRL}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["uid"])[0]}), len(d)

    def eff(y, terms, var, sex, sub=""):
        """e^beta of var for female authors (sex f), male authors (m: var + var:male) or the male/female ratio (int)."""
        def go():
            r, n = fit(y, terms, sub)
            w = pd.Series(0.0, index=r.params.index)
            if sex in ("f", "m"): w[var] = 1
            if sex in ("m", "int"): w[f"{var}:male"] = 1
            t = r.t_test(w.values)
            b, (lo, hi) = float(t.effect[0]), t.conf_int()[0]
            return dict(v=float(np.exp(b)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(t.pvalue), n=int(r.nobs))
        return go

    SEX = {"f": "女作者", "m": "男作者"}
    Y = {"ly": ("likes", "点赞"), "lc": ("collects", "收藏"), "lm": ("comments", "评论数")}
    A = "asym*male + nfill*male"
    S = "pursue*male + pay*male + prove*male + judge*male + nfill*male"
    SLOT = {"judge": "评判方是作者本人一侧（女作者：女方评判；男作者：男方评判）", "pay": "出钱方是对方（女作者：男方出钱；男作者：女方出钱）",
            "prove": "先证明自己的是对方（女作者：男方证明；男作者：女方证明）", "pursue": "主动方是对方（女作者：男方主动；男作者：女方主动）"}

    sz = lambda c: (lambda: P(int(c(data()).sum()), len(data())))
    reg("v6.rw.n", "n", "互动回归样本：切题、作者性别能判断、帖龄已知的帖数", lambda: dict(v=len(data())))
    for sx, sv in (("f", 0), ("m", 1)):
        reg(f"v6.rw.n.{sx}", "n", f"互动回归样本里{SEX[sx]}的帖数", (lambda sv=sv: lambda: dict(v=int((data().male == sv).sum())))())
        reg(f"v6.rw.asym1.{sx}", "pct", f"{SEX[sx]}帖里至少有一个槽位要对方承担的比例（分母：该性别回归样本）",
            (lambda sv=sv: lambda: (lambda d: P(int((d.asym >= 1).sum()), len(d)))(data()[data().male == sv]))())
        for k, kd in SLOT.items():
            reg(f"v6.rw.cnt.{k}.{sx}", "n", f"{SEX[sx]}帖里{kd}的篇数", (lambda sv=sv, k=k: lambda: dict(v=int(data()[data().male == sv][k].sum())))())
    for y, (yk, yz) in Y.items():
        for sx in ("f", "m"):
            reg(f"v6.rw.{yk}.asym.{sx}", "x", f"{SEX[sx]}：每多一个“要对方承担”的槽位，{yz}是原来的倍数（OLS log({yz}+1)，控制已写槽位数、log 粉丝、log 帖龄、视频、大类，按作者聚类，e^β）",
                eff(y, A, "asym", sx))
        reg(f"v6.rw.{yk}.asym.int", "x", f"{yz}：男作者的槽位倍数 ÷ 女作者的槽位倍数（交互项 e^β）", eff(y, A, "asym", "int"))
    for sub, sd in ((".d30", "只看发帖 ≤30 天"), (".noag", "剔除引流嫌疑强的帖")):
        reg(f"v6.rw.n{sub}", "n", f"互动回归样本，{sd}", (lambda sub=sub: lambda: dict(v=len(SUBSET[sub](data()))))())
        for y in ("ly", "lc"):
            for sx in ("f", "m"):
                reg(f"v6.rw.{Y[y][0]}.asym.{sx}{sub}", "x", f"稳健性（{sd}）：{SEX[sx]}每多一个“要对方承担”的槽位，{Y[y][1]}倍数", eff(y, A, "asym", sx, sub))
    for y in ("ly", "lc"):
        for sx in ("f", "m"):
            reg(f"v6.rw.{Y[y][0]}.asym.{sx}.nonfill", "x", f"稳健性（不控制已写槽位数，即和所有其他帖比）：{SEX[sx]}每多一个“要对方承担”的槽位，{Y[y][1]}倍数",
                eff(y, "asym*male", "asym", sx))
            reg(f"v6.rw.{Y[y][0]}.nfill.{sx}", "x", f"{SEX[sx]}：要对方承担的槽位数不变时，每多写一个关系脚本槽位，{Y[y][1]}倍数（主模型里的已写槽位数项）",
                eff(y, A, "nfill", sx))
    for k, kd in SLOT.items():
        for sx in ("f", "m"):
            reg(f"v6.rw.likes.{k}.{sx}", "x", f"{SEX[sx]}：{kd}的帖，点赞倍数（四个槽位哑变量同时进模型，控制同上）", eff("ly", S, k, sx))
    why("v6.rw.", "粉丝数、帖龄、视频、大类都拉平后，比较同一性别作者里剧本写法不同的帖。点赞和收藏同时受推荐分发和读者偏好影响，"
                  "这里分不开，只能说相关，不能推出算法偏袒哪种写法。")
