# v9 A1 search rank (same estimator as analysis/rank_a1.py). Ids: "v9.rk.*".
# Does the platform's search ranking favour posts with a gender-conflict frame or a "the other side bears it" script?
# Unit: one search card (keyword, note) from data/cards.jsonl for opened, v4 on-topic notes with author gender 女/男.
# y = log(rank+1), rank 0 = first; e^beta > 1 means listed further down. top20 = rank < 20 (linear probability, pp).
# Keyword fixed effects (compare within one keyword), author-clustered SE. Controls: log likes shown on the card
# (missing on some cards -> 0 plus a missing flag), log fans (profile visit), log note age at search time, video.
# d9hi / hostile: d9_conflict / d6_hostile >= 2, NA counted as 0 (main) or dropped (".sc").
# asym: slots where the other side bears it (pursue/pay/prove by the other gender, judge by the author's own), with nfill.
# ask: claim_v8 says the author herself/himself claims at least one such slot (notes covered by claim_v8 only).
def register(reg, H, why):
    import json, os
    root = os.environ.get("XHS_ROOT", ".")
    if not os.path.exists(f"{root}/data/cards.jsonl") or not os.path.exists(f"{root}/data/claim_v8.jsonl"): return
    import numpy as np, pandas as pd, statsmodels.formula.api as smf
    import topics_v4 as K
    from functools import cache
    P = H["P"]
    H["FAM_EXTRA"].append(("v9.rk.", "35 v9：搜索排名偏不偏向对立和让对方承担的帖"))
    OTHER = {"女": "男", "男": "女"}

    def num(s):
        s = str(s).strip()
        try: return float(s[:-1]) * 1e4 if s.endswith("万") else float(s)
        except ValueError: return 0.0

    @cache
    def data():
        T = K.table(); ns, _ = H["cm_notes"](); NB = {n["nid"]: n for n in ns}
        CL = {}
        for l in open(f"{root}/data/claim_v8.jsonl"):
            r = json.loads(l); CL[r["noteId"]] = r["roles"]
        rows = []
        for l in open(f"{root}/data/cards.jsonl"):
            c = json.loads(l); x = T.get(c["noteId"]); n = NB.get(c["noteId"])
            if x is None or n is None or not x["on4"] or x["gender"] not in OTHER: continue
            me, ot, s = x["gender"], OTHER[x["gender"]], x["script"]
            slot = {"pursue": s["s_pursue"] == ot, "pay": s["s_pay"] == ot, "prove": s["s_prove"] == ot, "judge": s["s_judge"] == me}
            cl = CL.get(c["noteId"], {})
            ask = sum(1 for k, v in cl.items() if v.get("stance") == "主张" and v.get("who") == (me if k == "s_judge" else ot))
            d9, d6 = x["dims"]["d9_conflict"], x["dims"]["d6_hostile"]
            age = max((c["at"] - int(c["noteId"][:8], 16) * 1000) / 864e5, 0.5)
            lk = c.get("likes")
            rows.append(dict(kw=c["kw"], rank=c["rank"], uid=n["uid"], male=int(me == "男"),
                             d9hi=int(d9 is not None and d9 >= 2), hostile=int(d6 is not None and d6 >= 2), d9na=int(d9 is None), d6na=int(d6 is None),
                             asym=sum(slot.values()), nfill=sum(v != "未涉及" for v in s.values()), ask=int(ask >= 1), claimed=int(c["noteId"] in CL),
                             ll=np.log1p(num(lk)) if lk not in (None, "") else 0.0, lmiss=int(lk in (None, "")),
                             lf=np.log1p(n["feat"]["fans"] or 0), la=np.log(age), video=int(bool(n["feat"]["video"]))))
        d = pd.DataFrame(rows)
        d["lr"] = np.log1p(d["rank"]); d["top20"] = (d["rank"] < 20).astype(int)
        return d

    CT = {"": "ll + lmiss + lf + la + video", ".nl": "lf + la + video"}
    SEXQ = {"f": lambda d: d[d.male == 0], "m": lambda d: d[d.male == 1], "a": lambda d: d}
    SEX = {"f": "女作者", "m": "男作者", "a": "男女合并（加作者性别哑变量）"}
    VAR = {"d9hi": "群体对立框架 ≥2", "hostile": "对异性整体的敌意 ≥2", "asym": "每多一个让对方承担的角色", "ask": "作者本人主张对方承担至少一个角色"}

    @cache
    def fit(y, var, sx, ct, sc):
        d = SEXQ[sx](data())
        if var == "ask": d = d[d.claimed == 1]
        if sc and var == "d9hi": d = d[d.d9na == 0]
        if sc and var == "hostile": d = d[d.d6na == 0]
        rhs = f"{var}{' + nfill' if var == 'asym' else ''} + {CT[ct]}{' + male' if sx == 'a' else ''} + C(kw)"
        r = smf.ols(f"{y} ~ {rhs}", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["uid"])[0]})
        b, (lo, hi) = float(r.params[var]), r.conf_int().loc[var]
        return b, float(lo), float(hi), float(r.pvalues[var]), int(r.nobs)

    def eff(var, sx, ct="", sc=False):
        def go():
            b, lo, hi, p, n = fit("lr", var, sx, ct, sc)
            return dict(v=float(np.exp(b)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=p, n=n)
        return go

    def pp(var, sx, ct="", sc=False):
        def go():
            b, lo, hi, p, n = fit("top20", var, sx, ct, sc)
            return dict(v=b, lo=lo, hi=hi, p=p, n=n)
        return go

    MD = "OLS log(排名+1)，同一搜索词内部比，控制卡片点赞、log 粉丝、log 帖龄、视频，按作者聚类，e^β；大于 1 表示排得更靠后"
    reg("v9.rk.n", "n", "A1 样本：搜索卡片张数（打开过、切题、作者性别能判断）", lambda: dict(v=len(data())))
    reg("v9.rk.n.au", "n", "A1 样本：作者数", lambda: dict(v=int(data().uid.nunique())))
    reg("v9.rk.n.kw", "n", "A1 样本：搜索词个数", lambda: dict(v=int(data().kw.nunique())))
    reg("v9.rk.lmiss", "pct", "A1 样本里卡片上没显示点赞的比例", lambda: P(int(data().lmiss.sum()), len(data())))
    reg("v9.rk.sc", "pct", "A1 样本里群体对立框架能打分的卡片比例", lambda: P(int((data().d9na == 0).sum()), len(data())))
    for sx in ("f", "m"):
        sv = int(sx == "m")
        reg(f"v9.rk.n.{sx}", "n", f"A1 样本里{SEX[sx]}的卡片张数", (lambda sv=sv: lambda: dict(v=int((data().male == sv).sum())))())
        reg(f"v9.rk.d9.share.{sx}", "pct", f"A1 样本里{SEX[sx]}卡片中群体对立框架 ≥2 的比例（NA 算 0）",
            (lambda sv=sv: lambda: (lambda d: P(int(d.d9hi.sum()), len(d)))(data()[data().male == sv]))())
    for var, vz in VAR.items():
        for sx in ("f", "m", "a"):
            reg(f"v9.rk.{var}.{sx}", "x", f"{SEX[sx]}：{vz}的帖，排名数是其他帖的倍数（{MD}）", eff(var, sx))
            reg(f"v9.rk.{var}.{sx}.top", "pp", f"{SEX[sx]}：{vz}的帖，进前 20 名的概率差（线性概率模型，控制同上）", pp(var, sx))
            reg(f"v9.rk.{var}.{sx}.nl", "x", f"稳健性（不控制点赞，因为点赞可能是排名的结果）：{SEX[sx]}：{vz}的帖，排名倍数", eff(var, sx, ".nl"))
    for var in ("d9hi", "hostile"):
        for sx in ("f", "m", "a"):
            reg(f"v9.rk.{var}.{sx}.sc", "x", f"稳健性（只用该维度能打分的帖）：{SEX[sx]}：{VAR[var]}的帖，排名倍数", eff(var, sx, sc=True))
    why("v9.rk.", "搜索排名由平台决定，是能看到的“给不给流量”的一个信号。同一个搜索词里比，点赞、粉丝、帖龄、视频拉平。"
                  "只看搜索，不看首页推荐流；只有一个账号、一个时间点；打开顺序按排名优先，靠后的帖打开得少。")
