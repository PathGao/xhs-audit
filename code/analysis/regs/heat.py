# Short-term heat of throwaway-looking (score 4-5) vs normal-looking (score 0-1) dating posts. Ids are "heat.".
# Same note table as k5_models (cm_notes): dating group, score known, age known. OLS on log(likes+1), author-clustered SE, e^beta.
def register(reg, H, why):
    import numpy as np, pandas as pd, statsmodels.formula.api as smf
    H["FAM_EXTRA"].append(("heat.", "5b 新空号帖的短期热度"))

    def data():
        ns, _ = H["cm_notes"]()
        d = pd.DataFrame([{"ly": np.log1p(n["likes"]), "lf": np.log1p(n["feat"]["fans"] or 0), "la": np.log(n["age_d"]), "age": n["age_d"],
                           "video": int(bool(n["feat"]["video"])), "b45": int(n["shell"] >= 4), "uid": n["uid"]}
                          for n in ns if n["group"] == "dating" and n["shell"] is not None and n["age_d"] and (n["shell"] >= 4 or n["shell"] <= 1)])
        return d[d.age <= 14]

    def fit(f):
        def go():
            d = data()
            r = smf.ols(f, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["uid"])[0]})
            b, (lo, hi) = r.params["b45"], r.conf_int().loc["b45"]
            return dict(v=float(np.exp(b)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(r.pvalues["b45"]), n=int(r.nobs))
        return go

    reg("heat.likes14.raw", "x", "相亲帖、发帖 ≤14 天：作者小号评分 4–5 分的帖点赞是 0–1 分的倍数（OLS log(赞+1)，控制帖龄、视频，按作者聚类，e^β）",
        fit("ly ~ b45 + la + video"))
    reg("heat.likes14.fans", "x", "同上，再控制作者粉丝数：按粉丝数拉平后的倍数", fit("ly ~ b45 + la + video + lf"))
    why("heat.", "新空号的帖绝对热度更低，因为它们几乎没有粉丝；按粉丝数拉平后反而略高，区间刚好碰到 1。"
                 "和“平台给新号一些初始流量”方向一致，但证据弱；粉丝数本身是评分的一项，拉平后的数只能读成“以它那点粉丝，赞不算少”。")
