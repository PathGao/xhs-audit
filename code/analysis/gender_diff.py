"""男女作者差在哪：同一组内，女性作者和男性作者的帖子、账号、行为比一比。
不重做“女性话题评论区更凶吗”（gender_topics.py 已做）。
性别 = 作者主页 basic.gender：1 女、0 男、2 未公开（gender_topics.py 已和主页性别图标逐个核对）。
比较一律 女 vs 男（填了性别的人），“未公开”单列。量的混杂（粉丝、帖龄、组别）用回归控制，标准误按作者聚类。
多项 女 vs 男 检验统一做 BH 校正（主表）。
输出 analysis/out/gender_diff.md 和 fig_gd_*.svg/.png。只读 data/。
Usage: .venv/bin/python -I analysis/gender_diff.py
"""
import os, re, sys, datetime as dt
from functools import cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, f"{ROOT}/analysis"]
import analyze
import shell
import gatekeep as GK  # load(): content codes (content.py) + threshold codes + comment vars, all 8 groups
import deletion as D
from style import plt, RED, RED_L, MID, DARK, INK, LINE, MM, save, ZH

import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.multitest import multipletests

OUT = f"{ROOT}/analysis/out"
G = ["dating", "conflict", "threshold", "buddy", "relation", "wealth", "consume", "control"]
GL = {1: "女", 0: "男", 2: "未公开"}
NUMF = dict(fontfamily=["Avenir Next", "Hiragino Sans GB"])


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson") if n else (np.nan, np.nan)
    return dict(v=k / n if n else np.nan, k=int(k), n=int(n), lo=lo, hi=hi)


# ---------------------------------------------------------------- text rules (dating self-claim, threshold strictness, V5 target)
# 相亲帖自报性别。A 在正文前 400 字找“我是谁/找谁”；B 只在标题找“02年…女生”这种自我介绍（正文里同样句式多半是在描述想找的人）。
SELF_A = {"F": re.compile(r"本人[是]?女|女找男|找男(朋友|友)|找个男(朋友|友)|找老公|性别[:：]\s*女|我是\S{0,6}(女生|女孩|姑娘)"),
          "M": re.compile(r"本人[是]?男|男找女|找女(朋友|友)|找个女(朋友|友)|找老婆|找媳妇|性别[:：]\s*男|我是\S{0,6}(男生|男孩|小伙)")}
SELF_B = {"F": re.compile(r"\d{2}\s*(年|后|岁|y)\S{0,6}(女生|女孩|女|妹子|姑娘)"),
          "M": re.compile(r"\d{2}\s*(年|后|岁|y)\S{0,6}(男生|男孩|男(?![友朋生孩])|小伙)")}


def self_claim(title, text):
    """'F' / 'M' / None（没写或两边都命中）。"""
    h = {k: bool(SELF_A[k].search(text[:400]) or SELF_B[k].search(title or "")) for k in "FM"}
    return "F" if h["F"] and not h["M"] else "M" if h["M"] and not h["F"] else None


CN_D = {"五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
H_NUM = re.compile(r"(1[5-9]\d)(?!\d)|[一1]米([五六七八九5-9])([0-9五六七八九一二三四])?|[一1]\.([5-9]\d?)")


def h_value(s):
    """第一个身高数字（厘米）。一米七 -> 170，1米75 -> 175，1.8 -> 180。"""
    m = H_NUM.search(s)
    if not m: return None
    if m.group(1): return int(m.group(1))
    if m.group(2):
        a = CN_D.get(m.group(2)) or int(m.group(2)); b = m.group(3)
        b = 0 if not b else ({"一": 1, "二": 2, "三": 3, "四": 4, **CN_D}.get(b) or int(b))
        return 100 + a * 10 + b
    x = m.group(4)
    return 100 + int(x) * (10 if len(x) == 1 else 1)


def height_cut(text):
    """对另一半的身高门槛数（厘米）：G1 命中处及其后 15 字里的第一个身高数；没有数字（如“卡身高”）返回 None。"""
    t = re.sub(r"\s+", " ", text)
    m = GK.m_g1(t)
    if not m: return None
    v = h_value(t[m.start():m.end() + 15])
    return v if v and 150 <= v <= 199 else None


V5_F = re.compile(r"(女的|女人|女生)(都|就该|就应该|就是|没一个)|普信女|捞女|拜金女|小仙女|所有女人")
V5_M = re.compile(r"(男的|男人|男生)(都|就该|就应该|就是|没一个)|普信男|国男|中国男人|男人嘛|天下男人|所有男人")


def v5_target(text):
    """V5 命中时概括的是哪一性：'男' / '女' / '两者'。"""
    m, f = bool(V5_M.search(text)), bool(V5_F.search(text))
    return "两者" if m and f else "男" if m else "女" if f else None


# ---------------------------------------------------------------- data
@cache
def load():
    """每帖一行：gatekeep 的编码 + features 的账号字段 + 首屏作者回话 + 4 项小号信号 + 删帖状态。"""
    df, raw = GK.load()
    feats = {x["noteId"]: x for x in analyze.rows("features.jsonl")}
    prof = {p["userId"]: p for p in analyze.rows("profiles.jsonl")}  # last profile (= numbers.profiles_last)
    f = df.noteId.map(feats)
    for k in ("follows", "posted", "uid_age_d", "body_len", "hashtags", "img"):
        df[k] = f.map(lambda x: x.get(k))
    df["fetched"] = df.noteId.map(lambda i: raw[i]["fetched"])
    df["ncom"] = df.noteId.map(lambda i: raw[i]["ncom"])
    df["elig"] = df.noteId.map(lambda i: any(c["layer"] == "other" for c in raw[i]["cs"]))
    df["rep"] = df.noteId.map(lambda i: int(any(c["layer"] == "author" for c in raw[i]["cs"])))
    sig = f.map(lambda x: shell.signals(x, prof.get(x["userId"])))
    for i, s in enumerate(["fans50", "noold", "noreply", "nogender", "ontopic"]):
        df[f"sig_{s}"] = sig.map(lambda v: None if v is None else int(v[i]))
    df["s4"] = sig.map(lambda v: None if v is None else sum(v) - v[3])  # 去掉“性别未设置”，男女才能比
    df["gc"] = df.gender.map({1: "F", 0: "M", 2: "U"})
    df["claim"] = [self_claim(t, x) for t, x in zip(df.title, df.text)]
    df["hcut"] = df.text.map(height_cut)
    df["v5t"] = df.text.map(v5_target)
    df["late"] = df.hour.map(lambda h: None if h is None or pd.isna(h) else int(h < 6))
    df["lf"] = np.log1p(df.fans); df["la"] = np.log(df.age_d)
    df["lfo"] = np.log1p(df.follows)
    for y in ("likes", "comments", "collects"): df[f"l_{y}"] = np.log1p(df[y])
    df["l_body"] = np.log1p(df.body_len)
    # 删帖：deletion.load_items 的同一规则，只多带 noteId
    latest, _ = D.load_items()
    pfirst = {}
    for p in analyze.rows("profiles.jsonl"): pfirst.setdefault(p["userId"], p)
    st, age = {}, {}
    for nid, rec in latest.items():
        p = pfirst.get(rec["userId"])
        if nid not in feats or not p: continue
        first = {n["id"] for n in p.get("notes") or [] if n.get("id")}
        st[nid] = D.status(nid, first, rec); age[nid] = (rec["at"] / 1000 - analyze.ts(nid)) / 86400
    df["del_st"] = df.noteId.map(st); df["del_age"] = df.noteId.map(age)
    df["gone14"] = np.where(df.del_st.isin(["alive", "gone"]) & (df.del_age <= 14), (df.del_st == "gone").astype(float), np.nan)
    return df


@cache
def authors():
    """每位作者一行：抓到的第一篇（按 fetchedAt，= numbers.authors()）。"""
    return load().sort_values("fetched", kind="stable").drop_duplicates("userId")


def fm(d):
    return d[d.gender.isin([0, 1])].assign(female=lambda x: (x.gender == 1).astype(int))


def clfit(kind, formula, d):
    fn = {"ols": smf.ols, "logit": smf.logit}[kind]
    kw = dict(disp=0) if kind == "logit" else {}
    return fn(formula, d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["userId"])[0]}, **kw)


def coef(m, t="female"):
    lo, hi = m.conf_int().loc[t]
    return dict(v=float(np.exp(m.params[t])), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(m.pvalues[t]), n=int(m.nobs))


# ---------------------------------------------------------------- Q1 composition
@cache
def composition():
    df = load(); A = authors()
    rows = []
    for g in G:
        s = A[A.group == g]
        n = len(s)
        r = dict(group=g, n=n, **{GL[k]: int((s.gender == k).sum()) for k in (1, 0, 2)}, 无主页=int(s.gender.isna().sum()))
        r["fshare"] = wilson(r["女"], r["女"] + r["男"])
        r["unset"] = wilson(r["未公开"], n - r["无主页"])
        rows.append(r)
    allA = A[A.gender.notna()]
    tot = dict(f=wilson(int((allA.gender == 1).sum()), len(allA)), m=wilson(int((allA.gender == 0).sum()), len(allA)),
               u=wilson(int((allA.gender == 2).sum()), len(allA)))
    return rows, tot


@cache
def claims():
    """相亲组：自报性别规则在填了性别的作者上的准确率，以及未公开作者的自报分布（按帖）。"""
    d = load(); d = d[d.group == "dating"]
    out = {}
    for g in (1, 0, 2):
        s = d[d.gender == g]
        out[g] = dict(n=len(s), F=int((s.claim == "F").sum()), M=int((s.claim == "M").sum()))
    kF, kM = out[1]["F"], out[0]["M"]
    out["prec"] = wilson(kF + kM, kF + kM + out[1]["M"] + out[0]["F"])
    out["cov_f"] = wilson(out[1]["F"] + out[1]["M"], out[1]["n"]); out["cov_m"] = wilson(out[0]["F"] + out[0]["M"], out[0]["n"])
    u = out[2]; out["unset_f"] = wilson(u["F"], u["F"] + u["M"]); out["unset_cov"] = wilson(u["F"] + u["M"], u["n"])
    out["set_f"] = wilson(out[1]["n"], out[1]["n"] + out[0]["n"])
    return out


# ---------------------------------------------------------------- tests (女 vs 男, 组固定效应)
CTRL = "C(group) + lf + la + video + img"


@cache
def engagement():
    """OLS log(y+1) ~ female + 组 + log 粉丝 + log 帖龄 + 视频 + 图片数，按作者聚类。e^β = 女/男 倍数。另做相亲、对立组内。"""
    d = fm(load()).dropna(subset=["lf", "la", "img"])
    out = {}
    for y in ("likes", "comments", "collects"):
        out[(y, "all")] = coef(clfit("ols", f"l_{y} ~ female + {CTRL}", d))
        for g in ("dating", "conflict"):
            s = d[d.group == g]
            out[(y, g)] = coef(clfit("ols", f"l_{y} ~ female + lf + la + video + img", s))
        out[(y, "raw_f")] = float(d[d.female == 1][y].median()); out[(y, "raw_m")] = float(d[d.female == 0][y].median())
    return out


@cache
def reply():
    """首屏能看到作者回话：logit ~ female + 组 + log 评论数 + log 粉丝 + log 帖龄（只用首屏有他人评论的帖）。"""
    d = fm(load()); d = d[d.elig].dropna(subset=["lf", "la"]).assign(lc=lambda x: np.log1p(x.ncom))
    m = clfit("logit", "rep ~ female + C(group) + lc + lf + la", d)
    out = dict(all=coef(m), f=wilson(int(d[d.female == 1].rep.sum()), int((d.female == 1).sum())),
               m=wilson(int(d[d.female == 0].rep.sum()), int((d.female == 0).sum())))
    for g in ("dating",):
        s = d[d.group == g]
        out[g] = coef(clfit("logit", "rep ~ female + lc + lf + la", s))
        out[g + "_f"] = wilson(int(s[s.female == 1].rep.sum()), int((s.female == 1).sum()))
        out[g + "_m"] = wilson(int(s[s.female == 0].rep.sum()), int((s.female == 0).sum()))
    return out


@cache
def account():
    """按作者：粉丝、关注、注册天数中位数；4 项小号信号（不含性别）各自的命中率；≥3 项（4 项里）的比例。logit/OLS 带组固定效应。"""
    A = fm(authors()).copy()
    A["s4hi"] = (A.s4 >= 3).astype(float).where(A.s4.notna())
    A["lage_u"] = np.log(A.uid_age_d.clip(lower=1))
    out = {}
    for k in ("fans", "follows", "uid_age_d", "posted"):
        out[k] = {s: float(A[A.female == s][k].median()) for s in (1, 0)}
    for y, kind in (("lf", "ols"), ("lfo", "ols"), ("lage_u", "ols")):
        dd = A.dropna(subset=[y])
        out["m_" + y] = coef(smf.ols(f"{y} ~ female + C(group)", dd).fit(cov_type="HC1"))
    for y in ("s4hi", "sig_fans50", "sig_noold", "sig_noreply", "sig_ontopic"):
        dd = A.dropna(subset=[y]).copy(); dd[y] = dd[y].astype(int)
        out["m_" + y] = coef(smf.logit(f"{y} ~ female + C(group)", dd).fit(disp=0, cov_type="HC1"))
        out[y] = {s: wilson(int(dd[dd.female == s][y].sum()), int((dd.female == s).sum())) for s in (1, 0)}
        u = authors(); u = u[(u.gender == 2) & u[y if y != "s4hi" else "s4"].notna()]
        uy = (u.s4 >= 3) if y == "s4hi" else u[y]
        out[y]["u"] = wilson(int(uy.sum()), len(u))
    # 相亲组内单看
    s = A[A.group == "dating"].dropna(subset=["s4hi"])
    out["dating_s4hi"] = {k: wilson(int(s[s.female == k].s4hi.sum()), int((s.female == k).sum())) for k in (1, 0)}
    u = authors(); u = u[(u.group == "dating") & (u.gender == 2) & u.s4.notna()]
    out["dating_s4hi"]["u"] = wilson(int((u.s4 >= 3).sum()), len(u))
    return out


@cache
def deletion():
    """复查时帖龄 ≤14 天、可判定的帖：已不见的比例。logit ~ female + 组。复查到 11-29 才结束，数字是初步的。"""
    d = load(); d = d[d.gone14.notna()]
    out = {k: wilson(int(d[d.gender == k].gone14.sum()), int((d.gender == k).sum())) for k in (1, 0, 2)}
    e = fm(d).copy(); e["gone14"] = e.gone14.astype(int)
    keep = [g for g in G if e[e.group == g].gone14.sum() > 0]
    e = e[e.group.isin(keep)]
    out["m"] = coef(clfit("logit", "gone14 ~ female + C(group)", e))
    return out


@cache
def money():
    """谈钱（V6）、写出具体金额（T3）、抬身价：logit ~ female + 组 + log 正文长度（长帖更容易命中词表），按作者聚类。"""
    d = fm(load()).dropna(subset=["l_body"]).copy()
    out = {}
    for col, short in (("V6 金钱化叙事", "v6"), ("has_amount", "t3"), ("抬身价", "boost")):
        d[short] = d[col].astype(int)
        out[short] = coef(clfit("logit", f"{short} ~ female + C(group) + l_body", d))
        for g in ("conflict", "wealth", "dating"):
            s = d[d.group == g]
            out[(short, g)] = {k: wilson(int(s[s.female == k][short].sum()), int((s.female == k).sum())) for k in (1, 0)}
    # 对立组有金额的帖：最大金额中位数
    s = d[(d.group == "conflict") & d.has_amount]
    out["max_conflict"] = {k: (float(np.median([max(a for a, _ in xs) for xs in s[s.female == k].amounts])), int((s.female == k).sum())) for k in (1, 0)}
    return out


@cache
def generalize():
    """V5 概括整个异性群体：女 vs 男命中率（组固定效应），以及概括的是哪一性。"""
    d = fm(load()).dropna(subset=["l_body"]).copy(); d["v5"] = d["V5 异性群体指代"].astype(int)
    out = dict(m=coef(clfit("logit", "v5 ~ female + C(group) + l_body", d)))
    for k in (1, 0):
        s = d[d.female == k]
        out[k] = wilson(int(s.v5.sum()), len(s))
        h = s[s.v5 == 1]
        out[(k, "tgt")] = {t: int((h.v5t == t).sum()) for t in ("男", "女", "两者")}
        c = s[s.group == "conflict"]; out[(k, "conflict")] = wilson(int(c.v5.sum()), len(c))
    # “概括异性”= 女作者概括男、男作者概括女
    out["other_f"] = wilson(out[(1, "tgt")]["男"], sum(out[(1, "tgt")].values()))
    out["other_m"] = wilson(out[(0, "tgt")]["女"], sum(out[(0, "tgt")].values()))
    return out


@cache
def form():
    """帖子形态：凌晨 0–5 点发帖、正文长度、图片数、话题标签数、视频。组固定效应，按作者聚类。"""
    d = fm(load()).copy()
    out = {}
    e = d.dropna(subset=["late"]).copy(); e["late"] = e.late.astype(int)
    out["late"] = coef(clfit("logit", "late ~ female + C(group)", e))
    out["late_r"] = {k: wilson(int(e[e.female == k].late.sum()), int((e.female == k).sum())) for k in (1, 0)}
    out["video"] = coef(clfit("logit", "video ~ female + C(group)", d))
    out["video_r"] = {k: wilson(int(d[d.female == k].video.sum()), int((d.female == k).sum())) for k in (1, 0)}
    e = d.dropna(subset=["l_body"]); out["body"] = coef(clfit("ols", "l_body ~ female + C(group)", e))
    out["body_r"] = {k: float(e[e.female == k].body_len.median()) for k in (1, 0)}
    e = d[d.video == 0].dropna(subset=["img"]).assign(limg=lambda x: np.log(x.img.clip(lower=1)))
    out["img"] = coef(clfit("ols", "limg ~ female + C(group)", e))
    out["img_r"] = {k: float(e[e.female == k].img.median()) for k in (1, 0)}
    e = d.dropna(subset=["hashtags"]).assign(lh=lambda x: np.log1p(x.hashtags))
    out["tags"] = coef(clfit("ols", "lh ~ female + C(group)", e))
    out["tags_r"] = {k: float(e[e.female == k].hashtags.median()) for k in (1, 0)}
    return out


@cache
def thresholds():
    """相亲组：门槛的种类（身高、外貌、收入）按作者性别；身高门槛的具体数字。"""
    d = load(); d = d[d.group == "dating"]
    out = {}
    for col, short in (("G1 卡身高", "height"), ("G2 卡颜", "looks"), ("G3 卡钱", "income")):
        out[short] = {k: wilson(int(d[d.gender == k][col].sum()), int((d.gender == k).sum())) for k in (1, 0, 2)}
    for k in (1, 0, 2):
        h = d[(d.gender == k) & d.hcut.notna()].hcut
        out[("hcut", k)] = dict(med=float(h.median()) if len(h) else np.nan, q1=float(h.quantile(.25)) if len(h) else np.nan,
                                q3=float(h.quantile(.75)) if len(h) else np.nan, n=len(h), vals=sorted(h.astype(int).tolist()),
                                ge175=wilson(int((h >= 175).sum()), len(h)), ge180=wilson(int((h >= 180).sum()), len(h)))
    # 相亲组按自报性别（含未公开作者）：女找男时的身高门槛
    c = d[d.claim.isin(["F", "M"])]
    out["claimF_height"] = wilson(int(c[c.claim == "F"]["G1 卡身高"].sum()), int((c.claim == "F").sum()))
    out["claimM_height"] = wilson(int(c[c.claim == "M"]["G1 卡身高"].sum()), int((c.claim == "M").sum()))
    hF = d[(d.claim == "F") & d.hcut.notna()].hcut
    out["claimF_hcut"] = dict(med=float(hF.median()), n=len(hF))
    return out


@cache
def dating_codes():
    """相亲组内：logit 编码 ~ female + log 正文长度（门槛、谈钱、抬身价），稳健标准误（作者几乎一人一帖）。"""
    d = fm(load()); d = d[d.group == "dating"].dropna(subset=["l_body"]).copy()
    out = {}
    for col, short in (("G1 卡身高", "height"), ("G2 卡颜", "looks"), ("V6 金钱化叙事", "v6"), ("has_amount", "t3"), ("抬身价", "boost")):
        d[short] = d[col].astype(int)
        out[short] = coef(clfit("logit", f"{short} ~ female + l_body", d))
    return out


@cache
def tests():
    """主表：所有 女 vs 男 检验，BH 校正。"""
    e, r, a, dl, mo, ge, fo, dc = engagement(), reply(), account(), deletion(), money(), generalize(), form(), dating_codes()
    T = [("互动", "点赞（全部组）", e[("likes", "all")], "倍数"), ("互动", "评论（全部组）", e[("comments", "all")], "倍数"),
         ("互动", "收藏（全部组）", e[("collects", "all")], "倍数"),
         ("互动", "点赞（相亲组内）", e[("likes", "dating")], "倍数"), ("互动", "评论（相亲组内）", e[("comments", "dating")], "倍数"),
         ("回话", "首屏能看到作者回话", r["all"], "OR"),
         ("账号", "粉丝数", a["m_lf"], "倍数"), ("账号", "关注数", a["m_lfo"], "倍数"), ("账号", "注册天数", a["m_lage_u"], "倍数"),
         ("账号", "4 项小号信号中 ≥3 项", a["m_s4hi"], "OR"), ("账号", "粉丝关注都 <50", a["m_sig_fans50"], "OR"),
         ("账号", "没有半年前旧帖", a["m_sig_noold"], "OR"), ("账号", "有评论但作者没回", a["m_sig_noreply"], "OR"),
         ("账号", "其他笔记八成是两性题材", a["m_sig_ontopic"], "OR"),
         ("删帖", "≤14 天已不见", dl["m"], "OR"),
         ("谈钱", "谈钱词（V6）", mo["v6"], "OR"), ("谈钱", "写出具体金额（T3）", mo["t3"], "OR"), ("谈钱", "抬身价词", mo["boost"], "OR"),
         ("概括", "概括整个异性群体（V5）", ge["m"], "OR"),
         ("相亲", "对另一半卡身高", dc["height"], "OR"), ("相亲", "对另一半卡外貌", dc["looks"], "OR"),
         ("相亲", "谈钱词（V6）", dc["v6"], "OR"), ("相亲", "写出具体金额（T3）", dc["t3"], "OR"), ("相亲", "抬身价词", dc["boost"], "OR"),
         ("形态", "凌晨 0–5 点发帖", fo["late"], "OR"), ("形态", "视频帖", fo["video"], "OR"), ("形态", "正文长度", fo["body"], "倍数"),
         ("形态", "图片数（图文帖）", fo["img"], "倍数"), ("形态", "话题标签数", fo["tags"], "倍数")]
    t = pd.DataFrame([dict(sec=s, label=l, kind=k, **x) for s, l, x, k in T])
    t["q"] = multipletests(t.p, method="fdr_bh")[1]
    return t


# ---------------------------------------------------------------- figures
def fig_forest(t):
    """女/男 效应（倍数或 OR，对数轴），BH q<0.05 珊瑚色，其余灰。"""
    fig = plt.figure(figsize=(166 * MM, 140 * MM)); ax = fig.add_axes([.36, .07, .58, .92])
    y = np.arange(len(t))[::-1]
    col = [RED if q < .05 else MID for q in t.q]
    ax.hlines(y, t.lo, t.hi, color=col, lw=1.4); ax.scatter(t.v, y, s=16, color=col, zorder=3)
    ax.axvline(1, color=DARK, lw=.7)
    ax.set_xscale("log"); ax.xaxis.set_minor_locator(plt.NullLocator()); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xticks([.125, .25, .5, 1, 2, 4, 8, 16], ["1/8", "1/4", "1/2", "1", "2", "4", "8", "16"])
    ax.set_yticks(y, [f"{s}｜{l}（{k}）" for s, l, k in zip(t.sec, t.label, t.kind)])
    for yy, v, hi in zip(y, t.v, t.hi): ax.text(hi * 1.08, yy, f"{v:.2f}", va="center", fontsize=6.5, color=DARK, **NUMF)
    ax.set_xlim(.1, 30); ax.set_xlabel("女性作者 ÷ 男性作者（>1 = 女性更多；控制组别等，95% CI）")
    save(fig, f"{OUT}/fig_gd_forest")


def fig_comp(rows):
    """各组作者性别构成（按作者），女/男/未公开 堆叠横条。"""
    fig = plt.figure(figsize=(166 * MM, 58 * MM)); ax = fig.add_axes([.12, .16, .84, .8])
    for i, r in enumerate(rows[::-1]):
        n = r["女"] + r["男"] + r["未公开"]; x = 0
        for lab, c in (("女", RED), ("男", RED_L), ("未公开", MID)):
            w = r[lab] / n; ax.barh(i, w, .62, left=x, color=c)
            if w > .06: ax.text(x + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=6.5, color="white" if c != RED_L else INK, **NUMF)
            x += w
    ax.set_yticks(range(len(rows)), [ZH[r["group"]] for r in rows[::-1]]); ax.set_xlim(0, 1); ax.set_xticks([])
    ax.grid(False)
    for lab, c, xx in (("女", RED, .0), ("男", RED_L, .08), ("未公开", MID, .16)):
        ax.text(xx, -.11, "■ " + lab, color=c, transform=ax.transAxes, fontsize=7.5)
    save(fig, f"{OUT}/fig_gd_comp")


def fig_height(th):
    """相亲组女性作者对另一半的身高门槛数字分布。"""
    v = th[("hcut", 1)]["vals"]
    fig = plt.figure(figsize=(80 * MM, 50 * MM)); ax = fig.add_axes([.14, .2, .82, .76])
    bins = np.arange(min(v + [160]) - .5, max(v + [185]) + 1.5, 1)
    ax.hist(v, bins=bins, color=RED); ax.set_xlabel("身高门槛（厘米）"); ax.grid(axis="y")
    ax.axvline(np.median(v), color=DARK, lw=.7, ls="--")
    save(fig, f"{OUT}/fig_gd_height")


# ---------------------------------------------------------------- report
def P(x): return f"{x['v']:.1%}（{x['k']}/{x['n']}）"
def CI(x): return f"{x['v']:.1%} [{x['lo']:.1%}, {x['hi']:.1%}]（{x['k']}/{x['n']}）"
def EF(x): return f"{x['v']:.2f} [{x['lo']:.2f}, {x['hi']:.2f}]"


def main():
    L = []; w = L.append
    df = load(); rows, tot = composition(); cl = claims(); t = tests(); e = engagement(); r = reply(); a = account()
    dl = deletion(); mo = money(); ge = generalize(); fo = form(); th = thresholds()
    w("# 男女作者差在哪（analysis/gender_diff.py）\n")
    w(f"生成时间：{dt.datetime.now():%Y-%m-%d %H:%M}。样本：{len(df)} 帖，作者 {len(authors())} 人，8 组。只读 data/。")
    w("性别 = 作者主页 basic.gender，1 女、0 男、2 未公开（gender_topics.py 已和主页性别图标逐个核对）。比较默认是“填了女”对“填了男”，未公开单列。\n")
    w("## 0. 作者性别构成（按作者，第一篇所在组）\n")
    w("| 组 | 作者 | 女 | 男 | 未公开 | 无主页 | 填了性别的人里女性比例 | 有主页的人里未公开比例 |\n|---|---|---|---|---|---|---|---|")
    for x in rows:
        w(f"| {ZH[x['group']]} | {x['n']} | {x['女']} | {x['男']} | {x['未公开']} | {x['无主页']} | {CI(x['fshare'])} | {CI(x['unset'])} |")
    w(f"\n全部有主页作者：女 {P(tot['f'])}，男 {P(tot['m'])}，未公开 {P(tot['u'])}。图：fig_gd_comp。\n")
    w("## 1. 相亲帖里“未公开”的人自称什么\n")
    w("规则：正文前 400 字里“本人女/女找男/找男朋友/我是…女生”等，或标题里“02年…女生”这种自我介绍。两边都命中或都没命中记为未写。")
    w(f"在填了性别的作者上检验：女作者 {cl[1]['n']} 帖，自报女 {cl[1]['F']}、自报男 {cl[1]['M']}；男作者 {cl[0]['n']} 帖，自报男 {cl[0]['M']}、自报女 {cl[0]['F']}。"
      f"准确率 {CI(cl['prec'])}。覆盖率：女 {CI(cl['cov_f'])}，男 {CI(cl['cov_m'])}（两者接近，所以按自报算比例不会明显偏向一方）。")
    w(f"\n未公开性别的 {cl[2]['n']} 篇相亲帖：自报女 {cl[2]['F']}，自报男 {cl[2]['M']}，自报的人里女性 {CI(cl['unset_f'])}；覆盖率 {CI(cl['unset_cov'])}。"
      f"对比：填了性别的相亲作者（按帖）女性 {CI(cl['set_f'])}。\n")
    w("## 2. 女 vs 男 主表（BH 校正）\n")
    w("每行一个回归。互动 = OLS log(y+1)，控制组别、log 粉丝、log 帖龄、视频、图片数；回话 = logit，控制组别、log 评论数、log 粉丝、log 帖龄，只用首屏有他人评论的帖；"
      "账号 = 按作者，控制组别；删帖 = 复查时 ≤14 天、可判定的帖，控制组别；谈钱/概括 = logit，控制组别和 log 正文长度；形态 = 控制组别。帖级模型按作者聚类。q = BH 校正后的 p。\n")
    w("| 方面 | 结果 | 效应 | 女/男 [95% CI] | p | q | n |\n|---|---|---|---|---|---|---|")
    for x in t.itertuples():
        w(f"| {x.sec} | {x.label} | {x.kind} | {x.v:.2f} [{x.lo:.2f}, {x.hi:.2f}] | {x.p:.3g} | {x.q:.3g} | {x.n} |")
    w("\n图：fig_gd_forest（珊瑚色 = q<0.05）。\n")
    w("## 3. 互动明细\n")
    w("| 结果 | 全部组 | 相亲组内 | 对立组内 | 原始中位数 女 / 男 |\n|---|---|---|---|---|")
    for y, zh in (("likes", "点赞"), ("comments", "评论"), ("collects", "收藏")):
        w(f"| {zh} | {EF(e[(y, 'all')])} | {EF(e[(y, 'dating')])} | {EF(e[(y, 'conflict')])} | {e[(y, 'raw_f')]:.0f} / {e[(y, 'raw_m')]:.0f} |")
    w("\n## 4. 作者回话\n")
    w(f"全部组：女 {CI(r['f'])}，男 {CI(r['m'])}。相亲组：女 {CI(r['dating_f'])}，男 {CI(r['dating_m'])}，组内 OR {EF(r['dating'])}。\n")
    w("## 5. 账号形状（按作者）\n")
    w("| 指标 | 女 | 男 |\n|---|---|---|")
    for k, zh in (("fans", "粉丝中位数"), ("follows", "关注中位数"), ("uid_age_d", "注册天数中位数"), ("posted", "主页笔记数中位数（上限约 60）")):
        w(f"| {zh} | {a[k][1]:.0f} | {a[k][0]:.0f} |")
    for y, zh in (("s4hi", "4 项信号中 ≥3 项"), ("sig_fans50", "粉丝关注都 <50"), ("sig_noold", "没有半年前旧帖"), ("sig_noreply", "有评论但没回"), ("sig_ontopic", "八成两性题材")):
        w(f"| {zh} | {CI(a[y][1])} | {CI(a[y][0])} |（未公开 {CI(a[y]['u'])}）")
    ds = a["dating_s4hi"]
    w(f"\n相亲组 4 项中 ≥3 项：女 {CI(ds[1])}，男 {CI(ds[0])}，未公开 {CI(ds['u'])}。\n")
    w("## 6. 删帖（复查时帖龄 ≤14 天，初步）\n")
    w(f"女 {CI(dl[1])}，男 {CI(dl[0])}，未公开 {CI(dl[2])}。组固定效应 OR {EF(dl['m'])}。\n")
    w("## 7. 谈钱\n")
    w("| 编码 | 组 | 女 | 男 |\n|---|---|---|---|")
    for s, zh in (("v6", "谈钱 V6"), ("t3", "具体金额 T3"), ("boost", "抬身价")):
        for g in ("conflict", "wealth", "dating"):
            w(f"| {zh} | {ZH[g]} | {CI(mo[(s, g)][1])} | {CI(mo[(s, g)][0])} |")
    mc = mo["max_conflict"]
    w(f"\n对立组有金额的帖，每帖最大金额中位数：女 {mc[1][0]:.0f} 元（{mc[1][1]} 帖），男 {mc[0][0]:.0f} 元（{mc[0][1]} 帖）。\n")
    w("## 8. 概括整个异性群体（V5）\n")
    for k in (1, 0):
        tg = ge[(k, "tgt")]
        w(f"- {GL[k]}作者：全部组 {CI(ge[k])}；对立组 {CI(ge[(k, 'conflict')])}。命中的帖里概括“男”{tg['男']}、“女”{tg['女']}、两者 {tg['两者']}。")
    w(f"\n概括的是异性的比例：女作者 {CI(ge['other_f'])}，男作者 {CI(ge['other_m'])}。\n")
    w("## 9. 帖子形态\n")
    w(f"- 凌晨 0–5 点发帖：女 {CI(fo['late_r'][1])}，男 {CI(fo['late_r'][0])}。")
    w(f"- 视频帖：女 {CI(fo['video_r'][1])}，男 {CI(fo['video_r'][0])}。")
    w(f"- 正文长度中位数：女 {fo['body_r'][1]:.0f} 字，男 {fo['body_r'][0]:.0f} 字。图文帖图片数中位数：女 {fo['img_r'][1]:.0f}，男 {fo['img_r'][0]:.0f}。话题标签中位数：女 {fo['tags_r'][1]:.0f}，男 {fo['tags_r'][0]:.0f}。\n")
    w("## 10. 相亲门槛：谁设、设什么、设多高\n")
    w("门槛编码 = gatekeep.py 的 G1–G3（语境规则：命中处前 60 字最近的提示词是“要求”而非“自我介绍”）。身高数字 = G1 命中处及其后 15 字的第一个 150–199 的身高数（含“一米七”“1.75”）。\n")
    w("| 门槛 | 女 | 男 | 未公开 |\n|---|---|---|---|")
    for s, zh in (("height", "身高"), ("looks", "外貌"), ("income", "收入/房车/彩礼")):
        w(f"| {zh} | {CI(th[s][1])} | {CI(th[s][0])} | {CI(th[s][2])} |")
    for k in (1, 0, 2):
        h = th[("hcut", k)]
        if h["n"]: w(f"\n- {GL[k]}作者写出身高数字 {h['n']} 帖：中位数 {h['med']:.0f}，四分位 {h['q1']:.0f}–{h['q3']:.0f}；≥175 {P(h['ge175'])}；≥180 {P(h['ge180'])}。数字：{h['vals']}")
    w(f"\n按正文自报性别（含未公开作者）：自报女的帖卡身高 {CI(th['claimF_height'])}，自报男 {CI(th['claimM_height'])}；自报女的身高门槛中位数 {th['claimF_hcut']['med']:.0f}（{th['claimF_hcut']['n']} 帖）。\n")
    w("图：fig_gd_height。\n")
    w("## 不能说明什么\n")
    w("- 性别是主页自填，四成作者不公开；男作者在每组只有一两百人，组内结论区间宽。")
    w("- 评论者没有性别字段，所以不分析“谁评论谁”。")
    w("- 没有曝光量。互动倍数不能说明算法偏向哪一方。")
    w("- 词表（谈钱、概括、门槛）没有做人工信度检验，男女用词习惯不同也会影响命中。")
    open(f"{OUT}/gender_diff.md", "w").write("\n".join(L) + "\n")
    fig_forest(t); fig_comp(rows); fig_height(th)
    print(f"wrote {OUT}/gender_diff.md; notes={len(df)}; tests={len(t)}")


if __name__ == "__main__":
    main()
