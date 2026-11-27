"""What the money in conflict-group posts is about, how big it is, and whether money posts get more engagement.
Usage: imported by report/regs/money.py (df = numbers.gate()[0], the content.load() table). Read-only on data/.
Topics are keyword buckets over title+body (multi-label, one post can hit several). The conflict group's search words
themselves name money topics (彩礼, 零花钱, 年薪…), so the topic mix over the whole group follows the keyword mix;
the 5 new keywords (上嫁 etc.) carry no money word and give the cleaner, smaller sample.
"""
import re
import numpy as np
import statsmodels.formula.api as smf

TOPICS = {  # order = display order
    "彩礼嫁妆": r"彩礼|嫁妆|三金|改口费",
    "收入存款": r"年薪|月薪|年收入|月入|年入|工资|收入|存款",
    "房子": r"买房|首付|加名|房贷|房子|婚房",
    "日常给钱": r"零花钱|生活费|转账|红包|520|1314|给钱|养我",
    "礼物": r"礼物|送包|买包|包包|奢侈品",
    "谁来买单": r"AA|花钱|买单|请客|付钱|谁出|平摊",
}
TOPIC_RE = {k: re.compile(v) for k, v in TOPICS.items()}
BIG = {"收入", "彩礼/嫁妆", "房车资产"}  # content.AMT_CTX labels that mean a life-size sum


def money_posts(df, g="conflict"):
    return df[(df.group == g) & df["V6 金钱化叙事"]]


def topic_share(s, topic):
    """(k, n) posts in s whose text hits the topic bucket."""
    return int(s.text.map(lambda t: bool(TOPIC_RE[topic].search(t))).sum()), len(s)


def amount_rows(df, g="conflict"):
    """One row per post with an amount: (max amount, its context label)."""
    out = []
    for xs in df[df.group == g].amounts:
        if xs: out.append(max(xs))
    return out


def amount_big(df, g="conflict"):
    """(k, n): posts whose largest amount is >= 100k yuan."""
    r = amount_rows(df, g)
    return sum(v >= 1e5 for v, _ in r), len(r)


def amount_ctx(df, label, g="conflict"):
    """(k, n): posts whose largest amount sits next to this context word group (content.AMT_CTX)."""
    r = amount_rows(df, g)
    return sum(c == label for _, c in r), len(r)


def engagement(df, y, kw=None, g="conflict"):
    """e^β (lo, hi, p, n) of a money post vs a non-money post in group g: OLS on log(y+1), controls log fans, log age, video,
    author-clustered SE. kw = {noteId: search keyword} adds keyword fixed effects (compares posts found by the same word)."""
    s = df[(df.group == g) & df.fans.notna() & df.age_d.notna()].copy()
    s["m"] = s["V6 金钱化叙事"].astype(int)
    s["ly"] = np.log1p(s[y].astype(float)); s["lf"] = np.log1p(s.fans.astype(float)); s["la"] = np.log(s.age_d.astype(float))
    f = "ly ~ m + lf + la + video"
    if kw:
        s["kw"] = s.noteId.map(kw).fillna("?"); f += " + C(kw)"
    groups = s.userId.astype("category").cat.codes
    r = smf.ols(f, s).fit(cov_type="cluster", cov_kwds={"groups": groups})
    b, (lo, hi) = r.params["m"], r.conf_int().loc["m"]
    return dict(v=float(np.exp(b)), lo=float(np.exp(lo)), hi=float(np.exp(hi)), p=float(r.pvalues["m"]), n=int(r.nobs))
