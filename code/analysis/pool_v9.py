"""v9 pool: for each post that states requirements for the partner (data/gap_v1.jsonl via gap_compare), estimate the share
of opposite-sex people in the national population who meet the quantifiable requirements. No model calls, no web.

Rules:
- Height: the requested lower bound h; share = P(X >= h - 0.5) with X ~ Normal(mean, sd) of the opposite sex
  (mean: national 18-44 adult mean from report/drafts/city_benchmarks.json; sd: an ASSUMED value, the file has none;
  sensitivity: sd - 1 and sd + 1 cm). The -0.5 counts people whose height rounds to h.
- Education: the requested minimum tier; share = national 25-34 share of the opposite sex at that tier or above
  (2020 census, same file). 985/211 has no census line and uses the 本科及以上 share; 博士 uses 硕士及以上.
  Both are upper bounds.
- Age range only defines who the pool is; it is not multiplied in. The benchmarks are not age-matched to each post.
- Income, house, car, hukou, weight: no usable population distribution in the benchmark file, so they are not
  multiplied in. Posts that also ask for one of them are flagged (unq): their share is an upper bound.
- City (同城 or a named city) does not change a share, only the place the share applies to; ignored.
- Several conditions are multiplied as if independent. Height and education are positively correlated in the
  population, so the product tends to understate the joint share.
"""
import math

import gap_compare as C

SD = {"男": 6.5, "女": 6.0}  # ASSUMED adult height sd (cm) by sex; not in the benchmark file
MEAN = {"男": C.ext("18-44岁男性平均身高") or 169.7, "女": C.ext("18-44岁女性平均身高") or 158.0}
OPP = {"女": "男", "男": "女"}


def edu_line(sex, tier):
    """(share at tier or above, is_upper_bound) for the opposite-sex pool `sex`; tier = index into C.EDU."""
    if tier <= 0: return 1.0, False
    key = {1: "大专", 2: "本科", 3: "本科", 4: "硕士", 5: "硕士"}[tier]
    v = C.ext(f"25-34岁人口中{key}及以上比例({sex})")
    return (v / 100 if v is not None else float("nan")), tier in (3, 5)


def h_share(sex, h, dsd=0.0):
    """share of `sex` with height >= h - 0.5 under Normal(MEAN, SD + dsd)."""
    z = (h - 0.5 - MEAN[sex]) / (SD[sex] + dsd)
    return 0.5 * math.erfc(z / math.sqrt(2))


def unq(w):
    """the post also asks for something this file cannot quantify."""
    return ("income" in w or "weight" in w or w.get("house") == 1 or w.get("car") == 1 or w.get("hukou") == 1)


def post(author_sex, w, dsd=0.0):
    """dict for one post's want dict w, or None when neither height nor education is asked.
    keys: p (product), ph (height share or None), pe (education share or None), ub (education line is an upper bound), unq."""
    sex = OPP[author_sex]
    ph = h_share(sex, w["height"], dsd) if "height" in w else None
    pe, ub = edu_line(sex, w["edu"]) if "edu" in w else (None, False)
    if ph is None and pe is None: return None
    p = (ph if ph is not None else 1.0) * (pe if pe is not None else 1.0)
    return dict(p=p, ph=ph, pe=pe, ub=ub, unq=unq(w))


def combo(author_sex, h=None, tier=None, dsd=0.0):
    """share for a fixed requirement combination (height lower bound h, education tier)."""
    w = {}
    if h is not None: w["height"] = h
    if tier is not None: w["edu"] = tier
    return post(author_sex, w, dsd)["p"]
