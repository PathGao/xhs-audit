"""v6 gap: rule comparison of what a post asks of the partner against what it says about the poster (or the person being
introduced), field by field, on the facts extracted by analysis/gap_extract.py (data/gap_v1.jsonl).

Rules (no model scoring):
- A value counts only if its quote occurs verbatim in the text the model saw (NFKC, whitespace removed). Values whose quote
  is missing or not in the text are dropped and counted (drops()); implausible numbers are dropped and counted too.
- Ordered fields compared as 高于 / 持平 / 低于: edu (tier rank), income (annual, 万元; within ±10% = 持平),
  house, car, hukou (want 要求有 vs self 无 = 高于; 要求有 vs 有 = 持平; 明说不要求 vs 有 = 低于; 明说不要求 vs 无 = 持平).
- Height and age are not "higher": they are reported as want − self (height: want lower bound − own height, cm;
  age: midpoint of the wanted age range − own age, years). Weight and city are only counted.
- A field is comparable only when both sides are present after the quote check.
Only posts whose scope is 本人择偶 or 代他人征婚 enter the comparison.
"""
import json, os, re, unicodedata
from collections import Counter
from functools import cache

import label_haiku as L

PATH = f"{L.DATA}/gap_v1.jsonl"
EDU = ["高中及以下", "大专", "本科", "985211或海外名校", "硕士", "博士"]
ORD = ["edu", "income", "house", "car", "hukou"]
ALL = ["height", "age", "edu", "income", "house", "car", "hukou", "city", "weight"]
ZH = {"height": "身高", "age": "年龄", "edu": "学历", "income": "收入", "house": "房", "car": "车", "hukou": "户口或本地", "city": "城市", "weight": "体重"}
OWN = ("本人择偶", "代他人征婚")

_DROPS = Counter()


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or "")).lower()


def quote_ok(q, t):
    q = norm(q)
    return bool(q) and q in t


def money(o):
    """annual income in 万元, or None"""
    if o.get("amount") is None or o.get("unit") is None: return None
    v = o["amount"] * {"元": 1e-4, "千": 0.1, "万": 1.0}[o["unit"]] * (12 if o.get("period") == "月" else 1)
    return v if 0.5 <= v <= 2000 else "bad"


NUMK = {"cm", "age", "birth_year", "amount", "value", "min", "max"}


def num(v):
    m = re.search(r"-?\d+(\.\d+)?", unicodedata.normalize("NFKC", v or ""))
    return float(m.group()) if m else None


def clean(o):
    """schema has no nulls: "" and 未写 mean not written; numbers arrive as strings."""
    return {k: (v if k == "quote" else (num(v) if k in NUMK else (None if v in ("", "未写") else v))) for k, v in o.items()}


def _ok(side, f, o, t):
    """o if it has a value and its quote is verbatim; counts drops."""
    o = clean(o)
    vals = [v for k, v in o.items() if k != "quote" and v is not None]
    if not vals: return None
    if not quote_ok(o.get("quote"), t): _DROPS[(side, f, "quote")] += 1; return None
    return o


def facts(r):
    """(self, want) dicts of cleaned values for one extraction row."""
    t = norm(r["text"])
    s, w = {}, {}
    S, W = r["self"], r["want"]
    o = _ok("self", "height", S["height"], t)
    if o and o["cm"] is not None:
        if 140 <= o["cm"] <= 210: s["height"] = o["cm"]
        else: _DROPS[("self", "height", "range")] += 1
    o = _ok("self", "age", S["age"], t)
    if o:
        by = o["birth_year"]
        if by is not None and by < 100: by += 2000 if by <= 30 else 1900  # "95年" -> 1995, "00后" -> 2000
        a = o["age"] if o["age"] is not None else (r["year"] - by if by else None)
        if a is not None:
            if 16 <= a <= 70: s["age"] = a
            else: _DROPS[("self", "age", "range")] += 1
    o = _ok("self", "edu", S["edu"], t)
    if o and o["tier"]: s["edu"] = EDU.index(o["tier"])
    o = _ok("self", "income", S["income"], t)
    if o:
        m = money(o)
        if m == "bad": _DROPS[("self", "income", "range")] += 1
        elif m is not None: s["income"] = m
    for f, yes in (("house", "有"), ("car", "有"), ("hukou", "本地人或本地户口")):
        o = _ok("self", f, S[f], t)
        if o and o["v"]: s[f] = int(o["v"] == yes)
    o = _ok("self", "city", S["city"], t)
    if o and o["v"]: s["city"] = o["v"]
    o = _ok("self", "weight", S["weight"], t)
    if o and o["value"] is not None:
        kg = o["value"] / 2 if o.get("unit") == "斤" else o["value"]
        if 35 <= kg <= 150: s["weight"] = kg
        else: _DROPS[("self", "weight", "range")] += 1

    o = _ok("want", "height", W["height"], t)
    if o and o["min"] is not None:
        if 140 <= o["min"] <= 210: w["height"] = o["min"]
        else: _DROPS[("want", "height", "range")] += 1
    o = _ok("want", "age", W["age"], t)
    if o and o["kind"]:
        lo, hi = o["min"], o["max"]
        if o["kind"] == "出生年":
            fix = lambda y: None if y is None else (y + (2000 if y <= 30 else 1900) if y < 100 else y)
            lo, hi = fix(lo), fix(hi)
            lo, hi = (r["year"] - hi if hi else None), (r["year"] - lo if lo else None)
        elif o["kind"] == "比征婚主体大的岁数":
            lo, hi = (None, None) if "age" not in s else ((s["age"] + lo) if lo is not None else None, (s["age"] + hi) if hi is not None else None)
        mid = (lo + hi) / 2 if lo is not None and hi is not None else (lo if lo is not None else hi)
        if mid is not None:
            if 16 <= mid <= 70: w["age"] = mid
            else: _DROPS[("want", "age", "range")] += 1
    o = _ok("want", "edu", W["edu"], t)
    if o and o["min_tier"]: w["edu"] = EDU.index(o["min_tier"])
    o = _ok("want", "income", W["income"], t)
    if o:
        m = money(o)
        if m == "bad": _DROPS[("want", "income", "range")] += 1
        elif m is not None: w["income"] = m
    for f, yes in (("house", "要求有"), ("car", "要求有"), ("hukou", "要求本地人或本地户口")):
        o = _ok("want", f, W[f], t)
        if o and o["v"]: w[f] = int(o["v"] == yes)
    o = _ok("want", "city", W["city"], t)
    if o and o["v"]: w["city"] = o["v"]
    o = _ok("want", "weight", W["weight"], t)
    if o and o["max"] is not None: w["weight"] = o["max"]
    return s, w


def cmp(f, a, b):
    """want b vs self a -> 高于 / 持平 / 低于"""
    if f == "income":
        return "高于" if b > a * 1.1 else ("低于" if b < a * 0.9 else "持平")
    return "高于" if b > a else ("低于" if b < a else "持平")


@cache
def rows():
    """noteId -> row with scope, self, want, per-field verdicts and counts. Rows with scope outside OWN keep empty facts."""
    _DROPS.clear()
    out = {}
    if not os.path.exists(PATH): return out
    with open(PATH) as fh:
        for line in fh:
            r = json.loads(line)
            own = r["scope"] in OWN
            s, w = facts(r) if own else ({}, {})
            v = {f: cmp(f, s[f], w[f]) for f in ORD if f in s and f in w}
            c = Counter(v.values())
            place, psrc = (s["city"], "正文") if "city" in s else ((r.get("ip"), "IP属地") if r.get("ip") else (None, None))
            out[r["noteId"]] = dict(nid=r["noteId"], group=r["group"], scope=r["scope"], own=own, self=s, want=w, verdict=v, place=place, place_src=psrc,
                                    n_comp=len(v), n_hi=c["高于"], n_eq=c["持平"], n_lo=c["低于"],
                                    dh=(w["height"] - s["height"]) if "height" in s and "height" in w else None,
                                    da=(w["age"] - s["age"]) if "age" in s and "age" in w else None)
    return out


def drops():
    rows()
    return dict(_DROPS)


def raw_values():
    """count of non-null extracted values among OWN-scope rows (denominator for the drop rate)."""
    n = 0
    if not os.path.exists(PATH): return 0
    with open(PATH) as fh:
        for line in fh:
            r = json.loads(line)
            if r["scope"] not in OWN: continue
            for side in ("self", "want"):
                for f in ALL:
                    if any(v is not None for k, v in clean(r[side][f]).items() if k != "quote"): n += 1
    return n


def quantile(xs, q):
    xs = sorted(xs)
    if not xs: return float("nan")
    i = (len(xs) - 1) * q
    lo = int(i)
    return xs[lo] + (xs[min(lo + 1, len(xs) - 1)] - xs[lo]) * (i - lo)


# ---------------------------------------------------------------- city benchmarks (report/drafts/city_benchmarks.json)
# File shape: {"items": [{city, metric, value, unit, year, scope, source, source_type, url, note}]}; see city_benchmarks.md.
BENCH = os.path.join(os.path.dirname(L.DATA), "report", "drafts", "city_benchmarks.json")
M_PRIV = "城镇私营单位就业人员年平均工资"        # main income line: closer to ordinary young employees
M_NONPRIV = "城镇非私营单位就业人员年平均工资"   # upper reference
M_COLLEGE = "每10万人中大学(大专及以上)文化程度人数"  # 2020 census, all ages: reference only


def _key(name):
    return re.sub(r"(特别行政区|自治区|省|市|地区|自治州)$", "", norm(name or ""))


@cache
def bench_items():
    """(city key, metric) -> item, only items with a numeric value; {} when the file is missing."""
    if not os.path.exists(BENCH): return {}
    out = {}
    for it in json.load(open(BENCH)).get("items", []):
        if it.get("value") is None: continue
        try: float(it["value"])
        except (TypeError, ValueError): continue
        out[(_key(it["city"]), it["metric"])] = it
    return out


def ext(metric, city="全国"):
    """numeric value of one benchmark item, or None."""
    it = bench_items().get((_key(city), metric))
    return float(it["value"]) if it else None


@cache
def bench():
    """{city key: {"priv": 元/年, "nonpriv": 元/年, "college": share 0-1, "reprint": bool}} for cities (not 全国).
    Cities that publish only the 在岗职工 line (武汉, 长沙) get no wage: that line is not comparable with the others.
    reprint = the private wage comes from a media reprint of the yearbook (北京, 上海)."""
    out = {}
    for (c, m), it in bench_items().items():
        if c == "全国": continue
        d = out.setdefault(c, {})
        if m == M_PRIV:
            d["priv"] = float(it["value"]); d["reprint"] = it.get("source_type") != "官方原文"
        elif m == M_NONPRIV: d["nonpriv"] = float(it["value"])
        elif m == M_COLLEGE: d["college"] = float(it["value"]) / 1e5
    return out


def place_bench(place):
    """city benchmark for a free-text place: exact key, else the longest city key contained in the text."""
    b, k = bench(), _key(place)
    if not k or not b: return None
    if k in b: return b[k]
    hit = [c for c in b if c and c in k]
    return b[max(hit, key=len)] if hit else None
