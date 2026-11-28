# A1: does search ranking favour posts with a gender-conflict frame or a "the other side bears it" script?
# Unit: one search card (keyword, note) for opened, on-topic notes with a known author gender. Rank 0 = first.
# y = log(rank+1) (e^beta < 1 means listed earlier) and top20 (linear probability). Keyword fixed effects, author-clustered SE.
# Controls: log likes shown on the card at search time, log fans (profile visit), log note age at search time, video.
# Second spec drops the likes control, because likes can themselves be a result of ranking.
import importlib.util, sys, json, numpy as np, pandas as pd, statsmodels.formula.api as smf
sp = importlib.util.spec_from_file_location("numbers", "report/numbers.py"); N = importlib.util.module_from_spec(sp); sp.loader.exec_module(N)
import topics_v4 as K

def num(s):
    s = str(s or "0").strip()
    try: return float(s[:-1]) * 1e4 if s.endswith("万") else float(s)
    except ValueError: return np.nan

T = K.table(); ns, _ = N.cm_notes(); NB = {n["nid"]: n for n in ns}
CL = {}
for l in open("data/claim_v8.jsonl"):
    r = json.loads(l); CL[r["noteId"]] = r["roles"]
OTHER = {"女": "男", "男": "女"}
rows = []
for l in open("data/cards.jsonl"):
    c = json.loads(l); x = T.get(c["noteId"]); n = NB.get(c["noteId"])
    if x is None or n is None or not x["on4"] or x["gender"] not in OTHER: continue
    me, ot, s = x["gender"], OTHER[x["gender"]], x["script"]
    slot = {"pursue": s["s_pursue"] == ot, "pay": s["s_pay"] == ot, "prove": s["s_prove"] == ot, "judge": s["s_judge"] == me}
    cl = CL.get(c["noteId"], {})
    ask = sum(1 for k, v in cl.items() if v.get("stance") == "主张" and ((k == "s_judge" and v.get("who") == me) or (k != "s_judge" and v.get("who") == ot)))
    d9 = x["dims"]["d9_conflict"]; d6 = x["dims"]["d6_hostile"]
    born = int(c["noteId"][:8], 16) * 1000
    age = max((c["at"] - born) / 864e5, 0.5)
    rows.append(dict(kw=c["kw"], rank=c["rank"], uid=n["uid"], male=int(me == "男"), group=x["group"],
                     d9hi=int(d9 is not None and d9 >= 2), hostile=int(d6 is not None and d6 >= 2),
                     asym=sum(slot.values()), nfill=sum(v != "未涉及" for v in s.values()), ask=int(ask >= 1), claimed=int(c["noteId"] in CL),
                     ll=np.log1p(num(c.get("likes")) if c.get("likes") not in (None, "") else 0), lmiss=int(c.get("likes") in (None, "")), d9na=int(d9 is None), d6na=int(d6 is None), lf=np.log1p(n["feat"]["fans"] or 0), la=np.log(age), video=int(bool(n["feat"]["video"]))))
d = pd.DataFrame(rows).dropna()
d["lr"] = np.log1p(d["rank"]); d["top20"] = (d["rank"] < 20).astype(int)
print(f"cards {len(d)}, notes-authors {d.uid.nunique()}, kw {d.kw.nunique()}, female {int((d.male==0).sum())}, male {int(d.male.sum())}, claim coverage {d.claimed.mean():.0%}")
print("share d9hi f/m", d.groupby("male").d9hi.mean().round(3).to_dict(), "asym>=1", d.groupby("male").asym.apply(lambda v: (v>=1).mean()).round(3).to_dict(), "ask", d[d.claimed==1].groupby("male").ask.mean().round(3).to_dict())

def fit(y, var, sub, ctrl):
    dd = d if sub == "all" else d[d.male == (sub == "m")]
    if var == "ask": dd = dd[dd.claimed == 1]
    if SCORABLE and var == "d9hi": dd = dd[dd.d9na == 0]
    if SCORABLE and var == "hostile": dd = dd[dd.d6na == 0]
    extra = " + nfill" if var == "asym" else ""
    r = smf.ols(f"{y} ~ {var}{extra} + {ctrl} + C(kw)", dd).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd["uid"])[0]})
    b, (lo, hi) = r.params[var], r.conf_int().loc[var]
    return b, lo, hi, r.pvalues[var], int(r.nobs)

SCORABLE = len(sys.argv) > 1
print("scorable-only for d9/d6" if SCORABLE else "NA counted as 0 for d9/d6", "| d9 scorable share", round(1 - d.d9na.mean(), 3), "| likes missing", round(d.lmiss.mean(), 3))
CT = {"likes": "ll + lmiss + lf + la + video", "nolikes": "lf + la + video"}
for cname, ctrl in CT.items():
    print(f"\n=== controls: {cname} ===")
    for var in ("d9hi", "hostile", "asym", "ask"):
        for sub in ("f", "m", "all"):
            b, lo, hi, p, n = fit("lr", var, sub, ctrl + (" + male" if sub == "all" else ""))
            b2, lo2, hi2, p2, _ = fit("top20", var, sub, ctrl + (" + male" if sub == "all" else ""))
            print(f"{var:8s} {sub:3s} n={n:5d}  rank x{np.exp(b):.2f} [{np.exp(lo):.2f},{np.exp(hi):.2f}] p={p:.3f} | top20 {b2*100:+.1f}pp [{lo2*100:+.1f},{hi2*100:+.1f}] p={p2:.3f}")
