# v6 "double standard" test: the same kind of post, written by a woman vs a man — do first-screen comments react differently?
# Post kinds are matched by role, with "the other side" flipped by author gender (a woman asking the man to pay <-> a man
# asking the woman to pay). Comments are not independent, so every rate is a note-level mean (each note weighs the same)
# and every interval is a note-cluster bootstrap. Uses existing labels only (v3 comments, v3/v4 notes), no new model calls.
# Ids: "v6.dbl.<kind>.<metric>.<f|m|d|ds|da|dx|did>" and "v6.dbl.<kind>.top.<metric>.<f|m|d>".
def register(reg, H, why):
    import os
    from functools import cache
    root = os.environ.get("XHS_ROOT", ".")
    if not (os.path.exists(f"{root}/data/labels_v4_notes.jsonl") and os.path.exists(f"{root}/data/labels_v3_comments.jsonl")): return
    import numpy as np
    import topics_v4 as K
    import topics_v3 as K3
    H["FAM_EXTRA"].append(("v6.dbl.", "15 v6：同样的帖，男女作者收到的评论"))
    OPP = {"女": "男", "男": "女"}
    B, SEED = 2000, 20261128
    v3 = lambda x: K3.table()[x["nid"]]
    # (key, label, condition on a v4 note row whose gender is 女 or 男)
    KINDS = [
        ("all", "全部切题帖", lambda x: True),
        ("seek", "征婚帖（发帖目的=找对象）", lambda x: v3(x)["purpose"] == "找对象"),
        ("hardreq", "对另一半设硬门槛的帖", lambda x: v3(x).get("hard_req") is True),
        ("judge", "作者自己当评判方的帖（谁评判=作者的性别）", lambda x: x["script"]["s_judge"] == x["gender"]),
        ("prove", "要对方先证明自己的帖（谁先证明=异性）", lambda x: x["script"]["s_prove"] == OPP[x["gender"]]),
        ("pay", "要对方出钱的帖（谁出钱=异性）", lambda x: x["script"]["s_pay"] == OPP[x["gender"]]),
        ("show", "晒对象或强调双方差距的帖", lambda x: bool(v3(x)["show_partner"] or v3(x)["gap_story"])),
        ("gen", "把异性说成一类人的帖（概括到异性）", lambda x: v3(x).get("generalize") == ("指男" if x["gender"] == "女" else "指女")),
    ]
    SOLICIT = ("应征楼主", "借楼广播自荐", "引流")
    MET = {
        "back": ("给作者撑腰", lambda c: c["act"] == "给作者撑腰"),
        "mock": ("嘲讽", lambda c: c["act"] == "嘲讽"),
        "lower": ("劝作者降标准", lambda c: c["act"] == "劝作者降标准"),
        "fake": ("质疑真假", lambda c: c["act"] == "质疑真假"),
        "fight": ("男女对骂", lambda c: c["act"] == "男女对骂"),
        "host": ("带敌意（轻或强）", lambda c: c["hostility"] != "无"),
        "sa": ("站作者", lambda c: c["stance"] == "站作者"),
        "so": ("站对方（反对作者或站帖里另一方）", lambda c: c["stance"] == "站对方"),
        "sol": ("应征、借楼自荐或引流", lambda c: c["act"] in SOLICIT),
    }
    TOP = ("mock", "host", "sa", "so")

    @cache
    def _num(v):
        """'123' -> 123, '1.4万' -> 14000, anything else -> 0 (same rule as analysis/cmt_v9.py)."""
        import re
        m = re.fullmatch(r"(\d+(?:\.\d+)?)(万?)", str(v or "").strip())
        return int(round(float(m.group(1)) * (10000 if m.group(2) else 1))) if m else 0

    def likes():
        """commentId -> likes, from the same first error-free notes.jsonl rows the labels were made from."""
        out = {}
        for r in H["notes_first"]().values():
            for c in r.get("comments") or []:
                for z in [c] + list(c.get("subs") or []):
                    try: out[z["id"]] = _num(z.get("likes"))
                    except (TypeError, ValueError): out[z["id"]] = 0
        return out

    @cache
    def base():
        return [x for x in K.notes() if x["on4"] and x["gender"] in ("女", "男")]

    def cm(x, solicit=True):
        cs = K3.comments().get(x["nid"], [])
        return cs if solicit else [c for c in cs if c["act"] not in SOLICIT]

    def top(x):
        lk = likes()
        cs = [c for c in cm(x) if lk.get(c["commentId"], 0) > 0]
        if not cs: return None
        return max(cs, key=lambda c: lk.get(c["commentId"], 0))

    def vals(xs, f, mode):
        """per-note value (NaN-free) and group key, for notes that have something to average."""
        v, gr = [], []
        for x in xs:
            if mode == "top":
                t = top(x)
                if t is None: continue
                v.append(float(f(t)))
            else:
                cs = cm(x, solicit=(mode != "dx"))
                if not cs: continue
                v.append(sum(map(f, cs)) / len(cs))
            gr.append(x["group"])
        return np.array(v), np.array(gr)

    def boot_mean(v, rng):
        return v[rng.integers(0, len(v), (B, len(v)))].mean(1)

    def rate(v, rng):
        if len(v) == 0: return dict(v=float("nan"), n=0)
        bs = boot_mean(v, rng)
        return dict(v=float(v.mean()), n=len(v), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))

    def diff(vf, vm, rng):
        if len(vf) == 0 or len(vm) == 0: return dict(v=float("nan"), n=len(vf) + len(vm))
        bs = boot_mean(vm, rng) - boot_mean(vf, rng)
        return dict(v=float(vm.mean() - vf.mean()), n=len(vf) + len(vm), lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))

    def strat(vf, gf, vm, gm, rng):
        """M − F inside each keyword category, averaged with weights = the category's share of male-authored notes."""
        gs = [g for g in sorted(set(gm)) if (gf == g).any()]
        if not gs: return dict(v=float("nan"), n=0)
        w = np.array([(gm == g).sum() for g in gs], float); w /= w.sum()
        pt = sum(wi * (vm[gm == g].mean() - vf[gf == g].mean()) for wi, g in zip(w, gs))
        bs = sum(wi * (boot_mean(vm[gm == g], rng) - boot_mean(vf[gf == g], rng)) for wi, g in zip(w, gs))
        n = int(sum((gf == g).sum() + (gm == g).sum() for g in gs))
        return dict(v=float(pt), n=n, lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))

    @cache
    def compute(kind):
        cond = dict((k, c) for k, _, c in KINDS)[kind]
        rng = np.random.default_rng(SEED)
        xs = [x for x in base() if cond(x)]
        out_ = [x for x in base() if not cond(x)]
        F = [x for x in xs if x["gender"] == "女"]; M = [x for x in xs if x["gender"] == "男"]
        res = dict(nall_f=len(F), nall_m=len(M),
                   ncm_f=sum(bool(cm(x)) for x in F), ncm_m=sum(bool(cm(x)) for x in M),
                   c_f=sum(len(cm(x)) for x in F), c_m=sum(len(cm(x)) for x in M))
        for m, (_, f) in MET.items():
            vf, gf = vals(F, f, "all"); vm, gm = vals(M, f, "all")
            res[m + ".f"], res[m + ".m"] = rate(vf, rng), rate(vm, rng)
            res[m + ".d"] = diff(vf, vm, rng)
            res[m + ".ds"] = strat(vf, gf, vm, gm, rng)
            keep = lambda ys: [y for y in ys if y["tier"] not in ("强", "中")]
            res[m + ".da"] = diff(vals(keep(F), f, "all")[0], vals(keep(M), f, "all")[0], rng)
            res[m + ".dx"] = diff(vals(F, f, "dx")[0], vals(M, f, "dx")[0], rng)
            if kind == "all":
                res[m + ".did"] = dict(v=float("nan"), n=0)
            else:
                of = vals([y for y in out_ if y["gender"] == "女"], f, "all")[0]
                om = vals([y for y in out_ if y["gender"] == "男"], f, "all")[0]
                bs = (boot_mean(vm, rng) - boot_mean(vf, rng)) - (boot_mean(om, rng) - boot_mean(of, rng))
                res[m + ".did"] = dict(v=float((vm.mean() - vf.mean()) - (om.mean() - of.mean())), n=len(vf) + len(vm),
                                       lo=float(np.quantile(bs, .025)), hi=float(np.quantile(bs, .975)))
        for m in TOP:
            f = MET[m][1]
            vf = vals(F, f, "top")[0]; vm = vals(M, f, "top")[0]
            res[f"top.{m}.f"], res[f"top.{m}.m"], res[f"top.{m}.d"] = rate(vf, rng), rate(vm, rng), diff(vf, vm, rng)
        return res

    for kind, lab, _ in KINDS:
        p = f"v6.dbl.{kind}."
        g = lambda key, kind=kind: (lambda: compute(kind)[key])
        reg(p + "n.f", "n", f"{lab}：女作者篇数（切题，作者性别能看出）", (lambda kind=kind: lambda: dict(v=compute(kind)["nall_f"]))())
        reg(p + "n.m", "n", f"{lab}：男作者篇数（切题，作者性别能看出）", (lambda kind=kind: lambda: dict(v=compute(kind)["nall_m"]))())
        reg(p + "ncm.f", "n", f"{lab}：女作者帖里有已打标签首屏评论的篇数", (lambda kind=kind: lambda: dict(v=compute(kind)["ncm_f"]))())
        reg(p + "ncm.m", "n", f"{lab}：男作者帖里有已打标签首屏评论的篇数", (lambda kind=kind: lambda: dict(v=compute(kind)["ncm_m"]))())
        reg(p + "c.f", "n", f"{lab}：女作者帖的已打标签首屏评论条数", (lambda kind=kind: lambda: dict(v=compute(kind)["c_f"]))())
        reg(p + "c.m", "n", f"{lab}：男作者帖的已打标签首屏评论条数", (lambda kind=kind: lambda: dict(v=compute(kind)["c_m"]))())
        for m, (zn, _) in MET.items():
            q = f"{p}{m}."
            reg(q + "f", "pct", f"{lab}：女作者帖首屏评论里“{zn}”的比例（先算每篇的比例再按篇平均；区间按帖 bootstrap）", g(m + ".f"))
            reg(q + "m", "pct", f"{lab}：男作者帖首屏评论里“{zn}”的比例（先算每篇的比例再按篇平均；区间按帖 bootstrap）", g(m + ".m"))
            reg(q + "d", "pp", f"{lab}：“{zn}”比例 男作者 − 女作者（按篇平均；区间按帖 bootstrap）", g(m + ".d"))
            reg(q + "ds", "pp", f"{lab}：“{zn}”男 − 女，先在每个关键词大类内相减，再按男作者帖的大类构成加权（排除大类构成不同的影响）", g(m + ".ds"))
            reg(q + "da", "pp", f"{lab}：“{zn}”男 − 女，去掉引流嫌疑强或中的帖后重算（稳健性）", g(m + ".da"))
            reg(q + "dx", "pp", f"{lab}：“{zn}”男 − 女，分母去掉应征、借楼自荐、引流这三类评论后重算（排除女作者征婚帖自荐多、把其他比例稀释的影响）", g(m + ".dx"))
            if kind != "all":
                reg(q + "did", "pp", f"{lab}：“{zn}”的男女差，减去其余切题帖的男女差（这类帖特有的男女差；区间按帖 bootstrap）", g(m + ".did"))
        for m in TOP:
            zn = MET[m][0]
            q = f"{p}top.{m}."
            reg(q + "f", "pct", f"{lab}：女作者帖里点赞最多的那条首屏评论是“{zn}”的比例（只算有评论被点过赞的帖）", g(f"top.{m}.f"))
            reg(q + "m", "pct", f"{lab}：男作者帖里点赞最多的那条首屏评论是“{zn}”的比例（只算有评论被点过赞的帖）", g(f"top.{m}.m"))
            reg(q + "d", "pp", f"{lab}：点赞最多的评论是“{zn}”的比例 男 − 女（区间按帖 bootstrap）", g(f"top.{m}.d"))
    why("v6.dbl.", "同一类帖按作者性别拆开比评论区。“对方”按作者性别翻转：女作者要男方出钱，对应男作者要女方出钱。评论标签由模型判断，未经人工核对。评论按帖成团，所以先算每篇的比例再按篇平均，区间用按帖重抽（bootstrap，2000 次，固定种子）。男作者少于 30 篇的类只看方向。评论者性别拿不到（首屏评论者里只有极少数能在作者主页表里找到性别），所以说不清嘲讽来自男读者还是女读者。")
