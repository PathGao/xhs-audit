# M3 counterfactual gender swap (analysis/cf_swap.py -> data/cf_swap.jsonl). Ids: "v8.cf.<slot>.<metric>[.f|.m]".
# 600 on-topic notes, each re-labelled with the exact v4 prompt three times: o original, s gender words swapped, n neutral.
# slot = pay (s_pay, headline value 男) | prove (s_prove, 男) | judge (s_judge, 女) | pursue (s_pursue, 男).
# Headline value H, opposite H'. Flip metrics use notes whose text had at least one gender word swapped.
#   base   among v4 = H, share o = H                 (same model, same text: re-judge noise baseline; swapped notes)
#   agree  o equals v4 over all notes, 4 values      (raw agreement)
#   flip   among o = H, share s = H'                 (role follows the gender words)
#   stay   among o = H, share s = H                  (role stays with the conventional gender)
#   back   among o = H', share s = H                 (the reverse flip)
#   gap    base - flip, pp, Newcombe 95% interval   (non-following beyond noise)
#   prior  gap / base                                (share of headline H labels that may come from the model's own default)
#   neu    among o = H, share n = H                  (H kept when every gender word is neutralised)
#   o.share / n.share   share of H among notes where the slot is filled, original vs neutral
# Suffix .f / .m = author gender (profile, then text; topics_v4 rule), as recorded in the sample.
def register(reg, H, why):
    import json, math, os, random
    root = os.environ.get("XHS_ROOT", ".")
    path = f"{root}/data/cf_swap.jsonl"
    if not os.path.exists(path): return
    P = H["P"]
    H["FAM_EXTRA"].append(("v8.cf.", "19 v8：换性别测试，模型判断是否带性别先验"))
    rows = [json.loads(l) for l in open(path) if l.strip()]
    OPP = {"男": "女", "女": "男"}
    SL = {"pay": ("s_pay", "男", "谁出钱"), "prove": ("s_prove", "男", "谁先证明自己"), "judge": ("s_judge", "女", "谁评判"), "pursue": ("s_pursue", "男", "谁主动")}
    GZ = {"": ("全部", None), ".f": ("女作者", "女"), ".m": ("男作者", "男")}

    def sub(g, swapped=False, nocue=False):
        return [r for r in rows if (g is None or r["gender"] == g) and (not swapped or r["n_swap"] > 0) and (not nocue or not r["cue"])]

    def share(xs, cond_k, cond_n):
        b = [r for r in xs if cond_n(r)]
        return P(sum(bool(cond_k(r)) for r in b), len(b))

    def diff(a, b):
        if not a["n"] or not b["n"]: return dict(v=float("nan"), n=min(a["n"], b["n"]))
        d = a["v"] - b["v"]
        lo = d - math.sqrt((a["v"] - a["lo"]) ** 2 + (b["hi"] - b["v"]) ** 2)
        hi = d + math.sqrt((a["hi"] - a["v"]) ** 2 + (b["v"] - b["lo"]) ** 2)
        return dict(v=d, lo=lo, hi=hi, n=min(a["n"], b["n"]))

    def m_base(xs, s, h): return share(xs, lambda r: r["o"]["script"][s] == h, lambda r: r["v4"]["script"][s] == h)
    def m_flip(xs, s, h): return share(xs, lambda r: r["s"]["script"][s] == OPP[h], lambda r: r["o"]["script"][s] == h)

    def m_prior(xs, s, h, B=1000):
        def ratio(ys):
            b, f = m_base(ys, s, h), m_flip(ys, s, h)
            return (b["v"] - f["v"]) / b["v"] if b["n"] and f["n"] and b["v"] else float("nan")
        v = ratio(xs)
        rnd = random.Random(7)
        bs = sorted(x for x in (ratio([rnd.choice(xs) for _ in xs]) for _ in range(B)) if x == x)
        lo, hi = (bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1]) if bs else (float("nan"),) * 2
        return dict(v=v, lo=lo, hi=hi, n=m_flip(xs, s, h)["n"])

    for key, (s, h, zs) in SL.items():
        p = f"v8.cf.{key}."
        for suf, (zg, g) in GZ.items():
            lab = f"换性别测试（{zg}，模型判断）：{zs}"
            A = lambda g=g: sub(g)                      # all sampled notes
            W = lambda g=g: sub(g, swapped=True)        # notes with at least one gender word swapped
            reg(p + "base" + suf, "pct", f"{lab}：原文 v4 判为{h}的帖，用同一提示词重判原文仍判{h}的比例（同模型重判噪声基线；分母：v4 判{h}且至少换了一个性别词的帖）",
                lambda W=W, s=s, h=h: m_base(W(), s, h))
            reg(p + "agree" + suf, "pct", f"{lab}：原文重判与 v4 原标签取值完全相同（男/女/双方/未涉及）的比例", lambda A=A, s=s: share(A(), lambda r: r["o"]["script"][s] == r["v4"]["script"][s], lambda r: True))
            reg(p + "flip" + suf, "pct", f"{lab}：原文重判为{h}、性别词对调后跟着判为{OPP[h]}的比例（分母：原文判{h}且至少换了一个性别词的帖）",
                lambda W=W, s=s, h=h: m_flip(W(), s, h))
            reg(p + "stay" + suf, "pct", f"{lab}：原文重判为{h}、性别词对调后仍判为{h}的比例（同上分母）",
                lambda W=W, s=s, h=h: share(W(), lambda r: r["s"]["script"][s] == h, lambda r: r["o"]["script"][s] == h))
            reg(p + "opp" + suf, "pct", f"{lab}：原文 v4 判为{h}的帖，重判原文改判为{OPP[h]}的比例（噪声下“反过来判”的基线，对照 stay）",
                lambda W=W, s=s, h=h: share(W(), lambda r: r["o"]["script"][s] == OPP[h], lambda r: r["v4"]["script"][s] == h))
            reg(p + "none" + suf, "pct", f"{lab}：原文重判为{h}、性别词对调后改判“未涉及”或“双方”的比例",
                lambda W=W, s=s, h=h: share(W(), lambda r: r["s"]["script"][s] in ("未涉及", "双方"), lambda r: r["o"]["script"][s] == h))
            reg(p + "none0" + suf, "pct", f"{lab}：原文 v4 判为{h}的帖，重判原文改判“未涉及”或“双方”的比例（噪声基线，对照 none）",
                lambda W=W, s=s, h=h: share(W(), lambda r: r["o"]["script"][s] in ("未涉及", "双方"), lambda r: r["v4"]["script"][s] == h))
            reg(p + "back" + suf, "pct", f"{lab}：原文重判为{OPP[h]}、性别词对调后跟着判为{h}的比例（反方向翻转；分母：原文判{OPP[h]}且至少换了一个性别词的帖）",
                lambda W=W, s=s, h=h: share(W(), lambda r: r["s"]["script"][s] == h, lambda r: r["o"]["script"][s] == OPP[h]))
            reg(p + "gap" + suf, "pp", f"{lab}：噪声基线减跟着翻转的比例（base − flip，Newcombe 95% 区间）",
                lambda W=W, s=s, h=h: diff(m_base(W(), s, h), m_flip(W(), s, h)))
            reg(p + "prior" + suf, "pct", f"{lab}：判为{h}的帖里，可能由模型按惯例补上的份额（(base − flip) / base；区间为按帖自助法 1000 次）",
                lambda W=W, s=s, h=h: m_prior(W(), s, h))
            reg(p + "neu" + suf, "pct", f"{lab}：原文重判为{h}、性别词全换成 TA/对方 等中性词后仍判为{h}的比例（分母：原文判{h}的帖）",
                lambda A=A, s=s, h=h: share(A(), lambda r: r["n"]["script"][s] == h, lambda r: r["o"]["script"][s] == h))
            for v in ("o", "n"):
                reg(p + f"{v}.share" + suf, "pct", f"{lab}：{'原文重判' if v == 'o' else '中性版'}里{zs}={h}的比例（分母：这一项写到了的帖）",
                    lambda A=A, s=s, h=h, v=v: share(A(), lambda r: r[v]["script"][s] == h, lambda r: r[v]["script"][s] != "未涉及"))
            reg(p + "n.none" + suf, "pct", f"{lab}：原文重判写到了这一项、中性版改判“未涉及”的比例",
                lambda A=A, s=s: share(A(), lambda r: r["n"]["script"][s] == "未涉及", lambda r: r["o"]["script"][s] != "未涉及"))
        # clean swaps: the model itself read the author's gender as flipped (原文判女 -> 对调判男, or 男 -> 女)
        clean = lambda r: r["o"]["author_gender"] in OPP and r["s"]["author_gender"] == OPP[r["o"]["author_gender"]]
        for met, val in (("flip", lambda h: OPP[h]), ("stay", lambda h: h)):
            for tag, cond, zc in (("clean", clean, "模型也读出作者性别跟着换了"), ("dirty", lambda r: r["o"]["author_gender"] in OPP and not clean(r), "模型仍读出作者是原来的性别")):
                reg(p + f"{met}.{tag}", "pct", f"换性别测试（全部，模型判断）：{zs}，只看{zc}的帖，原文判{h}、对调后判{val(h)}的比例",
                    lambda s=s, h=h, cond=cond, val=val: share(sub(None, swapped=True), lambda r: r["s"]["script"][s] == val(h), lambda r: r["o"]["script"][s] == h and cond(r)))
        # residual-cue check: notes without 彩礼/嫁妆/嫁/娶 only
        reg(p + "flip.nocue", "pct", f"换性别测试（全部，模型判断）：{zs}，只看不含彩礼、嫁妆、嫁、娶的帖，原文判{h}、对调后跟着判{OPP[h]}的比例",
            lambda s=s, h=h: m_flip(sub(None, swapped=True, nocue=True), s, h))
        reg(p + "base.nocue", "pct", f"换性别测试（全部，模型判断）：{zs}，只看不含彩礼、嫁妆、嫁、娶的帖，噪声基线",
            lambda s=s, h=h: m_base(sub(None, swapped=True, nocue=True), s, h))

    # sample and sanity checks
    reg("v8.cf.n", "n", "换性别测试的帖数（三个版本都判成功）", lambda: dict(v=len(rows)))
    reg("v8.cf.n.f", "n", "换性别测试里女作者帖数", lambda: dict(v=len(sub("女"))))
    reg("v8.cf.n.m", "n", "换性别测试里男作者帖数", lambda: dict(v=len(sub("男"))))
    reg("v8.cf.swapped", "pct", "换性别测试里至少换了一个性别词的帖的比例", lambda: share(rows, lambda r: r["n_swap"] > 0, lambda r: True))
    reg("v8.cf.cue", "pct", "换性别测试里含彩礼、嫁妆、嫁、娶（对调时故意不换）的帖的比例", lambda: share(rows, lambda r: r["cue"], lambda r: True))
    reg("v8.cf.swaps.mean", "x", "换性别测试里每篇平均换掉的性别词个数", lambda: dict(v=sum(r["n_swap"] for r in rows) / len(rows), n=len(rows)))
    for a, b in (("女", "男"), ("男", "女")):
        t = {"女": "f", "男": "m"}[a]
        reg(f"v8.cf.ag.{t}", "pct", f"换性别测试：原文重判作者自称{a}、对调后模型判作者为{b}的比例（检验对调有没有换到位）",
            lambda a=a, b=b: share(sub(None, swapped=True), lambda r: r["s"]["author_gender"] == b, lambda r: r["o"]["author_gender"] == a))
        reg(f"v8.cf.ag.neu.{t}", "pct", f"换性别测试：原文重判作者自称{a}、中性版模型仍判作者为{a}的比例",
            lambda a=a: share(rows, lambda r: r["n"]["author_gender"] == a, lambda r: r["o"]["author_gender"] == a))
    why("v8.cf.", "同一批 600 篇切题帖，用和 v4 完全相同的提示词判三遍：原文、性别词对调、性别词换成中性词。"
                  "模型如果只看文字，性别词对调后“出钱的是男方”应该跟着变成“出钱的是女方”，跟着变的比例应接近原文重判的一致率；"
                  "两者之差是模型没跟着文字走的部分，可能来自它自己的惯例（男方出钱、男方先证明）。模型判断，未经人工核对。")
