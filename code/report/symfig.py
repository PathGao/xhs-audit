"""Generate women-vs-men dumbbell figures (class fb-db) from sym.* / v4.* registry ids (ask/gripe = claim_v8 author stance). Output is template HTML with ⟦id⟧ tokens.
Usage: python3 report/drafts/symfig.py <name> [fig_no]   (names: mirror, prem, group:<scope>)"""
import sys

GZ = {"dating": "相亲", "threshold": "门槛", "conflict": "两性对立", "wealth": "炫富", "buddy": "搭子", "relation": "纯感情", "all": "六类合计"}
KEY = '<div class="fb-key"><span><i></i>女作者帖</span><span><i class="ctl"></i>男作者帖</span><span style="margin-left:auto">右列：女 · 男</span></div>\n'
ASK = [("ask.judge", "主张由自己一方来挑"), ("ask.pay", "主张对方出钱"), ("ask.prove", "主张对方先证明自己"), ("ask.pursue", "主张对方主动")]
GRIPE = [("gripe.pay", "抱怨或反对自己一方出钱")]
SAME = [("pay.man", "出钱的是男方"), ("prove.man", "先证明自己的是男方"), ("judge.woman", "评判者是女方"), ("pursue.man", "主动的是男方")]
PREM = [("pt.looks", "对方的外貌条件须达标"), ("pt.pay", "对方承担恋爱开销"), ("pt.pursue", "对方主动追求"), ("pt.prove", "对方先自证、接受审视"),
        ("pt.emo", "对方提供情绪价值"), ("pt.care", "对方承担家务照料")]


def row(lab, f, m, small=""):
    s = f"<small>{small}</small>" if small else ""
    return (f'<div class="lab">{lab}{s}</div><div class="trk"><i class="ln" style="--a:⟦{m}:raw⟧;--b:⟦{f}:raw⟧"></i>'
            f'<i class="pt ctl" style="--v:⟦{m}:raw⟧"></i><i class="pt" style="--v:⟦{f}:raw⟧"></i></div>'
            f'<div class="val"><b>⟦{f}⟧</b>　<small>⟦{m}⟧</small></div>\n')


def sep(text):
    return f'<div class="lab em">{text}</div><div></div><div></div>\n'


def fig(title, sub, body, mx, ticks, cap):
    ax = '<div></div><div class="ax">' + "".join(f'<span style="--v:{t}">{round(t * 100)}%</span>' for t in ticks) + "</div><div></div>\n"
    return (f'<figure><div class="t">{title}</div><div class="m">{sub}</div>\n' + KEY + f'<div class="fb-db" style="--max:{mx}">\n'
            + "".join(body) + ax + f"</div>\n<figcaption>{cap}</figcaption></figure>\n")


def n_small(scope, item):
    return f"女 ⟦sym.{scope}.{item}.f:n⟧ · 男 ⟦sym.{scope}.{item}.m:n⟧ 篇"


def roles(scope, no, title):
    body = [sep("作者主张对方承担（基于作者态度）")] + [row(l, f"sym.{scope}.{k}.f", f"sym.{scope}.{k}.m", n_small(scope, k)) for k, l in ASK]
    body += [sep("作者抱怨自己一方承担")] + [row(l, f"sym.{scope}.{k}.f", f"sym.{scope}.{k}.m", n_small(scope, k)) for k, l in GRIPE]
    body += [sep("帖子默认由谁承担（同向）")] + [row(l, f"sym.{scope}.{k}.f", f"sym.{scope}.{k}.m", n_small(scope, k)) for k, l in SAME]
    cap = (f"<b>图 {no}</b>　数据：本审计抓取 + 模型读帖｜{GZ[scope]}，切题帖，性别看不出的作者不计入｜分母：写到这个角色的帖（上两段再去掉证据句不在原文的判断）｜"
           "上段：作者认为对方应当承担（女作者帖的对方是男方，男作者帖的对方是女方），评判一行是作者主张由自己一方来挑；"
           "中段：作者对自己一方承担表示不满或反对；下段：帖子默认由哪一性别承担，两点重合 = 男女共有同一个默认｜"
           "男作者某行不到 30 篇时只看方向｜层级：结果分析，模型判断，未经人工核对")
    return fig(title, "上段：作者是否主张对方承担；中段：作者是否抱怨自己一方承担；下段：帖子默认由谁承担", body, 1, [0, .25, .5, .75, 1], cap)


def prem(no):
    body = [row(l, f"sym.all.{k}.f", f"sym.all.{k}.m") for k, l in PREM]
    cap = (f"<b>图 {no}</b>　数据：本审计抓取 + 模型读帖｜六类合计｜分母：有经过原文核对的潜台词的切题帖，女作者 ⟦sym.all.pt.pay.f:n⟧ 篇、男作者 ⟦sym.all.pt.pay.m:n⟧ 篇｜"
           "女作者一侧算“对男方”的那条，男作者一侧算“对女方”的那条（如女作者认同“男方身高外貌须达标”、男作者认同“女方外貌年龄决定价值”）｜"
           "男作者一侧多是个位数到几十篇，只看方向｜层级：结果分析，模型判断，未经人工核对")
    return fig("潜台词也一样：女作者对男方的要求，多于男作者对女方的同类要求", "作者认同“对方应当……”的帖占比；女作者的“对方”是男方，男作者的“对方”是女方",
               body, .12, [0, .03, .06, .09, .12], cap)


if __name__ == "__main__":
    name, no = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "N-M")
    if name == "prem": print(prem(no), end="")
    else: print(roles(name.split(":")[1] if ":" in name else "all", no, sys.argv[3] if len(sys.argv) > 3 else "默认相同，主张不同"), end="")
