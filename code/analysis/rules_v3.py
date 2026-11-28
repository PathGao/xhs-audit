"""Rule-based signals for the v3 analysis (report/drafts/metrics_overview.md A4, A5 and group rules). No model calls.

Usage: imported by analysis/topics_v3.py; `python -I analysis/rules_v3.py` prints counts. Read-only on data/.
  copied_comments()   A4: a comment text (whitespace and emoji tags removed, >= 10 chars) that appears under >= 3 different
                      notes. Returns {noteId: number of such comments under it} and the number of distinct texts.
  service_pattern()   A5: >= 3 short comments by others asking for something (containing 接/求/蹲/想要, <= 8 chars) and an
                      author reply saying it was sent or queued (发你/已分享/查收/不用排队/三连/来啦…). Paid recovery, fortune telling, courses.
  boast_template(t)   wealth: “没什么好炫耀/不是炫耀/不为炫耀” style disclaimer.
  chat_app(t)         conflict: a fake chat-screenshot generator is named in the text or tags.
"""
import re, sys, os
from collections import defaultdict
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L

EMOJI = re.compile(r"\[[^\]]{1,8}\]")
ASK = re.compile(r"接|求|蹲|想要")
SENT = re.compile(r"发你|已发|私你|已私|发了|看私信|私信你|已经发|发过去|已分享|查收|不用排队|三连|来啦|来了")
BOAST = re.compile(r"没什么好炫耀|没什么可炫耀|不是为了炫耀|不为炫耀|不是炫耀|没啥好炫耀")
CHAT = re.compile(r"聊天记录生成|聊天生成器|对话生成器|聊天截图生成|微信对话生成|生成聊天")


def norm(t): return re.sub(r"\s+", "", EMOJI.sub("", t or ""))


@cache
def copied_comments(min_len=10, min_notes=3):
    where = defaultdict(set)
    nf = L.notes_first()
    for nid, r in nf.items():
        for cid, u, t, a, p in L.flat_comments(r):
            if a: continue
            s = norm(t)
            if len(s) >= min_len: where[s].add(nid)
    hot = {s for s, ns in where.items() if len(ns) >= min_notes}
    per = defaultdict(int)
    for nid, r in nf.items():
        for cid, u, t, a, p in L.flat_comments(r):
            if not a and norm(t) in hot: per[nid] += 1
    return dict(per), len(hot)


@cache
def service_pattern():
    out = set()
    for nid, r in L.notes_first().items():
        fc = L.flat_comments(r)
        asks = sum(1 for cid, u, t, a, p in fc if not a and len(norm(t)) <= 8 and ASK.search(norm(t)))
        sent = any(a and SENT.search(t or "") for cid, u, t, a, p in fc)
        if asks >= 3 and sent: out.add(nid)
    return out


def text_of(r):
    n = r["note"]
    return (n.get("title") or "") + "\n" + (n.get("desc") or "")


def boast_template(r): return bool(BOAST.search(text_of(r)))
def chat_app(r): return bool(CHAT.search(text_of(r)))


if __name__ == "__main__":
    per, k = copied_comments()
    print("copied comment texts", k, "notes with any", len(per), "comments", sum(per.values()))
    print("service pattern notes", len(service_pattern()))
    nf = L.notes_first()
    print("boast template", sum(boast_template(r) for r in nf.values()), "chat app", sum(chat_app(r) for r in nf.values()))
