"""v8 claim: for each relationship-script role a note fills (v4 s_pay / s_prove / s_pursue / s_judge not 未涉及), does the
AUTHOR argue that it should be so (主张), complain about / oppose it (抱怨或反对), only describe it (只是描述), or is it
unclear (看不出)? Each judgment carries a verbatim quote; a quote not found in the text sent is dropped and counted.

Why: v4 script records who the post assumes holds a role, not what the author asks for. "Women's posts: the man pays"
and "men's posts: the man pays" can be the same shared default; only the author's own stance tells a demand on the
other side ("the man should pay") from a complaint ("men always have to pay").

Scope: on-topic (v4 on_topic=是) notes of the six groups whose author gender is 女 or 男 and that fill at least one role.

Usage: .venv/bin/python -I analysis/claim_v8.py <cmd>
  count          scope size
  pilot [N=30]   realtime calls on a fixed random sample -> labels_work/pilot_claim.jsonl, printed for review
  submit         batch every in-scope note not yet labelled (resume-safe)
  collect        download ended batches into labels_work/raw_claim.jsonl
  write          build data/claim_v8.jsonl (quote-checked; dropped judgments counted)
  usage          token use and cost
Same de-identification and transport as gap_extract.py (label_haiku.note_input; ant CLI).
"""
import json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "claim1"
BATCHES = f"{WORK}/batches_claim.jsonl"
RAW = f"{WORK}/raw_claim.jsonl"
PILOT = f"{WORK}/pilot_claim.jsonl"
OUT = f"{DATA}/claim_v8.jsonl"

ROLES = {"s_pay": "谁出钱、谁付出物质", "s_prove": "谁要先证明自己（先发照片、先自我介绍、先表现诚意、先拿出条件）",
         "s_pursue": "谁追求、谁主动接近", "s_judge": "谁来评判、挑选、决定合不合格"}
WHO = {"男": "男方", "女": "女方", "双方": "男女双方一起"}
STANCE = ["主张", "抱怨或反对", "只是描述", "看不出"]


@cache
def tv4():
    """topics_v4.table() needs the numbers.py helper namespace (gate, cm_notes)."""
    import importlib.util as u
    root = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
    sp = u.spec_from_file_location("xnum_claim", f"{root}/report/numbers.py")
    m = u.module_from_spec(sp); sp.loader.exec_module(m)
    import topics_v3 as K3; K3.init(vars(m))
    import topics_v4 as K
    return K.table()


def filled(x):
    return [s for s in ROLES if x["script"][s] != "未涉及"]


def in_scope(x):
    return x["on4"] and x["gender"] in ("女", "男") and bool(filled(x))


@cache
def items():
    t = tv4()
    return [it for it in V.note_items() if it[1]["noteId"] in t and in_scope(t[it[1]["noteId"]])]


def text(r):
    """exactly what the model sees (de-identified title, body, author's own comments); quotes are checked against it."""
    return L.note_input(r)


BOOK = """你是社交平台内容研究的标注员。输入是一篇小红书笔记的标题、正文和作者在评论区的发言（如有），以及作者的性别和这篇帖子默认的几个恋爱角色由谁承担（之前的标注已经判好，你不用重判谁承担）。帖子末尾 # 开头的话题标签一律不看。

你的任务：对列出的每个角色，判断作者本人对“这个角色由这一方承担”这件事的态度。不做价值评判，只看文字。
- 主张：作者认为应当如此。包括明确要求或期待对方这样做（“男生请先发照片”“约会当然男生买单”）、赞成这种安排、把它写成自己的择偶条件或做法（征婚帖列出对对方的要求，就是主张由自己一方来挑）。
- 抱怨或反对：作者对这种安排不满、吐槽、反对，或认为不应当如此（“凭什么都要男的出钱”“为什么总要我先证明”）。
- 只是描述：作者只是叙述发生了什么、别人是怎么做的，或在转述、讨论现象，没有表明自己赞成或反对。
- 看不出：文字不足以判断作者的态度。
晒对象、感谢或炫耀对方为自己做了什么，本身只算“只是描述”；作者同时写出“就该这样”“这才是爱”“男生/女生都应该”这类评价时才算“主张”。
作者转述别人的说法，看作者最后站在哪边。拿不准就选“看不出”，不要硬判。

每个角色都要在 quote 里摘一段支撑这个判断的原文（30 字以内，必须是输入里一字不差连续出现的文字）；选“看不出”时 quote 可以留空字符串。摘不出原文就改选“看不出”。"""


def role_lines(x):
    return "\n".join(f"- {s}（{ROLES[s]}）：帖子默认由{WHO[x['script'][s]]}承担" for s in filled(x))


def schema(x):
    one = {"type": "object", "additionalProperties": False, "required": ["stance", "quote"],
           "properties": {"stance": {"type": "string", "enum": STANCE}, "quote": {"type": "string"}}}
    fs = filled(x)
    return {"type": "object", "additionalProperties": False, "required": fs, "properties": {s: one for s in fs}}


def params(x4, r):
    user = f"作者性别：{x4['gender']}\n要判断的角色：\n{role_lines(x4)}\n\n{text(r)}"
    return {"model": MODEL, "max_tokens": 500, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema(x4)}},
            "system": BOOK, "messages": [{"role": "user", "content": user}]}


def parse(msg):
    if msg.get("stop_reason") in ("refusal", "max_tokens"): return None, msg.get("stop_reason")
    try: return json.loads(next(b["text"] for b in msg["content"] if b["type"] == "text")), None
    except Exception as e: return None, f"parse:{e}"[:80]


def call(it):
    cid, x, r = it
    x4 = tv4()[x["noteId"]]
    last = ""
    for attempt in range(4):
        try:
            msg = json.loads(L.ant(["messages", "create"], params(x4, r), timeout=180))
            lab, err = parse(msg)
            u = msg["usage"]
            return dict(id=cid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]], mode="realtime")
        except Exception as e:
            time.sleep(2 * (attempt + 1)); last = str(e)
    return dict(id=cid, label=None, error=f"call:{last}"[:200], usage=[0, 0], mode="realtime")


def pilot(k, seed="claim1"):
    pick = random.Random(seed).sample(items(), k)
    with ThreadPoolExecutor(8) as ex: out = list(ex.map(call, pick))
    with open(PILOT, "w") as f:
        for row in out: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    t = tv4()
    for (cid, x, r), row in zip(pick, out):
        x4 = t[x["noteId"]]
        print(f"=== {cid} {x4['gender']} {x4['group']} {x4['purpose']}\n{L.cut(L.one_line(text(r)), 260)}")
        for s, v in (row["label"] or {}).items():
            ok = qok(v["quote"], text(r))
            print(f"  {s}={x4['script'][s]}  {v['stance']}  {'' if ok else '[QUOTE MISSING] '}{v['quote']}")
        if row["error"]: print("  ERROR", row["error"])


def submit():
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if not b.get("collected"): pending |= set(b["ids"])
    done = L.done_ids(RAW)
    todo = [it for it in items() if it[0] not in done and it[0] not in pending]
    print("in scope", len(items()), "todo", len(todo), "pending", len(pending))
    t = tv4()
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(t[x["noteId"]], r)} for cid, x, r in chunk]}
        out = json.loads(L.ant(["messages:batches", "create"], body, timeout=900))
        L.append(BATCHES, {"batch": out["id"], "ids": [c for c, _, _ in chunk], "at": time.time()})
        print("submitted", out["id"], len(chunk), flush=True)


def collect():
    import subprocess
    if not os.path.exists(BATCHES): return True
    bs = L.rows(BATCHES)
    for b in bs:
        if b.get("collected"): continue
        st = json.loads(L.ant(["messages:batches", "retrieve", "--message-batch-id", b["batch"]]))
        if st["processing_status"] != "ended":
            print(b["batch"], st["processing_status"], st["request_counts"]); continue
        p = subprocess.run(["ant", "messages:batches", "results", "--message-batch-id", b["batch"], "--format", "jsonl"],
                           capture_output=True, text=True, timeout=900)
        if p.returncode: print("results failed", b["batch"], p.stderr[-300:]); continue
        ok = bad = 0
        for line in p.stdout.splitlines():
            if not line.strip(): continue
            res = json.loads(line); cid, rr = res["custom_id"], res["result"]
            if rr["type"] != "succeeded": bad += 1; continue
            m = rr["message"]; lab, err = parse(m)
            L.append(RAW, dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]], mode="batch"))
            ok += lab is not None; bad += lab is None
        b["collected"] = True
        print(b["batch"], "ok", ok, "failed", bad, flush=True)
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)
    return all(b.get("collected") for b in bs)


def norm(s):
    return re.sub(r"\s+", "", s or "")


def qok(q, t):
    q = norm(q).strip("“”\"'…。，,.")
    return bool(q) and q in norm(t)


def write():
    lab, t = L.latest(RAW), tv4()
    n = dropped = judged = 0
    with open(OUT, "w") as f:
        for cid, x, r in items():
            if cid not in lab: continue
            x4, tx, roles = t[x["noteId"]], text(r), {}
            for s in filled(x4):
                v = (lab[cid]["label"] or {}).get(s)
                if v is None: continue
                judged += 1
                st, q = v["stance"], v["quote"]
                if st != "看不出" and not qok(q, tx): st, dropped = "丢弃", dropped + 1  # quote not in the text: judgment discarded
                roles[s] = dict(who=x4["script"][s], stance=st, quote=q)
            f.write(json.dumps(dict(noteId=x["noteId"], cid=cid, group=x4["group"], gender=x4["gender"], model=MODEL, codebook=VERSION,
                                    roles=roles), ensure_ascii=False) + "\n"); n += 1
    print("written", n, "of", len(items()), "| role judgments", judged, "dropped (quote not in text)", dropped)


def usage():
    tot, usd = [0, 0], 0.0
    for p in (RAW, PILOT):
        if os.path.exists(p):
            for r in L.rows(p):
                tot[0] += r["usage"][0]; tot[1] += r["usage"][1]
                usd += (r["usage"][0] * L.PRICE[0] + r["usage"][1] * L.PRICE[1]) / 1e6 * (.5 if r.get("mode") == "batch" else 1)
    print("tokens", tot, "cost $%.3f" % usd)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "count": print("in scope", len(items()))
    elif cmd == "pilot": pilot(int(a[0]) if a else 30, *(a[1:2] or ["claim1"]))
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "usage": usage()
