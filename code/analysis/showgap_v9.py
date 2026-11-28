"""v9 showgap: in posts that show off a partner, compare a couple or ask whether two people match, which side the post
says is "higher" (man / woman / each on some / no gap), on which dimensions, and how the author takes the gap. Each
dimension judgment and the attitude carry a verbatim quote; a quote not found in the text sent is dropped and counted.

Why: researcher view V14 and chapter 6 treat "晒对象、比差距" as one kind of post. Here we ask whether women and men
authors show the same kind of gap, in particular the exchange pattern "man higher on money/family + woman higher on
looks/youth" and its reverse.

Scope: v3 on_topic notes of the six groups with v3 show_partner or gap_story true, or v3 purpose 求评判般配.
Purpose 晒 alone is left out: without show_partner/gap_story it is mostly showing money, gifts or daily life.

Usage: .venv/bin/python -I analysis/showgap_v9.py <cmd>
  count          scope size by group and author gender
  pilot [N=30]   realtime calls on a fixed random sample -> labels_work/pilot_showgap.jsonl, printed for review
  submit         batch every in-scope note not yet labelled (resume-safe)
  collect        download ended batches into labels_work/raw_showgap.jsonl
  write          build data/showgap_v9.jsonl (quote-checked; dropped judgments counted)
  usage          token use and cost
Same de-identification and transport as gap_extract.py (label_haiku.note_input; ant CLI).
"""
import json, os, random, re, sys, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "showgap2"
BATCHES = f"{WORK}/batches_showgap.jsonl"
RAW = f"{WORK}/raw_showgap.jsonl"
PILOT = f"{WORK}/pilot_showgap.jsonl"
OUT = f"{DATA}/showgap_v9.jsonl"

DIMS = {"money": "钱与收入", "family": "家境", "edu_job": "学历职业", "looks": "外貌", "height": "身高",
        "younger": "年龄更年轻", "personality": "性格情绪", "other": "其他"}
SIDE = ["男方", "女方", "没提到"]
HIGHER = ["男方高出", "女方高出", "各有高低", "没有差距"]
ATT = ["炫耀", "担心", "求评价", "吐槽", "中性"]
COUPLE = ["作者和自己的对象或配偶", "作者和相亲对象、追求者或前任", "别人的一对（朋友、亲戚、网友、名人）", "泛谈男女，没有具体的一对", "看不出"]


@cache
def _num():
    """topics_v3/v4 tables need the numbers.py helper namespace (gate, cm_notes)."""
    import importlib.util as u
    root = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
    sp = u.spec_from_file_location("xnum_showgap", f"{root}/report/numbers.py")
    m = u.module_from_spec(sp); sp.loader.exec_module(m)
    import topics_v3 as K3; K3.init(vars(m))
    return m


@cache
def tv3():
    _num()
    import topics_v3 as K3
    return K3.table()


@cache
def tv4():
    _num()
    import topics_v4 as K
    return K.table()


def gender(nid):
    """topics_v4 gender (profile, else stated in text); notes without a v4 row fall back to the v3 profile gender."""
    x4 = tv4().get(nid)
    if x4: return x4["gender"]
    g = tv3()[nid]["gender"]
    return g if g in ("女", "男") else "不清楚"


def in_scope(x):
    return x["on_topic"] and (x["show_partner"] or x["gap_story"] or x["purpose"] == "求评判般配")


@cache
def items():
    t = tv3()
    return [it for it in V.note_items() if it[1]["noteId"] in t and in_scope(t[it[1]["noteId"]])]


def text(r):
    """exactly what the model sees (de-identified title, body, author's own comments); quotes are checked against it."""
    return L.note_input(r)


BOOK = """你是社交平台内容研究的信息抽取员。输入是一篇小红书笔记的标题、正文和作者在评论区的发言（如有）。这些帖子在晒对象、比较两个人的条件，或让大家评价两个人配不配。帖子末尾 # 开头的话题标签一律不看。不做价值评判，只看文字明写的内容，不从照片、语气里推测。

couple 帖子里被比较的是哪一对：
- 作者和自己的对象或配偶（男女朋友、老公老婆、暧昧对象）
- 作者和相亲对象、追求者或前任
- 别人的一对（朋友、亲戚、网友、名人）
- 泛谈男女，没有具体的一对（讲“男生/女生一般怎样”）
- 看不出
couple_quote：支撑这个判断的原文（30 字以内）。

dims 八个维度，每个维度判“这一对里在这一项上高出的一方”：男方 / 女方 / 没提到。“高出”的意思是：钱与收入更多、家境更好、学历或职业更好、外貌更好看、身高更高、年龄更年轻、性格情绪更好（更温柔、更稳定、更会照顾人）、其他方面更好（在 other_what 里用不超过 10 个字写是什么）。
只有文字写出或明确表达两人在这一项上不一样时才判男方或女方（“他月薪3万我才5千”“我比他好看”“他家里条件比我好很多”“他比我小5岁”）。只写一方的情况、没有和另一方对比的（“男朋友给我转了5200”“他很帅”）判“没提到”。送礼物、转账、买单、请客本身不算钱与收入高出，除非文字同时写了两人收入或财力的对比。家境指父母、家庭的经济和社会条件；本人收入算钱与收入。
每个判了男方或女方的维度都要附 quote：从输入原文里一字不差地复制一段连续文字（30 字以内），必须包含这个判断的出处。判“没提到”时 quote 填空字符串。摘不出原文就改判“没提到”。

higher 总的来看哪一方高出：男方高出 / 女方高出 / 各有高低（不同维度各有一方高出）/ 没有差距（没写出差距，或写明两人差不多）。higher_quote：支撑的原文（选“没有差距”时可以留空字符串）。

attitude 作者对这个差距（没有差距时对这段关系）的态度，选最主要的一个：
- 炫耀：展示对方给的好处或自己占的优势，带得意、满足。
- 担心：担心差距会影响关系、配不上、被看不起、未来怎么办。
- 求评价：问大家配不配、值不值、该不该继续，自己没有明确倾向。
- 吐槽：对对方或这种差距不满、抱怨。
- 中性：只是讲述或讨论，看不出以上倾向。
attitude_quote：支撑的原文（30 字以内，必须是输入里一字不差连续出现的文字，不要跨过标题和正文的分界）；选“中性”时可以留空字符串。摘不出原文就改选“中性”。

比较的不是一男一女（同性的一对、两个相亲对象或两个候选人二选一、看不出男女），dims 一律判“没提到”，higher 选“没有差距”。"""


def _f(props):
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def schema():
    S = {"type": "string"}
    E = lambda xs: {"type": "string", "enum": xs}
    dim = _f({"side": E(SIDE), "quote": S})
    return _f({"couple": E(COUPLE), "couple_quote": S,
               "dims": _f({k: dim for k in DIMS}), "other_what": S,
               "higher": E(HIGHER), "higher_quote": S,
               "attitude": E(ATT), "attitude_quote": S})


SCH = schema()


def params(r):
    return {"model": MODEL, "max_tokens": 900, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCH}},
            "system": BOOK, "messages": [{"role": "user", "content": text(r)}]}


def parse(msg):
    if msg.get("stop_reason") in ("refusal", "max_tokens"): return None, msg.get("stop_reason")
    try: return json.loads(next(b["text"] for b in msg["content"] if b["type"] == "text")), None
    except Exception as e: return None, f"parse:{e}"[:80]


def call(it):
    cid, x, r = it
    last = ""
    for attempt in range(4):
        try:
            msg = json.loads(L.ant(["messages", "create"], params(r), timeout=180))
            lab, err = parse(msg)
            u = msg["usage"]
            return dict(id=cid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]], mode="realtime")
        except Exception as e:
            time.sleep(2 * (attempt + 1)); last = str(e)
    return dict(id=cid, label=None, error=f"call:{last}"[:200], usage=[0, 0], mode="realtime")


def norm(s):
    return re.sub(r"\s+", "", s or "")


def qok(q, t):
    q = norm(q).strip("“”\"'…。，,.")
    return bool(q) and q in norm(t)


def checked(lab, tx):
    """quote-checked view of one label: dims with a missing quote become 丢弃; direction rebuilt from kept dims."""
    dims, drop = {}, 0
    for k in DIMS:
        v = lab["dims"][k]
        s = v["side"]
        if s != "没提到" and not qok(v["quote"], tx): s, drop = "丢弃", drop + 1
        dims[k] = dict(side=s, quote=v["quote"])
    att = lab["attitude"]
    if att != "中性" and not qok(lab["attitude_quote"], tx): att, drop = "丢弃", drop + 1
    sides = {d["side"] for d in dims.values()} & {"男方", "女方"}
    rule = "各有高低" if len(sides) == 2 else "男方高出" if sides == {"男方"} else "女方高出" if sides == {"女方"} else "没有差距"
    return dict(couple=lab["couple"], couple_quote=lab["couple_quote"], dims=dims, other_what=lab["other_what"],
                higher_model=lab["higher"], higher_quote=lab["higher_quote"], higher=rule,
                attitude=att, attitude_quote=lab["attitude_quote"]), drop


def pilot(k, seed="showgap1"):
    pick = random.Random(seed).sample(items(), k)
    with ThreadPoolExecutor(8) as ex: out = list(ex.map(call, pick))
    with open(PILOT, "w") as f:
        for row in out: f.write(json.dumps(row, ensure_ascii=False) + "\n")
    t = tv3()
    for (cid, x, r), row in zip(pick, out):
        x3, tx = t[x["noteId"]], text(r)
        print(f"=== {cid} {gender(x['noteId'])} {x3['group']} {x3['purpose']}\n{L.cut(L.one_line(tx), 300)}")
        if row["error"] or not row["label"]: print("  ERROR", row["error"]); continue
        c, d = checked(row["label"], tx)
        print(f"  couple={c['couple']} | higher model={c['higher_model']} rule={c['higher']} | att={c['attitude']} 「{c['attitude_quote']}」 drop={d}")
        for k, v in c["dims"].items():
            if v["side"] != "没提到": print(f"    {DIMS[k]}: {v['side']} 「{v['quote']}」")
        if c["other_what"]: print("    other_what:", c["other_what"])


def submit():
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if not b.get("collected"): pending |= set(b["ids"])
    done = L.done_ids(RAW)
    todo = [it for it in items() if it[0] not in done and it[0] not in pending]
    print("in scope", len(items()), "todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(r)} for cid, x, r in chunk]}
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


def write():
    lab, t = L.latest(RAW), tv3()
    n = judged = dropped = 0
    with open(OUT, "w") as f:
        for cid, x, r in items():
            if cid not in lab or not lab[cid].get("label"): continue
            nid, tx = x["noteId"], text(r)
            c, d = checked(lab[cid]["label"], tx)
            judged += sum(v["side"] != "没提到" for v in c["dims"].values()) + (c["attitude"] != "中性")
            dropped += d
            x3 = t[nid]
            f.write(json.dumps(dict(noteId=nid, cid=cid, group=x3["group"], gender=gender(nid), purpose=x3["purpose"],
                                    show_partner=x3["show_partner"], gap_story=x3["gap_story"], model=MODEL, codebook=VERSION,
                                    n_judged=sum(v["side"] != "没提到" for v in c["dims"].values()) + (c["attitude"] != "中性"),
                                    n_dropped=d, **c), ensure_ascii=False) + "\n"); n += 1
    print("written", n, "of", len(items()), "| judgments with a quote", judged, "dropped (quote not in text)", dropped)


def usage():
    tot, usd = [0, 0], 0.0
    for p in (RAW, PILOT, f"{WORK}/pilot_showgap_r0.jsonl"):
        if os.path.exists(p):
            for r in L.rows(p):
                tot[0] += r["usage"][0]; tot[1] += r["usage"][1]
                usd += (r["usage"][0] * L.PRICE[0] + r["usage"][1] * L.PRICE[1]) / 1e6 * (.5 if r.get("mode") == "batch" else 1)
    print("tokens", tot, "cost $%.3f" % usd)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "count":
        t = tv3(); xs = [t[x["noteId"]] for _, x, _ in items()]
        print("in scope", len(xs), Counter(x["group"] for x in xs).most_common(), Counter(gender(x["nid"]) for x in xs))
    elif cmd == "pilot": pilot(int(a[0]) if a else 30, *(a[1:2] or ["showgap1"]))
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "usage": usage()
