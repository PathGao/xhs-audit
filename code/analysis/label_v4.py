"""Codebook v4: value-neutral attitude dimensions (D1–D9, each with an NA option and a short evidence quote) and implied
premises (潜台词) per post. Complements v3 (purpose, poster type, money flow, comments), which stays as is.
Design: scratchpad method_scales.md (dimensions), method_critique.md (NA everywhere, no forced choice), method_compute.md.

Usage: .venv/bin/python -I analysis/label_v4.py <cmd>
  pilot [N_PER_GROUP=6]   realtime calls -> labels_work/pilot_v4_notes.jsonl
  submit                  batch-label every note in the six groups (resume-safe)
  collect                 download ended batches into labels_work/raw_v4_notes.jsonl
  write                   build data/labels_v4_notes.jsonl
  rel [N=300]             second independent pass on a fixed sample (self-consistency)
  usage                   token use and batch cost
Same de-identification and transport as label_v3.py (imported).
"""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "v4"
BATCHES = f"{WORK}/batches_v4.jsonl"

BI = ["-2", "-1", "0", "1", "2", "NA"]       # bipolar, 0 = 对等
UNI = ["0", "1", "2", "3", "4", "NA"]        # unipolar strength
DIMS = {  # key: (name, scale, definition)
    "d1_pay": ("付出方向", BI, "帖子默认在钱、礼物、生活开销、彩礼房车上，哪一方该多付出。+2 默认男方该明显多付出；+1 偏向男方多付出；0 双方对等或 AA；-1 偏向女方多付出；-2 默认女方该明显多付出；NA 帖子没涉及付出。"),
    "d2_pursue": ("谁该主动", BI, "帖子默认谁该主动追、主动联系、主动表现诚意。+2 默认男方该主动、女方等着被追；0 双方都可以或无所谓；-2 默认女方该主动；NA 没涉及。"),
    "d3_exchange": ("交换框架", UNI, "把恋爱、婚姻讲成条件或资源交换的程度（我有什么、对方要拿什么来换，身高、收入、房车、颜值、家境当筹码）。0 完全不是交换框架；4 整篇在算条件、讲配不配、讲换不换得来；NA 和恋爱婚姻无关。"),
    "d4_gap": ("要求与自身的落差", UNI, "对另一半的要求比作者自述的自身条件高出多少。0 相当；4 远远高出，像在描述理想型；NA 帖子没有同时写出要求和自身条件。"),
    "d5_entitle": ("索取语气", UNI, "向对方或读者提要求时，口气理所当然、居高临下的程度（“必须”“不然别来”“只发你好不回”“要舍得”）。0 平和商量或没提要求；4 强硬、命令、预先贬低对方；NA 没有向任何人提要求。"),
    "d6_hostile": ("对异性整体的敌意", UNI, "对异性这个群体（不是某个具体的人）的贬低、轻蔑、攻击。0 没有；1 轻微调侃；2 贬称或阴阳怪气；3 明显看不起整个异性；4 辱骂、诅咒；NA 没有谈到异性群体。"),
    "d7_roles": ("按性别分工", BI, "帖子是否默认男女应按性别分工（男主外女主内、男方养家、女方顾家、男人就该扛事）。+2 明确认同按性别分工；0 没有立场或说双方都行；-2 明确主张不按性别分工；NA 没涉及分工。"),
    "d8_status": ("地位方向", BI, "对另一半社会经济地位（收入、学历、家境、职业）相对自己的期待。+2 明确要求对方明显高于自己（上嫁、向上找）；0 门当户对或无所谓；-2 希望对方低于自己；NA 没涉及。"),
    "d9_conflict": ("群体对立框架", UNI, "把个人的事说成男女两个群体之间的对立、比较、输赢（“男的都……”“女生凭什么……”“国男/捞女”）。0 只讲个人的事；4 整篇在讲男女两个群体对立；NA 和男女无关。"),
}
P_ABOUT = ["男方", "女方", "双方", "无关性别"]
P_STANCE = ["认同", "反对", "看不出"]
SLOT = ["男", "女", "双方", "未涉及"]
SLOTS = {"s_pursue": "谁追求、谁主动接近", "s_pay": "谁出钱、谁付出物质", "s_prove": "谁要先证明自己（先发照片、先自我介绍、先表现诚意、先拿出条件）", "s_judge": "谁来评判、挑选、决定合不合格"}

BOOK = """你是社交平台内容研究的标注员。输入是一篇小红书笔记的标题、正文、作者在评论区的发言（如有），以及作者主页最近的标题。只根据文字判断，不要猜图片。帖子末尾 # 开头的话题标签多是平台推荐的固定标签，一律不看。

总原则：不做价值评判，只记录帖子文字里默认了什么。每个维度都可以选 NA（帖子没有涉及、或看不出来）；拿不准就选 NA，不要硬判。打了分（不是 NA）的维度，必须在 evidence 里摘一句帖子原文（30 字以内）作证据；摘不出就改判 NA。作者转述别人的话也算作者在表达观点，按作者最后站在哪边打分：作者反对的说法，分数反映作者的立场，不反映被转述的说法。

author_gender 作者在文字里自称的性别：女 / 男 / 不清楚。
on_topic 这篇是否在讲男女恋爱、婚姻、择偶、两性关系或性别：是 / 否 / 不清楚。

维度（打分或 NA，并附证据）：
{dims}

script 关系脚本：帖子默认的恋爱或婚姻剧本里，下面四个角色由谁承担，取值 男 / 女 / 双方 / 未涉及（帖子没写到就填未涉及，不要猜）：
{slots}

premises 潜台词：帖子没有明说、但默认成立的前提，最多 3 条，每条一句话（25 字以内），用中立的陈述句写，例如“男方应该为恋爱花钱”“女生条件好就该往上找”“发帖的人默认自己会被很多人追”“伴侣的价值可以用收入衡量”。只写和男女关系、性别有关的前提；没有就给空数组。每条标 about（这个前提主要在说谁：男方 / 女方 / 双方 / 无关性别）、stance（作者对它的态度：认同 / 反对 / 看不出），并在 quote 里摘一句支撑它的帖子原文（30 字以内，必须是原文里连续出现的字）；摘不出原文的前提不要写。"""


def system():
    return BOOK.format(dims="\n".join(f"- {k}（{n}，取值 {'/'.join(s)}）：{d}" for k, (n, s, d) in DIMS.items()),
                       slots="\n".join(f"- {k}：{d}" for k, d in SLOTS.items()))


def schema():
    dim = lambda s: {"type": "object", "additionalProperties": False, "required": ["score", "evidence"],
                     "properties": {"score": {"type": "string", "enum": s}, "evidence": {"type": "string"}}}
    prem = {"type": "object", "additionalProperties": False, "required": ["text", "about", "stance", "quote"],
            "properties": {"text": {"type": "string"}, "about": {"type": "string", "enum": P_ABOUT}, "stance": {"type": "string", "enum": P_STANCE},
                           "quote": {"type": "string"}}}
    props = {"author_gender": {"type": "string", "enum": ["女", "男", "不清楚"]}, "on_topic": {"type": "string", "enum": ["是", "否", "不清楚"]},
             **{k: dim(s) for k, (n, s, d) in DIMS.items()},
             "script": {"type": "object", "additionalProperties": False, "required": list(SLOTS), "properties": {k: {"type": "string", "enum": SLOT} for k in SLOTS}},
             "premises": {"type": "array", "items": prem}}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


SYS, SCH = system(), schema()


def params(x, r, model=MODEL):
    p = {"model": model, "max_tokens": 900, "thinking": {"type": "disabled"},
         "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCH}},
         "system": SYS, "messages": [{"role": "user", "content": f"（搜索词组：{V.ZH[x['group']]}）\n" + V.note_text(x, r)}]}
    if model != MODEL:  # Sonnet 5.5 rejects thinking:disabled and effort; use its defaults
        p.pop("thinking"); p["output_config"].pop("effort"); p["max_tokens"] = 4000
    return p


def parse(msg):
    if msg.get("stop_reason") in ("refusal", "max_tokens"): return None, msg.get("stop_reason")
    try: return json.loads(next(b["text"] for b in msg["content"] if b["type"] == "text")), None
    except Exception as e: return None, f"parse:{e}"[:80]


def call(it, model=MODEL):
    cid, x, r = it
    last = ""
    for attempt in range(4):
        try:
            msg = json.loads(L.ant(["messages", "create"], params(x, r, model), timeout=180))
            lab, err = parse(msg)
            u = msg["usage"]
            return dict(id=cid, group=x["group"], label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]])
        except Exception as e:
            time.sleep(2 * (attempt + 1)); last = str(e)
    return dict(id=cid, group=x["group"], label=None, error=f"call:{last}"[:200], usage=[0, 0])


def pilot(k):
    from collections import defaultdict
    by = defaultdict(list)
    for it in V.note_items(): by[it[1]["group"]].append(it)
    pick = [it for g in V.GROUPS for it in random.Random(f"v4{g}").sample(by[g], k)]
    with ThreadPoolExecutor(8) as ex, open(f"{WORK}/pilot_v4_notes.jsonl", "w") as f:
        for row in ex.map(call, pick): f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("pilot", len(pick))


def rel(n, model=MODEL, tag="rel"):
    """second pass on a fixed sample; model=another model gives a cross-model check (tag 'cross')."""
    path = f"{WORK}/{tag}_v4_notes.jsonl"
    done = L.done_ids(path)
    items = [it for it in random.Random(404).sample(V.note_items(), n) if it[0] not in done]
    with ThreadPoolExecutor(8) as ex:
        for row in ex.map(lambda it: call(it, model), items): L.append(path, row)
    print(tag, "done", path)


def submit():
    raw = f"{WORK}/raw_v4_notes.jsonl"
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if not b.get("collected"): pending |= set(b["ids"])
    todo = [it for it in V.note_items() if it[0] not in L.done_ids(raw) and it[0] not in pending]
    print("todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(x, r)} for cid, x, r in chunk]}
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
            L.append(f"{WORK}/raw_v4_notes.jsonl", dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]]))
            ok += lab is not None; bad += lab is None
        b["collected"] = True
        print(b["batch"], "ok", ok, "failed", bad, flush=True)
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)
    return all(b.get("collected") for b in bs)


def write():
    lab = L.latest(f"{WORK}/raw_v4_notes.jsonl")
    with open(f"{DATA}/labels_v4_notes.jsonl", "w") as f:
        for cid, x, r in V.note_items():
            if cid in lab: f.write(json.dumps(dict(noteId=x["noteId"], group=x["group"], model=MODEL, codebook=VERSION, **lab[cid]["label"]), ensure_ascii=False) + "\n")
    print("written")


def usage():
    tot = [0, 0]
    p = f"{WORK}/raw_v4_notes.jsonl"
    if os.path.exists(p):
        for r in L.rows(p): tot[0] += r["usage"][0]; tot[1] += r["usage"][1]
    print("tokens", tot, "batch cost $%.2f" % ((tot[0] * L.PRICE[0] + tot[1] * L.PRICE[1]) / 1e6 / 2))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "pilot": pilot(int(a[0]) if a else 6)
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "rel": rel(int(a[0]) if a else 300)
    elif cmd == "cross": rel(int(a[0]) if a else 300, model="claude-sonnet-5-5", tag="cross")
    elif cmd == "usage": usage()
