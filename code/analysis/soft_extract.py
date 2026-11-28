"""v8 soft: extract (not score) the soft conditions a post asks of the partner and the soft things the poster (or the person
being introduced) says about themself, each item with a verbatim quote, on the same posts as chapter 11
(data/gap_v1.jsonl). Counting and comparison are rules (rows() below), not the model.

"Soft" = no fixed scale: looks, body, temperament, personality, character/values, emotional care, ambition, job and money
without numbers, family, relationship history, habits and hobbies. Numeric hard fields (height, age, edu tier, income,
house, car, hukou, city, weight) stay in gap_extract.py and are not extracted here.

Usage: .venv/bin/python -I analysis/soft_extract.py <cmd>
  pilot [N=30]   realtime calls on a fixed random sample -> labels_work/pilot_soft.jsonl
  show           print the pilot rows next to the text, for a manual read
  submit         batch every post not yet extracted (resume-safe)
  collect        download ended batches into labels_work/raw_soft.jsonl
  write          build data/soft_v1.jsonl
  usage          token use and batch cost
Input text is the exact de-identified text the chapter 11 extraction saw (gap_v1.jsonl "text"); quotes are checked against it.
"""
import json, os, random, re, sys, time, unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "soft1"
GAP = f"{DATA}/gap_v1.jsonl"
BATCHES = f"{WORK}/batches_soft.jsonl"
RAW = f"{WORK}/raw_soft.jsonl"
PILOT = f"{WORK}/pilot_soft.jsonl"
OUT = f"{DATA}/soft_v1.jsonl"

CATS = ["外貌颜值", "身材体型", "气质形象", "性格脾气", "人品三观与责任担当", "情绪价值与相处", "上进心与能力",
        "工作与经济", "家庭背景", "感情态度与经历", "生活习惯与爱好", "其他"]
TONE = ["长处", "短处或自嘲", "中性陈述"]

BOOK = """你是社交平台内容研究的信息抽取员。输入是一篇小红书笔记的标题、正文和作者在评论区的发言（如有）。你只把文字里明写的“软条件”抽出来，不打分、不评价、不推测。# 开头、[话题] 结尾的话题标签一律不看，也不能当 quote。

“征婚主体”指作者本人；如果作者是替别人（朋友、亲戚、嘉宾）征婚，指被介绍的那个人。

want：征婚主体对想找的另一半提出的软要求或偏好，包括“不要……”“不接受……”。相亲对象、前任、现任、追求者的实际情况不是要求，不抽。泛泛讨论“男生/女生都想要什么”、转述别人的要求，不抽。“颜控”“卡颜”“微卡颜”是对对方外貌的要求，放进 want 的 外貌颜值，不算自我描述。
self：征婚主体对自己的软描述（长相、性格、爱好、家庭等），包括自夸和自嘲。

“软条件”指没有固定刻度的条件。下面这些硬条件一律不抽（另有程序处理）：身高、体重、年龄、出生年、学历或学校、收入金额、有没有房和车、户口、所在城市、同城、异地、地域范围。只说了这些硬条件的句子整句不抽。没有数字的说法要抽：“个子高”“高一点”抽进 身材体型；“收入稳定”“经济条件好”“有稳定工作”“体制内”抽进 工作与经济。
下面这些不是对人的条件，也不抽：中介勿扰、私信要带自我介绍、交换照片、三无号不回、找到就删帖之类的发帖和私信规则。

类目（cat，只能选一个）：
- 外貌颜值：长相、五官、颜值、好看、帅、漂亮、颜控卡颜、皮肤、声音。
- 身材体型：胖瘦、体型、身材管理、肌肉、BMI 正常、“个子高”这类没有数字的说法。
- 气质形象：气质、穿搭、干净清爽、会打扮、爱干净、谈吐形象。
- 性格脾气：性格、脾气、情绪稳定、温柔、开朗、成熟、幽默、内向外向、MBTI、i人e人。
- 人品三观与责任担当：人品、善良、三观、有担当、靠谱、真诚、孝顺、尊重女性/男性、有原则、不渣、顾家。
- 情绪价值与相处：对伴侣怎么样：体贴、会照顾人、愿意陪伴、会哄人、懂浪漫、主动、有分寸感、回消息、沟通好、不冷暴力、给安全感。
- 上进心与能力：上进、努力、有规划、有能力、自律、聪明、有见识。
- 工作与经济：没有具体数字的工作或经济情况：工作稳定、体制内、有事业、经济独立、大方不抠、条件好。
- 家庭背景：家庭和睦、父母明事理、父母有退休金、家境、独生子女、原生家庭。
- 感情态度与经历：认真谈、不短择、奔着结婚、结婚或生育打算、专一、不暧昧不养鱼、恋爱经历、母胎单身、未婚未育、离异。
- 生活习惯与爱好：抽烟喝酒、打游戏、作息、做饭、运动、旅游、宠物、兴趣爱好、共同话题。
- 其他：放不进以上任何一类的软条件。

规则：
1. 一条 = 一个具体说法。“温柔体贴有上进心”拆成三条（性格脾气、情绪价值与相处、上进心与能力），可以共用同一段 quote。
2. 每条附 quote：从输入原文里一字不差地复制一段连续文字（30 字以内），必须包含这一条的出处。
3. self 的每条另填 tone：长处（夸自己或说自己好的地方）、短处或自嘲（说自己的缺点、不足）、中性陈述（只是描述，看不出褒贬，如“i人”“喜欢猫”）。
4. 拿不准是对自己的描述还是对对方的要求，不抽。原文没有的，两个列表留空。不要从照片、话题标签、语气里推测。"""


def schema():
    item = lambda props: {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}
    cat = {"type": "string", "enum": CATS}
    q = {"type": "string"}
    return item({"want": {"type": "array", "items": item({"cat": cat, "quote": q})},
                 "self": {"type": "array", "items": item({"cat": cat, "tone": {"type": "string", "enum": TONE}, "quote": q})}})


SCH = schema()


@cache
def items():
    """(cid, gap row) for every chapter 11 post; same text the chapter 11 extraction saw."""
    return [(r["cid"], r) for r in L.rows(GAP)]


def params(r):
    return {"model": MODEL, "max_tokens": 2000, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCH}},
            "system": BOOK, "messages": [{"role": "user", "content": r["text"]}]}


def parse(msg):
    if msg.get("stop_reason") in ("refusal", "max_tokens"): return None, msg.get("stop_reason")
    try: return json.loads(next(b["text"] for b in msg["content"] if b["type"] == "text")), None
    except Exception as e: return None, f"parse:{e}"[:80]


def call(it):
    cid, r = it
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


def pilot(k, seed="soft1"):
    own = [it for it in items() if it[1]["scope"] in ("本人择偶", "代他人征婚")]
    pick = random.Random(seed).sample(own, k)
    with ThreadPoolExecutor(8) as ex, open(PILOT, "w") as f:
        for row in ex.map(call, pick): f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("pilot", len(pick))


def show():
    g = dict(items())
    for p in L.rows(PILOT):
        r = g[p["id"]]
        print("=" * 80, p["id"], r["scope"], r["subject_gender"]); print(r["text"][:900]); print("-" * 40)
        if not p["label"]: print("ERR", p["error"]); continue
        t = norm(r["text"])
        for side in ("want", "self"):
            for x in p["label"][side]:
                print(f"  {side:4s} {x['cat']:10s} {x.get('tone', ''):6s} {'ok ' if quote_ok(x['quote'], t) else 'BAD'} {x['quote']}")


def submit():
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if not b.get("collected"): pending |= set(b["ids"])
    done = L.done_ids(RAW) if os.path.exists(RAW) else set()
    todo = [it for it in items() if it[0] not in done and it[0] not in pending]
    print("in scope", len(items()), "todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(r)} for cid, r in chunk]}
        out = json.loads(L.ant(["messages:batches", "create"], body, timeout=900))
        L.append(BATCHES, {"batch": out["id"], "ids": [c for c, _ in chunk], "at": time.time()})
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
    lab = L.latest(RAW)
    n = 0
    with open(OUT, "w") as f:
        for cid, r in items():
            if cid in lab and lab[cid]["label"]:
                f.write(json.dumps(dict(noteId=r["noteId"], cid=cid, group=r["group"], model=MODEL, codebook=VERSION,
                                        scope=r["scope"], text=r["text"], **lab[cid]["label"]), ensure_ascii=False) + "\n"); n += 1
    print("written", n, "of", len(items()))


def usage():
    tot = 0.0; tok = [0, 0]
    for p in (RAW, PILOT, f"{WORK}/pilot_soft_r0.jsonl"):
        if os.path.exists(p):
            for r in L.rows(p):
                tok[0] += r["usage"][0]; tok[1] += r["usage"][1]
                tot += (r["usage"][0] * L.PRICE[0] + r["usage"][1] * L.PRICE[1]) / 1e6 * (.5 if r.get("mode") == "batch" else 1)
    print("tokens", tok, "cost $%.3f" % tot)


# ---------------------------------------------------------------- rules (no model): quote check and per-post counts
OWN = ("本人择偶", "代他人征婚")
_DROPS = Counter()
LOOKS_WANT = re.compile("颜控|卡颜")


def norm(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s or "")).lower()


def quote_ok(q, t):
    """verbatim in the text and not a hashtag (the codebook says tags are not read)."""
    q = norm(q)
    return bool(q) and q in t and "[话题]" not in q


@cache
def rows():
    """noteId -> dict(scope, own, want=[(cat, quote)], self=[(cat, tone, quote)], wcat=set, scat=set).
    Items whose quote is not verbatim in the text are dropped and counted (drops()); exact duplicates are merged."""
    _DROPS.clear()
    out = {}
    if not os.path.exists(OUT): return out
    for r in L.rows(OUT):
        t = norm(r["text"])
        w, s = [], []
        for x in r["want"]:
            if not quote_ok(x["quote"], t): _DROPS["want"] += 1; continue
            k = (x["cat"], norm(x["quote"]))
            if k not in w: w.append(k)
        for x in r["self"]:
            if not quote_ok(x["quote"], t): _DROPS["self"] += 1; continue
            if LOOKS_WANT.search(norm(x["quote"])): _DROPS["self_looks_want"] += 1; continue  # "颜控/卡颜" is a want, not a self description
            k = (x["cat"], x["tone"], norm(x["quote"]))
            if k not in s: s.append(k)
        out[r["noteId"]] = dict(nid=r["noteId"], scope=r["scope"], own=r["scope"] in OWN, want=w, self=s,
                                wcat={c for c, _ in w}, scat={c for c, _, _ in s},
                                n_raw=len(r["want"]) + len(r["self"]))
    return out


def drops():
    rows()
    return dict(_DROPS)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "pilot": pilot(int(a[0]) if a else 30, *(a[1:2] or ["soft1"]))
    elif cmd == "show": show()
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "usage": usage()
