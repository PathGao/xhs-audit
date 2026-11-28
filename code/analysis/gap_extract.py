"""v6 gap: extract (not score) the author's own stated conditions and the conditions asked of the partner, field by field,
each value with a verbatim quote. Comparison is done by rules in analysis/gap_compare.py, not by the model.

Scope: on-topic (v4 on_topic=是) notes in dating and threshold, plus relation sub "seek" (征婚外溢), plus every note of the
v4 cross-model sample (analysis/labels_work/cross_v4_notes.jsonl) that Haiku or Sonnet could rate on d4_gap, so the rule
result can be checked against both models.

Usage: .venv/bin/python -I analysis/gap_extract.py <cmd>
  pilot [N=30]   realtime calls on a fixed random sample -> labels_work/pilot_gap.jsonl
  submit         batch every in-scope note not yet extracted (resume-safe)
  collect        download ended batches into labels_work/raw_gap.jsonl
  write          build data/gap_v1.jsonl (keeps the exact text sent, for quote checks)
  usage          token use and batch cost
Same de-identification and transport as label_v4.py (label_haiku.deid via note_input; ant CLI).
"""
import json, os, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "gap1"
BATCHES = f"{WORK}/batches_gap.jsonl"
RAW = f"{WORK}/raw_gap.jsonl"
OUT = f"{DATA}/gap_v1.jsonl"

EDU = ["高中及以下", "大专", "本科", "985211或海外名校", "硕士", "博士"]  # ordered, low -> high
SCOPE = ["本人择偶", "代他人征婚", "泛谈或转述", "没有择偶条件"]
MONEY_UNIT = ["元", "千", "万"]
PERIOD = ["月", "年"]
AGE_KIND = ["岁数", "出生年", "比征婚主体大的岁数"]


@cache
def tv4():
    """topics_v4.table() needs the numbers.py helper namespace (gate, cm_notes)."""
    import importlib.util as u
    root = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
    sp = u.spec_from_file_location("xnum_gap", f"{root}/report/numbers.py")
    m = u.module_from_spec(sp); sp.loader.exec_module(m)
    import topics_v3 as K3; K3.init(vars(m))
    import topics_v4 as K
    return K.table()


def cross_ids():
    """noteIds of the v4 cross sample where Haiku or Sonnet rated d4_gap (not NA)."""
    p = f"{WORK}/cross_v4_notes.jsonl"
    if not os.path.exists(p): return set()
    a, c = L.latest(f"{WORK}/raw_v4_notes.jsonl"), L.latest(p)
    cid2nid = {cid: x["noteId"] for cid, x, r in V.note_items()}
    return {cid2nid[i] for i in c if i in a and (a[i]["label"]["d4_gap"]["score"] != "NA" or c[i]["label"]["d4_gap"]["score"] != "NA")}


def in_scope(x):
    return x["on4"] and (x["group"] in ("dating", "threshold") or (x["group"] == "relation" and x["sub"] == "seek"))


@cache
def items():
    t, cx = tv4(), cross_ids()
    return [it for it in V.note_items() if it[1]["noteId"] in t and (in_scope(t[it[1]["noteId"]]) or it[1]["noteId"] in cx)]


def text(r):
    """exactly what the model sees (de-identified title, body, author's own comments); quotes are checked against it."""
    return L.note_input(r)


BOOK = """你是社交平台内容研究的信息抽取员。输入是一篇小红书笔记的标题、正文和作者在评论区的发言（如有）。你的任务只是把文字里明写的事实抽出来，不打分、不评价、不推测。帖子末尾 # 开头的话题标签一律不看。

scope 这篇帖子里的择偶条件属于谁：
- 本人择偶：作者写自己的条件、为自己找对象提要求。
- 代他人征婚：作者替别人（朋友、亲戚、嘉宾）征婚，写那个人的条件和要求。
- 泛谈或转述：在泛泛讨论“女生/男生要求”、转述别人或网上的要求，没有作者自己（或被介绍的人）真正要找的对象。
- 没有择偶条件：既没写自身条件也没提要求。
“征婚主体”指本人择偶时的作者，或代他人征婚时被介绍的那个人。只有 scope 为前两类时才抽 self 和want；后两类 self 和 want 的所有字段一律按“没写”填。

self 征婚主体自己的条件；want 对另一半的要求（下限或区间）。每个字段都要附 quote：从输入原文里一字不差地复制一段连续的文字（30 字以内），必须包含这个值的出处。原文没写的字段：数字填空字符串 ""，选项填“未写”，quote 填空字符串。数字只写阿拉伯数字（如 "175"、"1.2"），不带单位。不要从照片、话题标签、语气里推测；“个子高”“收入稳定”“学历不错”这种没有具体值的说法不抽（学历除外，见下）。

want 只抽作者明确提出的要求或可接受范围。相亲对象、前任、现任、追求者的实际情况不是要求，不抽进 want。

字段：
- height 身高，统一成厘米（“一米七”=170，“1米65”=165，“165”=165）。want 的身高写下限 min 和上限 max（“175以上”min=175、max 留空；“170-180”两者都填）。
- age 年龄。self：写了岁数填 age（岁），写了出生年份或“95年/95后/00后”填 birth_year（四位数，95→1995）；“本人07”“我05”“女06”这类紧跟在自称后的两位数是出生年（07→2007），不是岁数。代他人征婚时，被介绍的人的条件照样抽进 self。want：kind 选 岁数（“25-30岁”）、出生年（“95-98年”，填四位数）、比征婚主体大的岁数（“比我大0-5岁”min=0 max=5；“比我小”用负数；“同龄”min=0 max=0）。
- edu 学历档：高中及以下 / 大专 / 本科 / 985211或海外名校 / 硕士 / 博士。写了具体学校或“985/211/QS前100/海外名校”且是本科层次，选 985211或海外名校；写了研究生学历选硕士或博士。want 填可接受的最低档（“本科及以上”=本科）；列出几档都可以时取其中最低的一档（“本硕博都可以”=本科）；只说“在读”“学生”“同校”、没有学历档的不算学历要求。
- income 收入：amount 照原文数字（“年薪30w”amount=30, unit=万, period=年；“月入8k”amount=8, unit=千, period=月；“税后1.2万/月”amount=1.2, unit=万, period=月）。want 填下限。只抽个人收入，家庭资产、存款、礼金不算。
- house 房：self 填 有 / 无；want 填 要求有 / 明说不要求。“有房有车”两项都算。“父母有房”“家里有房”也算有。
- car 车：同 house。
- hukou 户口或本地：只看原文明说的户口或“本地人/外地人/老家在哪”；长居、工作、读书所在地不算户口（填到 city）。self 填 本地人或本地户口 / 外地人或非本地户口；want 填 要求本地人或本地户口 / 明说不要求。
- city 城市：self 填征婚主体所在城市（原文写什么填什么）；want 填 要求同城或指定城市 / 明说不限 。
- weight 体重：value 照原文数字，unit 斤 或 kg（原文没写单位就填未写）。want 填对方体重上限 max。

拿不准是自身条件还是对对方的要求，就按“没写”填。"""


def _f(props):
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def schema():
    # The API allows at most 16 union-typed parameters, so nothing is nullable: numbers are strings ("" = not written)
    # and every enum has "未写". gap_compare.py parses them.
    N = {"type": "string"}
    E = lambda xs: {"type": "string", "enum": xs + ["未写"]}
    Q = {"type": "string"}
    self_ = _f({"height": _f({"cm": N, "quote": Q}),
                "age": _f({"age": N, "birth_year": N, "quote": Q}),
                "edu": _f({"tier": E(EDU), "quote": Q}),
                "income": _f({"amount": N, "unit": E(MONEY_UNIT), "period": E(PERIOD), "quote": Q}),
                "house": _f({"v": E(["有", "无"]), "quote": Q}),
                "car": _f({"v": E(["有", "无"]), "quote": Q}),
                "hukou": _f({"v": E(["本地人或本地户口", "外地人或非本地户口"]), "quote": Q}),
                "city": _f({"v": N, "quote": Q}),
                "weight": _f({"value": N, "unit": E(["斤", "kg"]), "quote": Q})})
    want = _f({"height": _f({"min": N, "max": N, "quote": Q}),
               "age": _f({"kind": E(AGE_KIND), "min": N, "max": N, "quote": Q}),
               "edu": _f({"min_tier": E(EDU), "quote": Q}),
               "income": _f({"amount": N, "unit": E(MONEY_UNIT), "period": E(PERIOD), "quote": Q}),
               "house": _f({"v": E(["要求有", "明说不要求"]), "quote": Q}),
               "car": _f({"v": E(["要求有", "明说不要求"]), "quote": Q}),
               "hukou": _f({"v": E(["要求本地人或本地户口", "明说不要求"]), "quote": Q}),
               "city": _f({"v": E(["要求同城或指定城市", "明说不限"]), "quote": Q}),
               "weight": _f({"max": N, "unit": E(["斤", "kg"]), "quote": Q})})
    return _f({"scope": {"type": "string", "enum": SCOPE}, "subject_gender": {"type": "string", "enum": ["女", "男", "不清楚"]},
               "self": self_, "want": want})


SCH = schema()


def params(r):
    return {"model": MODEL, "max_tokens": 1200, "thinking": {"type": "disabled"},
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
            return dict(id=cid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]])
        except Exception as e:
            time.sleep(2 * (attempt + 1)); last = str(e)
    return dict(id=cid, label=None, error=f"call:{last}"[:200], usage=[0, 0])


def pilot(k, seed="gap1"):
    pick = random.Random(seed).sample(items(), k)
    with ThreadPoolExecutor(8) as ex, open(f"{WORK}/pilot_gap.jsonl", "w") as f:
        for row in ex.map(call, pick): f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("pilot", len(pick))


def submit():
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if not b.get("collected"): pending |= set(b["ids"])
    todo = [it for it in items() if it[0] not in L.done_ids(RAW) and it[0] not in pending]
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
            L.append(RAW, dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]]))
            ok += lab is not None; bad += lab is None
        b["collected"] = True
        print(b["batch"], "ok", ok, "failed", bad, flush=True)
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)
    return all(b.get("collected") for b in bs)


def write():
    lab = L.latest(RAW)
    n = 0
    with open(OUT, "w") as f:
        for cid, x, r in items():
            if cid in lab:
                f.write(json.dumps(dict(noteId=x["noteId"], cid=cid, group=x["group"], model=MODEL, codebook=VERSION,
                                        year=time.gmtime((r["note"].get("time") or 0) / 1000).tm_year, ip=r["note"].get("ipLocation"), text=text(r), **lab[cid]["label"]),
                                   ensure_ascii=False) + "\n"); n += 1
    print("written", n, "of", len(items()))


def usage():
    tot = [0, 0]
    for p in (RAW, f"{WORK}/pilot_gap.jsonl", f"{WORK}/pilot_gap_r1.jsonl"):
        if os.path.exists(p):
            for r in L.rows(p): tot[0] += r["usage"][0]; tot[1] += r["usage"][1]
    print("tokens", tot, "batch-price cost $%.2f (pilot rows are realtime: at most 2x that part)" % ((tot[0] * L.PRICE[0] + tot[1] * L.PRICE[1]) / 1e6 / 2))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "pilot": pilot(int(a[0]) if a else 30, *(a[1:2] or ["gap1"]))
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "usage": usage()
