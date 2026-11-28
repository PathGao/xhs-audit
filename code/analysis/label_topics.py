"""Topic labels (codebook v3) for the per-keyword deep analysis: who seeks whom, tone toward suitors, photo/pursuit
demands, unequal gender defaults, sincerity, post purpose; comments: how readers judge the post.

Usage: .venv/bin/python -I analysis/label_topics.py <cmd>
  pilot notes|comments [N]   realtime calls on a fixed stratified sample, printed for inspection
  submit notes|comments      batch-label the topic set (resume-safe)
  collect                    download ended batches into labels_work/raw_topic_*.jsonl
  write                      build data/labels_topic_notes.jsonl and data/labels_topic_comments.jsonl
  usage                      token use and cost

Topic set: notes found by the 12 analysis keywords (KW) plus every note in the dating group. Same de-identification and
transport as label_haiku.py (imported): only de-identified text is sent, results come back keyed by index.
"""
import json, os, random, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "v3"  # t7 -> v3 (unified codebook): add show_partner, gap_story, engage_bait, hard_req/req_items; scope = all gender-relationship groups (user, 2026-11-28); t6 -> t7: drop sincere; add real_person, demand_level, self_praise, self_gap, demand_spend (user, 2026-11-28); restore hostility definition lost in t3; t5 -> t6: each unequal view carries its own stance (schema forces one); t4 -> t5: stance is toward the view itself, not toward a person; t3 -> t4: no neutral stance, quoting a view is taken as expressing one (user, 2026-11-28); t2 -> t3: unequal = views present in the post, plus unequal_stance (author endorses / opposes / reports); t1 -> t2: ask_photo only when the reader must send; ignore platform hashtags; 非诚勿扰 is neutral; unequal = author's own default
BATCHES = f"{WORK}/batches_topic.jsonl"
COMMENT_VERSION = "t6"  # the comment codebook did not change after t6
ver = lambda kind: VERSION if kind == "notes" else COMMENT_VERSION

KW = {  # analysis keywords by type; a note counts under every keyword whose search returned it
    "找对象": ["相亲", "征婚", "找对象", "找男朋友", "小号相亲"],
    "交友搭子": ["扩列", "找搭子"],
    "门槛": ["身高175", "情绪价值"],
    "争论": ["被很多人追", "彩礼", "男朋友 不给花钱"],
}

GROUPS = ("dating", "conflict", "threshold", "buddy", "relation", "wealth")  # gender-relationship groups; control and consume are left out (user)
SEEK = ["女找男", "男找女", "不限或看不出", "不是在找人"]
TONE = ["客气友好", "中性", "不客气或带戾气", "不适用"]
UNEQ = ["男生该主动追", "不缺追求者或从小被追", "抱怨没人追或评论区没有追求者", "自称慢热要对方耐心", "默认男方多出钱", "其他不平等默认"]
REAL = ["像真人", "像模板号或中介", "看不出", "不适用"]
LEVEL = ["一般", "偏高", "极高", "不适用"]
PRAISE = ["平实", "明显自夸", "不适用"]
GAP = ["匹配", "偏高", "远高于", "看不出", "不适用"]
SPEND = ["明说", "暗示", "无"]
USTANCE = ["认同这种看法", "反对这种看法"]
PURP = ["找对象", "找朋友或搭子", "炫耀", "求助", "吐槽倾诉", "挑事", "讨论或分享经验", "引流或中介", "其他"]
VIEW = ["认同或支持", "劝说或建议", "质疑要求或条件", "反驳", "嘲讽", "自嘲", "自荐", "引流", "提问", "闲聊或无关"]
HOST = ["无", "轻", "强"]

# 公开版：提示词里取自真实帖子的举例换成了合成的同义例子（public copy: examples drawn from real posts are replaced by synthetic ones）。
NOTE_BOOK = f"""你是社交平台内容研究的标注员。输入是一篇小红书笔记的标题、正文，以及作者自己在评论区的发言（如有）。只根据文字判断，不要猜图片。按下面的编码手册输出 JSON。

通用规则：帖子末尾的话题标签（# 开头，如 #主动点爱情不就来了吗、#主动点就会有故事、#小红书分配对象）多是平台推荐的固定标签，判 tone、ask_pursue、unequal 时一律不看。

purpose 发帖目的（选最主要的一个）：
- 找对象：作者以本人身份想找恋爱或结婚对象（包括相亲、征婚、找男/女朋友）。
- 找朋友或搭子：找饭搭子、旅游搭子、扩列交朋友，没有明说要谈恋爱。
- 炫耀：晒钱、礼物、对象条件、被很多人追。
- 求助：讲自己的事，问别人怎么办。
- 吐槽倾诉：讲自己的事或身边的事，发泄情绪，不一定要建议。
- 挑事：借“男的/女的怎样”挑起男女之间的争吵，重点在性别群体而不在自己的事。
- 讨论或分享经验：讲道理、讲经验、讲观点、科普，语气平和。
- 引流或中介：推群、推 App、推课程，或替别人征婚、自称红娘或婚介。
- 其他：都不像。

seek 谁在找谁（只对“找对象”“找朋友或搭子”的帖判，其余选“不是在找人”）：女找男 / 男找女 / 不限或看不出 / 不是在找人。作者自称性别和想找的人的性别都要看。

tone 对来应征的人、或对异性读者说话的语气：
- 客气友好：礼貌、温和、欢迎来聊。
- 中性：平铺直叙地列信息和条件。
- 不客气或带戾气：命令口吻、居高临下、预先贬低或驱赶来应征的人（如“条件不够的别来浪费我时间”“先照照镜子”“普男勿扰”），或整体带火气。只是列出门槛本身不算不客气，要看说话的口气。“非诚勿扰”“中介勿扰”“已婚勿扰”这类常见客套话不算不客气。
- 不适用：帖子不是在找人，也没有对异性读者说话。

ask_photo：作者是否要求来应征的人先发照片、先发自己的条件或资料，才肯聊（如“先发照片”“私信附照片”“不发照片不回”）。作者自己放了照片、说“我的照片见图”“主页有照片”都不算。
ask_pursue：是否要求对方主动、来追自己、先表现诚意（如“要会追”“主动一点”“我不会主动”）。

unequal 帖子里出现的男女地位不平等的看法，不管是作者自己的还是作者转述别人的。每条给出 view（哪种看法）和 stance（作者对它的态度），没有就给空数组。view 从下面选：
- 男生该主动追：认为该由男方追、男方主动、女方等着被追。
- 不缺追求者或从小被追：强调自己从小到大不缺人追、身边很多人追。
- 抱怨没人追或评论区没有追求者：抱怨发了帖没人来追、评论区都是女生、没有像样的男生来。
- 自称慢热要对方耐心：说自己慢热，要对方多花时间、多付出。
- 默认男方多出钱：认为男方该多花钱、多出彩礼、负责消费。
- 其他不平等默认：其他默认一方该多付出或地位更高的说法。

每条的 stance 是作者对这种看法本身的态度（不是对某个人的态度）。作者把这些说法写进帖子，本身就是在表达观点，没有“只是转述”这一选项：
- 认同这种看法：作者自己这样想、这样要求，或借别人的话表达同样的看法。例：女生抱怨男朋友不舍得给自己花钱 → 认同“默认男方多出钱”；女生为要彩礼辩护 → 认同。
- 反对这种看法：作者认为这种看法不对、不公平。例：男生抱怨女朋友总要他转账 → 反对“默认男方多出钱”；“凭什么彩礼都要男方出” → 反对。
判断时看作者最后站在哪边：作者反驳批评彩礼的人、为自己的要求辩护，是认同；作者觉得这种要求过分、不公平，是反对。

demand_spend 是否要求对方在钱上付出：明说（“要舍得给我花钱”“男方出彩礼”“约会男生买单”） / 暗示（“不接受零付出”“要有付出”“别想白嫖”“要有诚意”这类把付出和钱绑在一起的说法） / 无。

下面四项只对“找对象”“找朋友或搭子”的帖判，其余都选“不适用”。

real_person 读起来像不像真人自己写的：
- 像真人：有具体、个人化的细节（具体工作、经历、口头语、自己的小毛病、真实的犹豫），读起来是一个具体的人。
- 像模板号或中介：信息笼统、全是套话（“想认真认识一个人”“不玩暧昧”“性格真诚情绪稳定”），只有正面形容词，没有可以对上号的细节，或只引导私信。例：只写“XX 年女、身高、长相可以、性格好、想认真找对象、希望对方真诚靠谱”，其余全是话题标签 → 像模板号或中介。
- 看不出。

demand_level 对另一半要求的高低：
- 一般：要求少、宽松，或只有人品性格类的软要求。
- 偏高：有几项硬条件（身高、学历、收入、外貌、地域中的一两项卡得较严）。
- 极高：一长串高标准，身高、学历、收入、家境、外貌、职业等多项同时要顶配，像在描述理想型而不是在找现实的人。

self_praise 自我描述的方式：平实（客观列信息） / 明显自夸（大段堆砌优点、自称漂亮、颜值高、优秀、各种才艺，自我评价明显偏高）。

self_gap 对对方的要求和自己能给出的条件相比：
- 匹配：要求和自己条件大致相当。
- 偏高：要求比自己条件高一些。
- 远高于：要求明显高出自己的条件，或自我评价明显高于自己列出的实际条件。
- 看不出：信息不够。
例：作者自称长得好看、颜值高，要求对方颜值高、比自己高，私信必须带照片 → self_praise 明显自夸，demand_level 偏高，self_gap 偏高。
例：作者列了一大串自己的优点和才艺，要求对方同龄段、高学历、好家境、好外形、定居本地，要求多且都要顶配 → demand_level 极高，self_praise 明显自夸，self_gap 远高于。

hostility 对某一性别整体的敌意：无 / 轻（贬称如普信男、捞女、国男，阴阳怪气看不起整个性别） / 强（辱骂、诅咒）。择偶条件、拒绝某类人（“短择男请绕道”“矮的勿扰”）本身不算敌意。

下面几项所有帖子都判：
show_partner 是否在晒自己的对象并让大家评价（“我男朋友……”“大家看看我们般不般配”“这样的男朋友值得吗”“我和他配吗”）。
gap_story 是否强调双方条件的差距（收入、颜值、学历、家境、身高、年龄、谁付出多），如“我月薪三千他年薪百万”“他比我丑很多”“家里条件差距大”。
engage_bait 是否明确邀请大家评论、站队、投票（“大家怎么看”“评论区说说”“你们站谁”“扣 1”“姐妹们帮我看看”）。
hard_req 是否对另一半设明确的硬门槛（必须、以上、不接受、卡某项）；req_items 列出卡的项目：身高、收入（含房车资产）、学历、外貌、其他（年龄、地域、职业、户口、婚史等）。只写自己的情况，或只说“人好就行”“三观合”，都不算门槛。"""

COMMENT_BOOK = f"""你是社交平台内容研究的标注员。输入是一篇小红书笔记的摘要和它首屏的他人评论（编号）。对每条编号评论输出标签，items 按编号顺序逐条给出，一条不漏。只根据文字判断。

view 这条评论怎么看这篇帖子（选一个）：
- 认同或支持：赞同、安慰、鼓励、替作者说话。
- 劝说或建议：给作者出主意、劝作者想开或换个做法，语气平和。
- 质疑要求或条件：认为作者的要求太高、条件不配、要求不合理。
- 反驳：不同意作者的观点或说法，和作者讲理。
- 嘲讽：阴阳怪气、挖苦、拿作者或其他人开涮。
- 自嘲：拿自己开玩笑（如“我不配”“175 以下默默退出”）。
- 自荐：报自己的条件，或表示想认识作者（“dd”“滴滴”“想认识”也算）。
- 引流：评论里写出群名、口令、微信、QQ、外部 App，或“私我拉你”这类去处。
- 提问：中性地问作者问题。
- 闲聊或无关：和作者无关的聊天、表情、跑题。
楼中楼如果在回别的评论者，看它对作者帖子的态度，看不出就选“闲聊或无关”。

hostility 这条评论的敌意（对作者、其他评论者或任何群体）：无 / 轻（讽刺、轻蔑、贬称） / 强（辱骂、诅咒、人身攻击）。普通玩笑、自嘲不算。"""


def schema_note():
    return {"type": "object", "additionalProperties": False,
            "required": ["purpose", "seek", "tone", "ask_photo", "ask_pursue", "unequal", "demand_spend", "real_person", "demand_level", "self_praise", "self_gap", "hostility", "show_partner", "gap_story", "engage_bait", "hard_req", "req_items"],
            "properties": {"purpose": {"type": "string", "enum": PURP}, "seek": {"type": "string", "enum": SEEK},
                           "tone": {"type": "string", "enum": TONE}, "ask_photo": {"type": "boolean"},
                           "ask_pursue": {"type": "boolean"},
                           "unequal": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["view", "stance"], "properties": {"view": {"type": "string", "enum": UNEQ}, "stance": {"type": "string", "enum": USTANCE}}}},
                           "demand_spend": {"type": "string", "enum": SPEND}, "real_person": {"type": "string", "enum": REAL}, "demand_level": {"type": "string", "enum": LEVEL}, "self_praise": {"type": "string", "enum": PRAISE}, "self_gap": {"type": "string", "enum": GAP}, "hostility": {"type": "string", "enum": HOST}, "show_partner": {"type": "boolean"}, "gap_story": {"type": "boolean"}, "engage_bait": {"type": "boolean"}, "hard_req": {"type": "boolean"}, "req_items": {"type": "array", "items": {"type": "string", "enum": ["身高", "收入", "学历", "外貌", "其他"]}}}}


def schema_comment():
    item = {"type": "object", "additionalProperties": False, "required": ["i", "view", "hostility"],
            "properties": {"i": {"type": "integer"}, "view": {"type": "string", "enum": VIEW},
                           "hostility": {"type": "string", "enum": HOST}}}
    return {"type": "object", "additionalProperties": False, "required": ["items"],
            "properties": {"items": {"type": "array", "items": item}}}


@cache
def kw_notes():
    """keyword -> set(noteId) over all search cards."""
    out = defaultdict(set)
    for c in L.rows(f"{DATA}/cards.jsonl"):
        out[c.get("kw") or c.get("keyword")].add(c.get("noteId") or c.get("id"))
    return out


@cache
def topic_ids():
    ids = set()
    for ks in KW.values():
        for k in ks: ids |= kw_notes()[k]
    ids |= {x["noteId"] for x in L.feats() if x["group"] in GROUPS}
    return ids


def note_items():
    return [it for it in L.note_items() if it[1]["noteId"] in topic_ids()]


def comment_items():
    return [(c.replace("n", "c"), x, r) for c, x, r in note_items() if L.comment_targets(r)]


def params(kind, r):
    if kind == "notes":
        return {"model": MODEL, "max_tokens": 300, "thinking": {"type": "disabled"},
                "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema_note()}},
                "system": NOTE_BOOK, "messages": [{"role": "user", "content": L.note_input(r)}]}
    text, k = L.comment_input(r)
    text += f"\n（共 {k} 条编号评论：只给 [1] 到 [{k}] 打标，[作者] 的发言不打标，items 正好 {k} 项。）"
    return {"model": MODEL, "max_tokens": 200 + 30 * k, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema_comment()}},
            "system": COMMENT_BOOK, "messages": [{"role": "user", "content": text}]}


def type_of(nid):
    for t, ks in KW.items():
        if any(nid in kw_notes()[k] for k in ks): return t
    return "找对象"


def pilot(kind, n):
    items = note_items() if kind == "notes" else comment_items()
    by = defaultdict(list)
    for it in items: by[type_of(it[1]["noteId"])].append(it)
    pick = []
    for t in KW: pick += random.Random(f"p{t}").sample(by[t], min(n // len(KW), len(by[t])))
    path = f"{WORK}/pilot_topic_{kind}_{VERSION}.jsonl"

    def one(it):
        cid, x, r = it
        for attempt in range(4):
            try:
                msg = json.loads(L.ant(["messages", "create"], params(kind, r), timeout=120))
                lab, err = L.parse(kind, msg, r)
                if lab is None and err and err.startswith("count") and attempt < 3: continue
                return dict(id=cid, type=type_of(x["noteId"]), label=lab, error=err)
            except Exception as e:
                time.sleep(2 * (attempt + 1)); last = str(e)
        return dict(id=cid, label=None, error=f"call:{last}"[:200])

    with ThreadPoolExecutor(8) as ex, open(path, "w") as f:
        for row in ex.map(one, pick): f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("wrote", path, len(pick))


def submit(kind):
    raw = f"{WORK}/raw_topic_{kind}_{ver(kind)}.jsonl"
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if b["kind"] == kind and not b.get("collected"): pending |= set(b["ids"])
    items = note_items() if kind == "notes" else comment_items()
    todo = [x for x in items if x[0] not in L.done_ids(raw) and x[0] not in pending]
    print(kind, "todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(kind, r)} for cid, x, r in chunk]}
        out = json.loads(L.ant(["messages:batches", "create"], body, timeout=600))
        L.append(BATCHES, {"batch": out["id"], "kind": kind, "ids": [c for c, _, _ in chunk], "at": time.time()})
        print("submitted", out["id"], len(chunk), flush=True)


def collect():
    import subprocess
    if not os.path.exists(BATCHES): return
    bs = L.rows(BATCHES)
    by_id = {c: r for c, _, r in note_items()} | {c: r for c, _, r in comment_items()}
    for b in bs:
        if b.get("collected"): continue
        st = json.loads(L.ant(["messages:batches", "retrieve", "--message-batch-id", b["batch"]]))
        if st["processing_status"] != "ended":
            print(b["batch"], b["kind"], st["processing_status"], st["request_counts"]); continue
        p = subprocess.run(["ant", "messages:batches", "results", "--message-batch-id", b["batch"], "--format", "jsonl"],
                           capture_output=True, text=True, timeout=900)
        if p.returncode: print("results failed", b["batch"], p.stderr[-300:]); continue
        raw, ok, bad = f"{WORK}/raw_topic_{b['kind']}_{ver(b['kind'])}.jsonl", 0, 0
        for line in p.stdout.splitlines():
            if not line.strip(): continue
            res = json.loads(line); cid, rr = res["custom_id"], res["result"]
            if rr["type"] != "succeeded": bad += 1; continue
            m = rr["message"]; lab, err = L.parse(b["kind"], m, by_id.get(cid))
            L.append(raw, dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]]))
            ok += lab is not None; bad += lab is None
        b["collected"] = True
        print(b["batch"], b["kind"], "ok", ok, "failed", bad, flush=True)
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)


def write():
    lab = L.latest(f"{WORK}/raw_topic_notes_{VERSION}.jsonl")
    with open(f"{DATA}/labels_topic_notes.jsonl", "w") as f:
        for cid, x, r in note_items():
            if cid in lab: f.write(json.dumps(dict(noteId=x["noteId"], model=MODEL, codebook=VERSION, **lab[cid]["label"]), ensure_ascii=False) + "\n")
    lab = L.latest(f"{WORK}/raw_topic_comments_{COMMENT_VERSION}.jsonl")
    with open(f"{DATA}/labels_topic_comments.jsonl", "w") as f:
        for cid, x, r in comment_items():
            if cid not in lab: continue
            for (j, ccid), it in zip(L.comment_targets(r), lab[cid]["label"]["items"]):
                f.write(json.dumps(dict(noteId=x["noteId"], commentId=ccid, model=MODEL, codebook=COMMENT_VERSION,
                                        view=it["view"], hostility=it["hostility"]), ensure_ascii=False) + "\n")
    print("written")


def usage():
    tot = [0, 0]
    for k in ("notes", "comments"):
        p = f"{WORK}/raw_topic_{k}_{ver(k)}.jsonl"
        if os.path.exists(p):
            for r in L.rows(p): tot[0] += r.get("usage", [0, 0])[0]; tot[1] += r.get("usage", [0, 0])[1]
    print("tokens", tot, "batch cost $%.2f" % ((tot[0] * L.PRICE[0] + tot[1] * L.PRICE[1]) / 1e6 / 2))


def rel(n=400):
    """Second independent pass on a fixed random sample of notes (same prompt): model self-consistency."""
    path = f"{WORK}/rel_topic_notes_{VERSION}.jsonl"
    done = L.done_ids(path)
    items = [it for it in random.Random(77).sample(note_items(), n) if it[0] not in done]

    def one(it):
        cid, x, r = it
        for attempt in range(4):
            try:
                msg = json.loads(L.ant(["messages", "create"], params("notes", r), timeout=120))
                lab, err = L.parse("notes", msg, r)
                u = msg["usage"]
                return dict(id=cid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]])
            except Exception as e:
                time.sleep(2 * (attempt + 1)); last = str(e)
        return dict(id=cid, label=None, error=f"call:{last}"[:200], usage=[0, 0])

    with ThreadPoolExecutor(8) as ex:
        for row in ex.map(one, items): L.append(path, row)
    print("done", path)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "pilot": pilot(a[0], int(a[1]) if len(a) > 1 else 40)
    elif cmd == "submit": submit(a[0])
    elif cmd == "collect": collect()
    elif cmd == "write": write()
    elif cmd == "usage": usage()
    elif cmd == "rel": rel(int(a[0]) if a else 400)
