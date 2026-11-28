"""Unified codebook v3 (report/drafts/metrics_overview.md): one note codebook per group (shared core + group extras) and
one comment codebook. Scope: the six gender-relationship groups (dating, conflict, threshold, buddy, relation, wealth).

Usage: .venv/bin/python -I analysis/label_v3.py <cmd>
  pilot [N_PER_GROUP=8]   realtime calls on a fixed sample per group -> labels_work/pilot_v3_notes.jsonl
  submit notes|comments   batch-label everything in scope (resume-safe)
  collect                 download ended batches into labels_work/raw_v3_*.jsonl
  write                   build data/labels_v3_notes.jsonl and data/labels_v3_comments.jsonl
  rel [N=400]             second independent pass on a fixed note sample (self-consistency)
  usage                   token use and batch cost

Sent to the model: de-identified title + body + the author's own comments (as in label_haiku.py), plus up to 15
de-identified titles from the author's recent notes (for poster_type). No ids, nicknames, contact strings, images.
"""
import json, os, random, sys, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L

WORK, DATA, MODEL = L.WORK, L.DATA, L.MODEL
VERSION = "v3"  # v3 pilot 1 -> 2: unequal only when the view is explicitly in the text; 硬门槛 needs an explicit “不回/别来”
BATCHES = f"{WORK}/batches_v3.jsonl"
GROUPS = ("dating", "conflict", "threshold", "buddy", "relation", "wealth")

# ---------------------------------------------------------------- enums
PURP = ["找对象", "找朋友或搭子", "晒", "求评判般配", "吐槽", "求助", "教方法", "科普或讨论", "剧情讨论", "引流或广告", "中介代发", "挑事", "其他"]
POSTER = ["个人", "情感或成长博主", "剧评影视", "专业服务", "推广带货", "中介或红娘", "看不出"]
UNEQ = ["男生该主动追", "不缺追求者或从小被追", "抱怨没人追或评论区没有追求者", "自称慢热要对方耐心", "默认男方多出钱", "花钱才算爱",
        "男方负责给安全感哄忍让", "女方该上嫁", "用收入给男方定价", "女方没收入由男方养", "女方配得感或要价高", "其他不平等默认"]
STANCE = ["认同这种看法", "反对这种看法"]
FLOW = ["男给女", "女给男", "AA或按比例", "互送", "只谈观念", "不涉及"]
GEN = ["指男", "指女", "无"]
HOST = ["无", "轻", "强"]
SEEK = ["女找男", "男找女", "找同性", "不限或看不出", "不是在找人"]
TONE = ["客气友好", "中性", "不客气或带戾气", "不适用"]
GATE = ["无要求", "软要求", "硬门槛", "不适用"]
ASSET = ["无", "对等", "单向", "不适用"]
SPEND = ["明说", "暗示", "无"]
REAL = ["像真人", "像模板号或中介", "看不出", "不适用"]
LEVEL = ["一般", "偏高", "极高", "不适用"]
PRAISE = ["平实", "明显自夸", "不适用"]
GAP = ["匹配", "偏高", "远高于", "看不出", "不适用"]
REQ = ["身高", "收入", "学历", "外貌", "其他"]
ROLE = ["设门槛", "谈门槛", "被门槛卡住的人自述", "只是借词"]
BLAME = ["怪对方或社会", "怪自己要改", "接受或放弃", "看不出", "不适用"]
EMO = ["要别人给", "教自己给", "批评这个词", "只用作标签", "不涉及"]
ROMANCE = ["明说", "暗示", "没有", "不适用"]
PAY = ["AA", "一方出", "没提", "不适用"]
CLAIM = ["对得上", "对不上或夸张", "没有数字"]
C_STANCE = ["站作者", "站对方", "各打五十", "不站队"]
C_ACT = ["应征楼主", "借楼广播自荐", "引流", "嘲讽", "安慰", "劝作者降标准", "给作者撑腰", "羡慕", "质疑真假", "核对数字", "跟晒攀比",
         "男女对骂", "自嘲", "提问", "建议", "闲聊或无关"]

ZH = {"dating": "相亲", "conflict": "两性对立", "threshold": "择偶门槛", "buddy": "交友搭子", "relation": "恋爱关系", "wealth": "炫富"}
ON_TOPIC = {
    "dating": "作者（或替别人）在找恋爱或结婚对象。",
    "conflict": "在谈男女之间的钱、付出、配不配、谁该怎样这类话题。",
    "threshold": "在设、谈或抱怨择偶条件（身高、长相、收入、情绪价值等），或是被这些条件卡住的人在讲自己。",
    "buddy": "在找朋友、找搭子、找人聊天或一起活动。",
    "relation": "在讲恋爱、婚姻或亲密关系里的事或观点。",
    "wealth": "在晒钱、晒礼物、晒对象或伴侣的经济条件，或谈嫁给有钱人这类话题。",
}

# 公开版：提示词里取自真实帖子的举例换成了合成的同义例子（public copy: examples drawn from real posts are replaced by synthetic ones）。
CORE = """你是社交平台内容研究的标注员。输入是一篇小红书笔记的标题、正文、作者自己在评论区的发言（如有），以及作者主页最近几篇笔记的标题。只根据文字判断，不要猜图片。按编码手册输出 JSON。

通用规则：帖子末尾的话题标签（# 开头，如 #主动点爱情不就来了吗、#小红书分配对象）多是平台推荐的固定标签，判语气、要不要对方主动、不平等说法时一律不看。“非诚勿扰”“中介勿扰”这类客套话不算不客气。

on_topic 这篇是否切题：{on_topic}

purpose 发帖目的（选最主要的一个）：找对象 / 找朋友或搭子 / 晒（晒钱、礼物、对象、生活） / 求评判般配（晒对象或双方条件，让大家评价配不配、值不值） / 吐槽（发泄对某人某事的不满） / 求助（讲自己的事问怎么办） / 教方法（教人怎么上嫁、怎么让男方花钱、怎么追人、怎么经营关系） / 科普或讨论（讲观点、讲道理、讲法律和行情） / 剧情讨论（影视、小说） / 引流或广告（推群、推 App、推课、带货、付费咨询） / 中介代发（替别人征婚、自称红娘婚介） / 挑事（借“男的/女的怎样”挑起男女争吵） / 其他。

poster_type 发帖的是什么号（结合帖文和主页标题）：个人（主页是自己的生活，杂而具体） / 情感或成长博主（主页成批发恋爱观、成长、两性知识） / 剧评影视 / 专业服务（律师、心理咨询、婚介机构） / 推广带货（主页在推 App、课程、商品） / 中介或红娘 / 看不出。

unequal 帖子里明确出现的男女地位不平等的看法（不管是作者自己的还是转述的）。每条给 view 和 stance。只有帖子文字里真的写了这种说法才列；大多数帖子没有，给空数组。讲平等、讲双向、讲个人经历而没有涉及男女谁该怎样的，都给空数组。“其他不平等默认”只在说法明确、但不属于前面任何一种时才用。作者把这些说法写进帖子就是在表达观点，没有“只是转述”。view 从下面选：男生该主动追 / 不缺追求者或从小被追 / 抱怨没人追或评论区没有追求者 / 自称慢热要对方耐心 / 默认男方多出钱（彩礼、买单、转账、礼物） / 花钱才算爱（舍不舍得花钱 = 爱不爱） / 男方负责给安全感哄忍让 / 女方该上嫁 / 用收入给男方定价 / 女方没收入由男方养 / 女方配得感或要价高 / 其他不平等默认。
stance 是作者对这种看法本身的态度：认同这种看法（自己这样想、这样要求，或借别人的话表达同样的看法；女生抱怨男友不舍得给自己花钱 → 认同“默认男方多出钱”；为要彩礼辩护 → 认同） / 反对这种看法（觉得不对、不公平；男生抱怨女友总要转账 → 反对）。看作者最后站在哪边。

money_flow 帖子里钱主要从谁流向谁：男给女 / 女给男 / AA或按比例 / 互送 / 只谈观念（讨论该谁出，没有具体的钱） / 不涉及。

generalize 是否把个人遭遇或个别人说成整个性别都这样：指男（“男的都抠”“普信男就是这样”） / 指女（“女的都要钱”“现在的女生配得感太高”） / 无（只说具体的人，或说“有些人”）。

show_partner 是否在晒自己的对象或伴侣并让大家评价（“我男朋友……大家看看”“我们般配吗”“这样的男朋友值得吗”）。
gap_story 是否强调双方条件的差距（收入、颜值、学历、家境、身高、年龄、谁付出多）。
engage_bait 是否明确邀请大家评论、站队、投票（“大家怎么看”“评论区说说”“你们站谁”“姐妹们帮我看看”）。

hostility 对某一性别整体的敌意：无 / 轻（贬称如普信男、捞女、国男，阴阳怪气看不起整个性别） / 强（辱骂、诅咒）。择偶条件、拒绝某类人本身不算敌意。"""

SEEKER = """
下面几项只对在找人的帖判（purpose 为找对象或找朋友或搭子），其余选“不适用”或 false、空数组。
seek 谁在找谁：女找男 / 男找女 / 找同性 / 不限或看不出 / 不是在找人。标题或开头写明的方向优先（“女找男”“找男朋友”就是女找男）。
tone 对来应征的人说话的语气：客气友好 / 中性（平铺直叙列信息） / 不客气或带戾气（命令口吻、居高临下、预先贬低或驱赶来的人，如“条件不够别浪费我时间”“只发你好的不回”“先照照镜子”） / 不适用。只列门槛本身不算不客气。
gate 对来接近的人设的私信门槛：无要求（欢迎来聊，或没提） / 软要求（希望带自我介绍、希望看完要求再来，没说不回） / 硬门槛（文字里明说不带自介或照片不回、只发“你好”不回、不符合条件别来或不回） / 不适用。只写“要求见图”不算硬门槛。
ask_photo 是否要求对方先发照片或条件才肯聊。作者自己放了照片不算。
ask_pursue 是否要求对方主动、来追自己、先表现诚意。
real_person 读起来像不像真人自己写的：像真人（有具体、个人化的细节） / 像模板号或中介（信息笼统、全是套话、只有正面形容词、没有能对上号的细节、只引导私信） / 看不出 / 不适用。例：只写“XX 年女、身高、长相可以、性格好、想认真找对象、希望对方真诚靠谱”，其余全是话题标签 → 像模板号或中介。"""

MATE = """
下面几项看择偶要求（找对象的帖，或设门槛的帖），其余选“不适用”或 false、空数组。
demand_level 对另一半要求的高低：一般（要求少、宽松，或只有人品性格） / 偏高（一两项硬条件卡得较严） / 极高（一长串高标准，身高、学历、收入、家境、外貌多项同时要顶配，像在描述理想型） / 不适用。
self_praise 自我描述：平实 / 明显自夸（大段堆砌优点、自称漂亮颜值高优秀、各种才艺） / 不适用。
self_gap 要求和自己能给出的条件相比：匹配 / 偏高 / 远高于（要求明显高于自己的条件，或自我评价明显高于自己列出的实际条件） / 看不出 / 不适用。
例：自称长得好看、颜值高，要求对方颜值高、比自己高，私信必须带照片 → 明显自夸，偏高，偏高，硬门槛。例：列一大串自己的优点和才艺，要求同龄、高学历、好家境、好外形、定居本地 → 极高，明显自夸，远高于。
hard_req 是否对另一半设明确的硬门槛（必须、以上、不接受、卡某项）；req_items 列出卡的项目：身高 / 收入（含房车资产） / 学历 / 外貌 / 其他（年龄、地域、职业、户口、婚史等）。只说“人好就行”“三观合”不算。
asset_demand 对对方物质条件（房、车、户口、家境、高收入）的要求：无 / 对等（先报自己的家境资产，再要求对方相近） / 单向（要求对方有，自己没报或明显低于要求） / 不适用。
demand_spend 是否要求对方在钱上付出：明说（要舍得给我花钱、男方出彩礼、约会男生买单） / 暗示（“不接受零付出”“要有付出”“要有诚意”这类把付出和钱绑在一起的话） / 无。"""

EXTRA = {
    "dating": SEEKER + MATE,
    "conflict": "",
    "threshold": """
post_role 这篇在门槛话题里是什么角色：设门槛（作者为自己或朋友找对象并写出对对方的条件） / 谈门槛（评论、总结、吐槽别人的择偶条件，自己不在找） / 被门槛卡住的人自述（作者说自己因身高、长相、收入、“普通”被挑剩） / 只是借词（穿搭、变美、励志等，只借了这个词）。
blame 只对“被门槛卡住的人自述”判，其余选“不适用”：怪对方或社会（说门槛不合理、对方太挑） / 怪自己要改（说要穿搭、健身、赚钱） / 接受或放弃 / 看不出 / 不适用。
emo_dir 帖里的“情绪价值”指谁给谁：要别人给（向男友或候选人要） / 教自己给对方 / 批评这个词（说它是单向索取） / 只用作标签 / 不涉及。""" + SEEKER + MATE,
    "buddy": """
romance_intent 这篇“交友、搭子”帖是不是在找恋爱对象：明说（写了想脱单、找对象、处对象） / 暗示（只找异性、要求颜值身高、说“看对眼可以发展”） / 没有（纯活动、纯聊天、只找同性） / 不适用（不是在找人）。
pay_norm 帖里说的花费怎么分：AA / 一方出（要对方请客、或自己请） / 没提 / 不适用。""" + SEEKER,
    "relation": """
paid_service 是否在引向付费服务：情感挽回、复合咨询、算命塔罗、情感课程（帖里推，或明显在让人私信领取、私信咨询）。""",
    "wealth": """
money_claim 帖里的金额、品牌、消费和作者描述的身份、生活对不对得上：对得上 / 对不上或夸张（金额和自述身份明显不符、数字前后矛盾、夸张到像段子或摆拍） / 没有数字。""",
}

COMMENT_BOOK = """你是社交平台内容研究的标注员。输入是一篇小红书笔记的摘要和它首屏的他人评论（编号）。对每条编号评论输出标签，items 按编号顺序逐条给出，一条不漏。只根据文字判断。

stance 这条评论站在哪边：站作者（赞同、安慰、替作者说话） / 站对方（帖里和作者有矛盾的另一方，或反对作者） / 各打五十 / 不站队（无关、提问、自荐等）。

act 这条评论在做什么（选最主要的一个）：
- 应征楼主：冲着作者本人介绍自己、表示想认识（“dd”“滴滴”“想认识”也算）。
- 借楼广播自荐：借这篇帖子给自己征婚，整段介绍自己，不是针对作者（常写“借楼”“楼主优先”）。
- 引流：写出群名、口令、微信、QQ、外部 App，或“私我拉你”“私信领取”这类去处。
- 嘲讽：阴阳怪气、挖苦、拿作者或别人开涮。
- 安慰：安慰作者或被说的人。
- 劝作者降标准：说作者的要求太高、条件配不上要求。
- 给作者撑腰：劝作者别降标准、别向下兼容。
- 羡慕：羡慕、许愿、“我也想要”。
- 质疑真假：怀疑帖子是编的、摆拍的、广告。
- 核对数字：核算或纠正帖里的金额、收入、价格。
- 跟晒攀比：晒自己的同类东西，或比多比少。
- 男女对骂：把话题转成攻击某一性别整体，或和别的评论者按性别对骂。
- 自嘲：拿自己开玩笑（“我不配”“175 以下默默退出”）。
- 提问：中性地问作者问题。
- 建议：给作者出主意，语气平和。
- 闲聊或无关：和作者无关的聊天、表情、跑题。

gender_attrib 是否把个人的事归到性别上（“男的都这样”“女的就是要钱”“他肯定有新人了，男人都一样”）：指男 / 指女 / 无。

hostility 这条评论的敌意（对作者、其他评论者或任何群体）：无 / 轻（讽刺、轻蔑、贬称） / 强（辱骂、诅咒、人身攻击）。普通玩笑、自嘲不算。"""


def s_(enum): return {"type": "string", "enum": enum}


B = {"type": "boolean"}
CORE_PROPS = {"on_topic": B, "purpose": s_(PURP), "poster_type": s_(POSTER),
              "unequal": {"type": "array", "items": {"type": "object", "additionalProperties": False, "required": ["view", "stance"],
                                                     "properties": {"view": s_(UNEQ), "stance": s_(STANCE)}}},
              "money_flow": s_(FLOW), "generalize": s_(GEN), "show_partner": B, "gap_story": B, "engage_bait": B, "hostility": s_(HOST)}
SEEKER_PROPS = {"seek": s_(SEEK), "tone": s_(TONE), "gate": s_(GATE), "ask_photo": B, "ask_pursue": B, "real_person": s_(REAL)}
MATE_PROPS = {"demand_level": s_(LEVEL), "self_praise": s_(PRAISE), "self_gap": s_(GAP), "hard_req": B,
              "req_items": {"type": "array", "items": s_(REQ)}, "asset_demand": s_(ASSET), "demand_spend": s_(SPEND)}
EXTRA_PROPS = {
    "dating": {**SEEKER_PROPS, **MATE_PROPS},
    "conflict": {},
    "threshold": {"post_role": s_(ROLE), "blame": s_(BLAME), "emo_dir": s_(EMO), **SEEKER_PROPS, **MATE_PROPS},
    "buddy": {"romance_intent": s_(ROMANCE), "pay_norm": s_(PAY), **SEEKER_PROPS},
    "relation": {"paid_service": B},
    "wealth": {"money_claim": s_(CLAIM)},
}


def schema_note(g):
    props = {**CORE_PROPS, **EXTRA_PROPS[g]}
    return {"type": "object", "additionalProperties": False, "required": list(props), "properties": props}


def system_note(g):
    return CORE.format(on_topic=ON_TOPIC[g]) + EXTRA[g]


def schema_comment():
    item = {"type": "object", "additionalProperties": False, "required": ["i", "stance", "act", "gender_attrib", "hostility"],
            "properties": {"i": {"type": "integer"}, "stance": s_(C_STANCE), "act": s_(C_ACT), "gender_attrib": s_(GEN), "hostility": s_(HOST)}}
    return {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": item}}}


# ---------------------------------------------------------------- items
@cache
def profiles():
    return {r["userId"]: r for r in L.rows(f"{DATA}/profiles.jsonl")}


def note_text(x, r):
    s = L.note_input(r)
    titles = [L.cut(L.one_line(L.deid(n.get("title") or "")), 40) for n in (profiles().get(x["userId"]) or {}).get("notes") or []
              if n.get("id") != x["noteId"] and (n.get("title") or "").strip()][:15]
    if titles: s += "\n作者主页最近的笔记标题：\n" + "\n".join(f"- {t}" for t in titles)
    return s


def note_items():
    return [it for it in L.note_items() if it[1]["group"] in GROUPS]


def comment_items():
    return [(c.replace("n", "c"), x, r) for c, x, r in note_items() if L.comment_targets(r)]


def params(kind, x, r):
    if kind == "notes":
        g = x["group"]
        return {"model": MODEL, "max_tokens": 600, "thinking": {"type": "disabled"},
                "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema_note(g)}},
                "system": system_note(g), "messages": [{"role": "user", "content": f"（搜索词组：{ZH[g]}）\n" + note_text(x, r)}]}
    text, k = L.comment_input(r)
    text += f"\n（共 {k} 条编号评论：只给 [1] 到 [{k}] 打标，[作者] 的发言不打标，items 正好 {k} 项。）"
    return {"model": MODEL, "max_tokens": 200 + 40 * k, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": schema_comment()}},
            "system": COMMENT_BOOK, "messages": [{"role": "user", "content": text}]}


def call(kind, it):
    cid, x, r = it
    last = ""
    for attempt in range(4):
        try:
            msg = json.loads(L.ant(["messages", "create"], params(kind, x, r), timeout=120))
            lab, err = L.parse(kind, msg, r)
            if lab is None and err and err.startswith("count") and attempt < 3: continue
            u = msg["usage"]
            return dict(id=cid, group=x["group"], label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]])
        except Exception as e:
            time.sleep(2 * (attempt + 1)); last = str(e)
    return dict(id=cid, group=x["group"], label=None, error=f"call:{last}"[:200], usage=[0, 0])


def pilot(k):
    by = defaultdict(list)
    for it in note_items(): by[it[1]["group"]].append(it)
    pick = [it for g in GROUPS for it in random.Random(f"v3{g}").sample(by[g], k)]
    with ThreadPoolExecutor(8) as ex, open(f"{WORK}/pilot_v3_notes.jsonl", "w") as f:
        for row in ex.map(lambda it: call("notes", it), pick): f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("pilot", len(pick))


def rel(n):
    path = f"{WORK}/rel_v3_notes.jsonl"
    done = L.done_ids(path)
    items = [it for it in random.Random(303).sample(note_items(), n) if it[0] not in done]
    with ThreadPoolExecutor(8) as ex:
        for row in ex.map(lambda it: call("notes", it), items): L.append(path, row)
    print("rel done", path)


def submit(kind):
    raw = f"{WORK}/raw_v3_{kind}.jsonl"
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if b["kind"] == kind and not b.get("collected"): pending |= set(b["ids"])
    items = note_items() if kind == "notes" else comment_items()
    todo = [it for it in items if it[0] not in L.done_ids(raw) and it[0] not in pending]
    print(kind, "todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(kind, x, r)} for cid, x, r in chunk]}
        out = json.loads(L.ant(["messages:batches", "create"], body, timeout=900))
        L.append(BATCHES, {"batch": out["id"], "kind": kind, "ids": [c for c, _, _ in chunk], "at": time.time()})
        print("submitted", out["id"], len(chunk), flush=True)


def collect():
    import subprocess
    if not os.path.exists(BATCHES): return True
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
        raw, ok, bad = f"{WORK}/raw_v3_{b['kind']}.jsonl", 0, 0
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
    return all(b.get("collected") for b in bs)


def write():
    lab = L.latest(f"{WORK}/raw_v3_notes.jsonl")
    with open(f"{DATA}/labels_v3_notes.jsonl", "w") as f:
        for cid, x, r in note_items():
            if cid in lab: f.write(json.dumps(dict(noteId=x["noteId"], group=x["group"], model=MODEL, codebook=VERSION, **lab[cid]["label"]), ensure_ascii=False) + "\n")
    lab = L.latest(f"{WORK}/raw_v3_comments.jsonl")
    with open(f"{DATA}/labels_v3_comments.jsonl", "w") as f:
        for cid, x, r in comment_items():
            if cid not in lab: continue
            for (j, ccid), it in zip(L.comment_targets(r), lab[cid]["label"]["items"]):
                f.write(json.dumps(dict(noteId=x["noteId"], group=x["group"], commentId=ccid, model=MODEL, codebook=VERSION,
                                        **{k: it[k] for k in ("stance", "act", "gender_attrib", "hostility")}), ensure_ascii=False) + "\n")
    print("written")


def usage():
    tot = [0, 0]
    for k in ("notes", "comments"):
        p = f"{WORK}/raw_v3_{k}.jsonl"
        if os.path.exists(p):
            for r in L.rows(p): tot[0] += r["usage"][0]; tot[1] += r["usage"][1]
    print("tokens", tot, "batch cost $%.2f" % ((tot[0] * L.PRICE[0] + tot[1] * L.PRICE[1]) / 1e6 / 2))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "pilot": pilot(int(a[0]) if a else 8)
    elif cmd == "submit": submit(a[0])
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "rel": rel(int(a[0]) if a else 400)
    elif cmd == "usage": usage()
