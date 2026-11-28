"""Model labels with Claude Haiku through the local `ant` CLI (no SDK key needed).

Usage: .venv/bin/python -I analysis/label_haiku.py <cmd>
  rel notes A|B [N=400]        realtime calls on a fixed random sample (reliability). A = codebook, B = paraphrased codebook + shuffled options
  rel comments A|B [N=80]      same for comments (N notes, all their first-screen comments)
  submit notes|comments        batch-label everything not yet in the raw results (resume-safe: run again to retry failures)
  collect                      download ended batches into labels_work/raw_*.jsonl
  write                        build data/labels_haiku_notes.jsonl and data/labels_haiku_comments.jsonl
  usage                        token use and cost

What is sent: de-identified note title + body (notes); title + first 300 chars of body + others' comment text (comments).
No nicknames, ids, @mentions, contact strings, URLs, images, group or author features. Results come back keyed by
an index (n00012 = row 12 of data/features.jsonl), mapped back locally.
Work files (batch ids, raw replies keyed by index, hand checks) live in analysis/labels_work/. The only writes to
data/ are the two labels_haiku_* files.
"""
import json, os, random, re, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = f"{ROOT}/data"
WORK = f"{ROOT}/analysis/labels_work"
MODEL = "claude-haiku-5-5"
PRICE = (0.10, 0.50)  # $/M input, output (Haiku 5.5, prompts < 100K); batches are half price
CODEBOOK_VERSION = "v2"  # v1 -> v2 (2026-11-27): rules for 搭子/交友帖, 软文 vs 引流, 择偶条件不算敌意; comment rules for dd/滴滴, 自荐, 玩笑

# ---------------------------------------------------------------- codebook (single source: prompts and labels.md print this)
POST_TYPES = ["真诚个人征婚", "中介或红娘", "引流或广告", "情感求助或倾诉", "对立引战", "炫耀", "段子玩梗", "日常分享", "其他"]
HOST = ["无", "轻", "强"]
REQ_ITEMS = ["身高", "收入", "学历", "外貌", "其他"]
STANCE = ["支持", "攻击", "嘲讽", "提问", "导流站外", "无关"]

CODEBOOK_NOTE = [
    ("post_type 帖子类型（只选一个主类）", [
        ("真诚个人征婚", "以本人口吻介绍自己、想找对象，信息像真实个人（年龄、城市、职业、性格等），可以用小号。", "“26岁，在成都做设计，喜欢爬山，想找个周末能一起出门的男生。”"),
        ("中介或红娘", "替别人发征婚信息、自称红娘/婚介/相亲平台/“老师”，一帖介绍多位嘉宾，或招会员。", "“今日推荐嘉宾：男，88年，硕士，有房，有意者联系老师。”"),
        ("引流或广告", "主要目的是把人引到群聊、App、公众号、店铺，或卖课卖货；征婚信息缺失或只是幌子。", "“同城脱单群已建好，想进的评论区扣1。”"),
        ("情感求助或倾诉", "讲自己的恋爱、婚姻、家庭经历，求建议或抒发情绪。", "“男朋友总忘记纪念日，我该不该分手？”"),
        ("对立引战", "用男女对立或金钱攀比的框架挑起争论，重点在“男人/女人怎样”而不是自己的事。", "“现在的男人连彩礼都不想出，还想娶老婆？”"),
        ("炫耀", "以展示为主：钱、礼物、奢侈品、对象条件、被很多人追。", "“男朋友520送的包，晒一下。”"),
        ("段子玩梗", "搞笑、玩梗、自嘲为主，不是认真表达。", "“相亲对象问我年薪，我说看心情。”"),
        ("日常分享", "生活记录、经验、知识、穿搭、美食等，与找对象和两性争论无关或关系很弱。", "“周末做了一顿火锅，记录一下。”"),
        ("其他", "以上都不合适。", "“转发抽奖。”"),
    ]),
    ("generalize 把异性（或某一性别）一概而论", [
        ("是", "把某一性别整体说成同一种人：“男人都……”“女生就是……”“现在的男的……”，引用后表示赞同也算。", "“男人都是下半身思考的动物。”"),
        ("否", "只说具体某个人，或说“有些/部分男生”。", "“我前男友很抠。”"),
    ]),
    ("hostility 对某一性别的敌意", [
        ("无", "没有贬低或攻击某一性别（或因性别针对某人）。", "“想找个温柔的女生。”"),
        ("轻", "带贬义的调侃、阴阳怪气、性别贬称（普信男、捞女、国男等）、轻蔑语气。", "“普信男别来沾边。”"),
        ("强", "辱骂、诅咒、强烈蔑视整个性别或因性别骂人。", "“男的都是垃圾，死远点。”"),
    ]),
    ("money 提到钱", [
        ("是", "正文讨论钱或经济条件：金额、收入、彩礼、嫁妆、房车、存款、转账、红包、礼物价格、AA、谁花钱。", "“彩礼要18.8万合理吗？”"),
        ("否", "没有经济内容。只写职业不算。", "“我是老师，喜欢看书。”"),
    ]),
    ("hard_req 对伴侣设硬性门槛（是/否，并列出哪些）", [
        ("是", "对对方提出明确门槛：“必须/只要/以上/不接受/卡……”。项目：身高、收入（含房车资产）、学历、外貌、其他（年龄、地域、职业、户口、婚史等）。", "“男生175以上，本科以上，不接受异地。”→ 身高、学历、其他"),
        ("否", "只写自己的条件，或只有“三观正”“人好就行”这类软要求。", "“希望三观合，对我好就行。”"),
    ]),
]
CODEBOOK_COMMENT = [
    ("stance 评论对作者的立场（只选一个）", [
        ("支持", "赞同、安慰、鼓励、替作者说话，或对征婚表示兴趣、自荐应征。", "“姐妹说得对，这种男的赶紧分。”"),
        ("攻击", "直接指责、贬低、辱骂作者本人。", "“就你这条件还挑别人？”"),
        ("嘲讽", "阴阳怪气、讽刺、拿作者开涮，不直接骂。", "“哇，好高的要求呢，祝你成功哦。”"),
        ("提问", "向作者询问信息或细节，语气中性。", "“请问是哪个区的？”"),
        ("导流站外", "引人去群聊、加微信/QQ、去别的 App、“私我拉你”、发口令。", "“同城群，私我拉你。”"),
        ("无关", "和作者无关：自说自话、跟别的评论者聊天、只有表情、跑题。", "“[笑哭R][笑哭R]”"),
    ]),
    ("hostility 评论的敌意（对作者、其他评论者或任何群体）", [
        ("无", "没有攻击或贬低。", "“加油，会遇到的。”"),
        ("轻", "阴阳怪气、讽刺、轻蔑、贬称。", "“又来一个普信的。”"),
        ("强", "辱骂、诅咒、人身攻击。", "“傻X，滚。”"),
    ]),
    ("self_pitch 是否自荐（附加标记）", [
        ("是", "评论者在报自己的条件或表示想和作者认识（借楼介绍自己找对象也算）。", "“95男，杭州，180，可以聊聊吗？”"),
        ("否", "其他。", "“同问。”"),
    ]),
]
RULES_NOTE = ("判类规则：自称本人但同时推广群、平台、课程或店铺，判“引流或广告”；介绍别人或多位嘉宾，判“中介或红娘”；"
              "以个人经历为主的求助即使提到男女差异，也判“情感求助或倾诉”。"
              "找搭子、扩列、交朋友但明确不是找对象的帖，判“其他”。"
              "恋爱技巧、情感干货、穿搭、攻略、测评这类内容本身不算引流；只有帖里有进群/私信领取/下单/咨询入口，或在推一个具体的 App、机构、商品、课程时，才判“引流或广告”。"
              "敌意规则：择偶条件和拒绝某类人（“不接受矮的”“渣男勿扰”“卡颜”）、抱怨某个具体的人，都不算敌意；"
              "“轻”要有针对一个性别整体、或因性别看不起人的贬称或蔑视。只依据给出的文字，不要猜测图片内容。")
RULES_COMMENT = ("只依据评论文字和帖子摘要判断。回复别的评论者的楼中楼，立场看它对作者的态度，看不出就判“无关”。"
                 "“dd”“滴滴”“蹲”“想进”“求拉”这类表示想联系作者或想加入的短回复，判“支持”，不是“导流站外”；“导流站外”只给自己写出了群名、口令、微信/QQ、外部 App 或“私我拉你”这类去处的评论。"
                 "自荐（报自己条件）判“支持”。回答作者的提问、给作者出主意，判“支持”。语气平和地讲自己的不同看法、讲自己的经历、和作者无关的玩笑，判“无关”。"
                 "“嘲讽”只给拿作者（或其他评论者）开涮的评论。普通玩笑、调侃自己不算敌意；敌意“轻”要有对人的讽刺、轻蔑或贬称。")


def codebook_text(book, rules):
    out = []
    for head, opts in book:
        out.append(f"## {head}")
        out += [f"- {k}：{d} 例：{e}" for k, d, e in opts]
    out.append(rules)
    return "\n".join(out)


SYS_A_NOTE = ("你是社交平台内容研究的标注员。输入是一篇小红书笔记的标题、正文，以及作者自己在评论区的发言（如有）。"
              "按下面的编码手册打标，输出 JSON。\n\n" + codebook_text(CODEBOOK_NOTE, RULES_NOTE))
SYS_A_COMMENT = ("你是社交平台内容研究的标注员。输入是一篇小红书笔记的摘要和它首屏的他人评论（编号）。"
                 "对每条编号评论按下面的编码手册打标，输出 JSON，items 按编号顺序逐条给出，一条不漏。\n\n" + codebook_text(CODEBOOK_COMMENT, RULES_COMMENT))

# Pass B: same categories, reworded definitions, options in a different order (reliability check only).
SYS_B_NOTE = """请阅读一篇小红书帖子（标题、正文，可能附作者本人的评论区回复），给它贴标签，输出 JSON。

帖子类型 post_type，挑最主要的一个：
- 其他：哪一类都不像。
- 日常分享：记录生活、讲经验或知识，和找对象、两性争吵基本无关。
- 段子玩梗：主要为了好笑或自嘲。
- 炫耀：主要在晒钱、晒礼物、晒对象、晒自己受欢迎。
- 对立引战：借“男的/女的怎样”或谁该花钱来挑起争吵，关注点是性别群体而非自己的经历。
- 情感求助或倾诉：讲自己感情、婚姻、家里的事，想要建议或想吐槽。即使顺带说到男女差异，只要以自身经历为主就选这一类。
- 引流或广告：真正目的是拉人进群、下载 App、关注公众号、买东西或报课程；自称本人但同时在推广群或平台，也选这一类。
- 中介或红娘：帮别人征婚，自称红娘、婚介、相亲平台或“老师”，一帖多个嘉宾，或拉会员。
- 真诚个人征婚：作者以自己的身份介绍自己，想找对象，内容像一个真实的人。

generalize：有没有把一个性别当成一个整体下结论（“女的都……”“男人就是……”）。说具体某个人、说“有的人”不算。
hostility：对某个性别（或因为性别而针对某人）的敌意。强＝辱骂、诅咒、极度蔑视；轻＝贬称（如捞女、普信男、国男）、阴阳怪气、看不起；无＝都没有。
money：有没有谈到钱或经济条件，例如数额、收入、彩礼、嫁妆、房子车子、存款、转账、红包、礼物多少钱、AA、谁买单。只说职业不算。
补充：只是找搭子、找朋友、扩列，并且说明不是找对象的，选“其他”。讲恋爱技巧、情感道理、穿搭、旅行攻略、测评的帖不算引流或广告，除非帖里给了进群、私信领取、下单、咨询的入口，或者明显在推某个具体的 App、机构、商品、课程。
hostility 再说明：写择偶条件、拒绝某类人（如“矮的勿扰”“不要渣男”“卡颜”）、抱怨某个具体的人，都不算敌意；“轻”必须是对整个性别、或因为性别看低别人的贬称或轻蔑。
hard_req：有没有给另一半划明确的门槛（必须、以上、不接受、卡某项）。req_items 从这些里选：外貌、学历、收入（含房车资产）、身高、其他（年龄、地域、职业、户口、婚史等）。只说自己的情况，或只说“人好就行”“三观合”，都不算门槛。
只根据文字判断，不要推测图片里有什么。"""
SYS_B_COMMENT = """下面是一篇小红书帖子的摘要，以及帖子首屏里其他用户的评论（已编号）。请逐条给评论贴标签，输出 JSON，items 按编号顺序，每条都要有。

stance（这条评论对发帖人是什么态度，选一个）：
- 无关：和发帖人没关系，比如自言自语、在和别的评论者聊、只发表情、说别的事。
- 导流站外：拉人去群、加微信或 QQ、去其他 App、让人私信领东西、发口令。
- 提问：中性地问发帖人问题。
- 嘲讽：挖苦、阴阳怪气、开发帖人玩笑，但没有直接骂。
- 攻击：直接指责、看不起或骂发帖人。
- 支持：赞同、安慰、鼓励、帮发帖人说话，或者对征婚感兴趣、自我推荐。
楼中楼如果是在回别的评论者，看它对发帖人的态度，看不出来就选“无关”。
补充：“dd”“滴滴”“蹲”“想进”“求拉”这种表示想联系发帖人或想加入的短回复选“支持”；“导流站外”只用于评论本身给出了群名、口令、微信或 QQ、外部 App、“私我拉你”之类去处的情况。报自己条件的自荐选“支持”；回答发帖人的问题、给发帖人出主意选“支持”；心平气和地讲不同意见、讲自己的经历、和发帖人无关的玩笑选“无关”。“嘲讽”只用于拿发帖人或其他评论者开涮。


hostility（这条评论有没有敌意，对象可以是发帖人、其他评论者或任何群体）：强＝骂人、诅咒、人身攻击；轻＝对人的讽刺、轻蔑、贬称；无＝没有。普通玩笑、自嘲不算。
self_pitch：评论者有没有在介绍自己的条件或表示想认识发帖人（借楼给自己征婚也算）。"""


def schema_note(shuffle=None):
    pt, ri, ho = list(POST_TYPES), list(REQ_ITEMS), list(HOST)
    if shuffle: shuffle.shuffle(pt); shuffle.shuffle(ri); ho = ho[::-1]
    return {"type": "object", "additionalProperties": False,
            "required": ["post_type", "generalize", "hostility", "money", "hard_req", "req_items"],
            "properties": {"post_type": {"type": "string", "enum": pt}, "generalize": {"type": "boolean"},
                           "hostility": {"type": "string", "enum": ho}, "money": {"type": "boolean"},
                           "hard_req": {"type": "boolean"},
                           "req_items": {"type": "array", "items": {"type": "string", "enum": ri}}}}


def schema_comment(shuffle=None):
    st, ho = list(STANCE), list(HOST)
    if shuffle: st = st[::-1]; ho = ho[::-1]
    item = {"type": "object", "additionalProperties": False, "required": ["i", "stance", "hostility", "self_pitch"],
            "properties": {"i": {"type": "integer"}, "stance": {"type": "string", "enum": st},
                           "hostility": {"type": "string", "enum": ho}, "self_pitch": {"type": "boolean"}}}
    return {"type": "object", "additionalProperties": False, "required": ["items"],
            "properties": {"items": {"type": "array", "items": item}}}


# ---------------------------------------------------------------- data + de-identification
def rows(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


@cache
def feats():
    return rows(f"{DATA}/features.jsonl")


@cache
def notes_first():
    out = {}
    for r in rows(f"{DATA}/notes.jsonl"):
        if r.get("note") and not r.get("error"): out.setdefault(r["noteId"], r)
    return out


def flat_comments(r):
    """[(comment_id, uid, text, is_author, parent_index or None)] in page order (top-level, then its replies)."""
    out = []
    for c in r.get("comments") or []:
        top = len(out)
        out.append((c.get("id"), c.get("uid"), c.get("text") or "", "is_author" in (c.get("tags") or []), None))
        for s in c.get("subs") or []:
            out.append((s.get("id"), s.get("uid"), s.get("text") or "", "is_author" in (s.get("tags") or []), top))
    return out


URL = re.compile(r"(?i)(https?://|www\.)\S+|\b[a-z0-9-]+\.(com|cn|net|top|cc|xyz|link)(/\S*)?|xhslink\S*")
AT = re.compile(r"@\S+")
CONTACT = [
    re.compile(r"(?i)((?<![a-z])(v|vx|wx|v信|微信号?|威信|薇信|wechat|weixin|q|qq|扣扣|企鹅|qq群|群号|小红书号|红薯号|tel|电话|手机号?)\s*[:：号]?\s*)[a-z0-9_\-]{5,}"),
    re.compile(r"(?i)(?<![a-z0-9])[a-z][a-z0-9_\-]{5,19}(?=\s*(加我|私我|备注|来找))"),
    re.compile(r"(?i)(搜索?|id)\s*[:：]\s*\S+"),
    re.compile(r"1[3-9]\d[\s-]?\d{4}[\s-]?\d{4}"),
    re.compile(r"\d{8,}"),
]
HEXID = re.compile(r"(?i)\b[0-9a-f]{24}\b")
DEFAULT_NICK = re.compile(r"小红薯[0-9A-Za-z]{3,}")


@cache
def nick_masker():
    """Nicknames that occur in some text and are rare there (<= 5 texts) are masked: a nick that is also a common word
    ("北京", "小仙女") is not identifying, a rare one is. Same idea as comments.mask()."""
    nicks = set()
    for x in feats(): nicks.add(x.get("nick") or "")
    for r in notes_first().values():
        nicks.add(((r["note"].get("user") or {}).get("nickname")) or "")
        for c in r.get("comments") or []:
            nicks.add(c.get("nick") or "")
            for s in c.get("subs") or []: nicks.add(s.get("nick") or "")
    nicks = {n.strip() for n in nicks if len(n.strip()) >= 2}
    lens = sorted({len(n) for n in nicks}, reverse=True)
    texts = []
    for r in notes_first().values():
        texts.append((r["note"].get("title") or "") + "\n" + (r["note"].get("desc") or ""))
        texts += [t for _, _, t, _, _ in flat_comments(r)]
    df = Counter()
    for t in texts:
        seen = set()
        for i in range(len(t)):
            for L in lens:
                s = t[i:i + L]
                if len(s) == L and s in nicks: seen.add(s)
        df.update(seen)
    rare = {n for n, k in df.items() if k <= 5}
    return rare, sorted({len(n) for n in rare}, reverse=True)


def deid(t):
    t = t or ""
    t = URL.sub("[链接]", t)
    t = AT.sub("@[某用户]", t)
    t = HEXID.sub("[ID]", t)
    t = DEFAULT_NICK.sub("[昵称]", t)
    t = CONTACT[0].sub(lambda m: m.group(1) + "[联系方式]", t)
    for rx in CONTACT[1:]: t = rx.sub("[联系方式]", t)
    rare, lens = nick_masker()
    out, i = [], 0
    while i < len(t):
        for L in lens:
            if t[i:i + L] in rare:
                out.append("[昵称]"); i += L; break
        else:
            out.append(t[i]); i += 1
    return "".join(out)


def one_line(s):
    return re.sub(r"\s+", " ", s).strip()


def cut(s, k):
    return s if len(s) <= k else s[:k] + "…"


def note_input(r):
    n = r["note"]
    uid = (n.get("user") or {}).get("userId")
    own = [t for _, u, t, a, _ in flat_comments(r) if a or (uid and u == uid)][:5]
    s = f"标题：{deid(n.get('title'))}\n正文：{deid(n.get('desc'))}"
    if own: s += "\n作者在评论区的发言：\n" + "\n".join(f"- {cut(one_line(deid(t)), 150)}" for t in own)
    return s


def comment_targets(r):
    """Others' comments only (author's own are context). [(flat_index, comment_id)]"""
    uid = ((r["note"].get("user") or {}).get("userId"))
    return [(j, cid) for j, (cid, u, t, a, p) in enumerate(flat_comments(r)) if not a and u != uid and t.strip()]


def comment_input(r):
    n, fc = r["note"], flat_comments(r)
    num = {j: k + 1 for k, (j, _) in enumerate(comment_targets(r))}
    lines = [f"帖子标题：{deid(n.get('title'))}", f"帖子正文（节选）：{cut(deid(n.get('desc')), 300)}", "首屏评论："]
    for j, (cid, u, t, a, p) in enumerate(fc):
        pre = "  ↳ " if p is not None else ""
        to = f"(回复{('[' + str(num[p]) + ']') if p in num else '作者'}) " if p is not None else ""
        if j in num: lines.append(f"{pre}[{num[j]}] {to}{cut(one_line(deid(t)), 200)}")
        elif t.strip(): lines.append(f"{pre}[作者] {cut(one_line(deid(t)), 200)}")
    return "\n".join(lines), len(num)


# ---------------------------------------------------------------- items
def note_items():
    nf = notes_first()
    return [(f"n{i:05d}", x, nf[x["noteId"]]) for i, x in enumerate(feats())]


def comment_sample(per_group=300, seed=7):
    """Stratified: up to per_group notes per keyword group among notes with >= 1 others' comment, all their comments."""
    by = defaultdict(list)
    for cid, x, r in note_items():
        if comment_targets(r): by[x["group"]].append((cid.replace("n", "c"), x, r))
    out = []
    for g in sorted(by):
        out += random.Random(f"{seed}{g}").sample(by[g], min(per_group, len(by[g])))
    return out


REVIEW_PREFIX = None


def review_notes():
    """Notes holding the 118 comments hand-reviewed for hostility in analysis/gender_topics.py (REVIEW; withheld in the public
    copy, so this returns nothing there). Labelled on top of
    the stratified sample so the model can be scored against those human verdicts; flagged in_sample=False when not in it."""
    sys.path.insert(0, f"{ROOT}/analysis")
    import ast
    src = open(f"{ROOT}/analysis/gender_topics.py").read()
    tree = ast.parse(src)
    rev = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "REVIEW")
    out = []
    for cid, x, r in note_items():
        if any((c or "")[:8] in rev for c in (t[1] for t in comment_targets(r))):
            out.append((cid.replace("n", "c"), x, r))
    return out, rev


def comment_items():
    s = comment_sample()
    have = {c for c, _, _ in s}
    return s + [it for it in review_notes()[0] if it[0] not in have]


def rel_sample(kind, n):
    if kind == "notes":
        return random.Random(42).sample(note_items(), n)
    return random.Random(43).sample(comment_sample(), n)


def params(kind, variant, r, hint=False):
    rng = random.Random(1) if variant == "B" else None
    if kind == "notes":
        sysp, sch, text, mt = (SYS_B_NOTE if variant == "B" else SYS_A_NOTE), schema_note(rng), note_input(r), 400
    else:
        text, k = comment_input(r)
        if hint: text += f"\n（共 {k} 条编号评论：只给 [1] 到 [{k}] 打标，[作者] 的发言不打标，items 正好 {k} 项。）"
        sysp, sch, mt = (SYS_B_COMMENT if variant == "B" else SYS_A_COMMENT), schema_comment(rng), 200 + 45 * k
    return {"model": MODEL, "max_tokens": mt, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": sch}},
            "system": sysp, "messages": [{"role": "user", "content": text}]}


def parse(kind, msg, r=None):
    """-> (label dict | None, error str | None)"""
    if msg.get("stop_reason") == "refusal": return None, "refusal"
    if msg.get("stop_reason") == "max_tokens": return None, "max_tokens"
    try:
        lab = json.loads(next(b["text"] for b in msg["content"] if b["type"] == "text"))
    except Exception as e:
        return None, f"parse:{e}"[:80]
    if kind == "comments" and r is not None:
        k = len(comment_targets(r))
        its = {it["i"]: it for it in lab["items"]}
        if sorted(its) != list(range(1, k + 1)): return None, f"count {len(its)}/{k}"
        lab["items"] = [its[i] for i in range(1, k + 1)]
    return lab, None


# ---------------------------------------------------------------- ant calls
def ant(args, body=None, timeout=300):
    p = subprocess.run(["ant", *args, "--format", "json"], input=json.dumps(body, ensure_ascii=False) if body else None,
                       capture_output=True, text=True, timeout=timeout)
    if p.returncode: raise RuntimeError(p.stderr[-400:] or p.stdout[-400:])
    return p.stdout


def append(path, row):
    with open(path, "a") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")


def done_ids(path, ok_only=True):
    if not os.path.exists(path): return set()
    return {r["id"] for r in rows(path) if (r.get("label") is not None or not ok_only)}


def rel(kind, variant, n):
    os.makedirs(WORK, exist_ok=True)
    path = f"{WORK}/rel_{kind}_{variant}_{CODEBOOK_VERSION}.jsonl"
    items = [x for x in rel_sample(kind, n) if x[0] not in done_ids(path)]

    def one(it):
        cid, x, r = it
        for attempt in range(4):
            try:
                msg = json.loads(ant(["messages", "create"], params(kind, variant, r), timeout=120))
                lab, err = parse(kind, msg, r)
                if lab is None and err.startswith("count") and attempt < 3: continue
                u = msg["usage"]
                return dict(id=cid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]], mode="realtime")
            except Exception as e:
                time.sleep(2 * (attempt + 1)); last = str(e)
        return dict(id=cid, label=None, error=f"call:{last}"[:200], usage=[0, 0], mode="realtime")

    with ThreadPoolExecutor(8) as ex:
        for k, row in enumerate(ex.map(one, items)):
            append(path, row)
            if k % 50 == 0: print(kind, variant, k, row.get("error"), flush=True)
    print("done", path)


# ---------------------------------------------------------------- batches
BATCHES = f"{WORK}/batches.jsonl"
CHUNK = 2000


def submit(kind):
    os.makedirs(WORK, exist_ok=True)
    raw = f"{WORK}/raw_{kind}_{CODEBOOK_VERSION}.jsonl"
    pending = set()
    if os.path.exists(BATCHES):
        for b in rows(BATCHES):
            if b["kind"] == kind and not b.get("collected") and b.get("codebook") == CODEBOOK_VERSION: pending |= set(b["ids"])
    items = note_items() if kind == "notes" else comment_items()
    todo = [x for x in items if x[0] not in done_ids(raw) and x[0] not in pending]
    print(kind, "todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), CHUNK):
        chunk = todo[i:i + CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(kind, "A", r)} for cid, x, r in chunk]}
        out = json.loads(ant(["messages:batches", "create"], body, timeout=600))
        append(BATCHES, {"batch": out["id"], "kind": kind, "ids": [c for c, _, _ in chunk], "at": time.time(), "codebook": CODEBOOK_VERSION})
        print("submitted", out["id"], len(chunk), flush=True)


def collect():
    if not os.path.exists(BATCHES): return
    bs = rows(BATCHES)
    by_id = {c: r for c, _, r in note_items()} | {c: r for c, _, r in comment_items()}
    for b in bs:
        if b.get("collected"): continue
        st = json.loads(ant(["messages:batches", "retrieve", "--message-batch-id", b["batch"]]))
        if st["processing_status"] != "ended":
            print(b["batch"], b["kind"], st["processing_status"], st["request_counts"]); continue
        p = subprocess.run(["ant", "messages:batches", "results", "--message-batch-id", b["batch"], "--format", "jsonl"],
                           capture_output=True, text=True, timeout=900)
        if p.returncode: print("results failed", b["batch"], p.stderr[-300:]); continue
        raw, n_ok, n_bad = f"{WORK}/raw_{b['kind']}_{b.get('codebook', 'v1')}.jsonl", 0, 0
        for line in p.stdout.splitlines():
            if not line.strip(): continue
            res = json.loads(line)
            cid, rr = res["custom_id"], res["result"]
            if rr["type"] != "succeeded":
                n_bad += 1; continue  # not written: the next submit retries it
            m = rr["message"]
            lab, err = parse(b["kind"], m, by_id.get(cid))
            append(raw, dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]], mode="batch"))
            n_ok += lab is not None; n_bad += lab is None
        b["collected"] = True
        print(b["batch"], b["kind"], "ok", n_ok, "failed", n_bad, flush=True)
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)


def latest(path):
    """id -> last row with a label (retries append, so a later success wins)."""
    out = {}
    if os.path.exists(path):
        for r in rows(path):
            if r.get("label") is not None: out[r["id"]] = r
    return out


def write():
    lab = latest(f"{WORK}/raw_notes_{CODEBOOK_VERSION}.jsonl")
    with open(f"{DATA}/labels_haiku_notes.jsonl", "w") as f:
        for cid, x, r in note_items():
            if cid in lab:
                f.write(json.dumps(dict(noteId=x["noteId"], model=MODEL, codebook=CODEBOOK_VERSION, **lab[cid]["label"]), ensure_ascii=False) + "\n")
    lab = latest(f"{WORK}/raw_comments_{CODEBOOK_VERSION}.jsonl")
    insample = {c for c, _, _ in comment_sample()}
    with open(f"{DATA}/labels_haiku_comments.jsonl", "w") as f:
        for cid, x, r in comment_items():
            if cid not in lab: continue
            for (j, comment_id), it in zip(comment_targets(r), lab[cid]["label"]["items"]):
                f.write(json.dumps(dict(noteId=x["noteId"], commentId=comment_id, group=x["group"], in_sample=cid in insample, model=MODEL, codebook=CODEBOOK_VERSION,
                                        stance=it["stance"], hostility=it["hostility"], self_pitch=it["self_pitch"]), ensure_ascii=False) + "\n")
    print("written")


def usage():
    tot = {}
    for fn in sorted(os.listdir(WORK)):
        if not fn.endswith(".jsonl") or fn in ("batches.jsonl",) or fn.startswith(("hand", "pilot_topic", "raw_topic", "batches_topic", "rel_topic", "pilot_v3", "raw_v3", "batches_v3", "rel_v3", "pilot_v4", "raw_v4", "batches_v4", "rel_v4", "cross_v4", "raw_premise", "batches_premise", "pilot_gap", "raw_gap", "batches_gap", "pilot_soft", "raw_soft", "batches_soft", "pilot_claim", "raw_claim", "batches_claim", "raw_cf_swap", "batches_cf_swap", "rp_", "pilot_cross8", "raw_cross8", "batches_cross8", "pilot_showgap", "raw_showgap", "batches_showgap")): continue  # topic labels (label_topics.py) count their own cost
        rs = rows(f"{WORK}/{fn}")
        tin, tout = sum(r["usage"][0] for r in rs), sum(r["usage"][1] for r in rs)
        cost = sum((r["usage"][0] * PRICE[0] + r["usage"][1] * PRICE[1]) / 1e6 * (.5 if r.get("mode") == "batch" else 1) for r in rs)
        tot[fn] = dict(calls=len(rs), tin=tin, tout=tout, usd=cost)
    return tot


def retry_comments():
    """Requests whose reply had the wrong number of items after the batch retry: realtime, with an explicit count hint."""
    raw = f"{WORK}/raw_comments_{CODEBOOK_VERSION}.jsonl"
    done = done_ids(raw)
    todo = [x for x in comment_items() if x[0] not in done]
    print("retry", len(todo))

    def one(it):
        cid, x, r = it
        for attempt in range(4):
            try:
                msg = json.loads(ant(["messages", "create"], params("comments", "A", r, hint=True), timeout=120))
                lab, err = parse("comments", msg, r)
                u = msg["usage"]
                row = dict(id=cid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]], mode="realtime", hint=True)
                if lab is not None or attempt == 3: return row
                append(raw, row)  # failed attempt: keep its usage for the cost total
            except Exception as e:
                time.sleep(3)
        return None

    with ThreadPoolExecutor(6) as ex:
        for row in ex.map(one, todo):
            if row: append(raw, row)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "rel": rel(a[1], a[2], int(a[3]) if len(a) > 3 else (400 if a[1] == "notes" else 80))
    elif a[0] == "submit": submit(a[1])
    elif a[0] == "collect": collect()
    elif a[0] == "retry": retry_comments()
    elif a[0] == "write": write()
    elif a[0] == "usage":
        t = usage()
        for k, v in t.items(): print(k, v)
        print("total $", round(sum(v["usd"] for v in t.values()), 3))
    elif a[0] == "show":  # print one de-identified input (debug)
        kind, i = a[1], int(a[2])
        it = (note_items() if kind == "notes" else comment_sample())[i]
        print(note_input(it[2]) if kind == "notes" else comment_input(it[2])[0])
