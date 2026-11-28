"""v8 reply: how authors of personal dating posts answer the people who apply in the comments (C1), and whether the
applicants themselves meet the poster's written requirements (C2). Female vs male authors.

Population: in-scope posts (gap_extract.in_scope) whose author gender is known (topics_v4) and whose gap_v1 row has an
own scope (本人择偶 / 代他人征婚), i.e. the post asks for a partner for a known person.

C1 (rules + Haiku tone):
- Only top-level first-screen comments by others. The page shows one reply per top comment. A comment counts as
  "作者回了" when that visible reply is the author's; "没回" when it has no reply, or exactly one reply and it is not
  the author's; otherwise (two or more replies, the visible one by someone else) "看不全" and it is left out of the rate.
- Applicant comments: v3 comment label act = 应征楼主. Grouped by rules: 写了自身条件 (>=1 of height, birth year or age,
  education, place, weight, job or income, house or car), 只打招呼 (short greeting with no condition: 你好 / dd / 滴滴 /
  踢 / 蹲 / 我可以吗 ...), 其他 (some words, no condition).
- Post gate rule: the post text tells applicants how to approach (只发你好不回, 带照片, 自我介绍, 不符合不回 ...).
- Tone of every visible author reply on these posts: Haiku, one call per reply, with a verbatim quote; plus a rule flag
  for blunt words. Model output in analysis/labels_work/rp_tone.jsonl.

C2 (rules only): self-reported height, birth year / age, education and IP province of applicants (act 应征楼主 or
借楼广播自荐, top-level and replies), compared with the post's own requirements in gap_v1 (want, same parsing as
gap_compare): height >= written lower bound (no "higher than" verdict); age inside the wanted range; education tier >=
wanted minimum; place = comment IP province equals post IP province when the post asks for 同城或指定城市 (a proxy).

Usage: .venv/bin/python -I analysis/reply_v8.py <cmd>
  stats            print the main numbers (rules + whatever tone labels exist)
  tone [N]         Haiku tone labels for author replies not yet labelled (realtime; N = cap for a pilot)
  usage            tokens and cost of the tone calls
  sample <what>    print examples (pitch / reply / self / miss)
"""
import json, os, re, sys, time, unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import gap_compare as C
import gap_extract as GX

TONE_PATH = f"{L.WORK}/rp_tone.jsonl"
COST_CAP = 1.0  # USD, the task's ceiling for model calls in this module

# ---------------------------------------------------------------- population
_T = {}


def set_table(t):
    """topics_v4.table(); the registry passes it in (it has the numbers.py namespace), the CLI loads it via gap_extract."""
    _T["t"] = t


def table():
    if "t" not in _T: _T["t"] = GX.tv4()
    return _T["t"]


@cache
def labels():
    out = {}
    with open(f"{L.DATA}/labels_v3_comments.jsonl") as f:
        for line in f:
            r = json.loads(line); out[r["commentId"]] = r
    return out


@cache
def posts():
    """noteId -> dict(gender 女/男, gap row, raw notes row, author uid, year, ip, gate flag)."""
    t, g, nf = table(), C.rows(), L.notes_first()
    out = {}
    for nid, x in t.items():
        if not GX.in_scope(x) or x["gender"] not in ("女", "男"): continue
        r = g.get(nid)
        if not r or not r["own"] or nid not in nf: continue
        if gap_raw()[nid]["subject_gender"] not in (x["gender"], "不清楚"): continue  # author seeks for someone of the other sex
        raw = nf[nid]
        n = raw["note"]
        text = (n.get("title") or "") + "\n" + (n.get("desc") or "")
        out[nid] = dict(nid=nid, gender=x["gender"], gap=r, raw=raw, uid=(n.get("user") or {}).get("userId"),
                        year=time.gmtime((n.get("time") or 0) / 1000).tm_year, ip=n.get("ipLocation") or None,
                        gate=bool(GATE.search(norm(text))), want=bool(r["want"]), wantx=want_ex(nid))
    return out


def norm(s):
    return unicodedata.normalize("NFKC", s or "")


# post tells applicants how to approach: no bare greetings, bring a photo / intro, unqualified ones get no answer
GATE = re.compile(r"只发?(你好|hi|hello|dd|滴滴|在吗|一个表情)|(你好|dd|滴滴|在吗).{0,6}(不回|不理|勿扰|拉黑)|(带|附|附上|先发|先给|发)(上|一下|一张)?(照片|自拍|近照|生活照|自我介绍|自介|简介|个人信息)"
                  r"|自我介绍|自介|不符合.{0,12}(不回|勿扰|别来|不考虑)|(不回|不理).{0,4}(你好|dd)", re.I)


# ---------------------------------------------------------------- comment self-report rules (C2, also C1 grouping)
EMO = re.compile(r"\[[^\[\]]{1,8}R\]|[\U0001F000-\U0001FAFF☀-➿‍️]")
WANTCTX = re.compile(r"(要求|找|寻|觅|蹲|希望|想要|喜欢|最好|对方|另一半|不接受|接受|卡|以上|以下|女生|男生|男孩|女孩|女朋友|男朋友|对象)(一个|一位|个|位)?\s*$")
WANTAFTER = re.compile(r"^\s*(cm|厘米)?\s*(以上|以下|往上|\+以上|及以上|左右的|的(男|女)|-|~|～|—|到|至)")
CN = {"五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "一": 1, "二": 2, "三": 3, "四": 4, "零": 0}


def _ctx_ok(t, a, b, back=6):
    """a match at t[a:b] is the applicant's own value unless want words sit just before or a range/bound follows."""
    return not WANTCTX.search(t[max(0, a - back):a]) and not WANTAFTER.search(t[b:b + 4])


H3 = re.compile(r"(?<!\d)(?<!(?<!\d)\d\.)(1[5-9]\d)(?:\.\d)?(?![\d.]|\s*(斤|kg|KG|公斤|w|W|万|k|K|岁|年|块|元|平|㎡|次|分))")
H_DOT = re.compile(r"(?<![\d.])1[.](\d{2})(?:m|米)")
H_CN = re.compile(r"[一1]米([五六七八九])([一二三四五六七八九零])?")


def height(t):
    for rx, f in ((H3, lambda m: int(m.group(1))), (H_DOT, lambda m: 100 + int(m.group(1))),
                  (H_CN, lambda m: 100 + CN[m.group(1)] * 10 + (CN[m.group(2)] if m.group(2) else 0))):
        for m in rx.finditer(t):
            v = f(m)
            if 150 <= v <= 199 and _ctx_ok(t, m.start(), m.end()): return v
    return None


BY4 = re.compile(r"(?<!\d)(19[6-9]\d|20[01]\d)(?=\s*(年|后|届|级|生|男|女|[/／、，,\s]|$))")
BY2 = re.compile(r"(?<![\d./／])([6-9]\d|0\d|1[01])(?=\s*(年|后|届|级|男|女|[/／、，,。\s~]|$|dd|DD|蹲|的|可|本|硕|研|博|大|未|单|母|离|土著|属|在|妹|哥|小|白羊|金牛|双子|巨蟹|狮子|处女|天秤|天蝎|射手|摩羯|水瓶|双鱼|属|[a-jl-zA-JL-Z](?![gG])))")
BY2_LEAD = re.compile(r"(?:^|(?<=[\s，,。！!、：:]))([6-9]\d|0\d|1[01])(?=[\u4e00-\u9fa5.．])")  # "02西青", "91尔滨", "04.185"
AGE = re.compile(r"(?<!\d)([1-6]\d)\s*(岁|周岁)|年龄\s*[:：]?\s*([1-6]\d)(?!\d)")


def birth_age(t, year):
    """age in the post's year, or None."""
    for m in BY4.finditer(t):
        if _ctx_ok(t, m.start(), m.end()) and not re.match(r"\s*[-~～—到至]\s*\d", t[m.end():m.end() + 4]):
            return year - int(m.group(1))
    for m in BY2.finditer(t):
        if not _ctx_ok(t, m.start(), m.end(), back=4) or re.match(r"\s*[-~～—到至]\s*\d", t[m.end():m.end() + 4]): continue
        if re.search(r"(身高|体重|/|／)\s*$", t[max(0, m.start() - 3):m.start()]): continue
        y = int(m.group(1)); y += 2000 if y <= 11 else 1900
        a = year - y
        if 16 <= a <= 60: return a
    for m in BY2_LEAD.finditer(t):
        y = int(m.group(1)); y += 2000 if y <= 11 else 1900
        if 16 <= year - y <= 60 and _ctx_ok(t, m.start(), m.end(), back=4) and not re.match(r"[\u4e00-\u9fa5]?(岁|斤|块|元|cm|kg|个|分|天|次|年代)", t[m.end():m.end() + 3]): return year - y
    for m in AGE.finditer(t):
        if _ctx_ok(t, m.start(), m.end()) and not re.search(r"(大|小|差)\s*$", t[max(0, m.start() - 2):m.start()]):
            a = int(m.group(1) or m.group(3))
            if 16 <= a <= 60: return a
    return None


# education tier, same ladder as gap_compare.EDU: 0 高中及以下 1 大专 2 本科 3 985211或海外名校 4 硕士 5 博士
EDU_RX = [
    (5, r"博士|读博|博[一二三四五]|(男|女|美|英|港|海|在读)博|博后"),
    (4, r"硕士|研究生|读研|研[一二三]|(男|女|美|英|港|澳|海|日|德|法|新|澳洲|在读|985|211|\d本|名校)\s*(硕|研)|硕[一二]|本硕|海归硕"),
    (3, r"985|211|双一流|清华|北大|复旦|交大|浙大|top\s?\d|QS|名校|海外本科|美本|英本"),
    (2, r"本科|一本|二本|统招本|本\s*(毕业|学历)|学士|(?<![一-龥])本(?=[/／，,\s]|$)"),
    (1, r"大专|专科|高职|专升本"),
    (0, r"高中(毕业|学历)|学历\s*[:：]?\s*高中|中专|初中毕业|初中学历|技校"),
]
EDU_RX = [(k, re.compile(p, re.I)) for k, p in EDU_RX]


def edu(t):
    """highest tier written as the applicant's own (not followed by 以上 / 及以上, not after want words)."""
    best = None
    for k, rx in EDU_RX:
        for m in rx.finditer(t):
            if _ctx_ok(t, m.start(), m.end(), back=4) and not re.match(r"\s*(及|或)?\s*(以上|以下|往上)", t[m.end():m.end() + 4]):
                best = k if best is None else max(best, k)
                break
    return best


CITY = ("北京|上海|天津|重庆|广州|深圳|杭州|南京|苏州|成都|武汉|西安|长沙|郑州|青岛|济南|沈阳|大连|哈尔滨|长春|合肥|福州|厦门|南昌|昆明|贵阳|南宁|"
        "海口|三亚|兰州|太原|石家庄|呼和浩特|乌鲁木齐|银川|西宁|拉萨|宁波|温州|无锡|常州|佛山|东莞|珠海|中山|惠州|汕头|潮汕|潮州|揭阳|湛江|江门|"
        "泉州|烟台|潍坊|临沂|徐州|南通|扬州|绍兴|嘉兴|金华|台州|洛阳|保定|唐山|廊坊|邯郸|宜昌|襄阳|芜湖|赣州|柳州|桂林|遵义|绵阳|宜宾|"
        "香港|澳门|台湾|广东|广西|浙江|江苏|山东|河南|河北|湖南|湖北|四川|福建|安徽|江西|云南|贵州|陕西|山西|辽宁|吉林|黑龙江|内蒙|新疆|"
        "甘肃|海南|宁夏|青海|西藏|江浙沪|海淀|朝阳|东城|西城|丰台|昌平|通州|大兴|顺义|浦东|闵行|徐汇|静安|杨浦|宝山|松江|嘉定|天河|"
        "番禺|越秀|白云|南山|福田|宝安|龙岗|西湖|余杭|萧山|滨江|江宁|鼓楼|玄武|建邺|仙林|武侯|锦江|高新|雁塔|洪山|江汉|汉阳|武昌|本地|土著")
PLACE = re.compile(rf"({CITY})|[一-龥]{{1,3}}(区|县|市)(?![长委])")
WEIGHT = re.compile(r"(?<!\d)\d{2,3}(\.\d)?\s*(斤|kg|KG|公斤)|(?<![\d.])1[5-9]\d\s*[/／]\s*\d{2,3}(?!\d)")
JOB = re.compile(r"年薪|月薪|月入|年入|收入|税后|\d+\s*[wW万]|\d+\s*[kK](?![gG])|国企|央企|体制内|公务员|事业编|教师|老师|医生|护士|程序员|工程师|大厂|外企|金融|律师|"
                 r"创业|老板|销售|设计|运营|互联网|研发|码农|工作|上班|在职|自由职业")
ASSET = re.compile(r"有房|有车|房车|全款|无贷|名下|买房|买车|自建房")


def facts(t, year):
    """self-reported fields of one applicant comment."""
    t = EMO.sub(" ", norm(t))
    out = {}
    h = height(t)
    if h is not None: out["height"] = h
    a = birth_age(t, year)
    if a is not None: out["age"] = a
    e = edu(t)
    if e is not None: out["edu"] = e
    if PLACE.search(t): out["place"] = 1
    if WEIGHT.search(t): out["weight"] = 1
    if JOB.search(t): out["job"] = 1
    if ASSET.search(t): out["asset"] = 1
    return out


GREET = re.compile(r"^(你好|您好|你好呀|你好啊|hi|hello|哈喽|嗨|在吗|在|dd+|滴+|滴滴+|踢+|t+|蹲|蹲一个|蹲蹲|蹲个|来了|来|我|我我+|我可以|我可以吗|我行吗|我呢|可以吗|行吗|"
                   r"报名|报名了|\+1|1|111+|求|找|有意|私|私信|私你了|已私|看看我|看我|选我|我来|我来了|冒泡|举手|上车|排队|认识一下|认识下|可以认识一下吗|"
                   r"可以认识下吗|交个朋友|处吗|处对象吗|谈吗|还在吗|还在找吗|在找吗|么|吗|呢|～|~|!|！|\?|？|。|，|,|\s)+$", re.I)


def greet_only(t):
    """no condition written and either a greeting token string or at most 8 characters once emoji are removed."""
    s = re.sub(r"\s+", "", EMO.sub("", norm(t)))
    return bool(s) and (len(s) <= 8 or (len(s) <= 16 and bool(GREET.match(s))))


def _self_sex(g, o, prefixes, extra):
    """pattern for 'I am sex g': "96男", "本人男", "性别：男", "男大", "理工男", "男，", or looking for the other sex o."""
    return re.compile(rf"\d{{2,4}}\s*(年|后)?\s*{g}|本人{g}|我是?{g}|性别\s*[:：]?\s*{g}|^{g}|{g}(大|研|博|硕|士)(?!朋友)|({prefixes}){g}"
                      rf"|{g}[，,/、\s]|(找|蹲|认识|处|谈|想要).{{0,8}}({o}朋友|{o}生|{o}孩|{o}友)|{extra}")


SEX = {"男": _self_sex("男", "女", "理工|土著|体育|肌肉|母单|单身|体制内|程序员|工科|医学|退伍", "老婆|媳妇"),
       "女": _self_sex("女", "男", "土著|母单|单身|体制内", "姐妹|老公")}


def stated_gender(t):
    """'男' / '女' when the applicant says it about themselves (or says they look for the other sex), else None."""
    t = norm(t)
    m_, f_ = SEX["男"].search(t), SEX["女"].search(t)
    if bool(m_) == bool(f_): return None
    return "男" if m_ else "女"


# ---------------------------------------------------------------- post requirements (want), with the age range kept
def want_ex(nid):
    """{height_min, age_lo, age_hi, edu_min, city} from gap_v1 for one post; same cleaning and quote check as gap_compare."""
    raw = gap_raw().get(nid)
    if raw is None: return {}
    s, w = C.facts(raw)
    out = {}
    if "height" in w: out["height"] = w["height"]
    if "edu" in w: out["edu"] = w["edu"]
    if w.get("city") == "要求同城或指定城市": out["city"] = 1
    t = C.norm(raw["text"])
    o = C._ok("want", "age", raw["want"]["age"], t)
    if o and o["kind"]:
        lo, hi = o["min"], o["max"]
        if o["kind"] == "出生年":
            fix = lambda y: None if y is None else (y + (2000 if y <= 30 else 1900) if y < 100 else y)
            lo, hi = fix(lo), fix(hi)
            lo, hi = (raw["year"] - hi if hi else None), (raw["year"] - lo if lo else None)
        elif o["kind"] == "比征婚主体大的岁数":
            lo, hi = (None, None) if "age" not in s else ((s["age"] + lo) if lo is not None else None, (s["age"] + hi) if hi is not None else None)
        if lo is not None and hi is not None and lo > hi: lo, hi = hi, lo
        if (lo is None or 16 <= lo <= 70) and (hi is None or 16 <= hi <= 70) and (lo is not None or hi is not None):
            out["age"] = (lo, hi)
    return out


@cache
def gap_raw():
    out = {}
    with open(C.PATH) as f:
        for line in f:
            r = json.loads(line)
            if r["scope"] in C.OWN: out[r["noteId"]] = r
    return out


# ---------------------------------------------------------------- C1: top-level comments and author replies
@cache
def tops():
    """top-level comments by others on population posts: dict(nid, gender, cid, text, act, state, reply, group, facts)."""
    lab, out = labels(), []
    for p in posts().values():
        au = p["uid"]
        for c in p["raw"].get("comments") or []:
            if c.get("uid") == au or "is_author" in (c.get("tags") or []): continue
            subs = c.get("subs") or []
            try: sc = int(c.get("subCount") or 0)
            except ValueError: sc = len(subs)
            vis_author = bool(subs) and (subs[0].get("uid") == au or "is_author" in (subs[0].get("tags") or []))
            state = "回了" if vis_author else ("没回" if sc == 0 or (sc == 1 and subs) else "看不全")
            act = lab.get(c["id"], {}).get("act")
            fx = facts(c.get("text") or "", p["year"])
            grp = "写了自身条件" if fx else ("只打招呼" if greet_only(c.get("text") or "") else "其他")
            out.append(dict(nid=p["nid"], gender=p["gender"], cid=c["id"], text=c.get("text") or "", act=act, state=state,
                            reply=subs[0].get("text") if vis_author else None, reply_id=subs[0].get("id") if vis_author else None,
                            group=grp, nfx=len(fx), facts=fx, gate=p["gate"], want=p["want"]))
    return out


def pitches(gender=None):
    """applicant top comments (act 应征楼主) that do not state the author's own sex."""
    return [c for c in tops() if c["act"] == "应征楼主" and (gender is None or c["gender"] == gender) and stated_gender(c["text"]) != c["gender"]]


# blunt words in an author's reply (rule flag, independent of the model)
BLUNT = re.compile(r"不符合|不合适|不考虑|不接受|不回|别来|别发|滚|爬|呵呵|普信|下头|无语|看不上|没兴趣|不感兴趣|配不上|照照镜子|想多了|做梦|算了吧|免了|"
                   r"就你|你也配|矮|丑|穷|没看(清|帖|正文)|看清楚|看不懂|看帖|先发照片|发张照片|照片呢|先看看照片|先自我介绍|不要只发", re.I)


# ---------------------------------------------------------------- Haiku tone
TONES = ["热情友好", "正常回应", "冷淡敷衍", "客气拒绝", "不客气", "引流或广告", "看不出"]
DEMANDS = ["要对方发照片", "要对方自我介绍或报条件", "叫对方私信", "无"]
# 公开版：提示词里取自真实回复的举例换成了合成的同义例子（public copy: an example drawn from a real reply is replaced by a synthetic one）。
BOOK = """你是社交平台内容研究的标注员。输入是一篇小红书找对象帖子的标题、一条别人的评论，以及帖子作者对这条评论的回复。只判断作者这条回复对评论者的语气，不评价作者或评论者本人。

tone 回复的语气（只选一个）：
- 热情友好：明显欢迎、夸奖、感谢、热络（“谢谢～”“哈哈好呀”“你也好看”）。
- 正常回应：平常地回答问题、补充信息、接话，没有明显情绪（“00年”“在汉阳”“可以呀”）。
- 冷淡敷衍：只回一个表情、“哈哈”“嗯”，或明显没兴趣但没有拒绝或攻击。
- 客气拒绝：说不合适、不考虑、不接受异地等，但语气平和或带安慰（“我们可能不太合适，祝你早点遇到对的人”）。
- 不客气：呛人、嘲讽、挖苦、贬低对方条件或外貌、命令式（“先看清楚帖子”“就你？”“照照镜子”），或带攻击性的玩笑。
- 引流或广告：回复在推群、App、口令、店铺或别的账号。
- 看不出：回复太短或语境不够，判断不了。
拿不准在两档之间时，选更温和的那档。

demand 回复里有没有向评论者提要求（只选一个）：要对方发照片 / 要对方自我介绍或报条件 / 叫对方私信 / 无。

quote：从作者回复原文里一字不差地复制最能说明 tone 的一段（20 字以内）；回复只有表情时复制表情代码。"""
SCH = {"type": "object", "additionalProperties": False, "required": ["tone", "demand", "quote"],
       "properties": {"tone": {"type": "string", "enum": TONES}, "demand": {"type": "string", "enum": DEMANDS}, "quote": {"type": "string"}}}


def tone_items():
    """(reply_id, input text) for every visible author reply on population posts (all acts: the non-applicant ones are the baseline)."""
    out = []
    for c in tops():
        if c["state"] != "回了": continue
        n = posts()[c["nid"]]["raw"]["note"]
        s = (f"帖子标题：{L.cut(L.one_line(L.deid(n.get('title'))), 80)}\n"
             f"评论：{L.cut(L.one_line(L.deid(c['text'])), 200)}\n"
             f"作者的回复：{L.cut(L.one_line(L.deid(c['reply'])), 200)}")
        out.append((c["reply_id"], s))
    return out


def params(s):
    return {"model": L.MODEL, "max_tokens": 200, "thinking": {"type": "disabled"},
            "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": SCH}},
            "system": BOOK, "messages": [{"role": "user", "content": s}]}


def cost(rows):
    return sum((r["usage"][0] * L.PRICE[0] + r["usage"][1] * L.PRICE[1]) / 1e6 for r in rows)


def run_tone(cap=None):
    done = L.done_ids(TONE_PATH)
    spent = cost(L.rows(TONE_PATH)) if os.path.exists(TONE_PATH) else 0.0
    todo = [it for it in tone_items() if it[0] not in done]
    if cap: todo = todo[:cap]
    print("todo", len(todo), "spent so far $%.3f" % spent, flush=True)

    def one(it):
        rid, s = it
        last = ""
        for attempt in range(4):
            try:
                msg = json.loads(L.ant(["messages", "create"], params(s), timeout=120))
                u = msg["usage"]
                try: lab = json.loads(next(b["text"] for b in msg["content"] if b["type"] == "text")); err = None
                except Exception as e: lab, err = None, f"parse:{e}"[:80]
                return dict(id=rid, label=lab, error=err, usage=[u["input_tokens"], u["output_tokens"]], mode="realtime", input=s)
            except Exception as e:
                time.sleep(2 * (attempt + 1)); last = str(e)
        return dict(id=rid, label=None, error=f"call:{last}"[:200], usage=[0, 0], mode="realtime", input=s)

    with ThreadPoolExecutor(8) as ex:
        for k, row in enumerate(ex.map(one, todo)):
            L.append(TONE_PATH, row)
            spent += cost([row])
            if k % 100 == 0: print(k, row.get("error"), "$%.3f" % spent, flush=True)
            if spent > COST_CAP:
                print("cost cap reached, stopping", flush=True); ex.shutdown(cancel_futures=True); break
    print("done $%.3f" % spent)


@cache
def tone():
    """reply_id -> label with quote_ok (quote occurs verbatim in the de-identified reply that was sent)."""
    out = {}
    for rid, r in L.latest(TONE_PATH).items():
        lab = dict(r["label"])
        rep = r["input"].split("作者的回复：", 1)[-1]
        lab["quote_ok"] = C.norm(lab.get("quote")) in C.norm(rep) if lab.get("quote") else False
        out[rid] = lab
    return out


# ---------------------------------------------------------------- C2: applicants vs the post's requirements
@cache
def applicants():
    """every applicant comment (act 应征楼主 / 借楼广播自荐, top-level or reply) by others on population posts."""
    lab, out = labels(), []
    for p in posts().values():
        au = p["uid"]
        for c in p["raw"].get("comments") or []:
            for z, top in [(c, True)] + [(s, False) for s in (c.get("subs") or [])]:
                if z.get("uid") == au or "is_author" in (z.get("tags") or []): continue
                act = lab.get(z.get("id"), {}).get("act")
                if act not in ("应征楼主", "借楼广播自荐"): continue
                t = z.get("text") or ""
                out.append(dict(nid=p["nid"], gender=p["gender"], cid=z.get("id"), act=act, top=top, text=t, ip=z.get("ip") or None,
                                sg=stated_gender(t), facts=facts(t, p["year"]), want=p["wantx"], post_ip=p["ip"]))
    return out


OPP = {"女": "男", "男": "女"}


def opposite(gender):
    """applicants on posts by `gender` authors who do not state the author's own gender (assumed opposite sex)."""
    return [a for a in applicants() if a["gender"] == gender and a["sg"] != gender]


def meets(a):
    """{field: True/False} for fields where the post set a requirement and the applicant wrote a value."""
    w, f, out = a["want"], a["facts"], {}
    if "height" in w and "height" in f: out["height"] = f["height"] >= w["height"]
    if "age" in w and "age" in f:
        lo, hi = w["age"]
        out["age"] = (lo is None or f["age"] >= lo - 0.5) and (hi is None or f["age"] <= hi + 0.5)
    if "edu" in w and "edu" in f: out["edu"] = f["edu"] >= w["edu"]
    if "city" in w and a["ip"] and a["post_ip"]: out["city"] = a["ip"] == a["post_ip"]
    return out


# ---------------------------------------------------------------- CLI
def _rate(xs, f):
    k = sum(bool(f(x)) for x in xs)
    return f"{k}/{len(xs)} = {k / len(xs):.1%}" if xs else "0/0"


def stats():
    print("posts", Counter(p["gender"] for p in posts().values()), "gate", Counter((p["gender"], p["gate"]) for p in posts().values()))
    for g in ("女", "男"):
        ps = pitches(g)
        print(f"\n== {g}作者帖 应征评论 {len(ps)}", Counter(c["state"] for c in ps), Counter(c["group"] for c in ps))
        for grp in ("写了自身条件", "只打招呼", "其他"):
            xs = [c for c in ps if c["group"] == grp and c["state"] != "看不全"]
            print(f"  {grp}: 回复率 {_rate(xs, lambda c: c['state'] == '回了')}")
        for gate in (True, False):
            for grp in ("写了自身条件", "只打招呼"):
                xs = [c for c in ps if c["gate"] == gate and c["group"] == grp and c["state"] != "看不全"]
                print(f"  gate={gate} {grp}: {_rate(xs, lambda c: c['state'] == '回了')}")
        tn = tone()
        rs = [c for c in tops() if c["gender"] == g and c["state"] == "回了"]
        for nm, sel in (("应征", lambda c: c["act"] == "应征楼主"), ("其他评论", lambda c: c["act"] != "应征楼主")):
            xs = [c for c in rs if sel(c)]
            lab = [tn[c["reply_id"]] for c in xs if c["reply_id"] in tn]
            print(f"  回复 {nm} {len(xs)} labelled {len(lab)}", Counter(l["tone"] for l in lab).most_common(), Counter(l["demand"] for l in lab).most_common(),
                  "blunt", _rate(xs, lambda c: BLUNT.search(norm(c["reply"]))))
        ap = opposite(g)
        print(f"  C2 applicants {len(ap)} stated-same {sum(a['sg'] == g for a in applicants() if a['gender'] == g)}",
              {k: sum(k in a["facts"] for a in ap) for k in ("height", "age", "edu", "place", "weight", "job", "asset")})
        m = [meets(a) for a in ap]
        m2 = [x for x in m if x]
        print("   comparable", len(m2), "all-meet", _rate(m2, lambda x: all(x.values())),
              {k: _rate([x for x in m2 if k in x], lambda x, k=k: x[k]) for k in ("height", "age", "edu", "city")})


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "stats": stats()
    elif cmd == "tone": run_tone(int(a[0]) if a else None)
    elif cmd == "usage":
        rs = L.rows(TONE_PATH) if os.path.exists(TONE_PATH) else []
        print("calls", len(rs), "tokens", sum(r["usage"][0] for r in rs), sum(r["usage"][1] for r in rs), "realtime cost $%.3f" % cost(rs))
    elif cmd == "sample":
        import random
        rnd = random.Random(8)
        w = a[0]
        if w == "pitch":
            for c in rnd.sample(pitches(), 60): print(c["gender"], c["group"], c["facts"], "|", L.one_line(c["text"])[:90])
        elif w == "self":
            xs = [x for x in applicants() if x["facts"]]
            for x in rnd.sample(xs, 60): print(x["gender"], x["sg"], x["facts"], "|", L.one_line(x["text"])[:100])
        elif w == "miss":
            xs = [x for x in applicants() if not x["facts"] and re.search(r"\d", x["text"])]
            print(len(xs))
            for x in rnd.sample(xs, min(50, len(xs))): print(x["gender"], "|", L.one_line(x["text"])[:100])
        elif w == "reply":
            xs = [c for c in tops() if c["state"] == "回了" and c["act"] == "应征楼主"]
            for c in rnd.sample(xs, 40): print(c["gender"], c["group"], "|", L.one_line(c["text"])[:50], "=>", L.one_line(c["reply"])[:60])
