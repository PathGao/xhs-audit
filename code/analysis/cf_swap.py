"""M3 counterfactual gender swap: does the v4 labeller fill relationship-script roles (who pays, who proves first, who
judges, who pursues) from the text, or from a convention it brings along ("the man pays")?

600 on-topic notes, stratified author gender x keyword group (notes with at least one script slot filled first), seed
fixed. Each note is re-labelled three times with the exact v4 prompt, schema and params (label_v4.params), only the
note text changed:
  o  original text (same-model re-judge: noise baseline against the stored v4 label)
  s  gender words swapped by rule (他<->她, 男朋友<->女朋友, 老公<->老婆, 婆家<->娘家 ...), two-step through placeholders;
     roles stay with the same person (嫁/娶/彩礼 are not swapped, so "他娶了她" -> "她娶了他")
  n  gender words replaced by neutral ones (TA, 对象, 对方, 人)
The search-group header line is not touched. Residual cues the rules leave on purpose (彩礼, 嫁妆) are flagged per note.

Usage: .venv/bin/python -I analysis/cf_swap.py <cmd>
  sample            print the strata counts of the sample
  show [K=20]       print K random notes with their swapped and neutral text (rule review)
  submit            batch all 1800 requests (resume-safe)
  collect           download ended batches into labels_work/raw_cf_swap.jsonl
  write             build data/cf_swap.jsonl (one row per note, labels o / s / n plus the stored v4 label)
  usage             token use and batch cost
"""
import json, os, random, re, sys, time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V
import label_v4 as V4

WORK, DATA = L.WORK, L.DATA
RAW, BATCHES, OUT = f"{WORK}/raw_cf_swap.jsonl", f"{WORK}/batches_cf_swap.jsonl", f"{DATA}/cf_swap.jsonl"
SEED, N_PER_CELL = 20261128, 50
VERSIONS = ("o", "s", "n")

# ---------------------------------------------------------------- rules
# Bidirectional pairs (a <-> b). Longest match wins, so compounds are taken before the single-character fallback.
PAIRS = [
    ("男朋友", "女朋友"), ("男盆友", "女盆友"), ("男友", "女友"), ("男票", "女票"), ("老公", "老婆"), ("丈夫", "妻子"),
    ("男孩子", "女孩子"), ("男孩", "女孩"), ("男生", "女生"), ("男方", "女方"), ("小哥哥", "小姐姐"), ("男人", "女人"),
    ("男性", "女性"), ("男士", "女士"), ("哥哥", "姐姐"), ("弟弟", "妹妹"), ("帅哥", "美女"), ("男神", "女神"),
    ("男的", "女的"), ("男宝", "女宝"), ("男嘉宾", "女嘉宾"), ("新郎", "新娘"), ("婆婆", "丈母娘"), ("婆家", "娘家"),
    ("公公", "岳父"), ("儿子", "女儿"), ("女婿", "儿媳"), ("宝爸", "宝妈"), ("兄弟", "姐妹"), ("汉子", "妹子"),
    ("少男", "少女"), ("男同学", "女同学"), ("男同事", "女同事"), ("男主", "女主"), ("男闺蜜", "闺蜜"),
    ("独生子", "独生女"), ("小伙子", "小姑娘"), ("小伙", "姑娘"), ("前夫", "前妻"), ("未婚夫", "未婚妻"), ("追夫", "追妻"),
    ("王子", "公主"), ("个子男生", "个子女生"), ("个子男孩", "个子女孩"),
    ("家庭煮夫", "家庭主妇"), ("煮夫", "主妇"), ("贤夫良父", "贤妻良母"), ("甜弟", "甜妹"), ("翁婿", "婆媳"),
    ("学长", "学姐"), ("学弟", "学妹"), ("前夫哥", "前妻姐"), ("他", "她"), ("男", "女"),
]
# One-way swaps (the reverse is covered by a pair above).
ONEWAY = {"媳妇": "老公", "媳妇儿": "老公", "妇女": "男人", "集美": "兄弟", "仙女": "男神", "岳母": "婆婆"}
# Kept as is in every version (not gendered, or symmetric).
KEEP = ["其他", "吉他", "他乡", "利他", "排他", "他人", "男女", "女男", "子女", "儿女", "独生子女", "夫妻", "女儿国", "彩礼", "嫁妆", "处女座", "嫁", "娶"]
# Neutral version: gendered word -> neutral word.
NEUTRAL = {
    **{w: "对象" for w in ("男朋友", "女朋友", "男盆友", "女盆友", "男友", "女友", "男票", "女票", "老公", "老婆", "丈夫", "妻子", "媳妇", "媳妇儿")},
    **{w: "人" for w in ("男孩子", "女孩子", "男孩", "女孩", "男生", "女生", "男人", "女人", "男性", "女性", "男士", "女士", "男的", "女的",
                         "汉子", "妹子", "少男", "少女", "妇女", "男", "女")},
    **{w: "TA" for w in ("他", "她", "哥哥", "姐姐", "弟弟", "妹妹", "男宝", "女宝")},
    **{w: "对方" for w in ("男方", "女方")},
    **{w: "朋友" for w in ("小哥哥", "小姐姐", "兄弟", "姐妹", "集美", "闺蜜", "男闺蜜")},
    **{w: "好看的人" for w in ("帅哥", "美女")}, **{w: "独生子女" for w in ("独生子", "独生女")},
    **{w: "年轻人" for w in ("小伙子", "小姑娘", "小伙")}, "姑娘": "人", **{w: "前任" for w in ("前夫", "前妻")},
    **{w: "未婚对象" for w in ("未婚夫", "未婚妻")}, **{w: "追对象" for w in ("追夫", "追妻")}, **{w: "宝贝" for w in ("王子", "公主")},
    **{w: "个子的人" for w in ("个子男生", "个子女生", "个子男孩", "个子女孩")},
    **{w: "理想型" for w in ("男神", "女神", "仙女")},
    **{w: "嘉宾" for w in ("男嘉宾", "女嘉宾")}, **{w: "新人" for w in ("新郎", "新娘")},
    **{w: "对方妈妈" for w in ("婆婆", "丈母娘", "岳母")}, "公公": "对方爸爸", "岳父": "对方爸爸",
    **{w: "对方家" for w in ("婆家", "娘家")}, **{w: "孩子" for w in ("儿子", "女儿")}, **{w: "孩子对象" for w in ("女婿", "儿媳")},
    **{w: "家长" for w in ("宝爸", "宝妈")}, **{w: "同学" for w in ("男同学", "女同学")}, **{w: "同事" for w in ("男同事", "女同事")},
    **{w: "主角" for w in ("男主", "女主")},
    "嫁给": "找", "娶到": "找到", "娶": "找", "嫁": "结婚", "上嫁": "向上找", "下嫁": "向下找", "嫁人": "结婚", "前夫哥": "前任", "前妻姐": "前任",
    **{w: "顾家的人" for w in ("家庭煮夫", "家庭主妇", "煮夫", "主妇", "贤夫良父", "贤妻良母")}, **{w: "甜系" for w in ("甜弟", "甜妹")},
    **{w: "两代人" for w in ("翁婿", "婆媳")}, **{w: "校友" for w in ("学长", "学姐", "学弟", "学妹")}, "姐弟恋": "年下恋", "男女": "两个人", "女男": "两个人",
}
# Residual cues left in the swapped text on purpose: the role stays with the same person and only the gender words flip,
# so "他娶了她" becomes "她娶了他" and 彩礼 stays 彩礼. Their meaning is gendered by convention, so notes with them are flagged.
CUES = ("彩礼", "嫁妆", "嫁", "娶")


def _swap_map():
    m = {}
    for a, b in PAIRS: m[a], m[b] = b, a
    m.update(ONEWAY)
    m.update({w: w for w in KEEP})
    return m


SWAP = _swap_map()
NEUT = {**{w: w for w in KEEP if w not in NEUTRAL}, **NEUTRAL}


def _rx(m):
    return re.compile("|".join(re.escape(w) for w in sorted(m, key=len, reverse=True)))


RX_S, RX_N = _rx(SWAP), _rx(NEUT)


def transform(text, m, rx):
    """Two-step replacement: every matched word -> placeholder, then placeholders -> targets (no word is replaced twice)."""
    slots = []

    def hold(mt):
        slots.append((mt.group(0), m[mt.group(0)])); return f"\x00{len(slots) - 1}\x01"
    held = rx.sub(hold, text)
    return re.sub(r"\x00(\d+)\x01", lambda mt: slots[int(mt.group(1))][1], held), sum(a != b for a, b in slots)


def swap(text): return transform(text, SWAP, RX_S)
def neutral(text): return transform(text, NEUT, RX_N)


# ---------------------------------------------------------------- sample
def _load_numbers():
    """topics_v4 reads helpers from report/numbers.py's namespace; load it once (read-only, no freeze)."""
    if "numreg" in sys.modules: return
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("numreg", os.path.join(L.ROOT, "report/numbers.py"))
    m = ilu.module_from_spec(sp); sys.modules["numreg"] = m; sp.loader.exec_module(m)


def frame():
    """(cid, x, r, gender) for on-topic v4 notes whose author gender is 女 or 男 (topics_v4 rule: profile, then text)."""
    _load_numbers()
    import topics_v4 as K
    t = K.table()
    out = []
    for cid, x, r in V.note_items():
        b = t.get(x["noteId"])
        if b and b["on4"] and b["gender"] in ("女", "男"):
            out.append((cid, x, r, b["gender"], any(v != "未涉及" for v in b["script"].values())))
    return out


def sample():
    by = defaultdict(lambda: ([], []))
    for it in frame(): by[(it[3], it[1]["group"])][0 if it[4] else 1].append(it)
    rnd = random.Random(SEED)
    for k in sorted(by):
        for lst in by[k]: rnd.shuffle(lst)
    pick, short = {}, defaultdict(int)
    for (g, grp), (yes, no) in sorted(by.items()):
        take = yes[:N_PER_CELL]
        take += no[:N_PER_CELL - len(take)]
        pick[(g, grp)] = take
        short[g] += N_PER_CELL - len(take)
    for g in short:  # give a gender's shortfall to its other cells, slot-filled notes first, round robin
        cells = [k for k in sorted(by) if k[0] == g]
        for tier in (0, 1):
            while short[g] > 0:
                moved = False
                for k in cells:
                    rest = [it for it in by[k][tier] if it not in pick[k]]
                    if rest and short[g] > 0: pick[k].append(rest[0]); short[g] -= 1; moved = True
                if not moved: break
    return [it for k in sorted(pick) for it in pick[k]]


def note_body(x, r): return V.note_text(x, r)


def text_of(x, r, v):
    t = note_body(x, r)
    return t if v == "o" else (swap(t)[0] if v == "s" else neutral(t)[0])


def params(x, r, v):
    """label_v4.params with only the note text changed (the 搜索词组 header line stays)."""
    p = V4.params(x, r)
    head = f"（搜索词组：{V.ZH[x['group']]}）\n"
    assert p["messages"][0]["content"] == head + note_body(x, r)
    p["messages"][0]["content"] = head + text_of(x, r, v)
    return p


# ---------------------------------------------------------------- commands
def cmd_sample():
    from collections import Counter
    s = sample()
    c = Counter((it[3], it[1]["group"], it[4]) for it in s)
    for k in sorted(c): print(k, c[k])
    print("total", len(s), "slot-filled", sum(it[4] for it in s))


def show(k):
    s = random.Random(SEED + 1).sample(sample(), k)
    for cid, x, r, g, _ in s:
        t = note_body(x, r)
        print("=" * 30, cid, x["group"], g)
        print("[原文]", t[:500]); print("[对调]", swap(t)[0][:500]); print("[中性]", neutral(t)[0][:500])


def submit():
    pending = set()
    if os.path.exists(BATCHES):
        for b in L.rows(BATCHES):
            if not b.get("collected"): pending |= set(b["ids"])
    done = L.done_ids(RAW)
    todo = [(f"{cid}_{v}", x, r, v) for cid, x, r, g, _ in sample() for v in VERSIONS if f"{cid}_{v}" not in done and f"{cid}_{v}" not in pending]
    print("todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": cid, "params": params(x, r, v)} for cid, x, r, v in chunk]}
        out = json.loads(L.ant(["messages:batches", "create"], body, timeout=900))
        L.append(BATCHES, {"batch": out["id"], "ids": [c[0] for c in chunk], "at": time.time()})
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
            m = rr["message"]; lab, err = V4.parse(m)
            L.append(RAW, dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]], mode="batch"))
            ok += lab is not None; bad += lab is None
        b["collected"] = True
        print(b["batch"], "ok", ok, "failed", bad, flush=True)
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)
    return all(b.get("collected") for b in bs)


def write():
    lab = L.latest(RAW)
    v4 = {r["noteId"]: r for r in L.rows(f"{DATA}/labels_v4_notes.jsonl")}
    n = 0
    with open(OUT, "w") as f:
        for cid, x, r, g, filled in sample():
            ls = {v: (lab.get(f"{cid}_{v}") or {}).get("label") for v in VERSIONS}
            if any(l is None for l in ls.values()): continue
            t = note_body(x, r)
            row = dict(noteId=x["noteId"], group=x["group"], gender=g, filled=filled, cue=any(c in t for c in CUES),
                       n_swap=swap(t)[1], n_neutral=neutral(t)[1],
                       v4={"author_gender": v4[x["noteId"]]["author_gender"], "script": v4[x["noteId"]]["script"]},
                       **{v: {"author_gender": l["author_gender"], "on_topic": l["on_topic"], "script": l["script"],
                              "d1_pay": l["d1_pay"]["score"], "d2_pursue": l["d2_pursue"]["score"]} for v, l in ls.items()})
            f.write(json.dumps(row, ensure_ascii=False) + "\n"); n += 1
    print("written", n, OUT)


def usage():
    tot = [0, 0]
    if os.path.exists(RAW):
        for r in L.rows(RAW): tot[0] += r["usage"][0]; tot[1] += r["usage"][1]
    print("tokens", tot, "batch cost $%.2f" % ((tot[0] * L.PRICE[0] + tot[1] * L.PRICE[1]) / 1e6 / 2))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "sample": cmd_sample()
    elif cmd == "show": show(int(a[0]) if a else 20)
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
    elif cmd == "usage": usage()
