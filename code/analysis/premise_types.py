"""Implied premises (潜台词) from codebook v4 -> a value-neutral typology.

Usage: .venv/bin/python -I analysis/premise_types.py <cmd>
  induce [N=1500]   stratified sample of verified premises -> one Opus call proposes 15–25 types (name, definition, about)
                    -> labels_work/premise_types.json
  submit            Haiku batch assigns every verified premise to one type (or 其他) -> labels_work/batches_premise.jsonl
  collect           -> labels_work/raw_premise.jsonl
  write             -> data/premises_v4.jsonl (one row per premise: noteId, group, text, about, stance, type)
A premise counts as verified when its quote appears verbatim (whitespace removed) in the title, body or the author's own
comments. Unverified premises are dropped and their share is reported (how often the model filled in its own assumptions).
"""
import json, os, random, re, sys, time
from collections import defaultdict
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V

WORK, DATA = L.WORK, L.DATA
OPUS = "claude-opus-5-5"
TYPES = f"{WORK}/premise_types.json"
BATCHES = f"{WORK}/batches_premise.jsonl"
CHUNK = 40  # premises per request
norm = lambda t: re.sub(r"\s+", "", t or "")


@cache
def source_text():
    out = {}
    for cid, x, r in V.note_items():
        n = r["note"]
        own = " ".join(t for _, _, t, a, _ in L.flat_comments(r) if a)
        out[x["noteId"]] = norm((n.get("title") or "") + (n.get("desc") or "") + own)
    return out


@cache
def premises():
    """[(pid, noteId, group, text, about, stance, verified)]"""
    out = []
    for r in L.rows(f"{DATA}/labels_v4_notes.jsonl"):
        src = source_text().get(r["noteId"], "")
        for i, p in enumerate(r.get("premises") or []):
            q = norm(p.get("quote"))
            out.append((f"{r['noteId'][:8]}{r['noteId'][-4:]}_{i}", r["noteId"], r["group"], p["text"], p["about"], p["stance"], bool(q) and q in src))
    return out


def verified(): return [p for p in premises() if p[6]]


INDUCE = """下面是从小红书两性话题帖子里抽出来的“潜台词”：帖子没有明说、但默认成立的前提，每条一句话，前面标了它来自哪类搜索词组。
请把它们归纳成 15–25 种类型。要求：
1. 类型名用中立的陈述，只描述“默认了什么”，不做好坏评价（写“默认男方承担恋爱开销”，不写“物化女性”“捞女心态”这类评价词）。
2. 类型要覆盖男方和女方两边，同一件事男女方向相反时分成两类（例如默认男方多付出、默认女方多付出）。
3. 每种给：name（15 字以内）、definition（一句话，说清什么样的潜台词归这类）、about（主要在说谁：男方 / 女方 / 双方 / 无关性别）、examples（从下面挑 2 条原句）。
4. 再给一类“其他”，放不进任何类型的归它。
只输出 JSON：{"types": [{"name":..., "definition":..., "about":..., "examples": [...]}]}"""


def induce(n):
    vs = verified()
    by = defaultdict(list)
    for p in vs: by[p[2]].append(p)
    k = max(1, n // len(by))
    pick = [p for g, ps in by.items() for p in random.Random(f"pt{g}").sample(ps, min(k, len(ps)))]
    random.Random(1).shuffle(pick)
    text = "\n".join(f"[{V.ZH[p[2]]}] {p[3]}" for p in pick)
    body = {"model": OPUS, "max_tokens": 8000, "system": INDUCE, "messages": [{"role": "user", "content": text}]}
    msg = json.loads(L.ant(["messages", "create"], body, timeout=900))
    out = next(b["text"] for b in msg["content"] if b["type"] == "text")
    out = out[out.index("{"): out.rindex("}") + 1]
    types = json.loads(out)["types"]
    json.dump({"types": types, "sample": len(pick), "usage": msg["usage"]}, open(TYPES, "w"), ensure_ascii=False, indent=1)
    print(len(types), "types from", len(pick), "premises")
    for t in types: print(" -", t["name"], "|", t["about"], "|", t["definition"])


def assign_system(types):
    lines = "\n".join(f"{i + 1}. {t['name']}：{t['definition']}" for i, t in enumerate(types))
    return ("把每条潜台词归到下面一个类型里，只看这句话本身的意思。都不像的归“其他”。输出 JSON，items 按编号逐条给出，一条不漏。\n\n类型：\n" + lines)


def submit():
    types = json.load(open(TYPES))["types"]
    names = [t["name"] for t in types] + (["其他"] if "其他" not in [t["name"] for t in types] else [])
    sysp = assign_system([t for t in types if t["name"] != "其他"])
    sch = {"type": "object", "additionalProperties": False, "required": ["items"], "properties": {"items": {"type": "array", "items": {
        "type": "object", "additionalProperties": False, "required": ["i", "type"],
        "properties": {"i": {"type": "integer"}, "type": {"type": "string", "enum": names}}}}}}
    vs = verified()
    done = L.done_ids(f"{WORK}/raw_premise.jsonl")
    reqs = []
    for j in range(0, len(vs), CHUNK):
        cid = f"p{j // CHUNK:05d}"
        if cid in done: continue
        chunk = vs[j:j + CHUNK]
        text = "\n".join(f"[{k + 1}] {p[3]}" for k, p in enumerate(chunk)) + f"\n（共 {len(chunk)} 条，items 正好 {len(chunk)} 项。）"
        reqs.append({"custom_id": cid, "params": {"model": L.MODEL, "max_tokens": 60 + 25 * len(chunk), "thinking": {"type": "disabled"},
                                                   "output_config": {"effort": "low", "format": {"type": "json_schema", "schema": sch}},
                                                   "system": sysp, "messages": [{"role": "user", "content": text}]}})
    for i in range(0, len(reqs), L.CHUNK):
        out = json.loads(L.ant(["messages:batches", "create"], {"requests": reqs[i:i + L.CHUNK]}, timeout=900))
        L.append(BATCHES, {"batch": out["id"], "n": len(reqs[i:i + L.CHUNK]), "at": time.time()})
        print("submitted", out["id"], len(reqs[i:i + L.CHUNK]))


def collect():
    import subprocess
    bs = L.rows(BATCHES) if os.path.exists(BATCHES) else []
    for b in bs:
        if b.get("collected"): continue
        st = json.loads(L.ant(["messages:batches", "retrieve", "--message-batch-id", b["batch"]]))
        if st["processing_status"] != "ended": print(b["batch"], st["processing_status"]); continue
        p = subprocess.run(["ant", "messages:batches", "results", "--message-batch-id", b["batch"], "--format", "jsonl"],
                           capture_output=True, text=True, timeout=900)
        for line in p.stdout.splitlines():
            if not line.strip(): continue
            res = json.loads(line); rr = res["result"]
            if rr["type"] != "succeeded": continue
            m = rr["message"]
            try: lab = json.loads(next(x["text"] for x in m["content"] if x["type"] == "text"))
            except Exception: lab = None
            L.append(f"{WORK}/raw_premise.jsonl", dict(id=res["custom_id"], label=lab, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]]))
        b["collected"] = True
    with open(BATCHES, "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)
    return all(b.get("collected") for b in bs)


def write():
    lab = L.latest(f"{WORK}/raw_premise.jsonl")
    vs = verified()
    with open(f"{DATA}/premises_v4.jsonl", "w") as f:
        for j in range(0, len(vs), CHUNK):
            cid = f"p{j // CHUNK:05d}"
            chunk = vs[j:j + CHUNK]
            items = {it["i"]: it["type"] for it in (lab.get(cid, {}).get("label") or {}).get("items", [])}
            for k, p in enumerate(chunk):
                f.write(json.dumps(dict(noteId=p[1], group=p[2], text=p[3], about=p[4], stance=p[5], type=items.get(k + 1)), ensure_ascii=False) + "\n")
    ps = premises()
    print("written; premises", len(ps), "verified", len(vs), f"dropped {1 - len(vs) / max(1, len(ps)):.1%}")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "induce": induce(int(a[0]) if a else 1500)
    elif cmd == "submit": submit()
    elif cmd == "collect": print("all collected" if collect() else "pending")
    elif cmd == "write": write()
