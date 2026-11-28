"""v8 cross-model check of the women-vs-men main line: re-judge with Sonnet the relationship script (v4) and the author's
stance on each filled role (claim_v8), on every men's on-topic post plus an equal number of women's on-topic posts.

Why: the v4 cross sample (300 random posts) holds only ~40 men's posts, too few to say whether the women-vs-men
comparison survives a change of judge.

Sample: all on-topic (v4 on_topic=是) posts with author gender 男 (topics_v4 rule: profile, then text), plus the same number
of women's on-topic posts drawn at random within each keyword group in proportion to the women's own group mix (so the
women's sample estimates the women's population). Seed fixed. Author gender and the sample frame stay those of the
stored Haiku pass; only the labels change.

Prompts: label_v4.params(model=Sonnet) unchanged (same codebook and schema). Claim: claim_v8's prompt and schema, built
from Sonnet's own script (the roles Sonnet filled), Sonnet params (no thinking:disabled, no effort).

Usage: .venv/bin/python -I analysis/cross_v8.py <cmd>
  sample           print the sample size by gender x group
  pilot [N=20]     realtime v4 + claim calls on N posts of the sample -> labels_work/pilot_cross8.jsonl; prints unit cost
  submit v4|claim  batch the sample (resume-safe); claim needs the v4 pass collected
  collect v4|claim download ended batches into labels_work/raw_cross8_<kind>.jsonl
  write            build data/cross_v8.jsonl (one row per post: Haiku and Sonnet script, Haiku and Sonnet claim)
  usage            token use and cost (Sonnet price)
"""
import json, os, random, subprocess, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cache

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import label_haiku as L
import label_v3 as V
import label_v4 as V4
import claim_v8 as C

WORK, DATA = L.WORK, L.DATA
SONNET = "claude-sonnet-5-5"
PRICE = (2.00, 10.00)  # $/M input, output (Sonnet 5.5); batches are half price
SEED = 20261128
PILOT = f"{WORK}/pilot_cross8.jsonl"
RAW = {k: f"{WORK}/raw_cross8_{k}.jsonl" for k in ("v4", "claim")}
BATCHES = {k: f"{WORK}/batches_cross8_{k}.jsonl" for k in ("v4", "claim")}
OUT = f"{DATA}/cross_v8.jsonl"


@cache
def sample():
    t = C.tv4()
    its = {it[1]["noteId"]: it for it in V.note_items()}
    on = [x for x in t.values() if x["on4"] and x["nid"] in its]
    men = sorted((x for x in on if x["gender"] == "男"), key=lambda x: x["nid"])
    women = defaultdict(list)
    for x in sorted((x for x in on if x["gender"] == "女"), key=lambda x: x["nid"]): women[x["group"]].append(x)
    nw = sum(len(v) for v in women.values())
    # largest-remainder allocation of len(men) draws over the women's groups, proportional to the women's group sizes
    quota = {g: len(men) * len(v) / nw for g, v in women.items()}
    k = {g: int(q) for g, q in quota.items()}
    for g in sorted(quota, key=lambda g: quota[g] - k[g], reverse=True)[:len(men) - sum(k.values())]: k[g] += 1
    rnd = random.Random(SEED)
    pick = [x for g in sorted(women) for x in rnd.sample(women[g], k[g])]
    return [its[x["nid"]] for x in men + pick]


def v4_params(x, r):
    return V4.params(x, r, model=SONNET)


def x4_sonnet(x, lab):
    """the claim prompt's role lines come from Sonnet's own script; author gender stays the sample's."""
    return dict(gender=C.tv4()[x["noteId"]]["gender"], script=lab["script"])


def claim_params(x4, r):
    p = C.params(x4, r)
    p["model"] = SONNET
    p.pop("thinking"); p["output_config"].pop("effort"); p["max_tokens"] = 3000
    return p


def has_roles(lab):
    return lab is not None and lab.get("on_topic") is not None and bool(C.filled(dict(script=lab["script"])))


def realtime(params):
    last = ""
    for attempt in range(4):
        try:
            msg = json.loads(L.ant(["messages", "create"], params, timeout=300))
            lab, err = V4.parse(msg)
            u = msg["usage"]
            return lab, err, [u["input_tokens"], u["output_tokens"]]
        except Exception as e:
            time.sleep(2 * (attempt + 1)); last = str(e)
    return None, f"call:{last}"[:200], [0, 0]


def pilot(n):
    pick = random.Random("cross8pilot").sample(sample(), n)

    def one(it):
        cid, x, r = it
        lab, err, u = realtime(v4_params(x, r))
        row = dict(id=cid, kind="v4", label=lab, error=err, usage=u, mode="realtime")
        out = [row]
        if has_roles(lab):
            cl, e2, u2 = realtime(claim_params(x4_sonnet(x, lab), r))
            out.append(dict(id=cid, kind="claim", label=cl, error=e2, usage=u2, mode="realtime"))
        return out
    with ThreadPoolExecutor(8) as ex: res = [r for rs in ex.map(one, pick) for r in rs]
    with open(PILOT, "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
    for kind in ("v4", "claim"):
        rs = [r for r in res if r["kind"] == kind]
        if not rs: continue
        usd = sum(cost(r["usage"], batch=True) for r in rs) / len(rs)
        print(kind, "calls", len(rs), "errors", sum(r["label"] is None for r in rs),
              "mean tokens in/out %.0f/%.0f" % (sum(r["usage"][0] for r in rs) / len(rs), sum(r["usage"][1] for r in rs) / len(rs)),
              "batch $/call %.4f" % usd)
    nv = sum(r["kind"] == "v4" for r in res); nc = sum(r["kind"] == "claim" for r in res)
    v4c = sum(cost(r["usage"], True) for r in res if r["kind"] == "v4") / max(nv, 1)
    clc = sum(cost(r["usage"], True) for r in res if r["kind"] == "claim") / max(nc, 1)
    N = len(sample())
    print("sample", N, "| est. batch cost v4 $%.2f, claim $%.2f (claim share %.2f)" % (v4c * N, clc * N * nc / max(nv, 1), nc / max(nv, 1)))


def cost(u, batch):
    return (u[0] * PRICE[0] + u[1] * PRICE[1]) / 1e6 * (.5 if batch else 1)


def todo_params(kind):
    if kind == "v4":
        return [(cid, v4_params(x, r)) for cid, x, r in sample()]
    lab = L.latest(RAW["v4"])
    out = []
    for cid, x, r in sample():
        l = lab.get(cid, {}).get("label")
        if has_roles(l): out.append((cid, claim_params(x4_sonnet(x, l), r)))
    return out


def submit(kind):
    pending = set()
    if os.path.exists(BATCHES[kind]):
        for b in L.rows(BATCHES[kind]):
            if not b.get("collected"): pending |= set(b["ids"])
    done = L.done_ids(RAW[kind])
    todo = [(c, p) for c, p in todo_params(kind) if c not in done and c not in pending]
    print(kind, "todo", len(todo), "pending", len(pending))
    for i in range(0, len(todo), L.CHUNK):
        chunk = todo[i:i + L.CHUNK]
        body = {"requests": [{"custom_id": c, "params": p} for c, p in chunk]}
        out = json.loads(L.ant(["messages:batches", "create"], body, timeout=900))
        L.append(BATCHES[kind], {"batch": out["id"], "ids": [c for c, _ in chunk], "at": time.time()})
        print("submitted", out["id"], len(chunk), flush=True)


def collect(kind):
    if not os.path.exists(BATCHES[kind]): return True
    bs = L.rows(BATCHES[kind])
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
            L.append(RAW[kind], dict(id=cid, label=lab, error=err, usage=[m["usage"]["input_tokens"], m["usage"]["output_tokens"]], mode="batch"))
            ok += lab is not None; bad += lab is None
        b["collected"] = True
        print(b["batch"], "ok", ok, "failed", bad, flush=True)
    with open(BATCHES[kind], "w") as f: f.writelines(json.dumps(b) + "\n" for b in bs)
    return all(b.get("collected") for b in bs)


def write():
    t = C.tv4()
    hv4 = L.latest(f"{WORK}/raw_v4_notes.jsonl")
    sv4, scl = L.latest(RAW["v4"]), L.latest(RAW["claim"])
    hcl = {}
    if os.path.exists(C.OUT):
        for r in L.rows(C.OUT): hcl[r["noteId"]] = r["roles"]
    n = dropped = judged = 0
    with open(OUT, "w") as f:
        for cid, x, r in sample():
            if cid not in sv4: continue
            x4, h, s = t[x["noteId"]], hv4[cid]["label"], sv4[cid]["label"]
            roles, tx = {}, C.text(r)
            for slot in C.filled(dict(script=s["script"])):
                v = (scl.get(cid, {}).get("label") or {}).get(slot)
                if v is None: continue
                judged += 1
                st = v["stance"]
                if st != "看不出" and not C.qok(v["quote"], tx): st, dropped = "丢弃", dropped + 1
                roles[slot] = dict(who=s["script"][slot], stance=st, quote=v["quote"])
            f.write(json.dumps(dict(noteId=x["noteId"], cid=cid, group=x4["group"], gender=x4["gender"], purpose=x4["purpose"],
                                    haiku=dict(on_topic=h["on_topic"], author_gender=h["author_gender"], script=h["script"]),
                                    sonnet=dict(on_topic=s["on_topic"], author_gender=s["author_gender"], script=s["script"]),
                                    claim_haiku=hcl.get(x["noteId"]), claim_sonnet=roles if cid in scl else None),
                               ensure_ascii=False) + "\n"); n += 1
    print("written", n, "of", len(sample()), "| sonnet claim judgments", judged, "dropped", dropped)


def usage():
    tot = 0.0
    for p in (PILOT, *RAW.values()):
        if not os.path.exists(p): continue
        rs = L.rows(p)
        usd = sum(cost(r["usage"], r.get("mode") == "batch") for r in rs)
        tot += usd
        print(os.path.basename(p), "calls", len(rs), "$%.3f" % usd)
    print("total $%.3f" % tot)


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    if cmd == "sample":
        t = C.tv4()
        print(len(sample()), Counter((t[x["noteId"]]["gender"], x["group"]) for _, x, _ in sample()))
    elif cmd == "pilot": pilot(int(a[0]) if a else 20)
    elif cmd == "submit": submit(a[0])
    elif cmd == "collect": print("all collected" if collect(a[0]) else "pending")
    elif cmd == "write": write()
    elif cmd == "usage": usage()
