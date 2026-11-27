"""First-pass analysis of crawled notes: per-note account/comment features compared across keyword groups,
and fuzzy phrase mining (char n-grams shared by many accounts, so reworded copies of one script still count).
Usage: .venv/bin/python -I analyze.py            -> prints tables; writes data/features.jsonl
"""
import json, os, re, statistics as st
from collections import Counter, defaultdict

DATA = os.environ.get("XHS_DATA", "data")
TOPIC = re.compile(r"相亲|征婚|对象|交友|男朋友|男友|女朋友|老公|老婆|彩礼|年薪|脱单|恋爱|单身|零花钱|结婚|AA|抠|男生|女生|找男|找女")
CITIES = "北京|上海|广州|深圳|杭州|成都|重庆|武汉|西安|南京|天津|苏州|长沙|郑州|青岛|厦门|合肥|济南|沈阳|大连|宁波|无锡|福州|昆明|南宁|哈尔滨|长春|石家庄|太原|南昌|贵阳|兰州|海口|东莞|佛山|珠海"
CITY = re.compile(CITIES)
NOISE = re.compile(r"\[[^\]]{1,8}\]|#[^#\s]{1,30}#?|@\S+|[^\w一-鿿]|_|\d")


def rows(name):
    p = f"{DATA}/{name}"
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def num(s):
    s = str(s or "0").replace("+", "")
    return int(float(s.replace("万", "")) * 10000) if "万" in s else int(re.sub(r"\D", "", s) or 0)


def ts(hex_id):
    return int(hex_id[:8], 16)


def all_comments(r):
    for c in r.get("comments") or []:
        yield c
        yield from c.get("subs") or []


def features(r, p, group):
    n = r["note"]
    uid = (n.get("user") or {}).get("userId", "")
    b = (p or {}).get("basic") or {}
    inter = {i["type"]: num(i.get("count")) for i in (p or {}).get("interactions") or []}
    pnotes = (p or {}).get("notes") or []
    times = sorted(ts(x["id"]) for x in pnotes if x.get("id"))
    it = n.get("interact") or {}
    likes, comments, collects, shares = (num(it.get(k)) for k in ("likedCount", "commentCount", "collectedCount", "shareCount"))
    cs = list(all_comments(r))
    author = [c for c in cs if "is_author" in (c.get("tags") or [])]
    others = [c for c in cs if "is_author" not in (c.get("tags") or [])]
    text = (n.get("title") or "") + "\n" + (n.get("desc") or "")
    ip = b.get("ipLocation") or n.get("ipLocation")
    claimed = set(CITY.findall(text))
    post_t = (n.get("time") or 0) / 1000
    return {
        "noteId": r["noteId"], "userId": uid, "group": group, "kw": r.get("kw"),
        "nick": b.get("nickname"), "bio": b.get("desc"), "gender": b.get("gender"),
        "fans": inter.get("fans"), "follows": inter.get("follows"), "posted": len(pnotes) if p else None,
        "likes": likes, "comments": comments, "collects": collects, "shares": shares,
        "uid_age_d": (r["fetchedAt"] / 1000 - ts(uid)) / 86400 if uid else None,
        "first_post_gap_d": (times[0] - ts(uid)) / 86400 if times and uid else None,  # registration -> oldest visible note
        "span_d": (times[-1] - times[0]) / 86400 if len(times) > 1 else 0 if times else None,
        "pos": times.index(ts(r["noteId"])) + 1 if ts(r["noteId"]) in times else None,
        "on_topic": sum(bool(TOPIC.search(x.get("title") or "")) for x in pnotes) / len(pnotes) if pnotes else None,
        "pinned": any("user_top" in (c.get("tags") or []) for c in cs),
        "author_replies": len(author),
        "edit_min": ((n.get("lastUpdateTime") or 0) - (n.get("time") or 0)) / 60000,
        "hour": __import__("time").localtime(post_t).tm_hour if post_t else None,
        "body_len": len(n.get("desc") or ""), "hashtags": len(n.get("tags") or []),
        "img": n.get("imageCount"), "video": n.get("type") == "video",
        "ip_mismatch": bool(ip and claimed and ip not in claimed),
        "claimed_city": "|".join(sorted(claimed)),
        "c_same_ip": sum(c.get("ip") == ip for c in others) / len(others) if others and ip else None,
        "c_fast": sum((c.get("t") or 0) / 1000 - post_t < 3600 for c in others) / len(others) if others and post_t else None,
        "collect_like": collects / likes if likes >= 10 else None,
        "comment_like": comments / likes if likes >= 10 else None,
    }


def share(xs, f):
    xs = [x for x in xs if f(x) is not None]
    return f"{sum(bool(f(x)) for x in xs) / len(xs):.0%}" if xs else "-"


def med(xs, k):
    v = [x[k] for x in xs if x[k] is not None]
    return f"{st.median(v):.1f}" if v else "-"


def ngrams(s, n):
    s = NOISE.sub("", s or "")
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def mine(texts_by_acct, base_by_acct, n=6, min_acc=8, top=40):
    """Char n-grams used by many distinct accounts; lift vs. control accounts. Greedy de-overlap for readability."""
    cnt, base = Counter(), Counter()
    for grams in texts_by_acct.values(): cnt.update(grams)
    for grams in base_by_acct.values(): base.update(grams)
    nb = max(len(base_by_acct), 1)
    out, shown = [], []
    for g, c in cnt.most_common():
        if c < min_acc or len(out) >= top: break
        if any(len(set(g) & set(s)) >= n - 2 and (g[1:] in s or g[:-1] in s or s[1:] in g or s[:-1] in g) for s in shown): continue
        shown.append(g)
        out.append((g, c, base[g] / nb))
    return out


if __name__ == "__main__":
    cards = {}
    for c in rows("cards.jsonl"): cards.setdefault(c["noteId"], c)
    profiles = {p["userId"]: p for p in rows("profiles.jsonl")}
    feats, seen = [], set()
    for r in rows("notes.jsonl"):
        if not r.get("note") or r.get("error") or r["noteId"] in seen: continue
        seen.add(r["noteId"])
        uid = (r["note"].get("user") or {}).get("userId")
        feats.append(features(r, profiles.get(uid), cards.get(r["noteId"], {}).get("group") or "?"))
    with open(f"{DATA}/features.jsonl", "w") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in feats)

    # 0. sanity: is the userId timestamp a registration time? It must never be after the account's oldest note.
    ok = [x for x in feats if x["first_post_gap_d"] is not None]
    print(f"userId-ts <= oldest note: {sum(x['first_post_gap_d'] >= -0.01 for x in ok)}/{len(ok)}")

    groups = ["dating", "buddy", "conflict", "relation", "threshold", "wealth", "consume", "control"]
    by = {g: [x for x in feats if x["group"] == g] for g in groups}
    print("\n| 指标 | " + " | ".join(groups) + " |")
    print("|---" * (len(groups) + 1) + "|")
    lines = [
        ("帖子数", lambda xs: str(len(xs))),
        ("粉丝<100", lambda xs: share(xs, lambda x: None if x["fans"] is None else x["fans"] < 100)),
        ("主页笔记≤3", lambda xs: share(xs, lambda x: None if x["posted"] is None else x["posted"] <= 3)),
        ("本帖是主页第1-3帖", lambda xs: share(xs, lambda x: None if x["pos"] is None else x["pos"] <= 3)),
        ("主页两性占比≥80%", lambda xs: share(xs, lambda x: None if x["on_topic"] is None else x["on_topic"] >= .8)),
        ("账号年龄中位(天)", lambda xs: med(xs, "uid_age_d")),
        ("注册→首帖中位(天)", lambda xs: med(xs, "first_post_gap_d")),
        ("主页跨度中位(天)", lambda xs: med(xs, "span_d")),
        ("关注=0", lambda xs: share(xs, lambda x: None if x["follows"] is None else x["follows"] == 0)),
        ("有置顶评论", lambda xs: share(xs, lambda x: x["pinned"])),
        ("首屏有作者回复", lambda xs: share(xs, lambda x: x["author_replies"] > 0)),
        ("IP与帖中城市不符", lambda xs: share(xs, lambda x: x["ip_mismatch"] if x["claimed_city"] else None)),
        ("评论/赞 中位", lambda xs: med(xs, "comment_like")),
        ("藏/赞 中位", lambda xs: med(xs, "collect_like")),
        ("评论者与作者同IP", lambda xs: med(xs, "c_same_ip")),
        ("1小时内评论占比", lambda xs: med(xs, "c_fast")),
        ("发帖后编辑>10分钟", lambda xs: share(xs, lambda x: x["edit_min"] > 10)),
        ("正文长度中位", lambda xs: med(xs, "body_len")),
        ("话题数中位", lambda xs: med(xs, "hashtags")),
        ("视频帖", lambda xs: share(xs, lambda x: x["video"])),
        ("性别=1", lambda xs: share(xs, lambda x: None if x["gender"] is None else x["gender"] == 1)),
        ("性别=2", lambda xs: share(xs, lambda x: None if x["gender"] is None else x["gender"] == 2)),
    ]
    for name, f in lines:
        print(f"| {name} | " + " | ".join(f(by[g]) for g in groups) + " |")

    hours = Counter(x["hour"] for x in by["dating"] if x["hour"] is not None)
    print("\ndating 发帖小时:", " ".join(f"{h}:{hours[h]}" for h in range(24)))

    # Fuzzy phrases: each account counted once per n-gram, so one spammer repeating itself doesn't inflate.
    notes = {r["noteId"]: r for r in rows("notes.jsonl") if r.get("note") and not r.get("error")}
    src = defaultdict(lambda: defaultdict(set))  # (source, side) -> uid -> grams
    for x in feats:
        r = notes[x["noteId"]]; side = "ctl" if x["group"] == "control" else "tgt" if x["group"] in ("dating", "conflict") else None
        if not side: continue
        n = r["note"]
        src[("正文", side)][x["userId"]] |= ngrams((n.get("title") or "") + (n.get("desc") or ""), 6)
        src[("简介", side)][x["userId"]] |= ngrams(x["bio"], 4)
        for c in all_comments(r):
            tags = c.get("tags") or []
            if "user_top" in tags: src[("置顶", side)][x["userId"]] |= ngrams(c.get("text"), 5)
            elif "is_author" in tags: src[("作者回复", side)][x["userId"]] |= ngrams(c.get("text"), 5)
            elif c.get("uid"): src[("他人评论", side)][c["uid"]] |= ngrams(c.get("text"), 5)
    for name, min_acc in (("正文", 15), ("简介", 5), ("置顶", 3), ("作者回复", 4), ("他人评论", 6)):
        res = mine(src[(name, "tgt")], src[(name, "ctl")], n=6 if name == "正文" else 4 if name == "简介" else 5, min_acc=min_acc, top=30)
        print(f"\n## {name}（相亲+对立组账号数；对照组使用率）")
        print("  ".join(f"{g}:{c}({b:.0%})" for g, c, b in res))
