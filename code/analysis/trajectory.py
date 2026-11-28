"""Account posting trajectory: does the author warm up an account with a few life posts and then switch to dating posts?
The researcher's agency model V2 (user, 2026-11-28): "中介都藏得很好，一般两三条生活帖后开始发相亲帖".

Usage: imported by report/regs/topics.py; `python -I analysis/trajectory.py` prints the shares. Read-only on data/.
Input: the author's profile note list (newest ~60 notes: id + title). Post time comes from the note id (hex timestamp).
Classes, oldest note first:
  看不全        the list holds >= 55 notes, so older notes may be hidden
  起号轨迹      1-5 notes before the first dating-title note, none of them on a gender topic, all within WARMUP_DAYS of it,
                and >= 80% of the notes from the first dating note on are on a gender topic
  一上来就发    the first visible note is already a dating-title note
  其他          anything else (long-running life account, mixed account)
Title classes are keyword rules on titles only (no body text in the list): DATING for dating posts, analyze.TOPIC for any
gender-relationship topic. Keyword rules miss untitled and image-only notes.
"""
import os, re, sys
from collections import Counter

ROOT = os.environ.get("XHS_ROOT", ".")  # project root of the original layout (data/, analysis/, report/)
sys.path.insert(0, ROOT)
from analyze import TOPIC, ts

DATING = re.compile(r"相亲|征婚|找对象|对象|脱单|找男|找女|男朋友|女朋友|交友|单身|奔现|处对象|谈恋爱|npy")
WARMUP_DAYS = 60
MAX_PREFIX = 5


def classify(profile, warmup_days=WARMUP_DAYS, max_prefix=MAX_PREFIX):
    notes = [n for n in (profile or {}).get("notes") or [] if n.get("id")]
    if not notes: return None
    if len(notes) >= 55: return "看不全"
    notes.sort(key=lambda n: ts(n["id"]))
    first = next((i for i, n in enumerate(notes) if DATING.search(n.get("title") or "")), None)
    if first is None: return "其他"
    if first == 0: return "一上来就发"
    pre, post = notes[:first], notes[first:]
    on = lambda n: bool(TOPIC.search(n.get("title") or ""))
    if (first <= max_prefix and not any(on(n) for n in pre)
            and ts(notes[first]["id"]) - ts(pre[0]["id"]) <= warmup_days * 86400
            and sum(on(n) for n in post) / len(post) >= .8):
        return "起号轨迹"
    return "其他"


if __name__ == "__main__":
    import json
    prof = {}
    for l in open(f"{ROOT}/data/profiles.jsonl"):
        r = json.loads(l); prof[r["userId"]] = r
    seen, by = set(), {}
    for l in open(f"{ROOT}/data/features.jsonl"):
        x = json.loads(l)
        if x["userId"] in seen: continue
        seen.add(x["userId"]); by.setdefault(x["group"], Counter())[classify(prof.get(x["userId"]))] += 1
    for g, c in by.items():
        n = sum(v for k, v in c.items() if k)
        print(g, n, {k: f"{v / n:.1%}" for k, v in c.most_common() if k})
