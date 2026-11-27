"""Account-side 'sparse account' signals, one definition for every script (report 3.2).
Input: a row of data/features.jsonl (analyze.py) and the author's profile row.
v0.2 (2026-11-13, review F3): 'late start' dropped (69% dating vs 81% control: not a signal once the span
condition is removed); topic share excludes the sampled note (it is on-topic by construction).
v0.3 (2026-11-16, user's field rules): fans<100 -> fans AND follows <50; "1-3 notes" + "span <30 d" merged into
"no note older than 180 d before the sampled one" (post count dropped: user, 11-16, says count means nothing); added "author never replies"
(only notes that have comments; we see the first ~10 comments, so it over-counts).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import TOPIC, ts

NAMES = ["粉丝和关注都不到 50", "主页没有比该帖早半年以上的旧帖", "有评论但作者一条没回", "性别未设置", "其他笔记八成以上是两性题材"]


def other_topic_share(feat, profile):
    others = [n for n in (profile or {}).get("notes") or [] if n.get("id") != feat["noteId"]]
    return sum(bool(TOPIC.search(n.get("title") or "")) for n in others) / len(others) if others else None


def signals(feat, profile, fan_cut=50, old_days=180):
    """List of 5 bools, or None when the profile is missing. Cut-offs are parameters only for the sensitivity table."""
    if feat.get("posted") is None:
        return None
    ot = other_topic_share(feat, profile)
    times = [ts(n["id"]) for n in (profile or {}).get("notes") or [] if n.get("id")]
    return [feat["fans"] is not None and feat["follows"] is not None and feat["fans"] < fan_cut and feat["follows"] < fan_cut,
            feat["posted"] < 55 and (not times or ts(feat["noteId"]) - min(times) < old_days * 86400),  # profile shows only the newest ~60: a fuller list may hide old notes
            bool(feat.get("comments")) and feat.get("author_replies") == 0,
            feat["gender"] == 2,
            ot is not None and ot >= .8]


def score(feat, profile, **cuts):
    s = signals(feat, profile, **cuts)
    return None if s is None else sum(s)


def band(sc):
    """0-1 / 2-3 / 4-5: the bands used in every table."""
    return None if sc is None else "0–1" if sc <= 1 else "2–3" if sc <= 3 else "4–5"


if __name__ == "__main__":
    nid, old = "6ad50000" + "0" * 16, "5d000000" + "0" * 16  # synthetic ids: only the timestamp prefix matters
    f = {"noteId": nid, "posted": 2, "fans": 5, "follows": 3, "comments": 4, "author_replies": 0, "gender": 2}
    assert signals(f, {"notes": [{"id": nid, "title": "相亲"}]}) == [True, True, True, True, False]
    assert signals(f, {"notes": [{"id": nid}, {"id": old}]})[1] is False  # has a years-old note
    assert signals({**f, "follows": 80, "comments": 0}, {})[:3] == [False, True, False]
    assert band(4) == "4–5" and band(1) == "0–1"
    print("ok")
