"""Sub-groups inside each keyword category, by what the post is actually for (user, 2026-11-28: e.g. dating posts that
recruit a 搭子 / an offline meet-up are their own kind). Rules over existing labels only (v3 purpose, post_role,
romance_intent, money_flow, poster_type, paid_service, on_topic; rules_v3.service_pattern) — no new model calls.
First matching rule wins, in the order listed.
"""
SUB = {
    "dating": [
        ("off", "跑题", lambda x: not x["on_topic"]),
        ("agent", "中介代发和引流", lambda x: x["purpose"] in ("中介代发", "引流或广告") or x["poster_type"] in ("中介或红娘", "推广带货")),
        ("f2m", "女找男征婚", lambda x: x["purpose"] == "找对象" and x.get("seek") == "女找男"),
        ("m2f", "男找女征婚", lambda x: x["purpose"] == "找对象" and x.get("seek") == "男找女"),
        ("seek", "方向不明的征婚", lambda x: x["purpose"] == "找对象"),
        ("buddy", "交友搭子式（约线下、扩列）", lambda x: x["purpose"] == "找朋友或搭子"),
        ("talk", "相亲经历、经验和讨论", lambda x: True),
    ],
    "conflict": [
        ("off", "跑题", lambda x: not x["on_topic"]),
        ("drama", "剧评影视", lambda x: x["purpose"] == "剧情讨论" or x["poster_type"] == "剧评影视"),
        ("ad", "广告引流", lambda x: x["purpose"] in ("引流或广告", "中介代发") or x["poster_type"] in ("推广带货", "中介或红娘")),
        ("seek", "借题找对象", lambda x: x["purpose"] in ("找对象", "找朋友或搭子")),
        ("recv", "晒收钱收礼", lambda x: x["purpose"] == "晒" and x["money_flow"] == "男给女"),
        ("show", "晒其他", lambda x: x["purpose"] == "晒"),
        ("stingy", "吐槽或求助：钱和付出", lambda x: x["purpose"] in ("吐槽", "求助") and x["money_flow"] != "不涉及"),
        ("vent", "吐槽或求助：其他", lambda x: x["purpose"] in ("吐槽", "求助")),
        ("judge", "求评判般配", lambda x: x["purpose"] == "求评判般配"),
        ("teach", "教方法（上嫁、让对方付出等）", lambda x: x["purpose"] == "教方法"),
        ("talk", "观点讨论和挑事", lambda x: True),
    ],
    "threshold": [
        ("off", "跑题", lambda x: not x["on_topic"]),
        ("set", "设门槛", lambda x: x.get("post_role") == "设门槛"),
        ("self", "被门槛卡住的人自述", lambda x: x.get("post_role") == "被门槛卡住的人自述"),
        ("talk", "谈门槛", lambda x: x.get("post_role") == "谈门槛"),
        ("borrow", "只是借词", lambda x: True),
    ],
    "buddy": [
        ("off", "跑题", lambda x: not x["on_topic"]),
        ("ad", "引流推广", lambda x: x["purpose"] in ("引流或广告", "中介代发") or x["poster_type"] in ("推广带货", "中介或红娘")),
        ("edge", "恋爱边缘交友", lambda x: x["purpose"] in ("找对象", "找朋友或搭子") and x.get("romance_intent") in ("明说", "暗示")),
        ("act", "纯交友和活动搭子", lambda x: x["purpose"] in ("找对象", "找朋友或搭子")),
        ("talk", "讨论异性友谊和交友经验", lambda x: True),
    ],
    "relation": [
        ("off", "跑题", lambda x: not x["on_topic"]),
        ("paid", "付费挽回和引流", lambda x: x.get("paid_service") or x["service"] or x["purpose"] == "引流或广告"),
        ("seek", "征婚外溢", lambda x: x["purpose"] in ("找对象", "找朋友或搭子")),
        ("vent", "冲突求助和倾诉", lambda x: x["purpose"] in ("求助", "吐槽")),
        ("show", "晒恋爱", lambda x: x["purpose"] in ("晒", "求评判般配")),
        ("teach", "情感说教", lambda x: x["purpose"] in ("教方法", "科普或讨论") or x["poster_type"] == "情感或成长博主"),
        ("talk", "其他讨论", lambda x: True),
    ],
    "wealth": [
        ("off", "跑题", lambda x: not x["on_topic"]),
        ("ad", "广告推广", lambda x: x["purpose"] in ("引流或广告", "中介代发") or x["poster_type"] in ("推广带货", "专业服务", "中介或红娘")),
        ("seek", "借题找对象", lambda x: x["purpose"] in ("找对象", "找朋友或搭子")),
        ("gift", "晒男方送的", lambda x: x["purpose"] in ("晒", "求评判般配") and x["money_flow"] == "男给女"),
        ("self", "晒自己消费和生活", lambda x: x["purpose"] in ("晒", "求评判般配")),
        ("marry", "谈嫁有钱人和教方法", lambda x: x["purpose"] in ("教方法", "科普或讨论", "挑事")),
        ("talk", "其他讨论和吐槽", lambda x: True),
    ],
}


def subtype(x):
    """x = a topics_v3 table row. Returns the sub-group key."""
    for key, name, cond in SUB[x["group"]]:
        if cond(x): return key
    return None


NAMES = {g: {k: n for k, n, _ in rules} for g, rules in SUB.items()}
