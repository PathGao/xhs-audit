"""Ask Gemini to audit and rewrite the report templates into plain spoken Chinese, chunk by chunk.
Usage: .venv/bin/python -I report/humanize.py [--model gemini-4-neon] [--only N]
Reads GEMINI_API_KEY from the environment (never printed). Writes report/humanize/<chunk>.{json,html} and
report/humanize/audit.md; replaces a chunk in src/*.tpl.html only when the rewrite passes the guards below:
  same ⟦id⟧ placeholders, same HTML tag sequence, same numbers outside placeholders.
src/p45_verbatim.html (the researcher's own words) is never sent or touched.
"""
import json, os, re, sys, time, urllib.request
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
SRC, OUT = f"{HERE}/src", f"{HERE}/humanize"
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "gemini-4-neon"
ONLY = int(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
SKIP = {int(x) for x in sys.argv[sys.argv.index("--skip") + 1].split(",")} if "--skip" in sys.argv else set()

PROMPT = """你是中文科普编辑。下面是一份外部审计报告的一段 HTML 模板，读者是普通网友和视频观众，不是研究者。
任务有两步：
1. 审计：找出读起来不像人话的地方。比如报告腔、AI 腔（“值得注意的是”“综上所述”“进一步”“显著”）、没解释的术语（OR、CI、口径、基线、回归、置信区间、样本）、长句套长句、名词堆叠、被动句、一句话塞三件事。
2. 改写：改成像一个懂行的朋友当面讲给你听。短句，主动语态，术语第一次出现时用一句白话说清它回答什么问题，数字后面说清它对普通人意味着什么。

硬规则，违反任何一条都算失败：
- 所有 ⟦…⟧ 占位符原样保留，一个不多一个不少，不改里面任何字符。它们会被替换成数字。
- HTML 标签的种类、顺序、属性一律不变，只改标签之间的文字。不新增、不删除任何标签。
- 占位符以外出现的数字（年份、日期、页码、编号如 G5/DV1/Q1/2.3、倍数、百分比）原样保留，个数和值都不变，不新增数字。
- 不改变任何结论的强弱：原文说“不能确认”就不能改成“说明”；原文的限定（初步、可能、只能并列）必须保留。证据等级标签（事实数据、结果分析、个人臆测、事实可证、数据支持但有替代解释、推测）原样保留。
- 不加原文没有的事实、例子、比喻和评价。不用破折号串句，不用感叹号。
- 篇幅和原文相近，不要变长超过三成。
- 这是整份 HTML 中的一个片段，开头或结尾的标签可能不成对，照原样保留，不要补齐。
- 以下固定字样一字不改：封面标题、“外部独立审计报告 · 非平台委托”、“研究者的个人评价（原文）”、小节编号（如 2.3、图 2-5、表 3-1）、图表来源行里的文件名和脚本名、术语“一次性小号”“小号评分”。
- 已经很口语、读起来顺的句子不要硬改，audit 里也不用列它。

只输出 JSON：{"audit": ["问题1：原句片段 → 怎么改的", ...], "html": "改写后的完整 HTML"}

下面是这一段 HTML：
"""

TOK = re.compile(r"⟦[^⟧]*⟧")
TAG = re.compile(r"<(/?[a-zA-Z0-9]+)([^>]*)>")


def tags(h): return [(n, a.strip()) for n, a in TAG.findall(h)]


def nums(h):
    text = TAG.sub(" ", TOK.sub(" ", h))
    return Counter(re.findall(r"\d+(?:[.,]\d+)*", text))


def check(old, new):
    errs = []
    if Counter(TOK.findall(old)) != Counter(TOK.findall(new)): errs.append("占位符 ⟦…⟧ 的集合变了")
    if tags(old) != tags(new): errs.append("HTML 标签序列或属性变了")
    if nums(old) != nums(new):
        a, b = nums(old), nums(new)
        errs.append(f"占位符以外的数字变了：少了 {dict(a - b)}，多了 {dict(b - a)}")
    if len(TAG.sub("", new)) > 1.3 * len(TAG.sub("", old)) + 40: errs.append("比原文长了三成以上")
    return errs


def call(text, key):
    body = {"contents": [{"role": "user", "parts": [{"text": text}]}],
            "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"}}
    req = urllib.request.Request(f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent",
                                 json.dumps(body).encode(), {"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    return json.loads(d["candidates"][0]["content"]["parts"][0]["text"])


def chunks(path):
    """Split at <section> and <h2> starts so each request stays small; the separators stay with the chunk they open."""
    s = open(path).read()
    cut = sorted({m.start() for m in re.finditer(r"<section\b|<h2\b|<style\b", s)} | {m.end() for m in re.finditer(r"</style>", s)}) or [0]
    cut = [0] + [c for c in cut if c > 0] + [len(s)]
    return s, [s[a:b] for a, b in zip(cut, cut[1:])]


def one(k, name, part, key):
    new, errs, res = part, ["未调用"], {}
    for attempt in range(3):
        msg = PROMPT + part if attempt == 0 else PROMPT + part + "\n\n上一次改写没通过检查：" + "；".join(errs) + "。请严格遵守硬规则重新改写。"
        try:
            res = call(msg, key)
            errs = check(part, res.get("html", ""))
        except Exception as e:
            errs = [f"调用失败 {str(e)[:120]}"]; time.sleep(10)
        if not errs: new = res["html"]; break
    json.dump({"chunk": k, "file": name, "errors": errs, **res}, open(f"{OUT}/{name[:4]}_{k:02d}.json", "w"), ensure_ascii=False, indent=1)
    print(k, name, "ok" if not errs else errs, flush=True)
    return new, errs, res


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor
    assert check("<p>a ⟦x⟧ 3 天</p>", "<p>甲 ⟦x⟧ 3 天</p>") == []
    assert check("<p>a ⟦x⟧ 3</p>", "<p>a 3</p>") and check("<p>3</p>", "<p>4</p>") and check("<p>a</p>", "<p><b>a</b></p>")
    key = os.environ.get("GEMINI_API_KEY") or sys.exit("GEMINI_API_KEY not set")
    os.makedirs(OUT, exist_ok=True)
    audit = []
    FILES = [f for f in ("ch_front.tpl.html", "ch02.tpl.html", "ch03.tpl.html", "ch_back.tpl.html", "conclusions.tpl.html") if os.path.exists(f"{SRC}/{f}")]
    # --new-only OLD1,OLD2: skip chunks whose text already appears verbatim in these earlier (already rewritten) templates
    OLD = "".join(open(f).read() for f in sys.argv[sys.argv.index("--new-only") + 1].split(",")) if "--new-only" in sys.argv else ""
    for name in FILES:
        path = f"{SRC}/{name}"
        whole, parts = chunks(path)
        todo = {k: p for k, p in enumerate(parts, 1)
                if (ONLY is None or k == ONLY) and k not in SKIP and TAG.sub("", p).strip()
                and not p.lstrip().startswith("<style") and not (OLD and p.strip() in OLD)}
        with ThreadPoolExecutor(6) as ex:  # shortcut: fixed 6 parallel requests, lower it if the API rate-limits
            done = {k: ex.submit(one, k, name, p, key) for k, p in todo.items()}
            done = {k: f.result() for k, f in done.items()}
        out = []
        for k, part in enumerate(parts, 1):
            if k not in done: out.append(part); continue
            new, errs, res = done[k]
            audit.append(f"\n## {name} 第 {k} 段{'：已采用' if not errs else '：未采用，保留原文。原因 ' + '；'.join(errs)}\n")
            audit += [f"- {a}" for a in res.get("audit", [])]
            out.append(new)
        open(path, "w").write("".join(out))
    open(f"{OUT}/audit_round2.md", "w").write(f"# Gemini（{MODEL}）人言化审计，第二轮\n" + "\n".join(audit) + "\n")
