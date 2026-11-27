"""Shared chart style for the report (report/STYLE.md V5/V9, v0.6 warm-red look). Import before plotting.
One accent hue for focus groups (red family, labelled directly), grey for the control group.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

font_manager.fontManager.addfont("/System/Library/Fonts/Hiragino Sans GB.ttc")
font_manager.fontManager.addfont("/System/Library/Fonts/Avenir Next.ttc")

RED, RED_D, RED_M, RED_L, BLUSH = "#E9505A", "#B8323D", "#F08A90", "#F7C6C8", "#FDF1F1"  # coral red, deliberately not the platform brand red
INK, DARK, MID, LINE = "#262626", "#5E5E5E", "#A8A8A8", "#E8E4E2"
# Old names kept so the analysis scripts keep importing them: TEAL = main series, TEAL1 = second, TEAL2 = light, TINT = card tint.
TEAL, TEAL1, TEAL2, TINT, ACCENT = RED, RED_D, RED_L, BLUSH, RED
# group -> color. Focus groups share the red hue (labelled in the chart), control is always grey.
GC = {"dating": RED, "conflict": RED_D, "threshold": RED_M, "buddy": "#D4606A", "relation": "#EDA3A7",
      "wealth": "#C98B90", "consume": "#E8BCBE", "control": MID}
ZH = {"dating": "相亲", "conflict": "两性对立", "relation": "纯感情", "threshold": "门槛", "buddy": "搭子", "wealth": "炫富", "consume": "消费", "control": "对照"}

plt.rcParams.update({
    "font.family": ["PingFang SC", "Hiragino Sans GB"], "axes.unicode_minus": False,  # svg text renders in the browser with PingFang
    "svg.fonttype": "none",  # keep text as text: crisp in print, same font as the page
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "text.color": INK, "axes.labelcolor": DARK, "xtick.color": DARK, "ytick.color": INK,
    "axes.edgecolor": LINE, "axes.linewidth": 0.7, "xtick.major.width": 0.6, "ytick.major.width": 0,
    "xtick.major.size": 2.5, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "x", "grid.color": "#F0ECEA", "grid.linewidth": 0.6,
    "axes.facecolor": "none", "figure.facecolor": "none", "savefig.facecolor": "none",  # charts sit on white cards
    "legend.frameon": False, "figure.dpi": 100, "savefig.bbox": "standard", "savefig.pad_inches": 0.02,  # figsize = printed size, so 8pt in the chart is 8pt on paper
})

MM = 1 / 25.4  # figure sizes in mm: full width 166mm, half 80mm


def save(fig, path):
    """SVG for the PDF, PNG (200dpi, white background) for video and review."""
    fig.savefig(path + ".svg")
    fig.savefig(path + ".png", dpi=200, facecolor="white")
    plt.close(fig)


# ---- emphasis colours for the figure pass: the group a chart is about = EM, other focus groups = EM_L, control = CTL
EM, EM_D, EM_L, CTL, CTL_L = "#E9505A", "#B8323D", "#F7C6C8", "#A8A8A8", "#E4E4E4"


def reg(id_, field="v"):
    """Read a frozen value from report/numbers.py STORED without importing it (importing recomputes everything, ~3 min)."""
    import ast, os, re
    src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "report", "numbers.py")).read()
    m = re.search(r'^    "' + re.escape(id_) + r'": (\{.*\}),?$', src, re.M)
    if not m: raise KeyError(id_)
    return ast.literal_eval(m.group(1).replace("nan", "None"))[field]
