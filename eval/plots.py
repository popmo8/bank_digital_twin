"""輸出 demo 圖表（PNG）。

配色採用經色盲安全驗證的類別色（藍、橘、青綠、黃，依固定順序），
格線與座標軸為淡色細線；同一張圖不放兩個 y 軸。
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from sim.entities import ACTION_ZH, ACTIONS, OPTION_ZH  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
INK, INK2, GRID, AXIS, GRAY = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BAND = "#fdf1e9"

_CJK = ["PingFang TC", "Heiti TC", "Noto Sans CJK TC", "Microsoft JhengHei", "Arial Unicode MS", "SimHei"]


def setup_style() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    available = {f.name for f in font_manager.fontManager.ttflist}
    fonts = [f for f in _CJK if f in available] + ["DejaVu Sans"]
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": fonts, "axes.unicode_minus": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "font.size": 10,
    })


def _pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def _save(fig, path: Path, title: str, subtitle: str | None = None):
    h = fig.get_figheight()                      # 以英吋換算，標題區高度固定
    fig.tight_layout(rect=(0, 0, 1, 1 - (0.85 if subtitle else 0.5) / h))
    fig.text(0.01, 1 - 0.08 / h, title, ha="left", va="top", fontsize=15, fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.01, 1 - 0.43 / h, subtitle, ha="left", va="top", fontsize=10, color=INK2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
SOP_C, AI_C = ORANGE, BLUE
YI = 1e4          # 萬元 → 億元


def _injections(ax, history: dict, cases: dict, y: float | None = None):
    for h in history["generations"]:
        for t in h.get("injected", []):
            ax.axvline(h["gen"], color=GRAY, lw=1, ls=":", zorder=0)
            if y is not None:
                ax.text(h["gen"] + 0.08, y, f"注入\n{SHORT_NAME.get(t, t)}", fontsize=8, color=INK2, va="top")


SHORT_NAME = {"fake_bank_insider": "冒充本行行員", "split_withdrawal": "拆單", "deepfake_video": "AI 深偽視訊"}


def results(sop: dict, ai: dict, path: Path, ai_label: str = "AI 櫃員") -> None:
    """三個主要數字：測試集 A（2025 華南）與 B（加入創意手法）。"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    sets = [("A", "A：2025 華南"), ("B", "B：加入創意手法")]
    y = np.arange(len(sets))
    h = 0.36
    panels = [("success_rate", "被成功詐騙率（件數）", lambda v: f"{v:.1%}", 1.0),
              ("loss_wan", "被成功詐騙總金額（億元，總額 13.3 億）", lambda v: f"{v / YI:.2f} 億", 1 / YI)]
    for ax, (key, title, fmt, scale) in zip(axes[:2], panels):
        for k, (who, m, c) in enumerate((("現行 SOP", sop, SOP_C), (ai_label, ai, AI_C))):
            vals = [m[w][key] * scale for w, _ in sets]
            ax.barh(y + (k - 0.5) * h, vals, height=h * 0.92, color=c, label=who)
            for yi, v, w in zip(y, vals, sets):
                ax.text(v, yi + (k - 0.5) * h, " " + fmt(m[w[0]][key]), va="center", fontsize=9, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels([s[1] for s in sets])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(max(sop[w][key], ai[w][key]) for w, _ in sets) * scale * 1.3)
        if key == "success_rate":
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.0))
    ax = axes[2]
    for k, (who, m, c) in enumerate((("現行 SOP", sop, SOP_C), (ai_label, ai, AI_C))):
        vals = [m[w]["complaints_per_year"] for w, _ in sets]
        ax.barh(y + (k - 0.5) * h, vals, height=h * 0.92, color=c)
        for yi, v in zip(y, vals):
            ax.text(v, yi + (k - 0.5) * h, f" {v:,.0f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([s[1] for s in sets])
    ax.invert_yaxis()
    ax.set_xlim(0, max(max(sop[w]["complaints_per_year"], ai[w]["complaints_per_year"]) for w, _ in sets) * 1.3)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("正常客戶客訴人數（一年，期望值）")
    ax.grid(axis="y", visible=False)
    _save(fig, path, "三個主要數字：現行 SOP vs AI 櫃員",
          "被害人約 1,360 位、潛在詐騙總額 13.3 億（依華南 2025 推估）；正常客戶一年約 540 萬筆。客訴機率依處置與滿意度推論（見 docs/DESIGN.md）。")


def generations(history: dict, cases: dict, path: Path) -> None:
    """10 代對抗訓練：被騙金額、滿意度、鋸齒。"""
    gens = history["generations"]
    g = [h["gen"] for h in gens]
    sop = history["sop"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    for w, c, ls in (("A", AI_C, "-"), ("B", AQUA, "-")):
        ax.plot(g, [h["test"][w]["loss_wan"] / YI for h in gens], ls, color=c, lw=2, marker="o", ms=4,
                label=f"AI 櫃員・測試集 {w}")
        ax.axhline(sop[w]["loss_wan"] / YI, color=c, lw=1.2, ls="--")
        ax.text(g[-1], sop[w]["loss_wan"] / YI, f"SOP・{w}", fontsize=8, color=c, ha="right", va="bottom")
    ax.set_ylim(0, None)
    ax.set_title("被成功詐騙總金額（億元）")
    ax.set_xlabel("世代")
    ax.legend(loc="center right")
    _injections(ax, history, cases, ax.get_ylim()[1] * 0.12)
    ax = axes[1]
    ax.plot(g, [h["test"]["A"]["complaints_per_year"] for h in gens], color=AI_C, lw=2, marker="o", ms=4, label="AI 櫃員")
    ax.axhline(sop["A"]["complaints_per_year"], color=SOP_C, lw=1.5, ls="--", label="現行 SOP")
    if history.get("target_complaints"):
        ax.axhline(history["target_complaints"], color=GRAY, lw=1.2, ls=":", label="目標：SOP 的 40%")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("正常客戶客訴人數／年（測試集 A，對數軸）")
    ax.set_xlabel("世代")
    ax.legend(loc="lower right")
    _injections(ax, history, cases)
    ax = axes[2]
    pre = [h["pre"]["victim_saved_rate"] for h in gens[1:]]
    post = [h["post"]["victim_saved_rate"] for h in gens[1:]]
    xs, ys = [], []
    for k, h in enumerate(gens[1:]):
        xs += [h["gen"] - 0.35, h["gen"] + 0.35]
        ys += [pre[k], post[k]]
    ax.plot(xs, ys, color=AI_C, lw=1.8)
    ax.plot([h["gen"] - 0.35 for h in gens[1:]], pre, "o", color=SOP_C, ms=6, label="訓練前（詐騙者剛換招）")
    ax.plot([h["gen"] + 0.35 for h in gens[1:]], post, "o", color=AI_C, ms=6, label="訓練後")
    ax.set_ylim(0, 1)
    _pct(ax)
    ax.set_title("鋸齒：這一代詐騙者的被害人，保住的比例")
    ax.set_xlabel("世代")
    ax.legend(loc="lower right")
    _injections(ax, history, cases)
    _save(fig, path, "10 代對抗訓練：詐騙換招 → 櫃員失手 → 櫃員再學回來",
          "虛線為現行 SOP；點線為注入創意手法的世代（第 3、5、7 代）。客訴成本放在 reward 裡；μ 依滿意度自動調整。")


def scammer_evolution(history: dict, cases: dict, types: list[str], path: Path) -> None:
    """各手法的詐騙者，資金路徑、指導方式、掩護說詞的分布怎麼隨世代改變。"""
    from matplotlib.patches import Patch

    from sim.entities import STRATEGY_DIMS
    gens = history["generations"]
    g = [h["gen"] for h in gens]
    dims = ["path", "coaching", "cover"]
    palette = SERIES + ["#8e5cc7", "#c2c2c2", "#6c4d00", "#d6488a"]
    color = lambda d, o: palette[STRATEGY_DIMS[d].index(o) % len(palette)]   # noqa: E731
    fig, axes = plt.subplots(len(dims), len(types), figsize=(4.4 * len(types) + 1.6, 3.0 * len(dims)), sharex=True)
    for i, d in enumerate(dims):
        used = []
        for j, t in enumerate(types):
            ax = axes[i][j]
            opts = [o for o in STRATEGY_DIMS[d] if o in gens[-1]["scammer"][t][d]]
            used += [o for o in opts if o not in used]
            vals = np.array([[h["scammer"][t][d].get(o, 0.0) for h in gens] for o in opts])
            ax.stackplot(g, vals, colors=[color(d, o) for o in opts], alpha=0.9, edgecolor="white", linewidth=0.6)
            ax.set_ylim(0, 1)
            ax.set_xlim(g[0], g[-1])
            _pct(ax)
            ax.grid(visible=False)
            if i == 0:
                ax.set_title(cases["scam"][t]["name"].split("（")[0], fontsize=11)
            if j == 0:
                ax.set_ylabel({"path": "資金路徑", "coaching": "指導方式", "cover": "掩護說詞"}[d])
            if i == len(dims) - 1:
                ax.set_xlabel("世代")
        used = [o for o in STRATEGY_DIMS[d] if o in used]
        axes[i][-1].legend(handles=[Patch(color=color(d, o), label=OPTION_ZH[d][o]) for o in used],
                           loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8, handlelength=1)
    _save(fig, path, "詐騙者怎麼換劇本（各手法、各維度的選擇比例）",
          "起點是 2025 現況的分布；詐騙 agent 每代針對當代櫃員，用 policy gradient 調整各維度。同一列的顏色代表同一個選項。")


def novel_types(history: dict, cases: dict, sop_b: dict, path: Path) -> None:
    """三種創意手法：注入後各代 AI 櫃員的被成功詐騙率（測試集 B）。"""
    gens = history["generations"]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for k, n in enumerate(cases_novel(cases)):
        c = SERIES[k]
        g = [h["gen"] for h in gens]
        ax.plot(g, [h["test"]["B"]["by_type"][n]["success_rate"] for h in gens], color=c, lw=2, marker="o", ms=4,
                label=SHORT_NAME.get(n, n))
        ax.axhline(sop_b["by_type"][n]["success_rate"], color=c, lw=1, ls="--")
    _injections(ax, history, cases, 1.0)
    ax.set_ylim(0, 1.05)
    _pct(ax)
    ax.set_xlabel("世代")
    ax.set_ylabel("被成功詐騙率")
    ax.legend(loc="lower left")
    _save(fig, path, "三種創意手法：AI 櫃員在注入後學會應付",
          "實線為各代 AI 櫃員在測試集 B 的被騙率；同色虛線為現行 SOP。注入前，這些手法對 AI 也是沒看過的。")


def cases_novel(cases: dict) -> list[str]:
    return [t for t, s in cases["scam"].items() if s.get("novel")]


def teller_actions(history: dict, path: Path, top: int = 16) -> None:
    """各代 AI 櫃員對被害人、正常客戶用了哪些動作（測試集 A）。"""
    gens = history["generations"]
    g = [h["gen"] for h in gens]
    use_v = {a: [h["test"]["A"]["victim_action_use"].get(a, 0.0) for h in gens] for a in ACTIONS}
    use_l = {a: [h["test"]["A"]["legit_action_use"].get(a, 0.0) for h in gens] for a in ACTIONS}
    acts = sorted(ACTIONS, key=lambda a: -max(use_v[a]))[:top]
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.42 * len(acts) + 1.8))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe2f8", BLUE, "#0d3f7a"])
    for ax, use, title in ((axes[0], use_v, "對被害人（使用該動作的比例）"), (axes[1], use_l, "對正常客戶（使用該動作的比例）")):
        m = np.array([use[a] for a in acts])
        ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if m[i, j] >= 0.005:
                    ax.text(j, i, f"{m[i, j]:.0%}" if m[i, j] >= 0.01 else "<1%", ha="center", va="center", fontsize=7.5,
                            color="white" if m[i, j] > 0.55 else INK)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g)
        ax.set_yticks(range(len(acts)))
        ax.set_yticklabels([ACTION_ZH[a] for a in acts], fontsize=8.5)
        ax.set_xlabel("世代")
        ax.set_title(title)
        ax.grid(visible=False)
    _save(fig, path, "AI 櫃員怎麼換做法：各代使用的動作",
          "左右兩張用同一組動作；正常客戶多半只需要範本兩題，系統查詢不打擾客戶、外部求證留給可疑的人。")


def tradeoff(points: list[dict], sop: dict, ai: dict, path: Path) -> None:
    """被騙金額 vs 正常客戶滿意度（測試集 A）：不同 μ 的 AI 櫃員。"""
    fig, ax = plt.subplots(figsize=(9, 5.4))
    pts = sorted(points, key=lambda p: p["satisfaction"])
    ax.plot([p["satisfaction"] for p in pts], [p["loss_wan"] / YI for p in pts], color=GRAY, lw=1.2, zorder=1)
    for p in pts:
        ax.plot(p["satisfaction"], p["loss_wan"] / YI, "o", color=AQUA, ms=9, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"μ={p['mu']:g}", (p["satisfaction"], p["loss_wan"] / YI), textcoords="offset points",
                    xytext=(8, 4), fontsize=8.5, color=INK2)
    ax.plot(sop["satisfaction"], sop["loss_wan"] / YI, "o", color=SOP_C, ms=11, markeredgecolor="white",
            markeredgewidth=2, label="現行 SOP")
    ax.plot(ai["satisfaction"], ai["loss_wan"] / YI, "o", color=AI_C, ms=11, markeredgecolor="white",
            markeredgewidth=2, label="AI 櫃員（對抗訓練、μ 自動調整）")
    ax.axvline(sop["satisfaction"], color=SOP_C, lw=1, ls="--")
    ax.set_ylim(0, None)
    ax.set_xlabel("正常客戶平均滿意度（越右越好）")
    ax.set_ylabel("被成功詐騙總金額（億元，越低越好）")
    ax.legend(loc="upper right")
    _save(fig, path, "取捨曲線：多問一點 vs 少被騙一點（測試集 A）",
          "青綠點：固定 μ、不對抗，各訓練一個 AI 櫃員。虛線左邊是滿意度低於 SOP 的區域。")


def satisfaction_breakdown(sop: dict, ai: dict, path: Path, rule_zh: dict) -> None:
    """正常客戶的滿意度扣在哪裡（每位客戶平均，測試集 A）。"""
    rules = [r for r in rule_zh if abs(sop["sat_parts"].get(r, 0)) > 1e-4 or abs(ai["sat_parts"].get(r, 0)) > 1e-4]
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(rules) + 1.6))
    y = np.arange(len(rules))
    h = 0.38
    for k, (who, m, c) in enumerate((("現行 SOP", sop, SOP_C), ("AI 櫃員", ai, AI_C))):
        vals = [-m["sat_parts"].get(r, 0.0) for r in rules]
        ax.barh(y + (k - 0.5) * h, vals, height=h * 0.92, color=c, label=who)
        for yi, v in zip(y, vals):
            ax.text(v, yi + (k - 0.5) * h, f" {v:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([rule_zh[r] for r in rules])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("平均每位正常客戶被扣的分數")
    ax.legend(loc="lower right")
    _save(fig, path, "滿意度扣在哪裡：現行 SOP vs AI 櫃員",
          "SOP 的扣分主要來自「有異常就簽名切結」；AI 多做系統查詢（不打擾客戶）、少讓正常客戶簽名。")


def data_layer(coverage: dict, rows: list[dict], path: Path) -> None:
    """左：延遲標註回接的涵蓋率；右：校準前／後 vs 真實紀錄。"""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    a1.plot(coverage["days"], coverage["known_share"], color=BLUE, lw=2)
    for d in (0, 30, 90):
        v = coverage["known_share"][d]
        a1.plot([d], [v], "o", color=BLUE, ms=8, markeredgecolor="white", markeredgewidth=2)
        a1.annotate(f"第 {d} 天 {v:.0%}", (d, v), textcoords="offset points", xytext=(6, -16 if d == 0 else 8),
                    fontsize=9, color=INK)
    a1.set_ylim(0, 1.02)
    _pct(a1)
    a1.set_xlabel("交易後經過的天數")
    a1.set_title("延遲標註：已知是詐騙的被害人比例")
    names = [r["name"] for r in rows]
    y = np.arange(len(rows))
    rel = lambda w: np.array([r[w] / r["real"] if r["real"] else 1.0 for r in rows])   # noqa: E731
    a2.axvline(1.0, color=GRAY, lw=1.5)
    a2.plot(rel("before"), y, "o", color=ORANGE, ms=9, markeredgecolor="white", markeredgewidth=2, label="校準前")
    a2.plot(rel("after"), y, "o", color=BLUE, ms=9, markeredgecolor="white", markeredgewidth=2, label="校準後")
    for i in y:
        a2.plot([rel("before")[i], rel("after")[i]], [i, i], color=GRID, lw=2, zorder=0)
    a2.set_yticks(y)
    a2.set_yticklabels(names)
    a2.invert_yaxis()
    a2.set_xlabel("模擬器 ÷ 真實紀錄（1.0 = 完全一致）")
    a2.set_title("校準：模擬器統計量對齊真實紀錄")
    a2.grid(axis="y", visible=False)
    a2.legend(loc="lower right")
    _save(fig, path, "① 真實資料層：延遲標註回接與模擬器校準",
          "紀錄經本地去識別化後入庫；事後的臨櫃通報、165／報案、警示帳戶接回當時的 session，再用來校準監視器偵測誤差。")


def offline_validation(ov: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 6))
    ax.plot([0, 1], [0, 1], color=GRID, lw=1.5)
    for key, color, label in (("ai", BLUE, f"AI 櫃員的判斷（AUC {ov['auc_ai']:.2f}）"),
                              ("raishen", ORANGE, f"雷神風險分數（AUC {ov['auc_raishen']:.2f}）")):
        fpr, tpr = ov["roc"][key]
        ax.plot(fpr, tpr, color=color, lw=2, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    _pct(ax)
    ax.set_xlabel("未標註為詐騙的紀錄中，被判斷為高風險的比例")
    ax.set_ylabel("事後證實為詐騙的紀錄中，被判斷為高風險的比例")
    ax.legend(loc="lower right")
    _save(fig, path, "離線驗證：在真實紀錄上檢查 AI 的風險判斷",
          f"{ov['n']} 筆去識別化紀錄，事後標註為詐騙 {ov['n_labeled_scam']} 筆；判斷只用客戶剛到櫃檯時看得到的資訊。")


# ---------------------------------------------------------------------------
# 經驗手冊：決策樹局部示意
def decision_tree_sketch(tree, cfg: dict, path: Path, fidelity: float | None = None) -> None:
    """只畫前兩層，再挑兩個分岔往下畫一層到建議動作；其餘分支收成「⋯」。

    挑法：左右兩邊各挑一個第二層節點，其子節點中「AI 最常做的動作」比例最高者（最能說明 AI 怎麼做決定）。
    """
    from matplotlib.patches import FancyBboxPatch

    from eval.distill import _describe
    from sim.entities import ACTION_ZH, ACTIONS

    t = tree.tree_
    total = t.n_node_samples[0]
    left, right = t.children_left, t.children_right

    def is_leaf(n):
        return left[n] == -1

    def majority(n):
        c = t.value[n][0]
        return ACTIONS[int(tree.classes_[int(np.argmax(c))])], float(c.max() / c.sum())

    def question(n):
        return _describe(int(t.feature[n]), ">", float(t.threshold[n]), cfg)[1] + "？"

    def purity_of_children(n):
        return -1 if is_leaf(n) else max(majority(left[n])[1], majority(right[n])[1])

    d1 = [left[0], right[0]]
    d2 = [c for n in d1 for c in ((left[n], right[n]) if not is_leaf(n) else ())]
    expand = set()
    for side in (d2[:2], d2[2:]):
        cands = [n for n in side if not is_leaf(n)]
        if cands:
            expand.add(max(cands, key=purity_of_children))

    fig, ax = plt.subplots(figsize=(16, 7.6))
    ax.set_xlim(-0.025, 1.025); ax.set_ylim(0, 1); ax.axis("off")
    ACT_STYLE = {"RELEASE": ("#e6f4e8", "#0a7d1f"), "REPORT": ("#fcebeb", "#c62f30"),
                 "COOLING_OFF": ("#fff4dc", "#b06d00"), "SIGN_RELEASE": ("#fff4dc", "#b06d00")}

    def node_box(x, y, text, sub, kind, action=None, w=0.2, h=0.13):
        if kind == "decision":
            fc, ec, ls, tc = "#ffffff", BLUE, "-", INK
        elif kind == "leaf":
            fc, tc = ACT_STYLE.get(action, ("#e7f0f7", BLUE))
            ec, ls = tc, "-"
        else:
            fc, ec, ls, tc = "#f6f4f0", GRAY, "--", INK2
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                    fc=fc, ec=ec, lw=1.6, ls=ls, zorder=2))
        ax.text(x, y + 0.018, text, ha="center", va="center", fontsize=11.5 if kind != "collapsed" else 10.5,
                color=tc, weight="bold" if kind != "collapsed" else "normal", zorder=3, wrap=True)
        ax.text(x, y - 0.035, sub, ha="center", va="center", fontsize=9, color=INK2, zorder=3)

    def edge(x0, y0, x1, y1, label):
        ax.plot([x0, x1], [y0 - 0.068, y1 + 0.068], color=AXIS, lw=1.5, zorder=1)
        ax.text((x0 + x1) / 2 + (0.012 if x1 > x0 else -0.012), (y0 + y1) / 2, label, ha="left" if x1 > x0 else "right",
                va="center", fontsize=10, color=INK2, zorder=3,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"))

    share = lambda n: f"占 {t.n_node_samples[n] / total:.0%} 的決策點"   # noqa: E731
    Y = [0.88, 0.64, 0.40, 0.13]
    X1 = [0.27, 0.73]
    X2 = [0.1, 0.365, 0.635, 0.9]
    node_box(0.5, Y[0], question(0), f"全部 {total:,} 個決策點", "decision")
    for i, n in enumerate(d1):
        edge(0.5, Y[0], X1[i], Y[1], "否" if i == 0 else "是")
        node_box(X1[i], Y[1], question(n), share(n), "decision")
    for j, n in enumerate(d2):
        edge(X1[j // 2], Y[1], X2[j], Y[2], "否" if j % 2 == 0 else "是")
        if n in expand:
            node_box(X2[j], Y[2], question(n), share(n), "decision", w=0.19)
            for k, c in enumerate((left[n], right[n])):
                xc = X2[j] + (-0.068 if k == 0 else 0.068)
                edge(X2[j], Y[2], xc, Y[3], "否" if k == 0 else "是")
                act, p = majority(c)
                node_box(xc, Y[3], ACTION_ZH[act], f"AI 有 {p:.0%} 這樣做", "leaf", action=act, w=0.112, h=0.12)
        else:
            act, p = majority(n)
            label = "⋯ 還有更多分岔" if not is_leaf(n) else "（到這裡就決定）"
            node_box(X2[j], Y[2], label, f"多半：{ACTION_ZH[act]}（{p:.0%}）", "collapsed", w=0.19)
    note = f"完整的樹深度 4、與 AI 實際動作一致率 {fidelity:.0%}；" if fidelity is not None else ""
    _save(fig, path, "經驗手冊決策樹（局部示意）",
          note + "這裡只畫出兩條路徑到「建議的下一步」，其餘分支以「⋯」表示。完整規則見 handbook.md。")


