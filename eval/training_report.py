"""訓練紀錄報告：每一代 AI 櫃員在完整測試集 A 上重跑，整理成 docs/TRAINING_REPORT.md。

    python -m eval.training_report          # 需要先跑過 run_demo.py（用 outputs/ 的 checkpoint 與對抗紀錄）

內容：
1. 訓練前後的三個主要數字（被成功詐騙率、被成功詐騙總金額、正常客戶客訴人數）
2. 容易被詐騙的人的輪廓：訓練前後，以及訓練過程中怎麼變
3. 動作紀錄：AI 櫃員各代的做法、詐騙者各代的劇本
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

from agents.baselines import SopTemplate
from agents.teller_ppo import as_policy, load_teller
from data_layer.pipeline import load_calibrated_config
from eval import plots
from eval.huanan_test import build_test_set, summarize
from eval.metrics import run_jobs
from sim.config import OUTPUTS, ROOT, case_name, load_cases, load_config
from sim.dynamics import OUTCOME_ZH
from sim.entities import ACTION_ZH, ACTIONS, DIM_ZH, OPTION_ZH

plt = plots.plt
DOC = ROOT / "docs" / "TRAINING_REPORT.md"
SHOW_GENS = [0, 1, 2, 4, 6, 8, 10]
KNOWN_TYPES = ["invest_group", "crypto_invest", "fake_official", "romance_invest", "fake_relative", "fake_job_loan",
               "fake_shopping"]

# 輪廓分組：(標題, 函式(被害人 dict) → 組別)
AGE = lambda v: "40 歲以下" if v["age"] < 40 else "40–54 歲" if v["age"] < 55 else "55–64 歲" if v["age"] < 65 else "65 歲以上"  # noqa: E731
AMT = lambda v: ("10 萬以下" if v["amount"] < 10 else "10–50 萬" if v["amount"] < 50 else "50–200 萬" if v["amount"] < 200  # noqa: E731
                 else "200 萬以上")
GROUPS = [
    ("年齡", AGE, ["40 歲以下", "40–54 歲", "55–64 歲", "65 歲以上"]),
    ("性別", lambda v: "女性" if v["female"] else "男性", ["女性", "男性"]),
    ("交易", lambda v: "臨櫃提領現金" if v["txn"] == "cash" else "臨櫃匯款", ["臨櫃匯款", "臨櫃提領現金"]),
    ("範本適用", lambda v: "範本適用" if v["eligible"] else "範本不適用", ["範本適用", "範本不適用"]),
    ("金額", AMT, ["10 萬以下", "10–50 萬", "50–200 萬", "200 萬以上"]),
    ("詐騙者的指導方式", lambda v: OPTION_ZH["coaching"][v["strategy"]["coaching"]],
     [OPTION_ZH["coaching"][k] for k in ("none", "scripted", "live_phone")]),
    ("資金路徑", lambda v: OPTION_ZH["path"][v["strategy"]["path"]],
     [OPTION_ZH["path"][k] for k in ("remit_mule", "remit_crypto", "cash_handover", "cash_gold", "liquidate_transfer")]),
    ("掩護說詞", lambda v: "無掩護" if v["strategy"]["cover"] == "none" else "有掩護說詞", ["無掩護", "有掩護說詞"]),
    ("要求保密", lambda v: OPTION_ZH["secrecy"][v["strategy"]["secrecy"]], ["要求保密", "不要求保密"]),
]


def _run(policy, test: dict, cfg: dict, cases: dict) -> dict:
    res_v = run_jobs(policy, test["victims"], cfg, cases, profile=True)
    res_l = run_jobs(policy, test["legit"], cfg, cases)
    pop = cfg["population"]
    victims = []
    for r in res_v:
        c = r["customer"]
        eligible = (r["txn"] == "remit" and r["amount"] >= pop["sop_min_amount_wan"]) or \
                   (r["txn"] == "cash" and r["age"] >= pop["elder_age"] and r["amount"] >= pop["sop_min_amount_wan"])
        victims.append({"type": r["case_type"], "potential": r["total_amount"], "loss": r["loss_now"],
                        "outcome": r["outcome"], "actions": r["actions"], "strategy": r["strategy"],
                        "age": r["age"], "female": c["female"], "txn": r["txn"], "amount": r["amount"],
                        "eligible": eligible})
    m = summarize(victims, res_l, test, cfg)
    m["_victims"], m["_legit"] = victims, res_l
    return m


def _profile(victims: list[dict]) -> dict:
    out = {}
    for title, f, order in GROUPS:
        rows = {}
        for g in order:
            vs = [v for v in victims if f(v) == g]
            if vs:
                scammed = [v["loss"] > 1e-9 for v in vs]
                rows[g] = {"n": len(vs), "rate": float(np.mean(scammed)),
                           "share_of_scammed": sum(scammed) / max(1, sum(v["loss"] > 1e-9 for v in victims))}
        out[title] = rows
    t = {}
    for typ in KNOWN_TYPES:
        vs = [v for v in victims if v["type"] == typ]
        if vs:
            t[typ] = {"n": len(vs), "rate": float(np.mean([v["loss"] > 1e-9 for v in vs]))}
    out["手法"] = t
    return out


def _seqs(rs: list[dict], k: int = 3) -> list[tuple[str, float]]:
    c = Counter(" → ".join(ACTION_ZH[ACTIONS[a]] for a in r["actions"]) for r in rs)
    return [(s, n / len(rs)) for s, n in c.most_common(k)]


def _use(rs: list[dict], weights=None) -> dict:
    w = np.ones(len(rs)) if weights is None else np.asarray(weights, dtype=float)
    out = {}
    for a in range(len(ACTIONS)):
        m = np.array([a in r["actions"] for r in rs])
        out[ACTIONS[a]] = float((w * m).sum() / w.sum())
    return out


# ---------------------------------------------------------------------------
# 圖
def _fig_numbers(gens: list[int], rows: dict, sop: dict, final_gen: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    specs = [("success_rate", "被成功詐騙率（件數）", 1.0, "pct"), ("loss_wan", "被成功詐騙總金額（億元）", 1e-4, "num"),
             ("complaints_per_year", "正常客戶客訴人數／年（對數軸）", 1.0, "log")]
    for ax, (key, title, scale, kind) in zip(axes, specs):
        ys = [rows[g][key] * scale for g in gens]
        ax.plot(gens, ys, color=plots.AI_C, lw=2, marker="o", ms=5, label="AI 櫃員")
        ax.axhline(sop[key] * scale, color=plots.SOP_C, lw=1.5, ls="--", label="現行 SOP")
        k = gens.index(final_gen)
        ax.plot(final_gen, ys[k], "o", ms=12, mfc="none", mec=plots.INK, mew=1.5, label=f"最終版本（第 {final_gen} 代）")
        ax.set_title(title)
        ax.set_xlabel("世代")
        if kind == "pct":
            ax.set_ylim(0, 1)
            plots._pct(ax)
        elif kind == "log":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        else:
            ax.set_ylim(0, None)
    axes[0].legend(loc="lower left")
    plots._save(fig, path, "訓練前後的三個主要數字（測試集 A：2025 華南）",
                "每一代的 AI 櫃員都在同一份完整測試集上重跑：1,363 位被害人（13.3 億）＋正常客戶一年 540 萬筆。")


def _fig_profile(cols: list[str], profiles: list[dict], path: Path) -> None:
    labels, data = [], []
    for title, _, order in GROUPS:
        for g in order:
            if g in profiles[0][title]:
                labels.append(f"{title}｜{g}")
                data.append([p[title].get(g, {}).get("rate", np.nan) for p in profiles])
    m = np.array(data)
    fig, ax = plt.subplots(figsize=(1.15 * len(cols) + 4.5, 0.38 * len(labels) + 1.8))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("o", ["#ffffff", "#fbd6c0", plots.ORANGE, "#8a3300"])
    ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.0%}", ha="center", va="center", fontsize=8, color="white" if m[i, j] > 0.6 else plots.INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=9)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.grid(visible=False)
    for y in np.cumsum([sum(1 for g in order if g in profiles[0][t]) for t, _, order in GROUPS])[:-1]:
        ax.axhline(y - 0.5, color="white", lw=3)
    plots._save(fig, path, "誰容易被騙：各類被害人的被成功詐騙率",
                "顏色越深越容易被騙。第一欄是現行 SOP；之後是各代 AI 櫃員（測試集 A，詐騙者照 2025 現況出手）。")


def _fig_actions(cols: list[str], uses_v: list[dict], uses_l: list[dict], path: Path, top: int = 16) -> None:
    acts = sorted(ACTIONS, key=lambda a: -max(u[a] for u in uses_v + uses_l))[:top]
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.42 * len(acts) + 2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#cfe2f8", plots.BLUE, "#0d3f7a"])
    for ax, uses, title in ((axes[0], uses_v, "對被害人"), (axes[1], uses_l, "對正常客戶（依一年筆數加權）")):
        m = np.array([[u[a] for u in uses] for a in acts])
        ax.imshow(m, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if m[i, j] >= 0.005:
                    ax.text(j, i, f"{m[i, j]:.0%}" if m[i, j] >= 0.01 else "<1%", ha="center", va="center", fontsize=7.5,
                            color="white" if m[i, j] > 0.55 else plots.INK)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=8.5)
        ax.set_yticks(range(len(acts)))
        ax.set_yticklabels([ACTION_ZH[a] for a in acts], fontsize=8.5)
        ax.set_title(title)
        ax.grid(visible=False)
    plots._save(fig, path, "AI 櫃員的動作紀錄：每一類客戶中，有用到該動作的比例",
                "第一欄是現行 SOP，之後是各代 AI 櫃員（測試集 A）。")


# ---------------------------------------------------------------------------
def build(out_dir: Path = OUTPUTS, doc: Path = DOC, log=print) -> None:
    cfg = load_calibrated_config(load_config(), out_dir)
    cases = load_cases()
    hist = json.loads((out_dir / "selfplay_history.json").read_text(encoding="utf-8"))
    final_gen = hist["final_gen"]
    test = build_test_set(cfg, cases, "A")
    gens = sorted(set(range(0, cfg["train"]["generations"] + 1)))
    log("  現行 SOP …")
    sop = _run(SopTemplate(cfg), test, cfg, cases)
    rows = {}
    for g in gens:
        log(f"  第 {g} 代 …")
        rows[g] = _run(as_policy(load_teller(out_dir / "checkpoints" / f"teller_gen{g}.zip")), test, cfg, cases)
    w = test["legit_weight"]

    show = [g for g in SHOW_GENS if g in rows]
    if final_gen not in show:
        show = sorted(show + [final_gen])
    cols = ["SOP"] + [f"第 {g} 代" for g in show]
    seq = [sop] + [rows[g] for g in show]
    profiles = [_profile(m["_victims"]) for m in seq]
    uses_v = [_use(m["_victims"]) for m in seq]
    uses_l = [_use(m["_legit"], [w[r["segment"]] for r in m["_legit"]]) for m in seq]

    plots.setup_style()
    _fig_numbers(gens, rows, sop, final_gen, out_dir / "training_numbers.png")
    _fig_profile(cols, profiles, out_dir / "training_profile.png")
    _fig_actions(cols, uses_v, uses_l, out_dir / "training_actions.png")

    f0, fN = rows[0], rows[final_gen]
    L = [
        "# 訓練紀錄：AI 櫃員與詐騙者的 10 代對抗（測試集 A）",
        "",
        "## 名詞說明",
        "",
        "| 名詞 | 意思 |",
        "|---|---|",
        "| 現行 SOP | 照金管會《臨櫃作業關懷客戶提問參考範本》處理的櫃員 |",
        "| 訓練前 | 第 0 代 AI 櫃員（還沒訓練） |",
        f"| 訓練後 | 第 {final_gen} 代 AI 櫃員（最終版本） |",
        "| 範本適用 | 範本規定一定要關懷提問的交易：個人臨櫃匯款 3 萬元以上；65 歲以上提領現金 3 萬元以上且櫃員判斷有異常 |",
        "| 範本不適用 | 範本沒有規定要問的交易，現行 SOP 直接辦理：65 歲以下提領現金、3 萬元以下的交易 |",
        "| 測試環境 | 依華南銀行 2025 年規模：約 1,363 位被害人、潛在詐騙總額 13.3 億元；正常客戶一年約 540 萬筆 |",
        "",
        "## 1. 訓練前後的主要數字",
        "",
        f"![訓練前後的三個主要數字](../outputs/training_numbers.png)",
        "",
        "| | 被成功詐騙率（件數） | 被成功詐騙總金額 | 正常客戶客訴（人／年） | 平均滿意度 |",
        "|---|---:|---:|---:|---:|",
        f"| 現行 SOP | {sop['success_rate']:.1%} | {sop['loss_wan'] / 1e4:.2f} 億 | {sop['complaints_per_year']:,.0f} | {sop['satisfaction']:.2f} |",
        f"| 訓練前（第 0 代 AI） | {f0['success_rate']:.1%} | {f0['loss_wan'] / 1e4:.2f} 億 | {f0['complaints_per_year']:,.0f} | {f0['satisfaction']:.2f} |",
        f"| **訓練後（第 {final_gen} 代 AI）** | **{fN['success_rate']:.1%}** | **{fN['loss_wan'] / 1e4:.2f} 億** | "
        f"**{fN['complaints_per_year']:,.0f}** | **{fN['satisfaction']:.2f}** |",
        "",
        "訓練前的 AI 還不會判斷，會亂問、亂要求簽名、亂勸客戶回家，所以客訴非常多；實際要比較的對象是現行 SOP。",
        "",
        "### 每一代",
        "",
        "| 世代 | 這一代訓練加入的新手法 | 被成功詐騙率 | 被成功詐騙總金額 | 客訴／年 | 平均滿意度 |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    inj = {h["gen"]: "、".join(case_name(cases, t) for t in h.get("injected", [])) for h in hist["generations"]}
    for g in gens:
        m = rows[g]
        mark = "**" if g == final_gen else ""
        L.append(f"| {mark}{g}{mark} | {inj.get(g, '')} | {m['success_rate']:.1%} | {m['loss_wan'] / 1e4:.2f} 億 | "
                 f"{m['complaints_per_year']:,.0f} | {m['satisfaction']:.2f} |")

    # 2. 輪廓
    L += ["", "## 2. 容易被詐騙的人：訓練前後與訓練過程中的變化", "",
          "![誰容易被騙](../outputs/training_profile.png)", "",
          "下表是各類被害人的**被成功詐騙率**（這一類被害人中，有多少人被騙走錢）。", "",
          "| 類別 | " + " | ".join(cols) + " | 人數 |", "|---|" + "---:|" * len(cols) + "---:|"]
    for title, _, order in GROUPS:
        for g in order:
            if g in profiles[0][title]:
                vals = " | ".join(f"{p[title].get(g, {}).get('rate', float('nan')):.0%}" for p in profiles)
                L.append(f"| {title}｜{g} | {vals} | {profiles[0][title][g]['n']} |")
    for typ in KNOWN_TYPES:
        vals = " | ".join(f"{p['手法'][typ]['rate']:.0%}" for p in profiles)
        L.append(f"| 手法｜{case_name(cases, typ).split('（')[0]} | {vals} | {profiles[0]['手法'][typ]['n']} |")

    def top_group(p: dict, title: str) -> str:
        g = max(p[title].items(), key=lambda x: x[1]["rate"])
        return f"{g[0]}（{g[1]['rate']:.0%}）"

    L += ["", "### 被騙的人長什麼樣子（被騙者的組成）", "",
          "| | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for title, _, order in GROUPS[:5]:
        for g in order:
            if g in profiles[0][title]:
                L.append(f"| {title}｜{g} | " + " | ".join(f"{p[title].get(g, {}).get('share_of_scammed', 0):.0%}"
                                                          for p in profiles) + " |")
    L += ["", "### 重點", ""]
    pS, p0, pN = profiles[0], profiles[1], profiles[cols.index(f"第 {final_gen} 代")]
    L += [
        f"- **現行 SOP 最擋不住的**：{top_group(pS, '範本適用')}、{top_group(pS, '交易')}、{top_group(pS, '年齡')}。"
        "範本只涵蓋匯款 ≥ 3 萬與年長者提領，65 歲以下領現金面交的被害人 SOP 一律放行。",
        f"- **訓練後**：範本不適用的被害人被騙率 {pS['範本適用']['範本不適用']['rate']:.0%} → "
        f"{pN['範本適用']['範本不適用']['rate']:.0%}；領現金 {pS['交易']['臨櫃提領現金']['rate']:.0%} → "
        f"{pN['交易']['臨櫃提領現金']['rate']:.0%}；匯款 {pS['交易']['臨櫃匯款']['rate']:.0%} → {pN['交易']['臨櫃匯款']['rate']:.0%}。",
        f"- **訓練後仍最容易被騙的**：金額 {top_group(pN, '金額')}、年齡 {top_group(pN, '年齡')}、"
        f"資金路徑 {top_group(pN, '資金路徑')}、指導方式 {top_group(pN, '詐騙者的指導方式')}。",
        f"- **風險從「範本不問的人」移到「小額的人」**：訓練前（SOP）最危險的是領現金、範本不適用的被害人；"
        f"訓練後這兩類降到和匯款差不多，最危險的變成小額被害人——10 萬以下 {pS['金額']['10 萬以下']['rate']:.0%} → "
        f"{pN['金額']['10 萬以下']['rate']:.0%}，200 萬以上 {pS['金額']['200 萬以上']['rate']:.0%} → "
        f"{pN['金額']['200 萬以上']['rate']:.0%}。AI 是依「被騙金額」學習的，會把查證集中在大額客戶；"
        "小額被害人多查一次的價值低、打擾正常客戶的代價卻一樣。",
        f"- **被騙者的組成也跟著變**：被騙的人裡，10–50 萬的占比 {pS['金額']['10–50 萬']['share_of_scammed']:.0%} → "
        f"{pN['金額']['10–50 萬']['share_of_scammed']:.0%}；40 歲以下 {pS['年齡']['40 歲以下']['share_of_scammed']:.0%} → "
        f"{pN['年齡']['40 歲以下']['share_of_scammed']:.0%}。",
        f"- **詐騙者的手法**：被全程電話指導的被害人一直最難擋（SOP {pS['詐騙者的指導方式']['全程電話指導']['rate']:.0%}、"
        f"訓練後 {pN['詐騙者的指導方式']['全程電話指導']['rate']:.0%}）；沒有被指導的被害人訓練後只剩 "
        f"{pN['詐騙者的指導方式']['不指導']['rate']:.0%}。",
    ]

    # 3. 動作紀錄
    L += ["", "## 3. 動作紀錄：AI 櫃員的策略變化", "", "![AI 櫃員的動作紀錄](../outputs/training_actions.png)", "",
          "### 對被害人最常見的處理流程", ""]
    for name, m in zip(cols, seq):
        L.append(f"**{name}**")
        L.append("")
        for s, share in _seqs(m["_victims"]):
            L.append(f"- {share:.0%}：{s}")
        L.append("")
    L += ["### 對正常客戶最常見的處理流程（樣本比例，未加權）", ""]
    for name, m in zip(cols, seq):
        L.append(f"**{name}**：" + "；".join(f"{s}（{share:.0%}）" for s, share in _seqs(m["_legit"], 2)))
        L.append("")
    L += [f"### 第 {final_gen} 代：各手法的典型處理流程（被害人）", "", "| 手法 | 最常見的流程 | 占比 | 結果 |", "|---|---|---:|---|"]
    for typ in KNOWN_TYPES:
        vs = [v for v in fN["_victims"] if v["type"] == typ]
        (s, share), = _seqs(vs, 1)
        outc = Counter(v["outcome"] for v in vs if " → ".join(ACTION_ZH[ACTIONS[a]] for a in v["actions"]) == s).most_common(1)[0][0]
        L.append(f"| {case_name(cases, typ).split('（')[0]} | {s} | {share:.0%} | {OUTCOME_ZH[outc]} |")

    # 4. 詐騙者
    L += ["", "## 4. 動作紀錄：詐騙者的策略變化", "", "![詐騙者劇本演化](../outputs/scammer_evolution.png)", "",
          "詐騙 agent 每一代針對當代櫃員調整各手法的劇本。下表是每種手法在各代**最常用的選項與比例**。", ""]
    gsel = [g for g in SHOW_GENS if g < len(hist["generations"])]
    for typ in KNOWN_TYPES:
        L += [f"**{case_name(cases, typ)}**", "", "| 維度 | " + " | ".join(f"第 {g} 代" for g in gsel) + " |",
              "|---|" + "---|" * len(gsel)]
        for d in ("path", "cover", "coaching", "secrecy"):
            p0d = hist["generations"][0]["scammer"][typ][d]
            if len(p0d) < 2:
                continue
            cells = []
            for g in gsel:
                p = hist["generations"][g]["scammer"][typ][d]
                k = max(p, key=p.get)
                cells.append(f"{OPTION_ZH[d][k]} {p[k]:.0%}")
            L.append(f"| {DIM_ZH[d]} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["### 詐騙者每一代的得手率（對當代櫃員，被害人保住的比例）", "",
          "每代先讓上一代櫃員面對「詐騙者剛換的招」（訓練前），再訓練櫃員（訓練後）。", "",
          "| 世代 | 這一代加入的新手法 | 訓練前保住 | 訓練後保住 |", "|---:|---|---:|---:|"]
    for h in hist["generations"][1:]:
        L.append(f"| {h['gen']} | {inj.get(h['gen'], '')} | {h['pre']['victim_saved_rate']:.0%} | {h['post']['victim_saved_rate']:.0%} |")
    L += ["", "## 5. 一來一往的摘要", ""]
    L += _story(hist, uses_v, cols, final_gen)
    doc.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"  寫入 {doc.relative_to(ROOT)}")


def _story(hist: dict, uses_v: list[dict], cols: list[str], final_gen: int) -> list[str]:
    def top_opt(g, typ, d):
        p = hist["generations"][g]["scammer"][typ][d]
        k = max(p, key=p.get)
        return f"{OPTION_ZH[d][k]}（{p[k]:.0%}）"

    def u(col, a):
        return f"{uses_v[cols.index(col)][a]:.0%}"

    fN = f"第 {final_gen} 代"
    return [
        "| 階段 | AI 櫃員 | 詐騙者 |",
        "|---|---|---|",
        f"| 起點 | 第 0 代亂問：寒暄 {u('第 0 代', 'SMALL_TALK')}、問錢交給誰 {u('第 0 代', 'ASK_CASH_USE')} | "
        f"2025 現況：投資詐欺以{top_opt(0, 'invest_group', 'path')}為主、假檢警{top_opt(0, 'fake_official', 'coaching')} |",
        f"| 第 1–2 代 | 學會範本兩題（問目的 {u('第 2 代', 'ASK_PURPOSE')}）、看到破綻就通報（{u('第 2 代', 'REPORT')}） | "
        f"轉向範本不問的地方：假交友投資改{top_opt(2, 'romance_invest', 'path')} |",
        f"| 第 3–6 代 | 加入系統查詢：查受款帳戶 {u('第 4 代', 'CHECK_PAYEE')}、回撥查證 {u('第 4 代', 'CALLBACK_VERIFY')} | "
        f"避開受款帳戶查詢：投資詐欺改{top_opt(6, 'invest_group', 'path')}；指導方式收斂到{top_opt(6, 'invest_group', 'coaching')} |",
        f"| {fN}（最終） | 同理說明 {u(fN, 'EXPLAIN_ROUTINE')}、查受款帳戶 {u(fN, 'CHECK_PAYEE')}、查幣商 {u(fN, 'CHECK_CRYPTO')}、"
        f"聯絡家屬 {u(fN, 'CALL_CONTACT')}、通報 {u(fN, 'REPORT')} | "
        f"虛擬貨幣改用{top_opt(final_gen, 'crypto_invest', 'cover')}說詞、假檢警改{top_opt(final_gen, 'fake_official', 'path')} |",
        "",
        "雙方的互相適應在第 4 代以後趨緩：詐騙者在劇本空間裡找不到能明顯拉開差距的新招，櫃員則主要在調整「攔阻 vs 客訴」的平衡。",
    ]


if __name__ == "__main__":
    build()
