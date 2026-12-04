"""把 metrics.json 和對抗訓練紀錄整理成 outputs/report.md（每次 run_demo 自動重寫）。"""
from __future__ import annotations

from pathlib import Path

from sim.config import case_name
from sim.entities import ACTION_ZH, DIM_ZH, OPTION_ZH
from sim.satisfaction import RULE_ZH

YI = 1e4


def _yi(v: float) -> str:
    return f"{v / YI:.2f} 億"


def _top(dims: dict) -> str:
    parts = []
    for d, p in dims.items():
        if len(p) < 2:
            continue
        k = max(p, key=p.get)
        parts.append(f"{DIM_ZH[d]}：{OPTION_ZH[d][k]} {p[k]:.0%}")
    return "；".join(parts)


def write_report(metrics: dict, history: dict, cfg: dict, cases: dict, path: Path) -> None:
    b, f = metrics["baselines"], metrics["final"]
    g = f["gen"]
    h = cfg["huanan"]
    cal = metrics["huanan_calibration"]
    L = [
        "# 結果報告：華南 2025 測試環境",
        "",
        "> 每次執行 `python run_demo.py` 自動產生。數字來自模擬，環境依華南 2025 公開數字與推估校準，"
        "說明見 [docs/HUANAN_TEST.md](../docs/HUANAN_TEST.md)。",
        "",
        "## 三個主要數字",
        "",
        f"潛在詐騙總額 **{h['fraud']['potential_total_wan'] / YI:.1f} 億**（預先設定）；"
        f"被害人約 {b['SOP']['A']['n_victims']:,} 位；正常客戶一年約 {sum(h['legit']['segments'].values()):,} 筆。",
        "",
        "| 測試集 | 做法 | 被成功詐騙率（件數） | 被成功詐騙總金額 | 正常客戶客訴（人／年） | 平均滿意度 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for w, name in (("A", "A：2025 華南"), ("B", "B：加入創意手法")):
        for who, m in (("現行 SOP（金管會範本）", b["SOP"][w]), (f"**AI 櫃員（第 {g} 代）**", f[w]),
                       ("只問兩題、一律放行", b["AskOnly"][w])):
            L.append(f"| {name} | {who} | {m['success_rate']:.1%} | {_yi(m['loss_wan'])} | "
                     f"{m['complaints_per_year']:,.0f} | {m['satisfaction']:.2f} |")
    L += ["", "客訴是期望值：每位正常客戶依處置（簽名切結、勸回、通報…）與最後的滿意度有一定客訴機率（推論，"
          "見 docs/DESIGN.md），乘上代表的人數加總。",
          f"SOP 的客訴中，因「簽名切結」產生的約 {b['SOP']['A']['complaints_signed_per_year']:,.0f} 件（測試集 A）。", "",
          "滿意度是所有正常客戶（四個客群依一年筆數加權）的平均；只看範本適用客群（匯款、年長者提領）："]
    L += [f"SOP {b['SOP']['A']['satisfaction_eligible']:.2f}、AI {f['A']['satisfaction_eligible']:.2f}（測試集 A）。",
          "", "## 次要數字（測試集 A，換算成一年）", "",
          "| 做法 | 攔下件數 | 保住金額 | 簽名切結的正常客戶 | 被通報的正常客戶 | 被勸回或通報的正常客戶 | 很不滿（滿意度 < 40） | 平均處理時間 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for who, m in (("現行 SOP", b["SOP"]["A"]), (f"AI 櫃員（第 {g} 代）", f["A"])):
        L.append(f"| {who} | {m['intercepted_cases']:,} | {_yi(m['saved_wan'])} | {m['signed_per_year']:,.0f} | "
                 f"{m['false_reports_per_year']:,.0f} | {m['blocked_per_year']:,.0f} | {m['very_unhappy_per_year']:,.0f} | "
                 f"{m['avg_seconds'] / 60:.1f} 分 |")
    L += ["", f"校準：客戶回答露出破綻的倍率 {cal['reveal_scale']:.2f}，讓現行 SOP 在測試集 A 攔下 "
          f"{cal['sop_intercept_rate']:.1%}（華南推估 {cal['target']:.1%}；實際 {h['fraud']['observed_intercepted_cases']} 件、"
          f"{h['fraud']['observed_intercepted_wan'] / YI:.2f} 億）。", ""]

    L += ["## 各手法的被成功詐騙率", "", "| 手法 | A：SOP | A：AI | B：SOP | B：AI |", "|---|---:|---:|---:|---:|"]
    for t in cases["scam"]:
        row = []
        for w in "AB":
            for m in (b["SOP"][w], f[w]):
                bt = m["by_type"].get(t)
                row.append(f"{bt['success_rate']:.0%}" if bt else "—")
        L.append(f"| {case_name(cases, t)} | " + " | ".join(row) + " |")

    adv = metrics["vs_adapted_scammer"]
    L += ["", "## 面對對抗訓練後的詐騙者", "",
          "把測試集 B 的劇本換成最後一代詐騙 agent 的分布（詐騙者已經針對 AI 調整過）：", "",
          "| 做法 | 被成功詐騙率 | 被成功詐騙總金額 | 滿意度 |", "|---|---:|---:|---:|"]
    for who, k in (("現行 SOP", "SOP"), ("AI 櫃員", "AI")):
        m = adv[k]
        L.append(f"| {who} | {m['success_rate']:.1%} | {_yi(m['loss_wan'])} | {m['satisfaction']:.2f} |")

    L += ["", "## 敏感度：範本適用的正常交易筆數", "", "不重新訓練，只改正常客戶的權重。", "",
          "| 範本適用筆數／年 | 被害人：正常客戶 | SOP 滿意度 | AI 滿意度 | AI 被通報的正常客戶／年 |", "|---:|---:|---:|---:|---:|"]
    for n, s in metrics["sensitivity"].items():
        L.append(f"| {int(n):,} | {s['SOP']['victim_to_legit']} | {s['SOP']['satisfaction']:.2f} | "
                 f"{s['AI']['satisfaction']:.2f} | {s['AI']['false_reports_per_year']:,.0f} |")

    L += ["", "## 敏感度：簽名切結的客訴率", "", "| 簽名切結的客訴率 | SOP 客訴／年 | AI 客訴／年 |", "|---:|---:|---:|"]
    cs = metrics["complaint_sensitivity"]
    L.append(f"| {cfg['satisfaction']['complaint']['outcome']['legit_signed']:.0%}（預設） | "
             f"{b['SOP']['A']['complaints_per_year']:,.0f} | {f['A']['complaints_per_year']:,.0f} |")
    for k, v in cs.items():
        L.append(f"| {float(k):.0%} | {v['SOP']:,.0f} | {v['AI']:,.0f} |")
    L += ["", "## 滿意度扣在哪裡（測試集 A，每位正常客戶平均）", "", "| 規則 | SOP | AI |", "|---|---:|---:|"]
    for r, zh in RULE_ZH.items():
        s0, s1 = b["SOP"]["A"]["sat_parts"].get(r, 0.0), f["A"]["sat_parts"].get(r, 0.0)
        if abs(s0) > 1e-4 or abs(s1) > 1e-4:
            L.append(f"| {zh} | {s0:+.3f} | {s1:+.3f} |")

    L += ["", "## 10 代對抗訓練", "",
          "| 世代 | 注入 | μ | A：被騙金額 | A：客訴／年 | A：滿意度 | B：被騙金額 | 這一代詐騙者：訓練前 → 後保住 |",
          "|---:|---|---:|---:|---:|---:|---:|---|"]
    for gen in history["generations"]:
        inj = "、".join(case_name(cases, t) for t in gen.get("injected", []))
        saw = (f"{gen['pre']['victim_saved_rate']:.0%} → {gen['post']['victim_saved_rate']:.0%}"
               if "pre" in gen else "—")
        L.append(f"| {gen['gen']} | {inj} | {gen['mu']:.4f} | {_yi(gen['test']['A']['loss_wan'])} | "
                 f"{gen['test']['A']['complaints_per_year']:,.0f} | {gen['test']['A']['satisfaction']:.2f} | {_yi(gen['test']['B']['loss_wan'])} | {saw} |")
    L += ["", f"最終版本：第 {g} 代（{'所有創意手法注入後、滿意度與客訴都不輸 SOP 的世代中，A＋B 被騙金額最低' if f['feasible'] else '沒有世代同時達到，取滿意度最高者'}）。", ""]

    L += ["## 詐騙者的劇本：第 0 代 → 最後一代（各維度最常用的選項）", "", "| 手法 | 第 0 代（2025 現況） | 最後一代 |", "|---|---|---|"]
    first, last = history["generations"][0]["scammer"], history["generations"][-1]["scammer"]
    for t in cases["scam"]:
        L.append(f"| {case_name(cases, t)} | {_top(first[t])} | {_top(last[t])} |")

    use = f["A"]["victim_action_use"]
    L += ["", "## AI 櫃員對被害人最常用的動作（測試集 A）", ""]
    L += [f"- {ACTION_ZH[a]}：{v:.0%}" for a, v in sorted(use.items(), key=lambda x: -x[1])[:10]]
    ov = metrics["offline_validation"]
    L += ["", "## 其他", "",
          f"- 離線驗證：在 {ov['n']:,} 筆去識別化紀錄上，AI 的風險判斷 AUC {ov['auc_ai']:.2f}，雷神風險分數 {ov['auc_raishen']:.2f}。",
          f"- 經驗手冊：決策樹與 AI 動作一致率 {metrics['handbook']['fidelity']:.0%}（見 handbook.md）。",
          f"- 執行時間：{metrics['timing_seconds'].get('總計', 0) / 60:.1f} 分鐘。", ""]
    path.write_text("\n".join(L), encoding="utf-8")
