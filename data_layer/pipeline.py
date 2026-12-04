"""① 真實資料層的完整流程：分行紀錄 → 本地去識別化 → 延遲標註回接 → 校準模擬器。

輸出（outputs/data_layer/）：
  deid_sessions.jsonl     去識別化後的紀錄（真正會入庫的內容）
  label_events.jsonl      延遲標註事件（警示帳戶、165／報案、臨櫃攔阻通報）
  deid_example.json       一筆紀錄去識別化前後的對照（假個資，給 demo 看）
  calibration.json        校準結果：監視器偵測誤差（套用到之後的對抗訓練）
  calibration_report.md   校準前／後／真實紀錄的統計量比較
另外把「事後證實受騙、當時卻被放行」的案例寫進情境庫：outputs/scenario_library/confirmed_cases.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.config import case_name

from .branch_logs import real_world_config, simulate_sessions
from .calibrate import build_labeled, calibrate, comparison_rows
from .deidentify import REMOVED_FIELDS
from .labels import SCAM, coverage_curve
from .offline_eval import AGE_MID


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def confirmed_cases(labeled: list[dict], cases: dict, limit: int) -> list[dict]:
    """當時在櫃檯被放行（或客戶自己離開），事後才經報案／165 證實受騙的案例 → 情境庫。"""
    name_to_id = {case_name(cases, k): k for k in cases["scam"]}
    out = []
    for s in labeled:
        if s["label"] != SCAM or not s["label_category"]:
            continue
        if s["teller"]["counter_outcome"] not in ("完成交易", "客戶中途離開", "婉拒（客戶不接受，離開）"):
            continue
        t = s["transaction"]
        sig = {k: v for k, v in s["camera_features"].items() if k != "duration_sec"}
        out.append({
            "id": f"confirmed-{s['session_id'][:8]}",
            "source": "事後證實受騙的臨櫃案例",
            "title": f"{s['label_category']}・{s['age_band']}・{t['type']} {t['amount_wan']:.0f} 萬",
            "case_type": name_to_id[s["label_category"]],
            "attrs": {"age": AGE_MID[s["age_band_idx"]], "amount": t["amount_wan"], "new_payee": t["new_payee"],
                      "dormant": t["dormant"], "risk_score": t["raishen_score"], "signals": sig},
            "note": f"{s['date']} 於 {s['branch']} 臨櫃辦理，當時結果「{s['teller']['counter_outcome']}」；"
                    f"{s['label_day']} 天後經{'、'.join(s['label_sources'])}證實受騙。",
        })
        if len(out) >= limit:
            break
    return out


def build_data_layer(cfg: dict, cases: dict, out_dir: Path, log=print) -> dict:
    dl = cfg["data_layer"]
    d_out = out_dir / "data_layer"
    d_out.mkdir(parents=True, exist_ok=True)
    lib_out = out_dir / "scenario_library"
    lib_out.mkdir(parents=True, exist_ok=True)

    cfg_world = real_world_config(cfg)
    results = simulate_sessions(cfg_world, cases, dl["n_sessions"], dl["seed"])
    labeled, events, raws = build_labeled(results, cfg_world, cases, dl["seed"])
    n_true = sum(r["_truth"]["is_scam"] for r in raws)
    log(f"  {len(raws)} 筆臨櫃紀錄（{dl['n_branches']} 家分行、{dl['months']} 個月），"
        f"其中真正的被害人 {n_true} 位（只有模擬才知道）")

    # 去識別化前後對照（假個資），原始紀錄不另外存檔
    raw0 = {k: v for k, v in raws[0].items() if k != "_truth"}
    (d_out / "deid_example.json").write_text(json.dumps(
        {"說明": "模擬的分行原始紀錄（全為假資料）與去識別化後實際入庫的內容", "移除或轉換的欄位": REMOVED_FIELDS,
         "原始紀錄（不入庫）": raw0, "去識別化後（入庫）": labeled[0] | {"label": None}},
        ensure_ascii=False, indent=1), encoding="utf-8")
    _write_jsonl(d_out / "deid_sessions.jsonl", [{k: v for k, v in s.items() if not k.startswith("label")}
                                                 for s in labeled])
    _write_jsonl(d_out / "label_events.jsonl", events)

    n_lab = sum(s["label"] == SCAM for s in labeled)
    cov = coverage_curve(events, n_true, dl["label_horizon_days"])
    log(f"  延遲標註：{dl['label_horizon_days']} 天內標出 {n_lab} 位被害人"
        f"（占真正被害人 {n_lab / max(n_true, 1):.0%}；當天就知道的只有 {cov['known_share'][0]:.0%}）")

    log("  校準模擬器…")
    cfg_cal, rep = calibrate(labeled, cfg, cases, log=log)
    rows = comparison_rows(rep, cases)
    (d_out / "calibration.json").write_text(json.dumps(
        {"detection_error": rep["detection_error"], "default": rep["default"], "grid": rep["grid"], "rows": rows,
         "truth_for_demo": rep["truth"]["detection_error"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    _write_report(d_out / "calibration_report.md", rep, rows, cov, n_true, n_lab, cases)

    confirmed = confirmed_cases(labeled, cases, dl["confirmed_cases_max"])
    (lib_out / "confirmed_cases.json").write_text(json.dumps(confirmed, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    log(f"  情境庫新增「事後證實受騙」案例 {len(confirmed)} 個")
    return {"cfg_calibrated": cfg_cal, "labeled": labeled, "coverage": cov, "report": rep, "rows": rows,
            "n_sessions": len(labeled), "n_true_scams": n_true, "n_labeled_scams": n_lab,
            "n_confirmed_cases": len(confirmed)}


def _write_report(path: Path, rep: dict, rows: list[dict], cov: dict, n_true: int, n_lab: int, cases: dict):
    gap = lambda w: float(np.mean([abs(r[w] - r["real"]) for r in rows]))   # noqa: E731
    lines = [
        "# 模擬器校準報告（① 真實資料層）",
        "",
        "> 黑客松現場沒有真實資料：「真實紀錄」是用一組刻意和模擬器預設值不同的參數產生的（`data_layer.real_world`）。",
        "> 校準只看得到去識別化後的紀錄與延遲標註，要從中把參數找回來。",
        "> 客戶回答時露出破綻的倍率，另外用華南 2025 的實際攔阻結果校準（見 outputs/report.md）。",
        "",
        "## 延遲標註",
        "",
        f"- 真正的被害人 {n_true} 位；{len(cov['days']) - 1} 天內經臨櫃通報、165／報案或警示帳戶標出 {n_lab} 位"
        f"（{n_lab / max(n_true, 1):.0%}）。",
        f"- 當天就知道的只有 {cov['known_share'][0]:.0%}（臨櫃當場通報的）；"
        f"第 30 天 {cov['known_share'][30]:.0%}；第 90 天 {cov['known_share'][-1]:.0%}。",
        "- 沒有報案的被害人會一直被當成正常客戶，所以所有統計量都要走同一套標註流程再比較。",
        "",
        "## 校準結果",
        "",
        "| 參數 | 模擬器預設 | 校準結果 | 真實值（只有模擬才知道） |",
        "|---|---:|---:|---:|",
        f"| 監視器偵測誤差 | {rep['default']:.2f} | {rep['detection_error']:.2f} | {rep['truth']['detection_error']:.2f} |",
        "",
        "## 統計量：校準前 → 校準後 vs 真實紀錄",
        "",
        "| 統計量 | 校準前 | 校準後 | 真實紀錄 |",
        "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['name']} | {r['before']:.0%} | {r['after']:.0%} | {r['real']:.0%} |")
    lines += ["", f"平均差距：校準前 {gap('before'):.3f} → 校準後 {gap('after'):.3f}。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def load_calibrated_config(cfg: dict, out_dir: Path) -> dict:
    """套用 outputs/ 的校準結果（偵測誤差、華南校準的 reveal_scale）；沒有就回傳原設定。"""
    from sim.config import with_overrides
    over = {}
    p = out_dir / "data_layer" / "calibration.json"
    if p.exists():
        over["signals.detection_error"] = json.loads(p.read_text(encoding="utf-8"))["detection_error"]
    p = out_dir / "huanan_calibration.json"
    if p.exists():
        over["dynamics.reveal_scale"] = json.loads(p.read_text(encoding="utf-8"))["reveal_scale"]
    return with_overrides(cfg, **over)


def load_labeled_sessions(cfg: dict, out_dir: Path) -> list[dict]:
    """從落地的去識別化紀錄＋延遲標註事件重建標註後的資料（--reuse 用）。"""
    from .labels import join_labels
    d = out_dir / "data_layer"
    sessions = [json.loads(x) for x in (d / "deid_sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    events = [json.loads(x) for x in (d / "label_events.jsonl").read_text(encoding="utf-8").splitlines()]
    return join_labels(sessions, events, cfg["data_layer"]["label_horizon_days"])
