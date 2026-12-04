"""校準模擬器：用「去識別化＋延遲標註」的紀錄，把模擬器的參數拉近真實世界。

做法：對紀錄和模擬器各算同一組統計量（走完全相同的紀錄 → 去識別化 → 延遲標註流程，偏誤才一致），
再調整模擬器參數，讓兩邊的統計量對齊。

這裡校準的是「監視器偵測誤差」：網格搜尋，讓「被害人／正常客戶身上偵測到各環境訊號的比例」對齊。
（客戶回答時露出破綻的倍率，改用華南 2025 的實際攔阻結果校準，見 eval/huanan_test.py。）
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from sim.config import case_name, with_overrides
from sim.entities import SIGNAL_IDS, SIGNAL_ZH

from .branch_logs import simulate_sessions, to_raw
from .deidentify import deidentify
from .labels import SCAM, join_labels, label_events


def build_labeled(results: list[dict], cfg: dict, cases: dict, seed: int, salt: str = "edge-salt"):
    rng = np.random.default_rng(seed)
    sessions, events, raws = [], [], []
    for i, r in enumerate(results):
        raw = to_raw(i, r, cfg, rng)
        d = deidentify(raw, salt)
        sessions.append(d)
        events += label_events(raw, d["session_id"], cfg, cases, rng)
        raws.append(raw)
    return join_labels(sessions, events, cfg["data_layer"]["label_horizon_days"]), events, raws


def observed_stats(labeled: list[dict], cases: dict) -> dict:
    name_to_id = {case_name(cases, k): k for k in cases["scam"]}
    scam = [s for s in labeled if s["label"] == SCAM]
    unknown = [s for s in labeled if s["label"] != SCAM]
    typed = [s for s in scam if s["label_category"]]
    mix = Counter(name_to_id[s["label_category"]] for s in typed)
    signals = {k: {"scam": float(np.mean([s["camera_features"][k] for s in scam])) if scam else 0.0,
                   "unknown": float(np.mean([s["camera_features"][k] for s in unknown])) if unknown else 0.0}
               for k in SIGNAL_IDS}
    return {
        "n": len(labeled), "n_labeled_scam": len(scam), "label_rate": len(scam) / max(len(labeled), 1),
        "type_mix": {k: mix[k] / max(len(typed), 1) for k in cases["scam"]},
        "signals": signals,
    }


def _sim_stats(cfg: dict, cases: dict, n: int, seed: int = 11) -> dict:
    res = simulate_sessions(cfg, cases, n, seed)
    labeled, _, _ = build_labeled(res, cfg, cases, seed)
    return observed_stats(labeled, cases)


def _signal_gap(a: dict, b: dict) -> float:
    return sum(abs(a["signals"][k][g] - b["signals"][k][g]) for k in SIGNAL_IDS for g in ("scam", "unknown"))


def calibrate(real_labeled: list[dict], cfg: dict, cases: dict, log=print) -> tuple[dict, dict]:
    dl = cfg["data_layer"]
    n = dl["sim_sessions_per_grid_point"]
    real = observed_stats(real_labeled, cases)
    before = _sim_stats(cfg, cases, n)
    gaps = {}
    for err in dl["calibration_grid"]["detection_error"]:
        c = with_overrides(cfg, **{"signals.detection_error": err})
        gaps[err] = _signal_gap(_sim_stats(c, cases, n), real)
    best = min(gaps, key=gaps.get)
    log(f"  監視器偵測誤差 → {best:.2f}（訊號比例差距 {gaps[best]:.3f}；預設 {cfg['signals']['detection_error']:.2f}）")
    cfg_cal = with_overrides(cfg, **{"signals.detection_error": best})
    after = _sim_stats(cfg_cal, cases, n)
    report = {"detection_error": best, "default": cfg["signals"]["detection_error"], "real": real,
              "before": before, "after": after, "grid": gaps, "truth": dl["real_world"]}
    return cfg_cal, report


def comparison_rows(report: dict, cases: dict) -> list[dict]:
    """校準前／後／真實紀錄的關鍵統計量，給報告和圖用。"""
    rows = []
    for k in SIGNAL_IDS:
        for g, zh in (("scam", "被害人"), ("unknown", "未標註客戶")):
            rows.append({"name": f"{zh}偵測到「{SIGNAL_ZH[k]}」",
                         **{w: report[w]["signals"][k][g] for w in ("before", "after", "real")}})
    return rows
