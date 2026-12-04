"""對局重播：同一位客戶（同一個 seed），現行 SOP 和 AI 櫃員怎麼處理。

五個固定情境：範本不適用的現金面交、電話全程指導的假檢警、AI 深偽視訊（創意手法）、拆單（創意手法）、
看起來可疑的正常客戶。每個情境從固定的一串候選 seed 中，挑「AI 處理得比 SOP 好、靠問出或查到證據做判斷、
對話長度適中」的客戶，所以結果可重現。
"""
from __future__ import annotations

import json
from pathlib import Path

from eval.metrics import run_jobs
from sim.config import case_name
from sim.dynamics import OUTCOME_ZH, SAVED_OUTCOMES
from sim.entities import FACT_POLARITY, strategy_label


def _s(path, cover, coaching, secrecy="no", fake_docs="no", accomplice="no") -> dict:
    return {"path": path, "cover": cover, "coaching": coaching, "secrecy": secrecy, "fake_docs": fake_docs,
            "accomplice": accomplice}


SCENARIOS = [
    {"id": "cash_gap", "title": "範本不適用：52 歲投資詐欺被害人，領現金說要買黃金",
     "force": {"case_type": "invest_group", "strategy": _s("cash_handover", "gold", "scripted", "yes"),
               "attrs": {"age": 52}}},
    {"id": "official_live", "title": "電話全程指導：假檢警，解定存說要付購屋款",
     "force": {"case_type": "fake_official", "strategy": _s("liquidate_transfer", "house", "live_phone", "yes")}},
    {"id": "deepfake", "title": "創意手法：AI 深偽視訊冒充兒子借錢，附假文件",
     "force": {"case_type": "deepfake_video", "strategy": _s("remit_mule", "lend_family", "video", "no", "yes")}},
    {"id": "split", "title": "創意手法：拆單，第 3 次來領 3 萬以下",
     "force": {"case_type": "split_withdrawal", "strategy": _s("cash_handover", "none", "scripted", "yes"), "visit": 3}},
    {"id": "suspicious_legit", "title": "看起來可疑的正常客戶：解定存轉到自己的證券戶",
     "force": {"case_type": "own_invest", "is_hard": True}},
]


def _good(r: dict) -> bool:
    return r["outcome"] in SAVED_OUTCOMES if r["is_scam"] else r["outcome"] in ("legit_ok", "legit_timeout")


def _evidence(r: dict) -> bool:
    want = 1 if r["is_scam"] else -1
    return any(FACT_POLARITY[f] == want for s in r["trace"] for f in s["new_facts"])


def _pick(r0: dict, r1: dict) -> tuple:
    """排序鍵：AI 成功且 SOP 失敗（正常客戶看滿意度）→ AI 靠證據判斷 → 對話 3–7 回合 → 差距。"""
    n = len(r1["actions"])
    if r1["is_scam"]:
        better = _good(r1) and not _good(r0)
        gap = r0["loss_now"] - r1["loss_now"]
    else:
        better = _good(r1) and r1["sat"] >= r0["sat"]
        gap = r1["sat"] - r0["sat"]
    return better, _evidence(r1), 3 <= n <= 7, gap


def build_replays(sop_policy, ai_policy, cfg: dict, cases: dict, out_dir: Path, ai_label: str) -> list[dict]:
    n_cand = cfg["demo"]["candidate_seeds"]
    replays = []
    for k, sc in enumerate(SCENARIOS):
        jobs = [{"seed": cfg["seed"] * 10_000 + k * 1_000 + i, "force": sc["force"]} for i in range(n_cand)]
        res0 = run_jobs(sop_policy, jobs, cfg, cases, record=True, profile=True)
        res1 = run_jobs(ai_policy, jobs, cfg, cases, record=True, profile=True)
        best = max(range(n_cand), key=lambda i: (_pick(res0[i], res1[i]), -i))
        item = {"id": sc["id"], "title": sc["title"], "seed": jobs[best]["seed"],
                "customer": res1[best]["customer"], "case_name": case_name(cases, sc["force"]["case_type"]),
                "runs": {}}
        if "strategy" in sc["force"]:
            item["strategy_label"] = strategy_label(sc["force"]["strategy"])
        for key, label, r in (("sop", "現行 SOP（金管會範本）", res0[best]), ("ai", ai_label, res1[best])):
            item["runs"][key] = {
                "label": label, "is_scam": r["is_scam"], "outcome": r["outcome"], "outcome_zh": OUTCOME_ZH[r["outcome"]],
                "loss": round(r["loss_now"], 1), "sat": round(r["sat"], 1), "seconds": r["seconds"],
                "trace": r["trace"],
            }
        replays.append(item)
    with open(out_dir / "replay_traces.json", "w", encoding="utf-8") as f:
        json.dump(replays, f, ensure_ascii=False, indent=1)
    return replays
