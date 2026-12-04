"""離線驗證：在（去識別化＋延遲標註的）紀錄上，檢查 AI 櫃員的風險判斷。

真實紀錄沒辦法「重來一次」讓 AI 櫃員接待，所以這裡只驗證 AI 在客戶剛到櫃檯時的判斷：
AI 選擇「直接放行」的機率越低，代表它越覺得這位客戶需要關懷提問。拿這個風險分數和事後標註比較 AUC，
並和雷神風險分數、現行 SOP 的觸發條件比較。

注意：沒有報案的被害人在紀錄裡會被當成「未知（視為正常）」，所以 AUC 是偏保守的估計。
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from agents.baselines import SopTemplate
from sim.entities import A, Customer
from sim.env import CounterEnv, encode_obs

from .labels import SCAM

AGE_MID = [32, 47, 60, 70, 80]


def customer_from_record(rec: dict) -> Customer:
    t = rec["transaction"]
    return Customer(
        is_scam=False, case_type="unknown", segment="", age=AGE_MID[rec["age_band_idx"]], female=False,
        amount=t["amount_wan"], txn="cash" if t["type"] == "臨櫃提領現金" else "remit",
        new_payee=t["new_payee"], dormant=t["dormant"], risk_score=t["raishen_score"], trust=0.5, purpose="other",
        signals={k: v for k, v in rec["camera_features"].items() if k != "duration_sec"},
    )


def offline_validation(model, labeled: list[dict], cfg: dict, cases: dict) -> dict:
    """客戶剛到櫃檯（還沒問任何問題）時，AI 不直接放行的機率當風險分數。"""
    env = CounterEnv(cfg, cases)
    obs, masks = [], []
    for rec in labeled:
        env.cust = customer_from_record(rec)
        obs.append(encode_obs(env.cust, cfg, 0, env.dyn.sat))
        masks.append(env.action_masks())
    obs, masks = np.stack(obs), np.stack(masks)
    with torch.no_grad():
        dist = model.policy.get_distribution(torch.as_tensor(obs), action_masks=masks)
        p_release = dist.distribution.probs[:, A["RELEASE"]].numpy()
    y = np.array([r["label"] == SCAM for r in labeled])
    ai_risk = 1 - p_release
    raishen = np.array([r["transaction"]["raishen_score"] for r in labeled])
    sop_first = SopTemplate(cfg)(obs, masks)
    sop_care = sop_first != A["RELEASE"]                 # 範本會不會關懷提問
    ai_care = ai_risk >= 0.5
    out = {
        "n": int(len(y)), "n_labeled_scam": int(y.sum()),
        "auc_ai": float(roc_auc_score(y, ai_risk)), "auc_raishen": float(roc_auc_score(y, raishen)),
        "sop_care_rate_scam": float(sop_care[y].mean()), "sop_care_rate_unknown": float(sop_care[~y].mean()),
        "ai_care_rate_scam": float(ai_care[y].mean()), "ai_care_rate_unknown": float(ai_care[~y].mean()),
    }
    out["roc"] = {name: [list(map(float, a)) for a in roc_curve(y, s)[:2]]
                  for name, s in (("ai", ai_risk), ("raishen", raishen))}
    return out
