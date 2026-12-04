"""延遲標註回接：事後的警示帳戶、報案、165 結果，接回當時的 session，資料才有 label。

- 當場通報攔下的被害人：當天就有「臨櫃攔阻通報」（被勸回家、打消念頭的不會有紀錄）
- 被放行的被害人：一部分事後報案／打 165（報案紀錄帶有詐騙手法分類）
- 匯款的收款帳戶：一部分事後被列為警示帳戶（只知道是詐騙，不知道手法）
- 正常客戶不會有標註；沒有標註的 session 一律視為「未知（當作正常）」
  → 有些被害人永遠沒有報案，所以標註本身會低估詐騙。這是真實資料的特性，報告裡要說清楚。
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from sim.config import case_name

SCAM = "詐騙"
UNKNOWN = "未知（視為正常）"


def label_events(raw: dict, session_id: str, cfg: dict, cases: dict, rng: np.random.Generator) -> list[dict]:
    t = raw["_truth"]
    if not t["is_scam"]:
        return []
    category = case_name(cases, t["case_type"])
    if t["outcome"] == "intercepted":
        return [{"session_id": session_id, "day": 0, "source": "臨櫃攔阻通報", "category": category}]
    lab = cfg["data_layer"]["delayed_labels"]
    events = []
    if rng.random() < lab["report_165_p"]:
        events.append({"session_id": session_id, "day": 1 + int(rng.exponential(lab["report_delay_mean"])),
                       "source": "165／報案", "category": category})
    if raw["transaction"]["payee_account"] and rng.random() < lab["alert_account_p"]:
        events.append({"session_id": session_id, "day": 1 + int(rng.exponential(lab["alert_delay_mean"])),
                       "source": "警示帳戶", "category": None})
    return events


def join_labels(sessions: list[dict], events: list[dict], as_of_day: int) -> list[dict]:
    """把到第 as_of_day 天為止收到的標註接回 session。"""
    by_id: dict[str, list[dict]] = {}
    for e in events:
        if e["day"] <= as_of_day:
            by_id.setdefault(e["session_id"], []).append(e)
    out = []
    for s in sessions:
        evs = sorted(by_id.get(s["session_id"], []), key=lambda e: e["day"])
        cat = next((e["category"] for e in evs if e["category"]), None)
        out.append(s | {
            "label": SCAM if evs else UNKNOWN,
            "label_sources": [e["source"] for e in evs],
            "label_category": cat,
            "label_day": evs[0]["day"] if evs else None,
        })
    return out


def coverage_curve(events: list[dict], n_true_scams: int, horizon: int) -> dict:
    """第 d 天時，已經知道是詐騙的 session 占「真正被害人」的比例（只有模擬才知道分母）。"""
    first = {}
    for e in events:
        first[e["session_id"]] = min(first.get(e["session_id"], 10**9), e["day"])
    days = np.array(sorted(first.values()))
    xs = list(range(horizon + 1))
    ys = [float(np.searchsorted(days, d, side="right") / max(n_true_scams, 1)) for d in xs]
    return {"days": xs, "known_share": ys}


def session_date(s: dict) -> dt.date:
    return dt.date.fromisoformat(s["date"])
