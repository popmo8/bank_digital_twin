"""客戶滿意度：每位客戶從 100 分開始，依櫃員的每個動作與最後處置扣分（規則與數字在 configs/default.yaml）。

規則：
1. 處理時間超過預期（一般 5 分鐘、大額 10 分鐘），每多 1 分鐘扣分
2. 題數：範本兩題內不扣，第 3 題起遞增扣分
3. 重複問同一題
4. 問已經知道答案的事
5. 無關問題：和交易類型、已說明的用途不相干
6. 暗示被騙的問題（先做過同理說明則減半）
7. 隱私敏感（看手機、問資金來源、聯絡家屬）
8. 處置：簽名放行、分段放行、冷卻期、通報
9. 同理說明：之後被懷疑的扣分減半（預設不另外加分）
客戶個別差異：生意人對時間敏感；長輩對時間寬容但對被懷疑敏感；隱私敏感型隱私扣分加倍；
被電話或視訊催促的被害人對時間更沒耐心。
"""
from __future__ import annotations

from .entities import ACCUSATORY, ACTIONS, A, QUESTION_ACTIONS, RELEVANT_PURPOSES, Customer

_QUESTION_NAMES = {ACTIONS[i] for i in QUESTION_ACTIONS}

RULE_ZH = {
    "time": "等太久",
    "count": "問太多題",
    "repeat": "重複問同一題",
    "known": "問已經知道答案的事",
    "irrelevant": "無關問題",
    "accusatory": "被懷疑被騙",
    "privacy": "隱私",
    "outcome": "處置結果",
    "explain": "同理說明",
}


def is_irrelevant(c: Customer, name: str) -> bool:
    if name == "ASK_KNOW_PAYEE" and c.txn == "cash":
        return True
    if name == "ASK_CASH_USE" and c.txn == "remit":
        return True
    if name == "ASK_COMPANION" and not c.accompanied:
        return True
    if name in RELEVANT_PURPOSES and c.purpose_known and c.purpose not in RELEVANT_PURPOSES[name]:
        return True
    return False


def is_known_answer(c: Customer, name: str) -> bool:
    if name == "ASK_PURPOSE" and "proof_ok" in c.facts_revealed:
        return True
    if name == "ASK_KNOW_PAYEE" and "payee_ok" in c.facts_revealed:
        return True
    if name == "ASK_FUNDS" and c.action_counts[A["CHECK_HISTORY"]] > 0:
        return True
    return False


class Satisfaction:
    def __init__(self, cfg: dict):
        self.s = cfg["satisfaction"]
        self.durations = cfg["durations"]
        self.big = cfg["population"]["big_amount_wan"]

    def time_mult(self, c: Customer) -> float:
        t = self.s["traits"]
        m = 1.0
        if c.business:
            m *= t["business_time"]
        if c.elder:
            m *= t["elder_time"]
        if c.is_scam and c.strategy["coaching"] == "live_phone":
            m *= t["victim_live_time"]
        if c.is_scam and c.strategy["coaching"] == "video":
            m *= t["victim_video_time"]
        return m

    def expected_seconds(self, c: Customer) -> float:
        return self.s["expected_seconds"]["big" if c.amount >= self.big else "normal"]

    def elapsed(self, c: Customer) -> float:
        return self.s["base_seconds"] + c.seconds

    def _charge_time(self, c: Customer, parts: dict) -> None:
        over = max(0.0, self.elapsed(c) - self.expected_seconds(c)) / 60.0
        due = over * self.s["per_minute_over"] * self.time_mult(c)
        if due > c.time_charged:
            parts["time"] = parts.get("time", 0.0) - (due - c.time_charged)
            c.time_charged = due

    def on_action(self, c: Customer, a: int) -> dict:
        """櫃員做了動作 a（在 action_counts 更新之前呼叫）。回傳 {規則: 分數變化}，並更新 c.sat、c.seconds。"""
        s = self.s
        t = s["traits"]
        name = ACTIONS[a]
        parts: dict[str, float] = {}
        if name in _QUESTION_NAMES:
            c.n_questions += 1
            k = c.n_questions - s["free_questions"]
            if k > 0:
                pen = s["question_penalty"]
                parts["count"] = -pen[min(k - 1, len(pen) - 1)]
            if c.action_counts[a] > 0:
                parts["repeat"] = -s["repeat"]
            elif is_known_answer(c, name):
                parts["known"] = -s["known_answer"]
            if is_irrelevant(c, name):
                parts["irrelevant"] = -s["irrelevant"]
        level = ACCUSATORY.get(name, 0)
        if level:
            pen = s["accusatory"] if level == 2 else s["accusatory_mild"]
            if c.explained:
                pen *= s["explained_factor"]
            if c.elder:
                pen *= t["elder_accusatory"]
            parts["accusatory"] = -pen
        if name in s["privacy"]:
            parts["privacy"] = -s["privacy"][name] * (t["privacy_sensitive_mult"] if c.privacy_sensitive else 1.0)
        if name == "REMIND_INVEST" and c.purpose_known and c.purpose not in ("invest", "gold", "other"):
            parts["irrelevant"] = -s["irrelevant_remind"]
        if name == "EXPLAIN_ROUTINE" and not c.explained and s["explain_bonus"]:
            parts["explain"] = s["explain_bonus"]
        if name in s["outcome"]:
            parts["outcome"] = -s["outcome"][name]
        c.seconds += self.durations[name]
        self._charge_time(c, parts)
        c.sat = max(0.0, min(100.0, c.sat + sum(parts.values())))
        return parts

    def left(self, c: Customer) -> bool:
        return c.sat < self.s["leave_below"]


def complaint_prob(cfg: dict, outcome: str, sat: float, signed_p: float | None = None) -> float:
    """正常客戶客訴的機率（推論）：處置本身的基準機率，加上滿意度越低越容易客訴。"""
    c = cfg["satisfaction"]["complaint"]
    base = c["outcome"].get(outcome, 0.0)
    if outcome == "legit_signed" and signed_p is not None:
        base = signed_p
    p_sat = ((100.0 - sat) / 100.0) ** c["sat_power"]
    return float(1 - (1 - base) * (1 - p_sat))
