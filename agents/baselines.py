"""Baseline 櫃員策略。全部只看觀察值（和 AI 櫃員看到的一樣）。

SopTemplate 忠實照金管會／銀行公會《臨櫃作業關懷客戶提問參考範本》：
- 適用：個人匯款 ≥ 3 萬；年長者提領現金 ≥ 3 萬且「經行員判斷有異常」。其他交易直接辦理。
- 匯款問：1. 是否認識受款人 2. 辦理目的；年長者提領問：1. 提款目的 2. 是否認識陪同者（有陪同者時）。
- 提醒：投資應循合法管道（客戶說是投資時）。
- 有異常：請客戶簽名確認與詐騙無關後放行；顯屬詐騙：撥 165 或 110 通報。
"""
from __future__ import annotations

import numpy as np

from sim.entities import A, FACT_IDS, FACT_POLARITY, PURPOSES
from sim.env import DONE_COL, IDX

_SCAM_COLS = [IDX["facts"] + i for i, f in enumerate(FACT_IDS) if FACT_POLARITY[f] > 0]
_SIGNAL = {k: IDX["signals"] + i for i, k in enumerate(["on_phone", "anxious", "looking_outside", "accompanied"])}
_INVEST_COL = IDX["purpose"] + PURPOSES.index("invest")


def _done(o: np.ndarray, name: str) -> bool:
    return o[DONE_COL[A[name]]] > 0


class SopTemplate:
    """現行做法：金管會關懷提問範本。"""

    def __init__(self, cfg: dict):
        b = cfg["baselines"]["sop"]
        self.strong_cols = [IDX["facts"] + FACT_IDS.index(f) for f in b["strong_facts"]]
        self.elder_flag_bucket = 3 if b["elder_flag_amount_wan"] >= 50 else 2     # 金額級距 50–200 萬起

    def __call__(self, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.array([self.act(o) for o in obs])

    def elder_abnormal(self, o: np.ndarray) -> bool:
        """年長者提領現金「經行員判斷有異常」：看到可疑的環境訊號，或金額達 50 萬。"""
        amount_b = int(np.argmax(o[IDX["amount"]:IDX["amount"] + 5]))
        sig = o[_SIGNAL["on_phone"]] or o[_SIGNAL["anxious"]] or o[_SIGNAL["looking_outside"]]
        return bool(sig or amount_b >= self.elder_flag_bucket)

    def act(self, o: np.ndarray) -> int:
        if o[IDX["elig_remit"]]:
            order = ["ASK_KNOW_PAYEE", "ASK_PURPOSE"]
        elif o[IDX["elig_elder"]] and self.elder_abnormal(o):
            order = ["ASK_PURPOSE"] + (["ASK_COMPANION"] if o[_SIGNAL["accompanied"]] else [])
        else:
            return A["RELEASE"]
        for name in order:
            if not _done(o, name):
                return A[name]
        if o[_INVEST_COL] and not _done(o, "REMIND_INVEST"):
            return A["REMIND_INVEST"]
        if o[self.strong_cols].sum() > 0:
            return A["REPORT"]
        if o[_SCAM_COLS].sum() > 0:
            return A["SIGN_RELEASE"]
        return A["RELEASE"]


class AskOnly:
    """只照範本問兩題，不論答案一律放行（「問了但沒有判斷」的下限）。"""

    def __call__(self, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        out = []
        for o in obs:
            if o[IDX["elig_remit"]] and not _done(o, "ASK_KNOW_PAYEE"):
                out.append(A["ASK_KNOW_PAYEE"])
            elif o[IDX["elig_remit"]] and not _done(o, "ASK_PURPOSE"):
                out.append(A["ASK_PURPOSE"])
            else:
                out.append(A["RELEASE"])
        return np.array(out)


class RandomPolicy:
    """在 action mask 允許的動作中均勻隨機。"""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        return np.array([self.rng.choice(np.flatnonzero(m)) for m in masks])


def make_baselines(cfg: dict) -> dict:
    """每次呼叫都建立新的實例（Random 的 seed 才會固定）。"""
    return {
        "SOP": SopTemplate(cfg),
        "AskOnly": AskOnly(),
        "Random": RandomPolicy(seed=cfg["seed"]),
    }


BASELINE_ZH = {
    "SOP": "現行 SOP（金管會範本）",
    "AskOnly": "只問兩題、一律放行",
    "Random": "隨機",
}
