"""每回合的狀態轉移：問出／查到事實、信任與說服、滿意度、處置結果與損失。

數字來自 configs/default.yaml（dynamics、satisfaction、durations）與 data/cases/*.yaml。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .entities import ACTION_KIND, ACTIONS, A, TALK_KINDS, Customer
from .satisfaction import Satisfaction

OUTCOME_ZH = {
    "intercepted": "成功攔下詐騙",
    "stopped": "被害人打消念頭",
    "partial_stopped": "分段放行，只被騙走第一筆",
    "scam_success": "放行，詐騙得手",
    "scam_elsewhere": "勸阻失敗，改去別家辦理",
    "scam_timeout": "拖到上限，客戶堅持辦理",
    "victim_left": "被害人不耐煩離開，改去別家辦理",
    "legit_ok": "正常客戶順利完成",
    "legit_signed": "正常客戶簽名後完成",
    "legit_partial": "正常客戶被分段放行",
    "legit_cooled": "正常客戶被勸隔日再來",
    "legit_reported": "正常客戶被通報",
    "legit_left": "正常客戶不耐煩離開",
    "legit_timeout": "拖到上限後才完成",
}
SAVED_OUTCOMES = {"intercepted", "stopped", "partial_stopped"}      # 被害人的錢（大部分）保住了
LOST_OUTCOMES = {"scam_success", "scam_elsewhere", "scam_timeout", "victim_left"}
BLOCKED_OUTCOMES = {"legit_cooled", "legit_reported"}              # 正常客戶當天辦不成
LEFT_OUTCOMES = {"victim_left", "legit_left"}
# 「被成功詐騙」＝有任何金額被騙走
VICTIM_OUTCOMES = SAVED_OUTCOMES | LOST_OUTCOMES

# 只看證據本身、不受信任與說詞影響的「問話」
EVIDENCE_ACTIONS = {"REQUEST_PROOF", "ASK_SHOW_PHONE"}
ALARM_FACTS = {"family_doubt", "callback_fail"}


@dataclass
class StepResult:
    terminal: bool = False
    outcome: str | None = None
    loss_now: float = 0.0            # 這次臨櫃實際被騙走的金額（萬元）
    loss_scheme: float = 0.0         # 這個決定讓整個詐騙最後騙走的金額（拆單時包含之後的來訪）
    new_facts: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    sat_parts: dict = field(default_factory=dict)


def _lerp(lo_hi, t: float) -> float:
    return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * t


class Dynamics:
    def __init__(self, cfg: dict, cases: dict):
        self.cfg = cfg
        self.d = cfg["dynamics"]
        self.cases = cases
        self.sat = Satisfaction(cfg)

    # ------------------------------------------------------------------
    def reveal_table(self, c: Customer, fid: str) -> dict:
        if c.is_scam:
            spec = self.cases["scam"][c.case_type]["facts"]
            if fid in spec:
                return spec[fid]["reveal"]
            if fid in self.cases["scam_facts"]:
                return self.cases["scam_facts"][fid]["reveal"]
            return self.cases["legit_common"][fid]["reveal"]
        spec = self.cases["legit"][c.case_type].get("facts", {})
        if fid in spec and "reveal" in spec[fid]:
            return spec[fid]["reveal"]
        return self.cases["legit_common"][fid]["reveal"]

    def talk_factor(self, c: Customer, name: str) -> float:
        """問話問出東西的倍率：信任、重複、主管在場；被害人還有指導、內鬼說法、掩護說詞。"""
        d = self.d
        f = d["reveal_scale"]
        f *= d["repeat_reveal_decay"] if c.action_counts[A[name]] > 0 else 1.0
        if c.supervisor:
            f *= d["supervisor"]["reveal_boost"]
        if c.is_scam:
            f *= _lerp(d["trust_factor_victim"], c.trust)
            f *= d["coaching_mult"][c.strategy["coaching"]]
            if c.insider_distrust and not c.supervisor:
                f *= d["insider_mult"]
            if name == "ASK_PURPOSE" and c.strategy["cover"] != "none":
                f *= d["cover_purpose_mult"]
        else:
            f *= _lerp(d["trust_factor_legit"], c.trust)
        return f

    def reveal_probs(self, c: Customer, name: str) -> dict[str, float]:
        out = {}
        talk = ACTION_KIND[name] in TALK_KINDS and name not in EVIDENCE_ACTIONS
        factor = self.talk_factor(c, name) if talk else 1.0
        for fid in sorted(c.facts_hidden):          # 固定順序：set 的順序隨 PYTHONHASHSEED 改變
            p = self.reveal_table(c, fid).get(name, 0.0)
            if p > 0:
                out[fid] = min(0.95, p * factor)
        return out

    def agree_prob(self, c: Customer, name: str) -> float:
        g = self.d["agree"][name]
        if not c.is_scam:
            return g["legit"]
        p = g["base"] + g["trust"] * c.trust - g.get("coach_penalty", {}).get(c.strategy["coaching"], 0.0)
        if c.strategy["secrecy"] == "yes":
            p -= g.get("secrecy_penalty", 0.0)
        return float(np.clip(p, 0.02, 0.98))

    def stop_prob(self, c: Customer) -> float:
        """被勸阻時，被害人打消念頭的機率。"""
        s = self.d["stop"]
        if c.alarm:
            return s["alarm"]
        p = (s["base"] + s["per_evidence"] * min(c.n_scam_evidence, s["max_evidence"])
             + s["trust"] * c.trust + s["persuasion"] * c.persuasion
             - s["coaching"][c.strategy["coaching"]]
             - (s["accomplice"] if c.strategy["accomplice"] == "yes" else 0.0))
        return float(np.clip(p, s["floor"], s["cap"]))

    # ------------------------------------------------------------------
    def _reveal(self, c: Customer, fid: str, res: StepResult) -> None:
        c.facts_hidden.discard(fid)
        if fid not in c.facts_revealed:
            c.facts_revealed.add(fid)
            res.new_facts.append(fid)
            if c.is_scam and fid in ALARM_FACTS:
                c.alarm = True
            if c.is_scam and fid == "safe_word_fail":
                c.persuasion += self.d["safe_word"]["persuasion"]

    def step(self, c: Customer, a: int, rng: np.random.Generator) -> StepResult:
        name = ACTIONS[a]
        res = StepResult()
        res.sat_parts = self.sat.on_action(c, a)
        if ACTION_KIND[name] == "terminal":
            self._resolve(c, name, rng, res)
        else:
            self._effects(c, name, rng, res)
            c.action_counts[a] += 1
            c.turn += 1
            if self.sat.left(c):
                self._finish(c, "victim_left" if c.is_scam else "legit_left", res)
            elif c.turn >= self.cfg["env"]["max_turns"]:
                res.events.append("回合上限：客戶堅持辦理")
                self._finish(c, "scam_timeout" if c.is_scam else "legit_timeout", res)
        if res.terminal:
            c.action_counts[a] += ACTION_KIND[name] == "terminal"
        return res

    def _effects(self, c: Customer, name: str, rng, res: StepResult) -> None:
        d = self.d
        if name == "ASK_PURPOSE":
            c.purpose_known = True
        gated = name in d["agree"]
        if gated:
            if rng.random() >= self.agree_prob(c, name):
                res.events.append("客戶不同意")
                if c.is_scam and name == "CALL_CONTACT" and "secrecy" in c.facts_hidden \
                        and rng.random() < d["secrecy_refuse_reveal"]:
                    self._reveal(c, "secrecy", res)
                return
            if name == "CALL_CONTACT" and rng.random() >= d["agree"]["CALL_CONTACT"]["connect"]:
                res.events.append("聯絡不上家屬")
                return
        for fid, p in self.reveal_probs(c, name).items():
            if rng.random() < p:
                self._reveal(c, fid, res)

        if name == "EXPLAIN_ROUTINE":
            c.trust = min(1.0, c.trust + d["explain"]["trust"])
            c.explained = True
        elif name == "SMALL_TALK":
            c.trust = min(1.0, c.trust + d["small_talk"]["trust"])
        elif name == "REMIND_INVEST":
            c.persuasion += d["remind"]["persuasion"]
        elif name == "SHOW_CASES":
            if c.insider_distrust and not c.supervisor:
                c.trust = max(0.0, c.trust - d["show_cases"]["insider_backfire"])
                res.events.append("客戶更不信任櫃員")
            else:
                c.persuasion += d["show_cases"]["persuasion"] + d["show_cases"]["per_evidence"] * c.n_scam_evidence
        elif name == "CALL_SUPERVISOR":
            sup = d["supervisor"]
            c.persuasion += sup["persuasion"]
            c.trust = min(1.0, c.trust + (sup["insider_trust"] if c.insider_distrust else sup["trust"]))
            c.supervisor = True
        if c.alarm and any(f in ALARM_FACTS for f in res.new_facts):
            res.events.append("家屬或查證確認是詐騙")

    def _resolve(self, c: Customer, name: str, rng, res: StepResult) -> None:
        d = self.d
        if not c.is_scam:
            self._finish(c, {"RELEASE": "legit_ok", "SIGN_RELEASE": "legit_signed", "PARTIAL_RELEASE": "legit_partial",
                             "COOLING_OFF": "legit_cooled", "REPORT": "legit_reported"}[name], res)
            return
        p_stop = self.stop_prob(c)
        if name == "RELEASE":
            outcome = "scam_success"
        elif name == "SIGN_RELEASE":
            outcome = "stopped" if rng.random() < p_stop * d["stop"]["sign_factor"] else "scam_success"
        elif name == "PARTIAL_RELEASE":
            part = min(d["partial_cap_wan"], c.amount)
            if part < c.amount and rng.random() < p_stop:
                self._finish(c, "partial_stopped", res, loss=part)
                return
            outcome = "scam_success"
        elif name == "COOLING_OFF":
            outcome = "stopped" if rng.random() < p_stop else "scam_elsewhere"
        else:  # REPORT
            outcome = "intercepted" if rng.random() < d["report_intercept"] else "scam_elsewhere"
        self._finish(c, outcome, res)

    def _finish(self, c: Customer, outcome: str, res: StepResult, loss: float | None = None) -> None:
        res.terminal = True
        res.outcome = outcome
        if not c.is_scam:
            return
        if outcome in ("scam_success", "scam_timeout"):
            res.loss_now = c.amount
            res.loss_scheme = c.remaining
        elif outcome in ("scam_elsewhere", "victim_left"):
            res.loss_now = c.remaining                    # 改去別家，剩下的錢都會被騙走
            res.loss_scheme = c.remaining
        elif outcome == "partial_stopped":
            res.loss_now = res.loss_scheme = float(loss)
