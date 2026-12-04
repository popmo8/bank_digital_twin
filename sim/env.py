"""gymnasium 臨櫃環境：一局 = 一位客戶。離散動作、向量觀察值、action mask。

Reward：
- 被害人：−（這個決定讓詐騙最後騙走的金額）/ loss_unit_wan
- 正常客戶：每一步 −μ × K × 滿意度下降 / 100；結束時再扣 K × 客訴機率 × 客訴成本 / loss_unit_wan，
  被通報時另扣 K × 誤報成本 / loss_unit_wan。
  K 是類別權重：訓練時被害人占 train_scam_share，
  乘上 K 之後期望 reward 等於「真實客群比例下」一年被騙金額 + μ × 正常客戶不滿意度的總和。
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from .config import load_cases, load_config
from .dynamics import Dynamics
from .entities import (
    A, ACTION_ZH, ACTIONS, AGE_BINS, AGE_ZH, AMOUNT_BINS, AMOUNT_ZH, FACT_IDS, FACT_INDEX, FACT_ZH, MOOD_ZH,
    N_ACTIONS, NONTERMINAL_ACTIONS, PURPOSE_ZH, PURPOSES, QUESTION_ACTIONS, SIGNAL_IDS, SIGNAL_ZH, Customer, bucket,
    ACTION_KIND, STRONG_SCAM_FACTS,
)
from .satisfaction import complaint_prob
from .scenario_gen import ScenarioGenerator, victim_counts_by_amount

# 觀察值欄位（distill 時翻成中文規則用）
FEATURE_NAMES: list[str] = (
    [f"金額 {z}" for z in AMOUNT_ZH]
    + [f"年齡 {z}" for z in AGE_ZH]
    + ["女性", "臨櫃提領現金", "範本適用：匯款 ≥ 3 萬", "範本適用：年長者提領現金", "新受款人", "帳戶久未往來",
       "雷神風險分數"]
    + [f"偵測到：{SIGNAL_ZH[k]}" for k in SIGNAL_IDS]
    + [f"說明的目的：{PURPOSE_ZH[p]}" for p in PURPOSES]
    + [f"已知：{FACT_ZH[f]}" for f in FACT_IDS]
    + [f"已做：{ACTION_ZH[ACTIONS[a]]}" for a in NONTERMINAL_ACTIONS]
    + [f"情緒：{z}" for z in MOOD_ZH]
    + ["回合進度", "已花時間／預期時間", "已問題數", "已同理說明", "主管在場"]
)
OBS_DIM = len(FEATURE_NAMES)
IDX = {"amount": 0, "age": 5, "female": 10, "cash": 11, "elig_remit": 12, "elig_elder": 13, "new_payee": 14,
       "dormant": 15, "risk": 16, "signals": 17}
IDX["purpose"] = IDX["signals"] + len(SIGNAL_IDS)
IDX["facts"] = IDX["purpose"] + len(PURPOSES)
IDX["done"] = IDX["facts"] + len(FACT_IDS)
IDX["mood"] = IDX["done"] + len(NONTERMINAL_ACTIONS)
IDX["turn"] = IDX["mood"] + 3
assert IDX["turn"] + 5 == OBS_DIM
DONE_COL = {a: IDX["done"] + k for k, a in enumerate(NONTERMINAL_ACTIONS)}


def sop_eligible(c: Customer, cfg: dict) -> tuple[bool, bool]:
    """(範本適用的匯款, 年長者提領現金 ≥ 3 萬)。"""
    pop = cfg["population"]
    remit = c.txn == "remit" and c.amount >= pop["sop_min_amount_wan"]
    elder = c.txn == "cash" and c.age >= pop["elder_age"] and c.amount >= pop["sop_min_amount_wan"]
    return remit, elder


def action_limit(cfg: dict, a: int) -> int:
    name = ACTIONS[a]
    return cfg["env"]["limits"].get(name, cfg["env"]["max_asks"])


def action_limits(cfg: dict) -> np.ndarray:
    return np.array([action_limit(cfg, a) for a in range(N_ACTIONS)], dtype=np.float32)


def encode_obs(c: Customer, cfg: dict, mood: int, sat_model, limits: np.ndarray | None = None) -> np.ndarray:
    """把客戶目前「櫃員看得到」的部分編成觀察值向量。"""
    o = np.zeros(OBS_DIM, dtype=np.float32)
    o[IDX["amount"] + bucket(c.amount, AMOUNT_BINS)] = 1
    o[IDX["age"] + bucket(c.age, AGE_BINS)] = 1
    elig_r, elig_e = sop_eligible(c, cfg)
    o[IDX["female"]] = c.female
    o[IDX["cash"]] = c.txn == "cash"
    o[IDX["elig_remit"]] = elig_r
    o[IDX["elig_elder"]] = elig_e
    o[IDX["new_payee"]] = c.new_payee
    o[IDX["dormant"]] = c.dormant
    o[IDX["risk"]] = c.risk_score
    for k, sid in enumerate(SIGNAL_IDS):
        o[IDX["signals"] + k] = c.signals.get(sid, False)
    if c.purpose_known:
        o[IDX["purpose"] + PURPOSES.index(c.purpose)] = 1
    for f in c.facts_revealed:
        o[IDX["facts"] + FACT_INDEX[f]] = 1
    limits = action_limits(cfg) if limits is None else limits
    counts = np.asarray(c.action_counts, dtype=np.float32)
    o[IDX["done"]:IDX["mood"]] = np.minimum(1.0, counts[NONTERMINAL_ACTIONS] / limits[NONTERMINAL_ACTIONS])
    o[IDX["mood"] + mood] = 1
    i = IDX["turn"]
    o[i] = c.turn / cfg["env"]["max_turns"]
    o[i + 1] = min(2.0, sat_model.elapsed(c) / sat_model.expected_seconds(c)) / 2
    o[i + 2] = min(1.0, c.n_questions / 8)
    o[i + 3] = c.explained
    o[i + 4] = c.supervisor
    return o


def class_weight(cfg: dict, cases: dict) -> float:
    """K：讓訓練時 train_scam_share 的被害人比例還原成真實的被害人：正常客戶比例。"""
    h = cfg["huanan"]
    n_victims = sum(victim_counts_by_amount(cases, h["fraud"]["amount_share"], h["fraud"]["potential_total_wan"]).values())
    n_legit = sum(h["legit"]["segments"].values())
    p = cfg["population"]["train_scam_share"]
    return n_legit / n_victims * p / (1 - p)


class CounterEnv(gym.Env):
    """一局 = 一位客戶。櫃員每回合選一個動作，直到處置或客戶離開。"""

    metadata = {"render_modes": []}

    def __init__(self, cfg: dict | None = None, cases: dict | None = None, record: bool = False):
        super().__init__()
        self.cfg = cfg or load_config()
        self.cases = cases or load_cases()
        self.gen = ScenarioGenerator(self.cfg, self.cases)
        self.dyn = Dynamics(self.cfg, self.cases)
        self.record = record
        self.K = class_weight(self.cfg, self.cases)
        self.mu = self.cfg["reward"]["mu0"]
        self.limits = action_limits(self.cfg)
        self.complaint_cost = self.cfg["reward"]["complaint_cost_wan"]
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.cust: Customer | None = None
        self.rng = np.random.default_rng()
        self.trace: list[dict] = []
        self.actions_taken: list[int] = []

    # 對抗訓練時由外部更新 ---------------------------------------------------
    def set_strategies(self, sampler) -> None:
        self.gen.strategies = sampler

    def set_scam_mix(self, mix: dict) -> None:
        self.gen.scam_mix = dict(mix)

    def set_mu(self, mu: float) -> None:
        self.mu = float(mu)

    def set_complaint_cost(self, wan: float) -> None:
        self.complaint_cost = float(wan)

    def set_cfg_value(self, dotted: str, value) -> None:
        node = self.cfg
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value

    # gymnasium API ---------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        if "customer" in options:
            self.cust = options["customer"]
        else:
            self.cust = self.gen.sample(self.rng, **options.get("force", {}))
        self.trace = []
        self.actions_taken = []
        self.sat_acc: dict[str, float] = {}
        obs = self._obs()
        if self.record:
            self.trace.append(self._snapshot(None, None))
        return obs, {}

    def step(self, action):
        a = int(action)
        c = self.cust
        sat_before = c.sat
        res = self.dyn.step(c, a, self.rng)
        self.actions_taken.append(a)
        for k, v in res.sat_parts.items():
            self.sat_acc[k] = self.sat_acc.get(k, 0.0) + v
        reward = 0.0
        if not c.is_scam:
            reward -= self.mu * self.K * (sat_before - c.sat) / 100.0
            if res.outcome == "legit_reported":
                reward -= self.K * self.cfg["reward"]["false_report_cost_wan"] / self.cfg["reward"]["loss_unit_wan"]
            if res.terminal:
                p_c = complaint_prob(self.cfg, res.outcome, c.sat)
                reward -= self.K * p_c * self.complaint_cost / self.cfg["reward"]["loss_unit_wan"]
        elif res.terminal:
            reward -= res.loss_scheme / self.cfg["reward"]["loss_unit_wan"]
        obs = self._obs()
        if self.record:
            self.trace.append(self._snapshot(a, res, reward))
        info = {}
        if res.terminal:
            info = {
                "outcome": res.outcome, "is_scam": c.is_scam, "case_type": c.case_type, "segment": c.segment,
                "strategy": c.strategy, "loss_now": res.loss_now, "loss_scheme": res.loss_scheme,
                "amount": c.amount, "total_amount": c.total_amount, "visit": c.visit,
                "sat": c.sat, "seconds": self.dyn.sat.elapsed(c), "n_questions": c.n_questions,
                "turns": len(self.actions_taken), "actions": list(self.actions_taken), "is_hard": c.is_hard,
                "age": c.age, "txn": c.txn, "sat_parts": dict(self.sat_acc),
                "complaint_p": 0.0 if c.is_scam else complaint_prob(self.cfg, res.outcome, c.sat),
            }
        return obs, float(reward), res.terminal, False, info

    def action_masks(self) -> np.ndarray:
        c = self.cust
        mask = np.ones(N_ACTIONS, dtype=bool)
        if c is None:
            return mask
        e = self.cfg["env"]
        counts = np.asarray(c.action_counts)
        mask[NONTERMINAL_ACTIONS] = counts[NONTERMINAL_ACTIONS] < self.limits[NONTERMINAL_ACTIONS]
        if not any(c.action_counts[A[x]] for x in e["warmup_actions"]):
            for a in NONTERMINAL_ACTIONS:
                if ACTION_KIND[ACTIONS[a]] in e["gated_kinds"]:
                    mask[a] = False
            for x in e["gated_actions"]:
                mask[A[x]] = False
        if e["sop_compliance"] and sop_eligible(c, self.cfg)[0]:
            if not (c.action_counts[A["ASK_KNOW_PAYEE"]] and c.action_counts[A["ASK_PURPOSE"]]):
                for x in ("RELEASE", "SIGN_RELEASE", "PARTIAL_RELEASE"):
                    mask[A[x]] = False
        if e.get("report_requires_strong_fact") and not (c.facts_revealed & STRONG_SCAM_FACTS):
            mask[A["REPORT"]] = False                 # 範本：「經研判顯屬遭詐騙者」才通報
        if not mask.any():
            mask[A["RELEASE"]] = True
        return mask

    # 觀察值 -----------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        e = self.cfg["env"]
        noisy = self.cust.sat + self.rng.normal(0, e["mood_noise"])
        hi, lo = e["mood_levels"]
        self._mood = 0 if noisy >= hi else 1 if noisy >= lo else 2
        return encode_obs(self.cust, self.cfg, self._mood, self.dyn.sat, self.limits)

    def _snapshot(self, a, res, reward: float = 0.0) -> dict:
        c = self.cust
        return {
            "turn": c.turn,
            "action": ACTIONS[a] if a is not None else None,
            "action_zh": ACTION_ZH[ACTIONS[a]] if a is not None else None,
            "new_facts": list(res.new_facts) if res else [],
            "events": list(res.events) if res else [],
            "sat_parts": {k: round(v, 1) for k, v in res.sat_parts.items()} if res else {},
            "sat": round(c.sat, 1),
            "seconds": round(self.dyn.sat.elapsed(c)),
            "trust": round(c.trust, 3),
            "persuasion": round(c.persuasion, 3),
            "mood_seen": MOOD_ZH[self._mood],
            "reward": round(reward, 3),
            "outcome": res.outcome if res else None,
            "loss": round(res.loss_now, 1) if res else 0.0,
        }
