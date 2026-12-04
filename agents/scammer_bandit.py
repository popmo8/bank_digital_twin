"""詐騙 agent：每種手法、每個劇本維度一個 softmax，用 policy gradient（REINFORCE）更新。

它不在現場，只在每位被害人來櫃檯之前替他挑好劇本（掩護說詞、資金路徑、指導方式、要不要保密、
假文件、車手陪同）。報酬 = 這位被害人最後被騙走的比例，再扣掉劇本的人力成本（全程電話指導、
視訊監看、做假文件、派車手陪同都要成本）。起點是「2025 現況」的劇本分布。
"""
from __future__ import annotations

import numpy as np

from sim.entities import STRATEGY_DIMS
from sim.scenario_gen import prior_strategy_probs


class ScammerAgent:
    def __init__(self, cfg: dict, cases: dict, seed: int = 0):
        sc = cfg["scammer"]
        self.lr = sc["lr"]
        self.costs = sc["costs"]
        self.rng = np.random.default_rng(seed)
        self.options: dict[str, dict[str, list[str]]] = {}
        self.logits: dict[str, dict[str, np.ndarray]] = {}
        for t, spec in cases["scam"].items():
            prior = prior_strategy_probs(spec)
            self.options[t] = {d: list(prior[d]) for d in STRATEGY_DIMS}
            self.logits[t] = {d: np.log(np.array([prior[d][o] for o in self.options[t][d]])) for d in STRATEGY_DIMS}

    def probs(self, case_type: str) -> dict[str, dict[str, float]]:
        out = {}
        for d, z in self.logits[case_type].items():
            p = np.exp(z - z.max())
            p /= p.sum()
            out[d] = {o: float(x) for o, x in zip(self.options[case_type][d], p)}
        return out

    def sample(self, case_type: str, rng) -> dict:
        s = {}
        for d, z in self.logits[case_type].items():
            p = np.exp(z - z.max())
            s[d] = self.options[case_type][d][rng.choice(len(p), p=p / p.sum())]
        return s

    def cost(self, s: dict) -> float:
        c = self.costs
        return (c["live_phone"] * (s["coaching"] == "live_phone") + c["video"] * (s["coaching"] == "video")
                + c["fake_docs"] * (s["fake_docs"] == "yes") + c["accomplice"] * (s["accomplice"] == "yes"))

    def update(self, results: list[dict]) -> dict[str, float]:
        """∇ = E[(r − b)(onehot(選項) − π)]，每種手法、每個維度各自更新。回傳各手法的得手率（被騙走比例）。"""
        out = {}
        for t in {r["case_type"] for r in results if r["is_scam"]}:
            rs = [r for r in results if r["is_scam"] and r["case_type"] == t]
            frac = np.array([r["loss_scheme"] / max(1e-9, r["total_amount"] - (r["visit"] - 1) * r["amount"]) for r in rs])
            reward = frac - np.array([self.cost(r["strategy"]) for r in rs])
            adv = reward - reward.mean()
            for d in STRATEGY_DIMS:
                opts = self.options[t][d]
                if len(opts) < 2:
                    continue
                z = self.logits[t][d]
                pi = np.exp(z - z.max())
                pi /= pi.sum()
                onehot = np.zeros((len(rs), len(opts)))
                onehot[np.arange(len(rs)), [opts.index(r["strategy"][d]) for r in rs]] = 1.0
                self.logits[t][d] = z + self.lr * (adv[:, None] * (onehot - pi[None, :])).mean(axis=0)
            out[t] = float(frac.mean())
        return out

    def snapshot(self) -> dict:
        return {t: self.probs(t) for t in self.logits}


def top_options(probs: dict, k: int = 2) -> dict[str, list[tuple[str, float]]]:
    """每個維度機率最高的 k 個選項。"""
    return {d: sorted(p.items(), key=lambda x: -x[1])[:k] for d, p in probs.items()}


class SnapshotStrategies:
    """用某一代詐騙 agent 存下來的分布出手（評估「對抗訓練後的詐騙者」用）。"""

    def __init__(self, snapshot: dict):
        self.snapshot = snapshot

    def sample(self, case_type: str, rng) -> dict:
        out = {}
        for d, p in self.snapshot[case_type].items():
            keys = list(p)
            w = np.array([p[k] for k in keys])
            out[d] = keys[rng.choice(len(keys), p=w / w.sum())]
        return out
