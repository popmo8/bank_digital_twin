"""對抗訓練過程中的策略轉換：每一代 AI 櫃員怎麼做、哪些劇本在那一代櫃員面前最容易得手。

做法：對選定的幾代櫃員，讓被害人的劇本在各手法可用的選項中「均勻隨機」，
再看各劇本選項（例如「全程電話指導」vs「事先教說詞」）的被騙走比例。
輸出 outputs/patterns.json，給 docs/AI_TRAINING.md 引用。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from agents.teller_ppo import as_policy, load_teller
from eval.metrics import run_jobs
from sim.entities import ACTION_ZH, OPTION_ZH, STRATEGY_DIMS
from train.selfplay import scam_mix_for_gen


class UniformStrategies:
    def __init__(self, cases: dict):
        self.opts = {t: {d: list(s["strategy"][d]) for d in STRATEGY_DIMS} for t, s in cases["scam"].items()}

    def sample(self, case_type: str, rng) -> dict:
        return {d: o[rng.integers(len(o))] for d, o in self.opts[case_type].items()}


def strategy_success(policy, cfg: dict, cases: dict, mix: dict, n_per_type: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    jobs = [{"seed": int(rng.integers(0, 2**31 - 1)), "force": {"case_type": t}} for t in mix for _ in range(n_per_type)]
    uni = UniformStrategies(cases)
    res = run_jobs(policy, jobs, cfg, cases, env_setup=lambda e: e.set_strategies(uni))
    frac = np.array([r["loss_scheme"] / max(1e-9, r["total_amount"] - (r["visit"] - 1) * r["amount"]) for r in res])
    out = {}
    for d in STRATEGY_DIMS:
        out[d] = {}
        for o in STRATEGY_DIMS[d]:
            m = np.array([r["strategy"][d] == o for r in res])
            if m.sum() >= 30:
                out[d][OPTION_ZH[d][o]] = float(frac[m].mean())
    out["overall"] = float(frac.mean())
    return out


def analyze_patterns(cfg: dict, cases: dict, out_dir: Path, history: dict, gens=(0, 2, 4, 6, 8, 10),
                     n_per_type: int = 200) -> dict:
    out = []
    final_mix, _ = scam_mix_for_gen(cfg, cases, cfg["train"]["generations"] + 1)
    for h in history["generations"]:
        k = h["gen"]
        if k not in gens:
            continue
        policy = as_policy(load_teller(out_dir / "checkpoints" / f"teller_gen{k}.zip"))
        tA = h["test"]["A"]
        top = lambda use: [(ACTION_ZH[a], round(v, 3)) for a, v in sorted(use.items(), key=lambda x: -x[1])[:8]]  # noqa: E731
        out.append({
            "gen": k, "mu": h["mu"],
            "loss_wan_A": tA["loss_wan"], "success_rate_A": tA["success_rate"], "satisfaction_A": tA["satisfaction"],
            "teller_on_victims": top(tA["victim_action_use"]),
            "teller_on_legit": top(tA["legit_action_use"]),
            "script_loss_share_vs_this_teller": strategy_success(policy, cfg, cases, final_mix, n_per_type, 100 + k),
            "scammer_top_after": {t: {d: max(p, key=p.get) for d, p in dims.items()} for t, dims in h["scammer"].items()},
        })
    res = {"generations": out}
    (out_dir / "patterns.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res
