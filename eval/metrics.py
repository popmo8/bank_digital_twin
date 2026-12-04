"""批次跑多局：一組環境同步推進、策略一次算整批；跑完的環境立刻換下一位客戶。"""
from __future__ import annotations

from collections import Counter
from typing import Callable

import numpy as np

from sim.dynamics import BLOCKED_OUTCOMES, SAVED_OUTCOMES
from sim.entities import ACTIONS
from sim.env import OBS_DIM, CounterEnv

# policy(obs[B, D], masks[B, N_ACTIONS]) -> actions[B]
Policy = Callable[[np.ndarray, np.ndarray], np.ndarray]


def run_jobs(
    policy: Policy,
    jobs: list[dict],
    cfg: dict,
    cases: dict,
    *,
    record: bool = False,
    collect_obs: bool = False,
    profile: bool = False,
    pool: int = 512,
    env_setup: Callable[[CounterEnv], None] | None = None,
) -> list[dict]:
    """每個 job 一局：{"seed": int, "force": {...}} 或 {"seed": int, "customer": Customer}。
    回傳每局結束時的 info，加上 reward、seed（record 時加 trace、profile 時加客戶資料）。"""
    n_env = max(1, min(pool, len(jobs)))
    envs = [CounterEnv(cfg, cases, record=record) for _ in range(n_env)]
    if env_setup:
        for e in envs:
            env_setup(e)
    results: list[dict | None] = [None] * len(jobs)
    obs = np.zeros((n_env, OBS_DIM), dtype=np.float32)
    slot_job = [-1] * n_env
    acc: list[dict] = [{} for _ in range(n_env)]
    next_job = 0

    def start(slot: int) -> bool:
        nonlocal next_job
        if next_job >= len(jobs):
            slot_job[slot] = -1
            return False
        j = jobs[next_job]
        opts = {"customer": j["customer"]} if "customer" in j else {"force": j.get("force", {})}
        obs[slot], _ = envs[slot].reset(seed=j["seed"], options=opts)
        acc[slot] = {"seed": j["seed"], "reward": 0.0}
        if profile:
            c = envs[slot].cust
            acc[slot]["customer"] = c.hidden_profile() | c.public_profile()
        if collect_obs:
            acc[slot]["obs"] = []
        slot_job[slot] = next_job
        next_job += 1
        return True

    active = [s for s in range(n_env) if start(s)]
    while active:
        masks = np.stack([envs[s].action_masks() for s in active])
        acts = np.asarray(policy(obs[active], masks)).reshape(-1)
        still = []
        for s, a in zip(active, acts):
            a = int(a)
            if collect_obs:
                acc[s]["obs"].append(obs[s].copy())
            o, r, term, trunc, info = envs[s].step(a)
            obs[s] = o
            acc[s]["reward"] += r
            if term or trunc:
                out = acc[s] | info
                if record:
                    out["trace"] = envs[s].trace
                    out["customer_obj"] = envs[s].cust
                results[slot_job[s]] = out
                if start(s):
                    still.append(s)
            else:
                still.append(s)
        active = still
    return results  # type: ignore[return-value]


def action_names(r: dict) -> list[str]:
    return [ACTIONS[a] for a in r["actions"]]


def quick_summary(results: list[dict]) -> dict:
    """訓練分布上的快速指標（被害人比例是訓練用的，不是真實比例）。"""
    victims = [r for r in results if r["is_scam"]]
    legit = [r for r in results if not r["is_scam"]]
    loss = sum(r["loss_scheme"] for r in victims)
    total = sum(r["total_amount"] - (r["visit"] - 1) * r["amount"] for r in victims) or 1.0
    return {
        "victim_saved_rate": float(np.mean([r["outcome"] in SAVED_OUTCOMES for r in victims])) if victims else 0.0,
        "victim_loss_share": float(loss / total),
        "legit_sat": float(np.mean([r["sat"] for r in legit])) if legit else 100.0,
        "legit_block_rate": float(np.mean([r["outcome"] in BLOCKED_OUTCOMES for r in legit])) if legit else 0.0,
        "avg_actions": float(np.mean([len(r["actions"]) for r in results])),
        "action_freq": dict(Counter(ACTIONS[a] for r in results for a in r["actions"])),
    }
