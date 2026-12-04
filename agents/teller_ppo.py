"""櫃員 agent：sb3-contrib MaskablePPO（MlpPolicy）。"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.vec_env import DummyVecEnv

from sim.env import CounterEnv


def make_vec_env(cfg: dict, cases: dict, *, seed: int) -> DummyVecEnv:
    n = cfg["train"]["n_envs"]
    env_cfg = copy.deepcopy(cfg)       # 每個 vec env 共用一份 cfg
    venv = DummyVecEnv([lambda: CounterEnv(env_cfg, cases) for _ in range(n)])
    venv.seed(seed)
    return venv


def build_teller(cfg: dict, venv: DummyVecEnv, seed: int) -> MaskablePPO:
    torch.set_num_threads(cfg["train"].get("torch_threads", 1))
    p = dict(cfg["train"]["ppo"])
    net_arch = p.pop("net_arch")
    return MaskablePPO(
        "MlpPolicy", venv, seed=seed, verbose=0, device="cpu",
        policy_kwargs={"net_arch": net_arch}, **p,
    )


def load_teller(path: str | Path) -> MaskablePPO:
    return MaskablePPO.load(str(path), device="cpu")


def as_policy(model: MaskablePPO, deterministic: bool = True):
    """把模型包成 eval.metrics 用的批次策略。"""
    def policy(obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        actions, _ = model.predict(obs, action_masks=masks, deterministic=deterministic)
        return actions
    return policy
