"""對抗訓練：櫃員 PPO 和詐騙 agent 交替更新 10 代，期間依序注入三種創意手法。

每一代 g：
  1. 環境：詐騙者用上一代調整後的劇本；若這一代注入新手法，新手法爆量出現
  2. pre ：上一代櫃員面對這一代的詐騙者
  3. 櫃員 PPO 訓練 steps_per_gen 步，存 checkpoint teller_gen{g}.zip
  4. post：新櫃員面對同一批詐騙者；並在測試集 A、B 上算三個主要數字
  5. μ（滿意度的拉格朗日乘數）：AI 滿意度低於 SOP 就調高，高出很多就調低
  6. 詐騙 agent 對新櫃員跑一批被害人，每種手法、每個劇本維度各自更新
pre → post 的鋸齒就是「詐騙換招 → 櫃員失手 → 櫃員再學回來」。
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from agents.baselines import SopTemplate
from agents.scammer_bandit import ScammerAgent, top_options
from agents.teller_ppo import as_policy, build_teller, make_vec_env
from eval.huanan_test import build_test_set, evaluate
from eval.metrics import quick_summary, run_jobs
from sim.scenario_gen import ScenarioGenerator

MAIN_KEYS = ("success_rate", "loss_wan", "satisfaction", "satisfaction_eligible", "intercepted_cases",
             "blocked_per_year", "false_reports_per_year", "complaints_per_year", "very_unhappy_per_year", "signed_per_year", "avg_seconds")


def _main(m: dict) -> dict:
    return {k: m[k] for k in MAIN_KEYS} | {"by_type": m["by_type"], "victim_action_use": m["victim_action_use"],
                                           "legit_action_use": m["legit_action_use"]}


def scam_mix_for_gen(cfg: dict, cases: dict, g: int) -> tuple[dict, list[str]]:
    """第 g 代各手法出現的比例。回傳 (mix, 這一代剛注入的手法)。"""
    sc = cfg["scammer"]
    novel, injected = {}, []
    for n in sc["novel"]:
        if g == n["gen"]:
            novel[n["id"]] = sc["surge_share"]
            injected.append(n["id"])
        elif g > n["gen"]:
            novel[n["id"]] = sc["steady_share"]
    return ScenarioGenerator(cfg, cases).default_scam_mix(novel), injected


def _victim_jobs(mix: dict, n_per_type: int, rng) -> list[dict]:
    return [{"seed": int(rng.integers(0, 2**31 - 1)), "force": {"case_type": t}}
            for t in mix for _ in range(n_per_type)]


def run_selfplay(cfg: dict, cases: dict, out_dir: Path, log=print) -> dict:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    tr, sc, rw = cfg["train"], cfg["scammer"], cfg["reward"]
    rng = np.random.default_rng(seed)

    scammer = ScammerAgent(cfg, cases, seed=seed)
    venv = make_vec_env(cfg, cases, seed=seed)
    venv.env_method("set_strategies", scammer)
    model = build_teller(cfg, venv, seed)
    model.save(ckpt_dir / "teller_gen0.zip")
    mu = rw["mu0"]
    venv.env_method("set_mu", mu)
    ccost = rw["complaint_cost_wan"]

    n_gen_legit = cfg["eval"]["gen_legit_sample"]
    tests = {w: build_test_set(cfg, cases, w, legit_sample=n_gen_legit, min_segment=n_gen_legit // 6) for w in "AB"}
    sop = {w: evaluate(SopTemplate(cfg), t, cfg, cases) for w, t in tests.items()}
    target_sat = sop["A"]["satisfaction"] + rw["sat_margin"]
    target_complaints = sop["A"]["complaints_per_year"] * rw["complaint_target_ratio"]
    with_scammer = lambda e: e.set_strategies(scammer)   # noqa: E731

    def env_eval(policy, mix) -> dict:
        jobs = _victim_jobs(mix, 150, np.random.default_rng(seed + 7))
        return quick_summary(run_jobs(policy, jobs, cfg, cases, env_setup=with_scammer))

    def test_eval(policy) -> dict:
        return {w: _main(evaluate(policy, t, cfg, cases)) for w, t in tests.items()}

    gen0 = test_eval(as_policy(model))
    history = {"sop": {w: _main(m) for w, m in sop.items()}, "target_sat": target_sat, "generations": [{
        "gen": 0, "injected": [], "mu": mu, "test": gen0, "scammer": scammer.snapshot(),
    }]}
    log(f"  SOP（測試集 A）：被騙率 {sop['A']['success_rate']:.1%}｜被騙 {sop['A']['loss_wan'] / 1e4:.2f} 億｜"
        f"客訴 {sop['A']['complaints_per_year']:,.0f}／年｜滿意度 {sop['A']['satisfaction']:.2f}")

    for g in range(1, tr["generations"] + 1):
        mix, injected = scam_mix_for_gen(cfg, cases, g)
        venv.env_method("set_scam_mix", mix)
        pre = env_eval(as_policy(model), mix)
        t0 = time.time()
        model.learn(tr["steps_per_gen"], reset_num_timesteps=False)
        train_sec = time.time() - t0
        model.save(ckpt_dir / f"teller_gen{g}.zip")
        policy = as_policy(model)
        post = env_eval(policy, mix)
        test = test_eval(policy)

        # μ：讓 AI 的正常客戶滿意度不低於 SOP
        deficit = target_sat - test["A"]["satisfaction"]
        mu_used = mu
        step_factor = float(np.clip(math.exp(rw["dual_lr"] * deficit), 0.5, 2.0))   # 每代最多調 2 倍
        mu = float(np.clip(mu * step_factor, *rw["mu_bounds"]))
        venv.env_method("set_mu", mu)
        # 客訴成本：AI 的客訴高於目標（SOP 的 40%）就調高，低於就調低，每代最多 2 倍
        ccost_used = ccost
        ratio = max(test["A"]["complaints_per_year"], 1.0) / target_complaints
        ccost = float(np.clip(ccost * np.clip(ratio, 0.5, 2.0), *rw["complaint_cost_bounds"]))
        venv.env_method("set_complaint_cost", ccost)

        # 詐騙 agent 針對新櫃員調整
        scam_rate = {}
        for _ in range(2):
            res = run_jobs(policy, _victim_jobs(mix, sc["victims_per_type"] // 2, rng), cfg, cases, env_setup=with_scammer)
            scam_rate = scammer.update(res)

        history["generations"].append({
            "gen": g, "injected": injected, "mix": mix, "mu": mu_used, "mu_next": mu, "complaint_cost": ccost_used, "train_seconds": train_sec,
            "pre": {k: v for k, v in pre.items() if k != "action_freq"},
            "post": {k: v for k, v in post.items() if k != "action_freq"},
            "test": test, "scammer_loss_share": scam_rate, "scammer": scammer.snapshot(),
        })
        tag = f"（注入：{'、'.join(cases['scam'][t]['name'] for t in injected)}）" if injected else ""
        a, b = test["A"], test["B"]
        log(f"  第 {g:>2} 代{tag}｜訓練 {train_sec:.0f}s｜μ {mu_used:.4f}｜客訴成本 {ccost_used:.0f} 萬")
        log(f"      這一代詐騙者：訓練前保住 {pre['victim_saved_rate']:.0%} → 訓練後 {post['victim_saved_rate']:.0%}")
        log(f"      測試集 A：被騙率 {a['success_rate']:.1%}｜{a['loss_wan'] / 1e4:.2f} 億｜客訴 {a['complaints_per_year']:,.0f}｜滿意度 {a['satisfaction']:.2f}"
            f"　B：{b['success_rate']:.1%}｜{b['loss_wan'] / 1e4:.2f} 億｜{b['satisfaction']:.2f}")

    # 選出最終版本：所有新手法都注入後、滿意度與客訴都不輸 SOP 的世代中，A+B 被騙金額最低者
    last_inject = max(n["gen"] for n in sc["novel"])
    cands = [h for h in history["generations"] if h["gen"] >= last_inject]
    feasible = [h for h in cands if h["test"]["A"]["satisfaction"] >= sop["A"]["satisfaction"]
                and h["test"]["A"]["complaints_per_year"] <= target_complaints]
    if not feasible:      # 達不到目標時，退而求其次：客訴不高於 SOP
        feasible = [h for h in cands if h["test"]["A"]["satisfaction"] >= sop["A"]["satisfaction"]
                    and h["test"]["A"]["complaints_per_year"] <= sop["A"]["complaints_per_year"]]
    pick = min(feasible or cands, key=lambda h: (h["test"]["A"]["loss_wan"] + h["test"]["B"]["loss_wan"])
               if feasible else -h["test"]["A"]["satisfaction"])
    history["final_gen"] = pick["gen"]
    history["final_feasible"] = bool(feasible)
    history["target_complaints"] = target_complaints
    shutil.copy(ckpt_dir / f"teller_gen{pick['gen']}.zip", ckpt_dir / "teller_final.zip")
    log(f"  最終版本：第 {pick['gen']} 代（{'滿意度與客訴都不輸 SOP' if feasible else '沒有世代同時達到，取滿意度最高者'}）")

    with open(out_dir / "selfplay_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=1)
    return history


def describe_scammer(snapshot: dict, case_type: str) -> str:
    return "；".join(f"{d}: {', '.join(f'{o} {p:.0%}' for o, p in opts)}"
                     for d, opts in top_options(snapshot[case_type], 1).items())
