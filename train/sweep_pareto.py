"""取捨曲線：從最終的 AI 櫃員出發，固定不同的 μ（滿意度的權重）、不對抗，各再訓練 sweep.steps 步，
在測試集 A 上算（正常客戶滿意度, 被騙金額）。"""
from __future__ import annotations

import time
from pathlib import Path

from agents.teller_ppo import as_policy, load_teller, make_vec_env
from eval.huanan_test import evaluate
from train.selfplay import scam_mix_for_gen


def run_sweep(cfg: dict, cases: dict, test: dict, out_dir: Path, log=print) -> list[dict]:
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mix, _ = scam_mix_for_gen(cfg, cases, cfg["train"]["generations"] + 1)
    points = []
    for mu in cfg["sweep"]["mus"]:
        venv = make_vec_env(cfg, cases, seed=cfg["seed"])
        venv.env_method("set_mu", mu)
        venv.env_method("set_scam_mix", mix)
        model = load_teller(ckpt_dir / "teller_final.zip")
        model.set_env(venv)
        t0 = time.time()
        model.learn(cfg["sweep"]["steps"])
        model.save(ckpt_dir / f"sweep_mu{mu:g}.zip")
        m = evaluate(as_policy(model), test, cfg, cases)
        points.append({"mu": mu, "loss_wan": m["loss_wan"], "success_rate": m["success_rate"],
                       "satisfaction": m["satisfaction"], "false_reports_per_year": m["false_reports_per_year"]})
        log(f"  μ = {mu:<6g}｜訓練 {time.time() - t0:.0f}s｜被騙率 {m['success_rate']:.1%}｜"
            f"{m['loss_wan'] / 1e4:.2f} 億｜滿意度 {m['satisfaction']:.2f}")
    return points
