"""一鍵執行整個流程：

① 真實資料層（分行紀錄 → 去識別化 → 延遲標註 → 校準監視器偵測誤差）
→ 華南 2025 測試環境（校準：現行 SOP 要重現華南攔下約 26%）→ 現行 SOP baseline
→ ② 對抗訓練 10 代（第 3、5、7 代注入創意手法）→ 最終評估（測試集 A、B，三個主要數字）
→ 敏感度分析 → 取捨曲線 → 離線驗證 → 策略轉換分析 → 對局重播 → 經驗手冊 → 圖表與報告。

    python run_demo.py              # 完整流程（MacBook Air CPU 約 8–10 分鐘）
    python run_demo.py --quick      # 煙霧測試：訓練步數與樣本縮小
    python run_demo.py --no-llm     # 不呼叫 LLM，對話一律用模板
    python run_demo.py --reuse      # 沿用 outputs/ 已訓練好的模型，只重跑評估、出圖、重播、手冊
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from agents.baselines import BASELINE_ZH, make_baselines
from agents.scammer_bandit import SnapshotStrategies
from agents.teller_ppo import as_policy, load_teller
from data_layer.offline_eval import offline_validation
from data_layer.pipeline import build_data_layer, load_calibrated_config, load_labeled_sessions
from demo.render_llm import llm_available, render_all, write_html
from demo.replay import build_replays
from eval import plots
from eval.distill import build_handbook
from eval.huanan_test import build_test_set, calibrate_reveal_scale, complaint_sensitivity, evaluate, sensitivity
from eval.patterns import analyze_patterns
from eval.report import write_report
from sim.config import OUTPUTS, load_cases, load_config, with_overrides
from sim.satisfaction import RULE_ZH
from sim.scenario_library import ScenarioLibrary, evolved_scenarios
from train.selfplay import run_selfplay, scam_mix_for_gen
from train.sweep_pareto import run_sweep

DROP = ("_raw",)


def _clean(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in DROP}


def _line(name: str, m: dict) -> str:
    return (f"  {name:<14}｜被成功詐騙率 {m['success_rate']:6.1%}｜被騙 {m['loss_wan'] / 1e4:5.2f} 億"
            f"｜客訴 {m['complaints_per_year']:>7,.0f}／年｜滿意度 {m['satisfaction']:6.2f}"
            f"｜通報正常客戶 {m['false_reports_per_year']:>7,.0f}／年")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="設定檔路徑（預設 configs/default.yaml）")
    ap.add_argument("--out", default=str(OUTPUTS), help="輸出資料夾")
    ap.add_argument("--quick", action="store_true", help="訓練步數與樣本縮小，用來快速檢查流程")
    ap.add_argument("--skip-sweep", action="store_true", help="跳過取捨曲線")
    ap.add_argument("--no-llm", action="store_true", help="對話一律用模板")
    ap.add_argument("--reuse", action="store_true", help="沿用已訓練的 checkpoint，跳過對抗訓練和取捨曲線")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.quick:
        cfg = with_overrides(cfg, **{
            "train.steps_per_gen": cfg["train"]["steps_per_gen"] // 10,
            "sweep.steps": cfg["sweep"]["steps"] // 10,
            "sweep.mus": cfg["sweep"]["mus"][:2],
            "eval.legit_sample": 6000,
            "eval.gen_legit_sample": 1800,
            "scammer.victims_per_type": 100,
            "demo.candidate_seeds": 40,
            "data_layer.n_sessions": 1500,
            "data_layer.sim_sessions_per_grid_point": 600,
        })
    cases = load_cases()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(cfg["seed"])
    plots.setup_style()
    timing: dict[str, float] = {}
    metrics: dict = {"config": {"seed": cfg["seed"], "generations": cfg["train"]["generations"],
                                "steps_per_gen": cfg["train"]["steps_per_gen"], "quick": args.quick}}
    t_all = time.time()
    n_steps = 10

    def step(k: int, name: str) -> float:
        print(f"\n▶ {k}/{n_steps} {name}", flush=True)
        return time.time()

    # 1. ① 真實資料層 -----------------------------------------------------------
    if args.reuse and (out / "data_layer" / "calibration.json").exists():
        print(f"\n▶ 1/{n_steps} ① 真實資料層：沿用已存的去識別化紀錄與校準結果")
        cfg = load_calibrated_config(cfg, out)
        labeled = load_labeled_sessions(cfg, out)
        dl_summary = json.loads((out / "metrics.json").read_text(encoding="utf-8")).get("data_layer", {})
    else:
        t = step(1, "① 真實資料層：分行紀錄 → 本地去識別化 → 延遲標註回接 → 校準監視器偵測誤差")
        dl = build_data_layer(cfg, cases, out, log=print)
        cfg, labeled = dl["cfg_calibrated"], dl["labeled"]
        plots.data_layer(dl["coverage"], dl["rows"], out / "data_layer.png")
        dl_summary = {k: dl[k] for k in ("n_sessions", "n_true_scams", "n_labeled_scams", "n_confirmed_cases")} | {
            "detection_error": dl["report"]["detection_error"], "comparison": dl["rows"],
            "coverage_day0": dl["coverage"]["known_share"][0], "coverage_day30": dl["coverage"]["known_share"][30],
            "coverage_day90": dl["coverage"]["known_share"][-1]}
        timing["真實資料層"] = time.time() - t
    metrics["data_layer"] = dl_summary

    # 2. 華南 2025 測試環境與校準 -------------------------------------------------
    t = step(2, "華南 2025 測試環境：建立測試集 A／B，校準到「現行 SOP 攔下約 26%」")
    test_a = build_test_set(cfg, cases, "A")
    test_b = build_test_set(cfg, cases, "B")
    h = cfg["huanan"]
    print(f"  測試集 A：被害人 {len(test_a['victims'])} 位、潛在詐騙總額 {test_a['potential_wan'] / 1e4:.1f} 億；"
          f"正常客戶抽樣 {len(test_a['legit']):,} 位，代表一年 {sum(h['legit']['segments'].values()):,} 筆")
    print(f"  測試集 B：同樣 13.3 億，其中 30% 換成三種創意手法（拆單被害人 {len(test_b['split'])} 位，多次來訪）")
    sop = make_baselines(cfg)["SOP"]
    if args.reuse and (out / "huanan_calibration.json").exists():
        cal = json.loads((out / "huanan_calibration.json").read_text(encoding="utf-8"))
        cfg["dynamics"]["reveal_scale"] = cal["reveal_scale"]
    else:
        scale, rate = calibrate_reveal_scale(cfg, cases, test_a, sop)
        cfg["dynamics"]["reveal_scale"] = scale
        cal = {"reveal_scale": scale, "sop_intercept_rate": rate, "target": h["fraud"]["observed_intercept_rate"]}
        (out / "huanan_calibration.json").write_text(json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  客戶回答露出破綻的倍率 → {cal['reveal_scale']:.2f}"
          f"（SOP 攔下 {cal['sop_intercept_rate']:.1%}，華南推估 {cal['target']:.1%}）")
    metrics["huanan_calibration"] = cal
    timing["華南校準"] = time.time() - t

    # 3. Baselines ---------------------------------------------------------------
    t = step(3, "Baselines：在測試集 A、B 上跑現行做法")
    base = {}
    for name, pol in make_baselines(cfg).items():
        base[name] = {w: evaluate(pol, tst, cfg, cases, raw=(name == "SOP")) for w, tst in (("A", test_a), ("B", test_b))}
        print(_line(BASELINE_ZH[name][:12], base[name]["A"]))
    a = base["SOP"]["A"]
    print(f"  → 現行 SOP 在測試集 A 攔下 {a['intercepted_cases']} 件、{a['saved_wan'] / 1e4:.2f} 億"
          f"（華南 2025 實際：{h['fraud']['observed_intercepted_cases']} 件、{h['fraud']['observed_intercepted_wan'] / 1e4:.2f} 億）")
    timing["Baselines"] = time.time() - t

    # 4. ② 對抗訓練 ---------------------------------------------------------------
    hist_path = out / "selfplay_history.json"
    if args.reuse and hist_path.exists():
        print(f"\n▶ 4/{n_steps} ② 對抗訓練：沿用 outputs/checkpoints 與 selfplay_history.json")
        history = json.loads(hist_path.read_text(encoding="utf-8"))
    else:
        t = step(4, f"② 對抗訓練：{cfg['train']['generations']} 代（每代櫃員 {cfg['train']['steps_per_gen']:,} 步）")
        history = run_selfplay(cfg, cases, out)
        timing["對抗訓練"] = time.time() - t
    g_final = history["final_gen"]
    ai_label = f"AI 櫃員（第 {g_final} 代）"
    evolved = evolved_scenarios(history, cases)
    (out / "scenario_library").mkdir(exist_ok=True)
    (out / "scenario_library" / "agent_evolved.json").write_text(json.dumps(evolved, ensure_ascii=False, indent=1),
                                                                 encoding="utf-8")
    metrics["scenario_library"] = ScenarioLibrary(cases, out).summary()

    # 5. 最終評估 ---------------------------------------------------------------
    t = step(5, "最終評估：三個主要數字（測試集 A、B）")
    model = load_teller(out / "checkpoints" / "teller_final.zip")
    ai = as_policy(model)
    final = {w: evaluate(ai, tst, cfg, cases, raw=True) for w, tst in (("A", test_a), ("B", test_b))}
    for w in "AB":
        print(f"  測試集 {w}")
        print(_line("現行 SOP", base["SOP"][w]))
        print(_line(ai_label, final[w]))
    # 次要：面對對抗訓練後的詐騙者（劇本換成最後一代詐騙 agent 的分布）
    adv = SnapshotStrategies(history["generations"][-1]["scammer"])
    test_adv = build_test_set(cfg, cases, "B", strategies=adv, legit_sample=cfg["eval"]["gen_legit_sample"],
                              min_segment=cfg["eval"]["gen_legit_sample"] // 6)
    vs_adv = {"SOP": evaluate(sop, test_adv, cfg, cases), "AI": evaluate(ai, test_adv, cfg, cases)}
    print(f"  面對最後一代詐騙者（測試集 B 的手法比例）：SOP 被騙 {vs_adv['SOP']['loss_wan'] / 1e4:.2f} 億、"
          f"AI {vs_adv['AI']['loss_wan'] / 1e4:.2f} 億")
    sens = {}
    for n in h["legit"]["sensitivity"]:
        sens[str(n)] = {"SOP": sensitivity(base["SOP"]["A"], test_a, cfg, n), "AI": sensitivity(final["A"], test_a, cfg, n)}
        s0, s1 = sens[str(n)]["SOP"], sens[str(n)]["AI"]
        print(f"  敏感度：範本適用 {n:,} 筆／年（被害人：正常客戶 {s0['victim_to_legit']}）→ "
              f"滿意度 SOP {s0['satisfaction']:.2f}、AI {s1['satisfaction']:.2f}")
    comp_sens = {}
    for p_sign in cfg["satisfaction"]["complaint"]["sensitivity_signed"]:
        comp_sens[str(p_sign)] = {"SOP": complaint_sensitivity(base["SOP"]["A"], test_a, cfg, p_sign),
                                  "AI": complaint_sensitivity(final["A"], test_a, cfg, p_sign)}
        print(f"  敏感度：簽名切結的客訴率 {p_sign:.0%} → 客訴 SOP {comp_sens[str(p_sign)]['SOP']:,.0f}、"
              f"AI {comp_sens[str(p_sign)]['AI']:,.0f}／年")
    metrics["complaint_sensitivity"] = comp_sens
    metrics["baselines"] = {k: {w: _clean(m) for w, m in v.items()} for k, v in base.items()}
    metrics["final"] = {"gen": g_final, "feasible": history["final_feasible"], **{w: _clean(m) for w, m in final.items()}}
    metrics["vs_adapted_scammer"] = vs_adv
    metrics["sensitivity"] = sens
    plots.results({w: base["SOP"][w] for w in "AB"}, final, out / "results.png", ai_label)
    plots.satisfaction_breakdown(base["SOP"]["A"], final["A"], out / "satisfaction.png", RULE_ZH)
    plots.generations(history, cases, out / "generations.png")
    plots.scammer_evolution(history, cases, ["invest_group", "crypto_invest", "fake_official"], out / "scammer_evolution.png")
    plots.novel_types(history, cases, base["SOP"]["B"], out / "novel_types.png")
    plots.teller_actions(history, out / "teller_actions.png")
    timing["最終評估"] = time.time() - t

    # 6. 取捨曲線 ---------------------------------------------------------------
    sweep_path = out / "tradeoff.json"
    if args.skip_sweep:
        points = []
    elif args.reuse and sweep_path.exists():
        points = json.loads(sweep_path.read_text(encoding="utf-8"))
    else:
        t = step(6, "取捨曲線：從最終 AI 櫃員出發，固定不同 μ 再訓練")
        small_a = build_test_set(cfg, cases, "A", legit_sample=cfg["eval"]["gen_legit_sample"],
                                 min_segment=cfg["eval"]["gen_legit_sample"] // 6)
        points = run_sweep(cfg, cases, small_a, out)
        sweep_path.write_text(json.dumps(points, ensure_ascii=False, indent=1), encoding="utf-8")
        timing["取捨曲線"] = time.time() - t
    if points:
        plots.tradeoff(points, base["SOP"]["A"], final["A"], out / "tradeoff.png")
    metrics["tradeoff"] = points

    # 7. 離線驗證 ---------------------------------------------------------------
    t = step(7, "離線驗證：在去識別化＋延遲標註的紀錄上檢查 AI 的風險判斷")
    ov = offline_validation(model, labeled, cfg, cases)
    plots.offline_validation(ov, out / "offline_validation.png")
    print(f"  AUC：AI 櫃員 {ov['auc_ai']:.2f}｜雷神風險分數 {ov['auc_raishen']:.2f}"
          f"（{ov['n']} 筆紀錄，標註為詐騙 {ov['n_labeled_scam']} 筆）")
    metrics["offline_validation"] = {k: v for k, v in ov.items() if k != "roc"}
    timing["離線驗證"] = time.time() - t

    # 8. 策略轉換 ---------------------------------------------------------------
    t = step(8, "策略轉換：各代櫃員的做法、各劇本在各代櫃員面前的得手率")
    pat = analyze_patterns(cfg, cases, out, history, n_per_type=40 if args.quick else 200)
    for gp in pat["generations"]:
        sc = gp["script_loss_share_vs_this_teller"]
        print(f"  第 {gp['gen']:>2} 代｜被騙走比例 {sc['overall']:.0%}｜"
              f"指導方式：{'、'.join(f'{k} {v:.0%}' for k, v in sc['coaching'].items())}")
    timing["策略轉換"] = time.time() - t

    # 9. 重播與渲染 ---------------------------------------------------------------
    t = step(9, "對局重播：同一位客戶，現行 SOP vs AI 櫃員")
    replays = build_replays(sop, ai, cfg, cases, out, ai_label)
    for r in replays:
        print(f"  {r['title']}｜SOP：{r['runs']['sop']['outcome_zh']}｜AI：{r['runs']['ai']['outcome_zh']}")
    use_llm = not args.no_llm and llm_available(cfg["llm"])
    mode = render_all(replays, cfg["llm"], use_llm=use_llm)
    write_html(replays, out / "replay.html", mode)
    timing["重播"] = time.time() - t

    # 10. 經驗手冊 ---------------------------------------------------------------
    t = step(10, "經驗手冊：決策樹蒸餾")
    rng = np.random.default_rng(cfg["seed"] + 5)
    mix, _ = scam_mix_for_gen(cfg, cases, cfg["train"]["generations"] + 1)
    n_hb = 600 if args.quick else 3000
    types = list(mix)
    jobs = [{"seed": int(rng.integers(0, 2**31 - 1)),
             "force": {"case_type": types[rng.choice(len(types), p=np.array(list(mix.values())) / sum(mix.values()))]}}
            for _ in range(n_hb)]
    jobs += [{"seed": int(rng.integers(0, 2**31 - 1)), "force": {"is_scam": False}} for _ in range(n_hb)]
    hb = build_handbook(ai, jobs, cfg, cases, g_final, out / "handbook.md")
    metrics["handbook"] = hb
    timing["經驗手冊"] = time.time() - t

    timing["總計"] = time.time() - t_all
    metrics["timing_seconds"] = {k: round(v, 1) for k, v in timing.items()}
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(metrics, history, cfg, cases, out / "report.md")
    print(f"\n完成，總時間 {timing['總計'] / 60:.1f} 分鐘。主要輸出：outputs/report.md、results.png、generations.png、"
          "scammer_evolution.png、novel_types.png、teller_actions.png、satisfaction.png、tradeoff.png、replay.html、handbook.md")


if __name__ == "__main__":
    main()
