"""華南 2025 測試環境：測試集 A（2025 現況）與 B（加入三種創意手法的未來情境）。

- 被害人：依金額占比與各手法平均金額換算人數（約 1,400 位），抽樣後把金額等比縮放，總額正好是 13.3 億。
  詐騙者照「2025 現況」的劇本分布出手（configs 裡各手法的 strategy）。
- 正常客戶：四個客群分層抽樣，每位代表「一年筆數 ÷ 抽樣數」位真實客戶。
- 每個做法報三個主要數字：被成功詐騙率（件數）、被成功詐騙總金額、正常客戶平均滿意度。
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from sim.dynamics import BLOCKED_OUTCOMES
from sim.entities import ACTIONS
from sim.satisfaction import complaint_prob
from sim.scenario_gen import ScenarioGenerator, victim_counts_by_amount

from .metrics import run_jobs

SPLIT_CONTINUE = {"scam_success", "scam_timeout"}       # 拆單：這次被領走，之後還會再來
SPLIT_ALL_LOST = {"scam_elsewhere", "victim_left"}      # 改去別家：剩下的全部被領走


def build_test_set(cfg: dict, cases: dict, which: str = "A", *, seed: int | None = None,
                   legit_sample: int | None = None, min_segment: int = 2000, strategies=None) -> dict:
    """strategies：詐騙者的劇本來源（預設「2025 現況」；也可以傳入對抗訓練後的詐騙 agent）。"""
    h = cfg["huanan"]
    seed = cfg["eval"]["seed"] if seed is None else seed
    legit_sample = legit_sample or cfg["eval"]["legit_sample"]
    rng = np.random.default_rng(seed + (0 if which == "A" else 1))
    gen = ScenarioGenerator(cfg, cases)
    strategies = strategies or gen.prior
    total = h["fraud"]["potential_total_wan"]
    share = dict(h["fraud"]["amount_share"])
    if which == "B":
        novel = h["future_scenario"]["novel_amount_share"]
        keep = 1 - sum(novel.values())
        share = {t: s * keep for t, s in share.items()} | dict(novel)
    counts = victim_counts_by_amount(cases, share, total)

    def new_seed() -> int:
        return int(rng.integers(0, 2**31 - 1))

    # 拆單被害人：每次來訪一個 job
    split, split_sum = [], 0.0
    plain = {}
    for t, n in counts.items():
        n = max(1, int(round(n)))
        spec = cases["scam"][t]
        if "visit_amount_wan" in spec:
            target = share[t] * total
            base = []
            for _ in range(n):
                s = new_seed()
                strat = strategies.sample(t, rng)
                c = gen.sample(np.random.default_rng(s), case_type=t, strategy=strat, visit=1)
                base.append((s, strat, c.amount, c.total_amount))
            scale = target / sum(b[3] for b in base)
            for s, strat, amt, tot in base:
                n_vis = max(2, int(round(tot * scale / amt)))
                split.append({"type": t, "seed": s, "strategy": strat, "amount": amt, "visits": n_vis})
                split_sum += amt * n_vis
        else:
            plain[t] = n

    # 一般被害人：抽樣後把各手法金額縮放到「總額 × 占比」，再整體補足到正好 13.3 億
    plain_share = sum(share[t] for t in plain)
    victims = []
    for t, n in plain.items():
        target = (total - split_sum) * share[t] / plain_share
        tmp = []
        for _ in range(n):
            s = new_seed()
            strat = strategies.sample(t, rng)
            c = gen.sample(np.random.default_rng(s), case_type=t, strategy=strat)
            tmp.append((s, strat, c.amount))
        scale = target / sum(x[2] for x in tmp)
        for s, strat, amt in tmp:
            a = amt * scale
            victims.append({"seed": s, "force": {"case_type": t, "strategy": strat,
                                                 "attrs": {"amount": a, "total_amount": a}}})

    # 正常客戶：分層抽樣
    segs = h["legit"]["segments"]
    seg_total = sum(segs.values())
    legit, weight = [], {}
    for seg, cnt in segs.items():
        n = max(min_segment, int(round(legit_sample * cnt / seg_total)))
        weight[seg] = cnt / n
        legit += [{"seed": new_seed(), "force": {"is_scam": False, "segment": seg}} for _ in range(n)]

    return {"which": which, "victims": victims, "split": split, "legit": legit, "legit_weight": weight,
            "potential_wan": total, "share": share, "counts": {t: int(round(n)) for t, n in counts.items()}}


def run_split(policy, split: list[dict], cfg: dict, cases: dict, env_setup=None) -> list[dict]:
    """拆單被害人：一次一輪來訪，直到被攔下、改去別家，或錢被領完。"""
    state = [{"type": s["type"], "potential": s["amount"] * s["visits"], "loss": 0.0, "done": False,
              "visits_made": 0, "outcome": None, "actions": [], "strategy": s["strategy"]} for s in split]
    v = 1
    while True:
        active = [i for i, st in enumerate(state) if not st["done"]]
        if not active:
            break
        jobs = []
        for i in active:
            s = split[i]
            amt = s["amount"]
            jobs.append({"seed": s["seed"] + v, "force": {
                "case_type": s["type"], "strategy": s["strategy"], "visit": v,
                "attrs": {"amount": amt, "total_amount": amt * s["visits"], "prior_loss": amt * (v - 1)}}})
        res = run_jobs(policy, jobs, cfg, cases, env_setup=env_setup)
        for i, r in zip(active, res):
            st = state[i]
            st["visits_made"] = v
            st["outcome"] = r["outcome"]
            st["actions"] += r["actions"]
            if r["outcome"] in SPLIT_CONTINUE:
                st["loss"] += split[i]["amount"]
                st["done"] = v >= split[i]["visits"]
            elif r["outcome"] in SPLIT_ALL_LOST:
                st["loss"] = st["potential"]
                st["done"] = True
            else:
                st["done"] = True
        v += 1
    return state


def evaluate(policy, test: dict, cfg: dict, cases: dict, *, env_setup=None, raw: bool = False) -> dict:
    """在測試集上跑一個做法，回傳三個主要數字和細項（raw=True 時另附每位客戶的結果，給敏感度分析用）。"""
    res_v = run_jobs(policy, test["victims"], cfg, cases, env_setup=env_setup)
    res_l = run_jobs(policy, test["legit"], cfg, cases, env_setup=env_setup)
    split = run_split(policy, test["split"], cfg, cases, env_setup=env_setup) if test["split"] else []

    victims = [{"type": r["case_type"], "potential": r["total_amount"], "loss": r["loss_now"],
                "outcome": r["outcome"], "actions": r["actions"], "strategy": r["strategy"]} for r in res_v]
    victims += [{"type": s["type"], "potential": s["potential"], "loss": s["loss"], "outcome": s["outcome"],
                 "actions": s["actions"], "strategy": s["strategy"], "visits": s["visits_made"]} for s in split]
    out = summarize(victims, res_l, test, cfg)
    if raw:
        out["_raw"] = (victims, res_l)
    return out


def summarize(victims: list[dict], legit: list[dict], test: dict, cfg: dict) -> dict:
    potential = sum(v["potential"] for v in victims)
    loss = sum(v["loss"] for v in victims)
    scammed = [v["loss"] > 1e-9 for v in victims]
    w = test["legit_weight"]
    eligible = set(cfg["huanan"]["legit"]["eligible_segments"])
    comp = cfg["satisfaction"]["complaint_below"]

    def wavg(rs, key, f=lambda r, k: r[k]):
        ws = np.array([w[r["segment"]] for r in rs])
        return float(np.sum(ws * np.array([f(r, key) for r in rs])) / ws.sum()) if rs else 0.0

    def per_year(rs, pred):
        return float(sum(w[r["segment"]] for r in rs if pred(r)))

    by_type = {}
    for t in sorted({v["type"] for v in victims}):
        vs = [v for v in victims if v["type"] == t]
        by_type[t] = {"n": len(vs), "success_rate": float(np.mean([v["loss"] > 1e-9 for v in vs])),
                      "loss_wan": float(sum(v["loss"] for v in vs)), "potential_wan": float(sum(v["potential"] for v in vs))}
    by_segment = {}
    for seg in w:
        rs = [r for r in legit if r["segment"] == seg]
        if rs:
            by_segment[seg] = {"sat": float(np.mean([r["sat"] for r in rs])),
                               "seconds": float(np.mean([r["seconds"] for r in rs])),
                               "per_year": float(w[seg] * len(rs)),
                               "blocked_per_year": per_year(rs, lambda r: r["outcome"] in BLOCKED_OUTCOMES)}
    elig = [r for r in legit if r["segment"] in eligible]
    wsum = sum(w[r["segment"]] for r in legit)
    rules = sorted({k for r in legit for k in r["sat_parts"]})
    sat_parts = {k: float(sum(w[r["segment"]] * r["sat_parts"].get(k, 0.0) for r in legit) / wsum) for k in rules}
    use_v = Counter(a for v in victims for a in set(v["actions"]))
    use_l = {ACTIONS[a]: per_year(legit, lambda r, a=a: a in r["actions"]) / sum(w[r["segment"]] for r in legit)
             for a in range(len(ACTIONS))}
    return {
        "which": test["which"],
        # 三個主要數字
        "success_rate": float(np.mean(scammed)),
        "loss_wan": float(loss),
        "satisfaction": wavg(legit, "sat"),
        # 細項
        "n_victims": len(victims),
        "potential_wan": float(potential),
        "intercepted_cases": int(len(victims) - sum(scammed)),
        "saved_wan": float(potential - loss),
        "satisfaction_eligible": wavg(elig, "sat"),
        "avg_seconds": wavg(legit, "seconds"),
        "blocked_per_year": per_year(legit, lambda r: r["outcome"] in BLOCKED_OUTCOMES),
        "false_reports_per_year": per_year(legit, lambda r: r["outcome"] == "legit_reported"),
        "complaints_per_year": float(sum(w[r["segment"]] * r["complaint_p"] for r in legit)),
        "complaints_signed_per_year": float(sum(w[r["segment"]] * r["complaint_p"] for r in legit
                                                if r["outcome"] == "legit_signed")),
        "very_unhappy_per_year": per_year(legit, lambda r: r["sat"] < comp),
        "signed_per_year": per_year(legit, lambda r: r["outcome"] == "legit_signed"),
        "left_per_year": per_year(legit, lambda r: r["outcome"] == "legit_left"),
        "sat_parts": sat_parts,
        "by_type": by_type,
        "by_segment": by_segment,
        "victim_action_use": {ACTIONS[a]: n / len(victims) for a, n in use_v.items()},
        "legit_action_use": {k: v for k, v in use_l.items() if v > 0},
        "victim_outcomes": dict(Counter(v["outcome"] for v in victims)),
    }


def sensitivity(result: dict, test: dict, cfg: dict, eligible_per_year: float) -> dict:
    """範本適用客群（匯款、年長者提領）改成另一個年筆數時的三個數字（不重新訓練）。"""
    h = cfg["huanan"]["legit"]
    factor = eligible_per_year / h["eligible_per_year"]
    w = {s: v * (factor if s in h["eligible_segments"] else 1.0) for s, v in test["legit_weight"].items()}
    victims, legit = result["_raw"]
    m = summarize(victims, legit, test | {"legit_weight": w}, cfg)
    n_legit = sum(w[s] * sum(1 for r in legit if r["segment"] == s) for s in w)
    return {"eligible_per_year": eligible_per_year, "legit_per_year": n_legit,
            "victim_to_legit": f"1:{n_legit / len(victims):,.0f}",
            **{k: m[k] for k in ("success_rate", "loss_wan", "satisfaction", "satisfaction_eligible",
                                 "false_reports_per_year", "complaints_per_year")}}


def complaint_sensitivity(result: dict, test: dict, cfg: dict, signed_p: float) -> float:
    """「簽名切結」的客訴率改成 signed_p 時，一年的客訴人數（不重新訓練）。"""
    _, legit = result["_raw"]
    w = test["legit_weight"]
    return float(sum(w[r["segment"]] * complaint_prob(cfg, r["outcome"], r["sat"], signed_p) for r in legit))


def calibrate_reveal_scale(cfg: dict, cases: dict, test: dict, policy, *, target: float | None = None,
                           lo: float = 0.2, hi: float = 4.0, iters: int = 9, log=print) -> tuple[float, float]:
    """二分搜尋 dynamics.reveal_scale，讓現行 SOP 在測試集 A 的攔下件數比例 ≈ 華南 2025（約 26%）。"""
    target = target if target is not None else cfg["huanan"]["fraud"]["observed_intercept_rate"]

    def rate(scale: float) -> float:
        cfg["dynamics"]["reveal_scale"] = scale
        res = run_jobs(policy, test["victims"], cfg, cases)
        return float(np.mean([r["loss_now"] <= 1e-9 for r in res]))

    r_hi = rate(hi)
    if r_hi < target:
        log(f"    reveal_scale 上限 {hi} 也只有 {r_hi:.1%}，採用上限")
        return hi, r_hi
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        r = rate(mid)
        if r < target:
            lo = mid
        else:
            hi = mid
    scale = math.sqrt(lo * hi)
    r = rate(scale)
    return scale, r
