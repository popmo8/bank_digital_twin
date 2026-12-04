"""核心模擬器：環境、action mask、滿意度規則、範本 baseline、華南測試集。"""
import numpy as np
import pytest

from agents.baselines import SopTemplate
from eval.huanan_test import build_test_set, run_split
from sim.config import load_cases, load_config
from sim.entities import A, ACTIONS, N_ACTIONS, Customer
from sim.env import OBS_DIM, CounterEnv, class_weight
from sim.satisfaction import Satisfaction


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def cases():
    return load_cases()


def _cust(**kw) -> Customer:
    d = dict(is_scam=False, case_type="tuition", segment="remit", age=45, female=False, amount=20.0, txn="remit",
             new_payee=True, dormant=False, risk_score=0.3, trust=0.8, purpose="tuition", total_amount=20.0)
    d.update(kw)
    return Customer(**d)


def test_random_rollouts_are_valid(cfg, cases):
    env = CounterEnv(cfg, cases)
    rng = np.random.default_rng(0)
    for s in range(300):
        obs, _ = env.reset(seed=s)
        assert obs.shape == (OBS_DIM,) and np.all((obs >= 0) & (obs <= 1))
        done = False
        while not done:
            m = env.action_masks()
            assert m.shape == (N_ACTIONS,) and m.any()
            obs, r, done, _, info = env.step(int(rng.choice(np.flatnonzero(m))))
        assert info["outcome"] and 0 <= info["sat"] <= 100
        assert info["loss_now"] >= 0 and info["loss_scheme"] <= info["total_amount"] + 1e-6


def test_masks_warmup_and_compliance(cfg, cases):
    env = CounterEnv(cfg, cases)
    env.reset(options={"customer": _cust()})
    m = env.action_masks()
    assert not m[A["REPORT"]] and not m[A["CALL_CONTACT"]] and not m[A["ASK_SECRECY"]]    # 先暖場
    assert not m[A["RELEASE"]]                     # 範本適用的匯款：沒問兩題不能放行
    assert m[A["CHECK_PAYEE"]]                     # 系統查詢不用先暖場
    env.step(A["ASK_KNOW_PAYEE"])
    env.step(A["ASK_PURPOSE"])
    m = env.action_masks()
    assert m[A["RELEASE"]] and m[A["CALL_CONTACT"]] and m[A["COOLING_OFF"]]
    assert not m[A["REPORT"]]                      # 沒有強烈詐騙證據：不能通報（範本「顯屬遭詐騙」）
    env.cust.facts_revealed.add("official_call")
    assert env.action_masks()[A["REPORT"]]
    env.reset(options={"customer": _cust(txn="cash", amount=2.0, segment="small_cash")})
    assert env.action_masks()[A["RELEASE"]]        # 3 萬以下：範本不適用，可以直接辦


def test_satisfaction_rules(cfg):
    sat = Satisfaction(cfg)
    s = cfg["satisfaction"]
    c = _cust()
    assert sat.on_action(c, A["ASK_KNOW_PAYEE"]) == {}               # 範本兩題內不扣
    assert sat.on_action(c, A["ASK_PURPOSE"]) == {}
    c.purpose_known = True
    c.action_counts[A["ASK_KNOW_PAYEE"]] = c.action_counts[A["ASK_PURPOSE"]] = 1
    p = sat.on_action(c, A["ASK_PURPOSE"])                           # 第 3 題、重複
    assert p["count"] == -s["question_penalty"][0] and p["repeat"] == -s["repeat"]
    p = sat.on_action(c, A["ASK_INVEST_GROUP"])                       # 說是學費卻問投資群組：無關＋暗示被騙
    assert p["irrelevant"] == -s["irrelevant"] and p["accusatory"] == -s["accusatory_mild"]
    assert p["count"] == -s["question_penalty"][1]
    c2 = _cust(txn="cash")
    assert sat.on_action(c2, A["ASK_KNOW_PAYEE"])["irrelevant"] == -s["irrelevant"]    # 領現金問受款人
    c3 = _cust()
    c3.explained = True
    assert sat.on_action(c3, A["ASK_SECRECY"])["accusatory"] == -s["accusatory"] * s["explained_factor"]
    c4 = _cust(privacy_sensitive=True)
    assert sat.on_action(c4, A["ASK_FUNDS"])["privacy"] == -s["privacy"]["ASK_FUNDS"] * 2
    c5 = _cust()
    p = sat.on_action(c5, A["REPORT"])                               # 通報：處置扣分＋20 分鐘
    assert p["outcome"] == -s["outcome"]["REPORT"] and p["time"] < 0
    assert c5.sat < 20


def test_sop_template_follows_the_form(cfg, cases):
    env = CounterEnv(cfg, cases)
    sop = SopTemplate(cfg)

    def run(c):
        obs, _ = env.reset(options={"customer": c})
        acts, done = [], False
        while not done:
            a = int(sop(obs[None], env.action_masks()[None])[0])
            acts.append(ACTIONS[a])
            obs, _, done, _, info = env.step(a)
        return acts

    assert run(_cust())[:2] == ["ASK_KNOW_PAYEE", "ASK_PURPOSE"]            # 匯款 ≥ 3 萬：兩題
    assert run(_cust(txn="cash", amount=80, age=50, segment="cash_big")) == ["RELEASE"]   # 非年長者提領：不適用
    assert run(_cust(txn="cash", amount=2, segment="small_cash")) == ["RELEASE"]
    elder = _cust(txn="cash", amount=80, age=75, segment="elder_cash", purpose="living")
    assert run(elder)[0] == "ASK_PURPOSE"                                    # 年長者大額提領：判斷異常 → 問目的


def test_test_set_totals(cfg, cases):
    a = build_test_set(cfg, cases, "A", legit_sample=3000, min_segment=200)
    total = sum(v["force"]["attrs"]["amount"] for v in a["victims"])
    assert abs(total - cfg["huanan"]["fraud"]["potential_total_wan"]) < 1e-6         # 正好 13.3 億
    b = build_test_set(cfg, cases, "B", legit_sample=3000, min_segment=200)
    total_b = sum(v["force"]["attrs"]["amount"] for v in b["victims"]) + sum(s["amount"] * s["visits"] for s in b["split"])
    assert abs(total_b / 133000 - 1) < 0.01
    w = a["legit_weight"]
    n = {s: sum(1 for j in a["legit"] if j["force"]["segment"] == s) for s in w}
    assert sum(w[s] * n[s] for s in w) == pytest.approx(sum(cfg["huanan"]["legit"]["segments"].values()))
    assert class_weight(cfg, cases) > 100


def test_split_withdrawal_loss_accumulates(cfg, cases):
    b = build_test_set(cfg, cases, "B", legit_sample=1000, min_segment=100)
    split = b["split"][:20]
    released = run_split(SopTemplate(cfg), split, cfg, cases)              # 每次都 < 3 萬：範本一律放行
    for st, s in zip(released, split):
        assert st["loss"] == pytest.approx(s["amount"] * s["visits"]) and st["visits_made"] == s["visits"]

    def cool_off(obs, masks):
        return np.array([A["COOLING_OFF"] if m[A["COOLING_OFF"]] else A["SMALL_TALK"] for m in masks])

    stopped = run_split(cool_off, split, cfg, cases)                        # 第 1 次就勸回：不會有第 2 次來訪
    assert all(st["visits_made"] == 1 for st in stopped)
