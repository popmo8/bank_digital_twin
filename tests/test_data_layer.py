"""① 真實資料層與情境庫：去識別化、延遲標註、校準、情境轉客戶。"""
import json

import numpy as np
import pytest

from data_layer.branch_logs import real_world_config, simulate_sessions, to_raw
from data_layer.calibrate import build_labeled, observed_stats
from data_layer.deidentify import deidentify
from data_layer.labels import SCAM, join_labels
from sim.config import load_cases, load_config
from sim.env import CounterEnv
from sim.scenario_library import ScenarioLibrary


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def cases():
    return load_cases()


@pytest.fixture(scope="module")
def results(cfg, cases):
    return simulate_sessions(real_world_config(cfg), cases, 300, seed=1)


def test_deidentified_record_has_no_pii(cfg, results):
    rng = np.random.default_rng(0)
    raw = to_raw(0, results[0], cfg, rng)
    d = deidentify(raw, "salt")
    text = json.dumps(d, ensure_ascii=False)
    for secret in (raw["customer"]["name"], raw["customer"]["national_id"], raw["customer"]["phone"],
                   raw["customer"]["account_no"]):
        assert secret not in text
    assert "_truth" not in d and "age" not in d
    assert d["customer_key"] == deidentify(raw, "salt")["customer_key"]      # 同一人可以串接


def test_delayed_labels_grow_over_time(cfg, cases, results):
    labeled, events, raws = build_labeled(results, real_world_config(cfg), cases, seed=2)
    sessions = [{k: v for k, v in s.items() if not k.startswith("label")} for s in labeled]
    day0 = sum(s["label"] == SCAM for s in join_labels(sessions, events, 0))
    day90 = sum(s["label"] == SCAM for s in join_labels(sessions, events, 90))
    n_true = sum(r["_truth"]["is_scam"] for r in raws)
    assert 0 < day0 <= day90 <= n_true
    assert not any(s["label"] == SCAM for s, r in zip(labeled, raws) if not r["_truth"]["is_scam"])
    stats = observed_stats(labeled, cases)
    assert abs(sum(stats["type_mix"].values()) - 1) < 1e-6


def test_every_library_scenario_generates_matching_customer(cfg, cases):
    lib = ScenarioLibrary(cases)
    env = CounterEnv(cfg, cases)
    for scn in lib.items:
        env.reset(seed=3, options={"force": lib.to_force(scn)})
        c = env.cust
        assert c.case_type == scn["case_type"] and c.scenario_id == scn["id"]
        if "strategy" in scn:
            assert c.strategy == scn["strategy"]
        if "amount" in scn.get("attrs", {}):
            assert c.amount == scn["attrs"]["amount"] and c.total_amount == c.amount
        for k, v in scn.get("attrs", {}).get("signals", {}).items():
            assert c.signals[k] == v
