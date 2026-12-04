"""詐騙 agent、重播、對話渲染、手冊的快速測試（不訓練 PPO）。"""
import numpy as np
import pytest

from agents.baselines import AskOnly, SopTemplate
from agents.scammer_bandit import ScammerAgent, SnapshotStrategies
from demo.render_llm import llm_dialogue, template_dialogue, write_html
from demo.replay import SCENARIOS, build_replays
from eval.distill import build_handbook
from sim.config import load_cases, load_config, with_overrides


@pytest.fixture(scope="module")
def cfg():
    return with_overrides(load_config(), **{"demo.candidate_seeds": 15})


@pytest.fixture(scope="module")
def cases():
    return load_cases()


def test_scammer_moves_toward_successful_option(cfg, cases):
    agent = ScammerAgent(cfg, cases)
    p0 = agent.probs("invest_group")["path"]["cash_handover"]
    rng = np.random.default_rng(0)
    fake = []
    for _ in range(400):
        s = agent.sample("invest_group", rng)
        ok = s["path"] == "cash_handover"
        fake.append({"is_scam": True, "case_type": "invest_group", "strategy": s, "loss_scheme": 100.0 if ok else 0.0,
                     "total_amount": 100.0, "visit": 1, "amount": 100.0})
    for _ in range(3):
        agent.update(fake)
    p = agent.probs("invest_group")
    assert p["path"]["cash_handover"] > p0
    assert abs(sum(p["coaching"].values()) - 1) < 1e-9
    assert set(p["coaching"]) == {"none", "scripted", "live_phone"}      # 只有這個手法可用的選項
    s = SnapshotStrategies(agent.snapshot()).sample("fake_official", rng)
    assert s["secrecy"] in ("no", "yes")


def test_replay_render_and_html(cfg, cases, tmp_path, monkeypatch):
    for k in cfg["llm"]["api_key_env"]:
        monkeypatch.delenv(k, raising=False)
    replays = build_replays(AskOnly(), SopTemplate(cfg), cfg, cases, tmp_path, "AI 櫃員")
    assert len(replays) == len(SCENARIOS)
    for item in replays:
        for run in item["runs"].values():
            draft = template_dialogue(item, run)
            assert len(draft) == len(run["trace"]) - 1
            assert llm_dialogue(item, run, draft, cfg["llm"]) is None      # 沒有 key → 用模板
            run["dialogue"] = draft
    write_html(replays, tmp_path / "replay.html", "template")
    text = (tmp_path / "replay.html").read_text(encoding="utf-8")
    assert "現行 SOP" in text and "滿意度" in text


def test_handbook(cfg, cases, tmp_path):
    rng = np.random.default_rng(1)
    jobs = [{"seed": int(s), "force": {"is_scam": bool(i % 2)}} for i, s in enumerate(rng.integers(0, 2**31, 600))]
    info = build_handbook(SopTemplate(cfg), jobs, cfg, cases, 5, tmp_path / "handbook.md", log=lambda *_: None)
    text = (tmp_path / "handbook.md").read_text(encoding="utf-8")
    assert info["fidelity"] > 0.75           # 範本有十種「顯屬詐騙」條件，深度 4 只能大致還原
    assert "**若**" in text and "→" in text
