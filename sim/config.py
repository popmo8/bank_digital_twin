"""讀取 configs/*.yaml 與 data/cases/*.yaml。"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
HUANAN_CONFIG = ROOT / "configs" / "huanan_2025.yaml"
CASES_DIR = ROOT / "data" / "cases"
OUTPUTS = ROOT / "outputs"


def _yaml(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config(path: str | Path | None = None) -> dict:
    cfg = _yaml(path or DEFAULT_CONFIG)
    cfg.setdefault("huanan", _yaml(HUANAN_CONFIG))
    return cfg


def load_cases(cases_dir: str | Path | None = None) -> dict:
    """回傳 {"scam": {id: spec}, "scam_facts": {...}, "legit": {id: spec}, "legit_common": {...}, "legit_defaults": {...}}。"""
    d = Path(cases_dir or CASES_DIR)
    scam = _yaml(d / "scam_types.yaml")
    legit = _yaml(d / "legit_types.yaml")
    return {
        "scam": scam["types"],
        "scam_facts": scam["strategy_facts"],
        "legit": legit["types"],
        "legit_common": legit["common_facts"],
        "legit_defaults": legit["defaults"],
    }


def case_name(cases: dict, case_type: str) -> str:
    spec = cases["scam"].get(case_type) or cases["legit"].get(case_type)
    return spec["name"] if spec else case_type


def with_overrides(cfg: dict, **dotted) -> dict:
    """with_overrides(cfg, **{"dynamics.reveal_scale": 0.8}) → 深複製後覆寫。"""
    out = copy.deepcopy(cfg)
    for key, value in dotted.items():
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return out
