"""核心：情境庫。情境可以持續新增，來源有三種（＋一般客群隨機抽樣）：

1. 165 公開手法（data/scenario_library/cases_165.yaml，人工整理；另含分行常見誤擋情境）
2. 事後證實受騙的臨櫃案例（① 真實資料層：延遲標註回接後找出的「當時被放行」案例）
3. 詐騙 agent 演化出的新劇本（② AI 對抗訓練層：最後一代詐騙 agent 各手法最常用的劇本）

每個情境都能轉成 ScenarioGenerator.sample() 的參數，生成一位帶隱藏狀態的虛擬客戶。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from .config import OUTPUTS, ROOT, case_name
from .entities import strategy_label

LIB_DIR = ROOT / "data" / "scenario_library"
SOURCE_165 = "165 公開手法"
SOURCE_LEGIT = "分行常見誤擋情境"
SOURCE_CONFIRMED = "事後證實受騙的臨櫃案例"
SOURCE_EVOLVED = "詐騙 agent 演化出的新劇本"


def evolved_scenarios(history: dict, cases: dict) -> list[dict]:
    """最後一代詐騙 agent：每種手法各維度最常用的選項組成的劇本，和第 0 代比較。"""
    first, last = history["generations"][0]["scammer"], history["generations"][-1]["scammer"]
    out = []
    for t, dims in last.items():
        s = {d: max(p, key=p.get) for d, p in dims.items()}
        s0 = {d: max(p, key=p.get) for d, p in first[t].items()}
        share = float(np.prod([dims[d][s[d]] for d in dims]))
        out.append({
            "id": f"evolved-{t}",
            "source": SOURCE_EVOLVED,
            "title": f"{case_name(cases, t)}・{strategy_label(s)}",
            "description": f"第 {history['generations'][-1]['gen']} 代詐騙 agent 最常用的劇本（第 0 代是：{strategy_label(s0)}）。",
            "case_type": t,
            "strategy": s,
            "share": share,
        })
    return out


class ScenarioLibrary:
    def __init__(self, cases: dict, out_dir: Path | None = None):
        out_dir = Path(out_dir or OUTPUTS)
        self.cases = cases
        with open(LIB_DIR / "cases_165.yaml", encoding="utf-8") as f:
            self.items: list[dict] = list(yaml.safe_load(f))
        for name in ("confirmed_cases.json", "agent_evolved.json"):
            p = out_dir / "scenario_library" / name
            if p.exists():
                self.items += json.loads(p.read_text(encoding="utf-8"))
        self.by_id = {s["id"]: s for s in self.items}

    def by_source(self, source: str) -> list[dict]:
        return [s for s in self.items if s["source"].startswith(source)]

    def summary(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for s in self.items:
            key = s["source"].split("（")[0]
            out[key] = out.get(key, 0) + 1
        return out

    @staticmethod
    def to_force(scn: dict) -> dict:
        """情境 → ScenarioGenerator.sample() 的關鍵字參數。"""
        f = {"case_type": scn["case_type"], "scenario_id": scn["id"]}
        for k in ("strategy", "is_hard", "attrs"):
            if k in scn:
                f[k] = scn[k]
        return f
