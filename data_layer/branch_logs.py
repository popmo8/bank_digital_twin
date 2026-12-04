"""模擬分行的「原始」臨櫃紀錄（監視器、麥克風、交易系統、櫃員端），含假的個資。

黑客松現場沒有真實資料，所以用一組「真實世界參數」（configs/default.yaml 的 data_layer.real_world）
跑模擬器產生紀錄。這組參數刻意和模擬器預設值不同，校準時要從紀錄裡把它們找回來。

原始紀錄只存在記憶體中：下一步立刻去識別化，原始內容不落地。
"""
from __future__ import annotations

import datetime as dt

import numpy as np

from agents.baselines import SopTemplate
from demo.render_llm import template_turn
from eval.metrics import run_jobs
from sim.config import with_overrides
from sim.entities import A, ACTIONS, TERMINAL_ACTIONS, TXN_ZH

SURNAMES = "陳林黃張李王吳劉蔡楊許鄭謝郭洪曾邱廖賴周"
GIVEN = "美玉秀麗淑惠志明家豪俊傑雅婷怡君建國文華金龍春桃"

# 櫃檯當下看得到的處理結果（不洩漏真相）
COUNTER_OUTCOME = {
    "intercepted": "通報",
    "stopped": "婉拒（客戶接受）",
    "partial_stopped": "分段辦理",
    "scam_elsewhere": "婉拒（客戶不接受，離開）",
    "scam_success": "完成交易",
    "scam_timeout": "完成交易",
    "victim_left": "客戶中途離開",
    "legit_ok": "完成交易",
    "legit_signed": "完成交易（簽名確認）",
    "legit_partial": "分段辦理",
    "legit_cooled": "婉拒（客戶接受）",
    "legit_reported": "通報",
    "legit_timeout": "完成交易",
    "legit_left": "客戶中途離開",
}


def real_world_config(cfg: dict) -> dict:
    """「真實世界」：監視器偵測誤差和模擬器預設值不同，校準時要從紀錄裡找回來。"""
    rw = cfg["data_layer"]["real_world"]
    return with_overrides(cfg, **{"signals.detection_error": rw["detection_error"]})


class HumanTellerPolicy:
    """紀錄中的櫃員：大致照金管會範本，偶爾自由發揮問別的題目。"""

    def __init__(self, cfg: dict, seed: int):
        self.sop = SopTemplate(cfg)
        self.deviate = cfg["data_layer"]["behavior"]["deviate_p"]
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray, masks: np.ndarray) -> np.ndarray:
        out = []
        for a, m in zip(self.sop(obs, masks), masks):
            free = [int(i) for i in np.flatnonzero(m) if i not in TERMINAL_ACTIONS]
            if (not m[a] or self.rng.random() < self.deviate) and free:
                a = self.rng.choice(free)
            out.append(int(a) if m[a] else A["RELEASE"])
        return np.array(out)


def simulate_sessions(cfg_world: dict, cases: dict, n: int, seed: int) -> list[dict]:
    """n 筆臨櫃紀錄。被害人比例刻意提高到 data_layer.scam_share（真實約千分之一，樣本會太少）。"""
    dl = cfg_world["data_layer"]
    rng = np.random.default_rng(seed)
    jobs = [{"seed": int(rng.integers(0, 2**31 - 1)), "force": {"is_scam": bool(rng.random() < dl["scam_share"])}}
            for _ in range(n)]
    mix = dl["real_world"]["scam_weights"]
    return run_jobs(HumanTellerPolicy(cfg_world, seed), jobs, cfg_world, cases, record=True, profile=True,
                    env_setup=lambda e: e.set_scam_mix(mix))


def _digits(rng, k: int) -> str:
    return "".join(str(d) for d in rng.integers(0, 10, size=k))


def to_raw(i: int, res: dict, cfg: dict, rng: np.random.Generator) -> dict:
    """把一局模擬結果包成「分行原始紀錄」的樣子（假個資）。"""
    dl = cfg["data_layer"]
    c = res["customer"]
    name = SURNAMES[rng.integers(len(SURNAMES))] + "".join(GIVEN[j] for j in rng.integers(len(GIVEN), size=2))
    national_id = "ABCDEFGHJKLMNPQRSTUVXYWZIO"[rng.integers(26)] + str(rng.integers(1, 3)) + _digits(rng, 8)
    phone = "09" + _digits(rng, 2) + "-" + _digits(rng, 3) + "-" + _digits(rng, 3)
    start = dt.datetime.fromisoformat(dl["start_date"])
    ts = start + dt.timedelta(days=int(rng.integers(0, dl["months"] * 30)), hours=int(rng.integers(9, 15)),
                              minutes=int(rng.integers(0, 60)))
    branch = int(rng.integers(1, dl["n_branches"] + 1))
    payee = None if c["txn"] == "cash" else "".join(_digits(rng, 3)) + "-" + _digits(rng, 11)

    lines = [f"客戶：您好，我是{name}，要辦{TXN_ZH[c['txn']]}，有事可以打我電話 {phone}。"]
    for step in res["trace"][1:]:
        t = template_turn(c, res["seed"], step)
        lines.append(f"櫃員：{t['teller']}")
        if t.get("narration"):
            lines.append(f"（{t['narration'].strip('（）')}）")
        if t.get("customer"):
            lines.append(f"客戶：{t['customer']}")
    actions = [ACTIONS[a] for a in res["actions"]]
    counter = COUNTER_OUTCOME[res["outcome"]]
    return {
        "session_key": f"BR{branch:02d}-{ts:%Y%m%d%H%M}-{i:05d}",
        "branch": f"BR{branch:02d}",
        "timestamp": ts.isoformat(),
        "customer": {"name": name, "national_id": national_id, "phone": phone, "age": c["age"],
                     "account_no": _digits(rng, 3) + "-" + _digits(rng, 11)},
        "transaction": {"type": TXN_ZH[c["txn"]], "amount_ntd": int(round(c["amount_wan"] * 10_000)),
                        "payee_account": payee, "new_payee": c["new_payee"], "dormant": c["dormant"],
                        "raishen_score": c["risk_score"]},
        "camera": {"signals": c["signals"], "duration_sec": int(res["seconds"] + rng.normal(0, 15))},
        "microphone": {"transcript": lines, "tone": "緊張" if c["signals"].get("anxious") else "平穩",
                       "long_pauses": int(rng.poisson(2.5 if c["signals"].get("anxious") else 0.8))},
        "teller": {"actions": actions,
                   "facts_revealed": [f for s in res["trace"] for f in s["new_facts"]],
                   "decision": actions[-1], "counter_outcome": counter},
        # 只用來產生「事後」的延遲標註；去識別化時會丟掉，也不會寫進任何檔案
        "_truth": {"is_scam": c["is_scam"], "case_type": c["case_type"], "outcome": res["outcome"]},
    }
