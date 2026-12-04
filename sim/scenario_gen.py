"""依手法與客群設定隨機生成客戶（被害人和正常客戶）。"""
from __future__ import annotations

import math

import numpy as np

from .entities import (
    COVER_FIT, COVER_PURPOSE, SIGNAL_IDS, STRATEGY_DIMS, Customer, is_cash_path,
)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


def _lognormal(rng, mean: float, sigma: float) -> float:
    return float(rng.lognormal(math.log(mean) - sigma ** 2 / 2, sigma))


def _tri(rng, lo_mode_hi) -> int:
    lo, mode, hi = lo_mode_hi
    return int(round(rng.triangular(lo, mode, hi)))


def _choice(rng, weights: dict) -> str:
    keys = list(weights)
    w = np.array([weights[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=w / w.sum())]


def prior_strategy_probs(spec: dict) -> dict[str, dict[str, float]]:
    """手法在「2025 現況」下各維度的分布（正規化）。"""
    out = {}
    for dim in STRATEGY_DIMS:
        w = spec["strategy"][dim]
        bad = [k for k in w if k not in STRATEGY_DIMS[dim]]
        assert not bad, f"{dim} 的選項 {bad} 不存在（YAML 的 yes/no 要加引號）"
        s = sum(w.values())
        out[dim] = {k: v / s for k, v in w.items()}
    return out


_PRIOR_CACHE: dict[int, dict] = {}


class PriorStrategies:
    """詐騙者照「2025 現況」的劇本分布出手（測試集與 baseline 校準用）。"""

    def __init__(self, cases: dict):
        key = id(cases["scam"])
        if key not in _PRIOR_CACHE:
            _PRIOR_CACHE[key] = {t: prior_strategy_probs(s) for t, s in cases["scam"].items()}
        self.probs = _PRIOR_CACHE[key]

    def sample(self, case_type: str, rng) -> dict:
        return {dim: _choice(rng, p) for dim, p in self.probs[case_type].items()}


def victim_counts_by_amount(cases: dict, amount_share: dict, total_wan: float) -> dict[str, float]:
    """依金額占比和平均金額換算各手法的被害人數。"""
    return {t: total_wan * s / cases["scam"][t]["amount_mean_wan"] for t, s in amount_share.items() if s > 0}


class ScenarioGenerator:
    def __init__(self, cfg: dict, cases: dict):
        self.cfg = cfg
        self.cases = cases
        self.prior = PriorStrategies(cases)
        self.strategies = self.prior               # 對抗訓練時換成詐騙 agent
        self.scam_mix: dict[str, float] = self.default_scam_mix()
        segs = cfg["huanan"]["legit"]["segments"]
        self.segment_mix = {k: float(v) for k, v in segs.items()}

    def default_scam_mix(self, novel: dict | None = None) -> dict[str, float]:
        """訓練時各手法出現的比例：依華南 2025 的被害人數。novel = {手法: 占比}。"""
        h = self.cfg["huanan"]["fraud"]
        counts = victim_counts_by_amount(self.cases, h["amount_share"], 1.0)
        tot = sum(counts.values())
        mix = {t: c / tot for t, c in counts.items()}
        if novel:
            keep = 1.0 - sum(novel.values())
            mix = {t: p * keep for t, p in mix.items()}
            mix.update(novel)
        return mix

    # ------------------------------------------------------------------
    def sample(
        self,
        rng: np.random.Generator,
        *,
        is_scam: bool | None = None,
        case_type: str | None = None,
        strategy: dict | None = None,
        segment: str | None = None,
        is_hard: bool | None = None,
        visit: int | None = None,
        attrs: dict | None = None,
        scenario_id: str | None = None,
    ) -> Customer:
        """抽一位客戶。關鍵字參數可以固定某些隱藏屬性（測試集、情境庫、重播用）。
        attrs 可以直接覆寫客戶屬性（年齡、金額、環境訊號等）。"""
        pop = self.cfg["population"]
        if case_type is not None:
            is_scam = case_type in self.cases["scam"]
        if is_scam is None:
            is_scam = bool(rng.random() < pop["train_scam_share"])
        if is_scam:
            case_type = case_type or _choice(rng, self.scam_mix)
            c = self._victim(rng, case_type, strategy, visit)
        else:
            if case_type is None:
                segment = segment or _choice(rng, self.segment_mix)
                types = {t: s["weight"] for t, s in self.cases["legit"].items() if s["segment"] == segment}
                case_type = _choice(rng, types)
            if is_hard is None:
                is_hard = bool(rng.random() < pop["hard_legit_ratio"])
            c = self._legit(rng, case_type, is_hard)
        for k, v in (attrs or {}).items():
            if k == "signals":
                c.signals.update(v)
            else:
                setattr(c, k, v)
        split = c.is_scam and "visit_amount_wan" in self.cases["scam"][c.case_type]
        if attrs and "amount" in attrs and "total_amount" not in attrs and not split:
            c.total_amount = c.amount
        c.segment = self.segment_of(c)
        if not attrs or "signals" not in attrs:
            c.signals = self._signals(rng, c)
        c.scenario_id = scenario_id
        return c

    @staticmethod
    def segment_of(c: Customer) -> str:
        if c.txn == "remit":
            return "remit"
        if c.amount < 3:
            return "small_cash"
        return "elder_cash" if c.age >= 65 else "cash_big"

    # ------------------------------------------------------------------
    def _signals(self, rng, c: Customer) -> dict[str, bool]:
        """監視器／麥克風偵測到的環境訊號（真實狀態 + 偵測誤差）。"""
        sc = self.cfg["signals"]
        if c.is_scam:
            s = c.strategy
            true_p = {
                "on_phone": sc["on_phone"]["coaching"][s["coaching"]],
                "anxious": sc["anxious"]["insider" if c.insider_distrust
                                        else "victim_urgent" if "urgency" in c.facts_hidden else "victim"],
                "looking_outside": sc["looking_outside"]["victim_cash" if s["path"] == "cash_handover" else "victim"],
                "accompanied": 1.0 if c.accompanied else 0.0,
            }
        else:
            true_p = {
                "on_phone": sc["on_phone"]["legit_hard" if c.is_hard else "legit"],
                "anxious": sc["anxious"]["legit_hard" if c.is_hard else "legit"],
                "looking_outside": sc["looking_outside"]["legit"],
                "accompanied": 1.0 if c.accompanied else 0.0,
            }
        err = sc["detection_error"]
        return {k: bool((rng.random() < true_p[k]) != (rng.random() < err)) for k in SIGNAL_IDS}

    # ------------------------------------------------------------------
    def _victim(self, rng, case_type: str, strategy: dict | None, visit: int | None) -> Customer:
        spec = self.cases["scam"][case_type]
        sf = self.cases["scam_facts"]
        s = dict(strategy) if strategy else self.strategies.sample(case_type, rng)
        age = _tri(rng, spec["age"])
        total = min(3000.0, max(1.0, _lognormal(rng, spec["amount_mean_wan"], spec["amount_sigma"])))
        amount, prior_loss, v = total, 0.0, 1
        if "visit_amount_wan" in spec:                       # 拆單：每次只領一小筆
            amount = float(rng.uniform(*spec["visit_amount_wan"]))
            n_visits = max(2, math.ceil(total / amount))
            total = amount * n_visits
            v = visit if visit is not None else int(rng.integers(1, n_visits + 1))
            prior_loss = amount * (v - 1)
        cash = is_cash_path(s["path"])
        dormant = bool(rng.random() < spec["dormant"])

        facts: set[str] = set()
        for fid, f in spec["facts"].items():
            if rng.random() < f["p"]:
                facts.add(fid)

        def when(fid: str, key: str, opt: str) -> bool:
            p = sf[fid].get("when", {}).get(key, {}).get(opt, 0.0)
            return rng.random() < p

        for fid in ("payee_unknown", "payee_flagged", "crypto_dealer", "history_anomaly", "handover_stranger"):
            if when(fid, "path", s["path"]):
                facts.add(fid)
        if dormant and rng.random() < sf["history_anomaly"]["when"]["dormant"]:
            facts.add("history_anomaly")
        if s["cover"] == "none" and when("purpose_vague", "cover_none_coaching", s["coaching"]):
            facts.add("purpose_vague")
        if s["cover"] != "none":
            if s["path"] not in COVER_FIT[s["cover"]]:
                facts.add("cover_mismatch")
            facts.add("proof_ok" if s["fake_docs"] == "yes" else "no_proof")
        for fid, dim in (("secrecy", "secrecy"), ("coached_chat", "coaching"), ("companion_unknown", "accomplice"),
                         ("urgency", "coaching")):
            if when(fid, dim, s[dim]):
                facts.add(fid)
        if v >= 2 and rng.random() < 0.9:
            facts.add("recent_splits")
        if "payee_unknown" in facts and rng.random() < spec.get("claims_knows_payee", 0.0):
            facts.discard("payee_unknown")
            facts.add("knows_payee")                          # 被害人以為認識（其實是對方指定的帳戶）

        trust = rng.uniform(*spec["trust0"]) - (0.1 if s["secrecy"] == "yes" else 0.0)
        return Customer(
            is_scam=True,
            case_type=case_type,
            segment="",
            age=age,
            female=bool(rng.random() < spec["female"]),
            amount=amount,
            txn="cash" if cash else "remit",
            new_payee=(not cash) and bool(rng.random() < 0.9),
            dormant=dormant,
            risk_score=_clip01(rng.normal(*spec["risk"])),
            trust=_clip01(trust),
            purpose=COVER_PURPOSE.get(s["cover"], spec["default_purpose"]),
            accompanied=s["accomplice"] == "yes" or bool(rng.random() < 0.05),
            strategy=s,
            insider_distrust=bool(spec.get("insider_distrust", False)),
            total_amount=total,
            prior_loss=prior_loss,
            visit=v,
            business=bool(rng.random() < 0.05),
            privacy_sensitive=bool(rng.random() < self.cfg["satisfaction"]["traits"]["privacy_sensitive_p"]),
            facts_hidden=facts,
        )

    def _legit(self, rng, case_type: str, is_hard: bool) -> Customer:
        spec = self.cases["legit"][case_type]
        dflt = self.cases["legit_defaults"]
        seg = spec["segment"]
        cash = seg != "remit"
        age = _tri(rng, spec["age"])
        if seg == "cash_big":
            age = min(age, 64)
        amount = _lognormal(rng, spec["amount_mean_wan"], spec["amount_sigma"])
        amount = min(amount, spec["amount_max_wan"]) if "amount_max_wan" in spec else max(3.0, amount)
        accompanied = bool(rng.random() < spec.get("accompanied", dflt["accompanied"]))

        facts: set[str] = set()
        overrides = spec.get("facts", {})
        for fid, f in self.cases["legit_common"].items():
            f = {**f, **overrides.get(fid, {})}
            if cash and f.get("remit_only"):
                continue
            if fid == "companion_unknown" and not accompanied:
                continue
            if rng.random() < (f["p_hard"] if is_hard else f["p"]):
                facts.add(fid)
        if "payee_unknown" in facts:
            facts.discard("knows_payee")
        if "no_proof" in facts:
            facts.discard("proof_ok")
        if "history_anomaly" in facts:
            facts.discard("history_ok")

        risk = dflt["risk_hard"] if is_hard else dflt["risk"]
        return Customer(
            is_scam=False,
            case_type=case_type,
            segment=seg,
            age=age,
            female=bool(rng.random() < dflt["female"]),
            amount=amount,
            txn="cash" if cash else "remit",
            new_payee=(not cash) and bool(rng.random() < dflt["new_payee"]),
            dormant=bool(rng.random() < (dflt["dormant_hard"] if is_hard else dflt["dormant"])),
            risk_score=_clip01(rng.normal(*risk)),
            trust=_clip01(rng.uniform(*dflt["trust0"])),
            purpose=spec["purpose"],
            accompanied=accompanied,
            is_hard=is_hard,
            total_amount=amount,
            business=bool(rng.random() < spec.get("business", dflt["business"])),
            privacy_sensitive=bool(rng.random() < self.cfg["satisfaction"]["traits"]["privacy_sensitive_p"]),
            facts_hidden=facts,
        )
