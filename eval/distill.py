"""經驗手冊：用深度 ≤ 4 的決策樹蒸餾第 N 代櫃員的策略，翻成中文規則。"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from sim.config import case_name
from sim.entities import (
    ACTION_ZH, ACTIONS, AGE_ZH, AMOUNT_ZH, FACT_IDS, FACT_ZH, MOOD_ZH, NONTERMINAL_ACTIONS, PURPOSE_ZH, PURPOSES,
    SIGNAL_IDS, SIGNAL_ZH,
)
from sim.env import FEATURE_NAMES, IDX, action_limit

from .metrics import run_jobs

_FLAGS = {
    "female": ("女性客戶", "男性客戶"),
    "cash": ("臨櫃提領現金", "臨櫃匯款"),
    "elig_remit": ("範本適用的匯款（≥ 3 萬）", "不是範本適用的匯款"),
    "elig_elder": ("年長者提領現金 ≥ 3 萬", "不是年長者提領現金"),
    "new_payee": ("新受款人", "不是新受款人"),
    "dormant": ("帳戶久未往來", "帳戶有正常往來"),
}


def _describe(feature: int, op: str, thr: float, cfg: dict) -> tuple[str, str]:
    """把 (feature, <=/>, threshold) 翻成 (分組鍵, 中文條件)。"""
    yes = op == ">"
    if IDX["amount"] <= feature < IDX["age"]:
        return f"amt{feature}", f"金額{'是' if yes else '不是'} {AMOUNT_ZH[feature - IDX['amount']]}"
    if IDX["age"] <= feature < IDX["female"]:
        return f"age{feature}", f"年齡{'是' if yes else '不是'} {AGE_ZH[feature - IDX['age']]}"
    for key, (t, f) in _FLAGS.items():
        if feature == IDX[key]:
            return key, t if yes else f
    if feature == IDX["risk"]:
        return "risk", f"雷神分數 {'>' if yes else '≤'} {thr:.2f}"
    if IDX["signals"] <= feature < IDX["purpose"]:
        k = SIGNAL_ZH[SIGNAL_IDS[feature - IDX["signals"]]]
        return f"sig{feature}", f"偵測到「{k}」" if yes else f"沒有偵測到「{k}」"
    if IDX["purpose"] <= feature < IDX["facts"]:
        p = PURPOSE_ZH[PURPOSES[feature - IDX["purpose"]]]
        return f"pur{feature}", f"客戶說目的是「{p}」" if yes else f"客戶說的目的不是「{p}」"
    if IDX["facts"] <= feature < IDX["done"]:
        f = FACT_ZH[FACT_IDS[feature - IDX["facts"]]]
        return f"fact{feature}", f"已知「{f}」" if yes else f"尚未發現「{f}」"
    if IDX["done"] <= feature < IDX["mood"]:
        a = NONTERMINAL_ACTIONS[feature - IDX["done"]]
        name = ACTION_ZH[ACTIONS[a]]
        lim = action_limit(cfg, a)
        if lim > 1 and thr >= 1 / lim:
            return f"done{feature}", f"「{name}」已做 {lim} 次" if yes else f"「{name}」做不到 {lim} 次"
        return f"done{feature}", f"已做「{name}」" if yes else f"還沒做「{name}」"
    if IDX["mood"] <= feature < IDX["turn"]:
        z = MOOD_ZH[feature - IDX["mood"]]
        return f"mood{feature}", f"客戶看起來「{z}」" if yes else f"客戶看起來不是「{z}」"
    k = feature - IDX["turn"]
    if k == 0:
        n = int(np.floor(thr * cfg["env"]["max_turns"]))
        if n == 0:
            return "turn", "已經做過至少一個動作" if yes else "客戶剛到櫃檯"
        return "turn", f"已超過 {n} 個動作" if yes else f"{n} 個動作以內"
    if k == 1:
        return "time", f"花的時間超過預期的 {thr * 2:.0%}" if yes else f"花的時間在預期的 {thr * 2:.0%} 以內"
    if k == 2:
        return "nq", f"已問超過 {int(thr * 8)} 題" if yes else f"問了 {int(thr * 8)} 題以內"
    if k == 3:
        return "explained", "已同理說明" if yes else "還沒同理說明"
    return "sup", "主管在場" if yes else "主管不在場"


def conds_to_text(conds: list[tuple[int, str, float]], cfg: dict) -> list[str]:
    """把決策路徑上的 (feature, op, threshold) 合併成中文條件。"""
    merged: dict[str, str] = {}
    risk_lo, risk_hi = None, None
    for f, op, thr in conds:
        if f == IDX["risk"]:
            if op == ">":
                risk_lo = thr if risk_lo is None else max(risk_lo, thr)
            else:
                risk_hi = thr if risk_hi is None else min(risk_hi, thr)
            continue
        key, text = _describe(f, op, thr, cfg)
        merged[key] = text                 # 同一特徵取最靠近葉子的條件
    if risk_lo is not None and risk_hi is not None:
        merged["risk"] = f"雷神分數介於 {risk_lo:.2f}–{risk_hi:.2f}"
    elif risk_lo is not None:
        merged["risk"] = f"雷神分數 > {risk_lo:.2f}"
    elif risk_hi is not None:
        merged["risk"] = f"雷神分數 ≤ {risk_hi:.2f}"
    return list(merged.values())


def _leaf_rules(tree, cfg: dict) -> list[dict]:
    t = tree.tree_
    rules = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            counts = t.value[node][0]
            action = int(tree.classes_[int(np.argmax(counts))])
            rules.append({"conds": conds, "action": action, "n": int(t.n_node_samples[node]),
                          "purity": float(counts.max() / counts.sum()), "leaf": int(node)})
            return
        f, thr = int(t.feature[node]), float(t.threshold[node])
        walk(t.children_left[node], conds + [(f, "<=", thr)])
        walk(t.children_right[node], conds + [(f, ">", thr)])

    walk(0, [])
    return [{**r, "text": conds_to_text(r["conds"], cfg)} for r in rules]


def explain(tree, obs: np.ndarray, cfg: dict) -> dict:
    """一個觀察值落在手冊的哪一條規則：條件、建議動作、一致率。"""
    t = tree.tree_
    node, conds = 0, []
    while t.children_left[node] != -1:
        f, thr = int(t.feature[node]), float(t.threshold[node])
        if obs[f] <= thr:
            conds.append((f, "<=", thr))
            node = t.children_left[node]
        else:
            conds.append((f, ">", thr))
            node = t.children_right[node]
    counts = t.value[node][0]
    action = int(tree.classes_[int(np.argmax(counts))])
    return {"conditions": conds_to_text(conds, cfg), "action": ACTIONS[action],
            "purity": float(counts.max() / counts.sum()), "leaf": int(node)}


def fit_tree(policy, jobs: list[dict], cfg: dict, cases: dict, max_depth: int = 4):
    """在一批客戶上收集（觀察值 → 櫃員動作），訓練深度 ≤ 4 的決策樹。"""
    results = run_jobs(policy, jobs, cfg, cases, collect_obs=True)
    X = np.array([o for r in results for o in r["obs"]])
    y = np.array([a for r in results for a in r["actions"]])
    rng = np.random.default_rng(cfg["seed"])
    idx = rng.permutation(len(X))
    cut = int(0.8 * len(X))
    tree = DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=20, random_state=cfg["seed"])
    tree.fit(X[idx[:cut]], y[idx[:cut]])
    fidelity = float((tree.predict(X[idx[cut:]]) == y[idx[cut:]]).mean())
    return tree, results, {"fidelity": fidelity, "n_train": cut, "n_samples": int(len(X))}


def build_handbook(policy, jobs: list[dict], cfg: dict, cases: dict, gen_n: int, path: Path, log=print) -> dict:
    """jobs：被害人和正常客戶各占一半的一批客戶（手冊要同時涵蓋兩種情況）。"""
    tree, results, info = fit_tree(policy, jobs, cfg, cases)
    fidelity, cut, n_samples = info["fidelity"], info["n_train"], info["n_samples"]
    from . import plots
    plots.setup_style()
    plots.decision_tree_sketch(tree, cfg, path.parent / "decision_tree.png", fidelity)
    rules = sorted(_leaf_rules(tree, cfg), key=lambda r: -r["n"])
    importances = sorted(zip(FEATURE_NAMES, tree.feature_importances_), key=lambda x: -x[1])[:6]

    # 典型處理流程（用隱藏真相分組，只為了說明，櫃員看不到）
    flows = defaultdict(Counter)
    for r in results:
        flows[r["case_type"]][" → ".join(ACTION_ZH[ACTIONS[a]] for a in r["actions"])] += 1

    lines = [
        "# 臨櫃防詐經驗手冊",
        "",
        f"> 由第 {gen_n} 代 AI 櫃員的策略蒸餾而來：在 {len(jobs)} 位模擬客戶（被害人與正常客戶各半）上，"
        f"收集「櫃員看到的資訊 → 櫃員的下一步」共 {n_samples} 筆，訓練深度 ≤ 4 的決策樹。",
        f"> 決策樹在保留資料上和 AI 櫃員的動作一致率：**{fidelity:.1%}**。",
        "> 規則是模擬環境學出來的提問策略，供訓練與討論使用，不是正式作業規範。"
        "一致率較低的規則，代表 AI 櫃員在那種情況會再綜合其他訊號（例如年齡、雷神分數）判斷。",
        "",
        "![決策樹局部示意](decision_tree.png)",
        "",
        "## 一、櫃員每一步怎麼決定",
        "",
        "依照涵蓋的情況多寡排序。「→」後面是建議的下一個動作。",
        "",
    ]
    for i, r in enumerate(rules, 1):
        cond = "、".join(r["text"]) if r["text"] else "任何情況"
        share = r["n"] / cut
        lines.append(f"{i}. **若** {cond}  \n   **→ {ACTION_ZH[ACTIONS[r['action']]]}**"
                     f"（涵蓋 {share:.1%} 的決策點，AI 櫃員在這種情況有 {r['purity']:.0%} 這樣做）")
    lines += ["", "## 二、各類客戶的典型處理流程", "",
              "以下依「真實身分」分組（櫃員當下看不到），列出 AI 櫃員最常見的處理順序。", "",
              "| 真實身分 | 最常見的流程 | 占比 |", "|---|---|---|"]
    order = list(cases["scam"]) + list(cases["legit"])
    for t in order:
        if t not in flows:
            continue
        total = sum(flows[t].values())
        for k, (seq, n) in enumerate(flows[t].most_common(2)):
            label = f"{'🔴' if t in cases['scam'] else '🟢'} {case_name(cases, t)}" if k == 0 else ""
            lines.append(f"| {label} | {seq} | {n / total:.0%} |")
    lines += ["", "## 三、決策時最看重的訊號", ""]
    for name, imp in importances:
        if imp > 0:
            lines.append(f"- {name}（重要度 {imp:.2f}）")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    log(f"  決策樹一致率 {fidelity:.1%}，共 {len(rules)} 條規則")
    return {"fidelity": fidelity, "n_rules": len(rules), "n_samples": n_samples}
