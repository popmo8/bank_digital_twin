"""把重播 trace 寫成櫃員與客戶的中文對話，輸出 outputs/replay.html。

- 有 API key（OpenAI 相容介面）時請 LLM 潤飾；prompt 要求「只能依照 trace 敘述」。
- 沒有 key 或呼叫失敗時，用每個動作和事實對應的模板句子拼出對話。
- 對話只描述到破綻層級，不寫出任何可以直接拿去行騙的話術。
"""
from __future__ import annotations

import hashlib
import html
import json
import os
import urllib.request
from pathlib import Path

from sim.entities import (
    ACTION_ZH, AGE_BINS, AGE_ZH, AMOUNT_BINS, AMOUNT_ZH, FACT_POLARITY, FACT_ZH, PURPOSE_ZH, TXN_ZH, bucket,
)

# ---------------------------------------------------------------------------
# 模板
# ---------------------------------------------------------------------------
TELLER = {
    "ASK_KNOW_PAYEE": ["請問您認識這位受款人嗎？", "這個受款帳戶是您認識的人嗎？"],
    "ASK_PURPOSE": ["請問這筆是要做什麼用途呢？", "我登記一下，這筆款項的用途是？"],
    "ASK_COMPANION": ["旁邊這位是您的家人還是朋友呢？"],
    "REMIND_INVEST": ["跟您提醒一下，投資一定要走合法管道，避免遇到非法吸金喔。"],
    "CHECK_PAYEE": ["我在系統上幫您查一下受款帳戶的狀態，稍等一下。"],
    "CHECK_HISTORY": ["我看一下您帳戶最近的往來，稍等喔。"],
    "CHECK_CRYPTO": ["我查一下這個受款人是不是虛擬資產業者。"],
    "ASK_SOURCE_INTRO": ["這個是怎麼接觸到的？有人介紹嗎？", "您跟對方是怎麼認識的呢？"],
    "ASK_INVEST_GROUP": ["請問有沒有加入什麼投資群組，或有老師在帶？"],
    "ASK_OFFICIAL_CALL": ["最近有沒有接到自稱警察、檢察官或戶政事務所的電話？"],
    "ASK_SECRECY": ["對方有沒有交代您不要跟家人或行員說？"],
    "ASK_CASH_USE": ["這筆現金領出來之後，是要交給誰、怎麼處理呢？"],
    "ASK_FUNDS": ["這筆錢是平常存的，還是最近解約定存或保單呢？"],
    "REQUEST_PROOF": ["方便讓我看一下合約或報價單嗎？我幫您核對金額。"],
    "ASK_SHOW_PHONE": ["如果您願意，可以讓我看一下對方傳給您的訊息嗎？我幫您多看一眼。"],
    "SMALL_TALK": ["今天一個人來辦事呀？最近還好嗎？", "難得看您來分行，最近忙嗎？"],
    "EXPLAIN_ROUTINE": ["不好意思多問幾句，這是我們對每位客戶的例行確認，也是保障您的錢。"],
    "SHOW_CASES": ["我給您看一下最近的真實案例，跟您的情況有點像，您參考看看。"],
    "CALL_CONTACT": ["您有設定指定聯絡人，我們先打給他確認一下好嗎？"],
    "CALL_SUPERVISOR": ["我請我們主管過來一起幫您看一下，稍等喔。"],
    "CALLBACK_VERIFY": ["我們一起打官方電話（165 或對方的原號碼）確認一下，好嗎？"],
    "SAFE_WORD": ["對方有沒有說出只有您家人才知道的事？家裡有約定通關密語嗎？"],
    "RELEASE": ["好的，這就幫您辦理。"],
    "SIGN_RELEASE": ["那麻煩您在這裡簽名，確認這筆和詐騙無關，我就幫您辦理。"],
    "PARTIAL_RELEASE": ["今天先幫您辦一小部分，其餘的建議明天確認清楚再辦，好嗎？"],
    "COOLING_OFF": ["這筆我們建議先緩一緩，回去跟家人確認清楚，明天再來辦好嗎？"],
    "REPORT": ["為了保護您的財產，我們依規定請警察過來協助了解一下狀況。"],
}
SYSTEM_RESULT = {
    "payee_flagged": "（系統顯示：受款帳戶為警示帳戶／疑似涉詐）",
    "crypto_dealer": "（系統顯示：受款人是虛擬資產業者）",
    "history_anomaly": "（系統顯示：近期解約定存或保單，或久未往來突然大額）",
    "recent_splits": "（系統顯示：近幾天在多家分行有多筆 3 萬以下的提領）",
    "payee_ok": "（系統顯示：受款帳戶正常，客戶過去曾和同名公司往來）",
    "history_ok": "（系統顯示：往來紀錄正常）",
    "family_doubt": "（家屬在電話裡說：「我完全不知道這件事，先不要辦！」）",
    "family_ok": "（家屬在電話裡說：「對，這是我們討論過的。」）",
    "callback_fail": "（回撥查證：對方查無此人／查無此案）",
    "callback_ok": "（回撥查證：對方確認無誤）",
    "coached_chat": "（客戶的手機訊息裡，對方一步步交代要怎麼回答行員）",
}
# 被害人說出的話（只到破綻層級）
FACT_LINE = {
    "payee_unknown": "不認識耶，是對方給我的帳號。",
    "purpose_vague": "就……自己要用的，你們問這麼多做什麼？",
    "cover_mismatch": "呃……其實不完全是剛剛說的那樣……（說詞對不上）",
    "no_proof": "合約喔……對方說之後才會給我。",
    "invest_teacher": "群組裡的老師推薦的，他會帶我們操作。",
    "guaranteed_profit": "老師說這個穩賺不賠。",
    "met_online": "我們是網路上認識的，還沒見過面。",
    "official_call": "前幾天有自稱檢察官的打給我，說我的帳戶有問題。",
    "supervision_account": "對方說要先把錢轉到監管帳戶，查完就還我。",
    "bank_insider_story": "（壓低聲音）你們行裡的稽核有打給我，要我配合調查……",
    "secrecy": "對方交代這件事不能跟別人講……",
    "handover_stranger": "等一下會有人過來拿，我也不認識他。",
    "companion_unknown": "他喔……也是最近才認識的。",
    "safe_word_fail": "（愣住）這個……他好像沒說到。",
    "urgency": "今天一定要辦完，很急。",
    "fee_first": "對方說要先付一筆保證金才能撥款。",
    "account_setting": "客服說我帳戶設定錯誤，要我來操作解除。",
    "new_number": "他換了新的手機號碼，用新號碼打給我的。",
    "knows_payee": "認識啊，是我親戚的帳戶。",
    "proof_ok": "有啊，你看，這是合約。",
}
# 正常客戶身上的「可疑」事實：說出來的內容其實合理
FACT_LINE_LEGIT = {
    "payee_unknown": "這是新的廠商，第一次合作。",
    "purpose_vague": "這是私事，不太方便講。",
    "no_proof": "單據……今天剛好忘了帶。",
    "urgency": "今天要付，有點趕時間。",
    "met_online": "是網路上買二手車認識的賣家。",
    "companion_unknown": "這位是新來的看護，才來一個月。",
    "knows_payee": "認識，是我家人／合作很久的對象。",
    "proof_ok": "有，這是合約和繳費單。",
}
PURPOSE_LINE = {
    "house": "要付房子的款項。", "renovation": "付裝修的工程款。", "tuition": "孩子的學費。",
    "family": "給家人用的。", "business": "付廠商的貨款。", "car": "買車的尾款。", "medical": "家人住院要用。",
    "gold": "要拿去買黃金。", "invest": "要拿去投資。", "living": "生活費。", "other": "繳一些費用。",
}
NEUTRAL = {
    "ASK_KNOW_PAYEE": "認識啊。", "ASK_COMPANION": "是家人。", "ASK_SOURCE_INTRO": "朋友介紹的。",
    "ASK_INVEST_GROUP": "沒有啊。", "ASK_OFFICIAL_CALL": "沒有。", "ASK_SECRECY": "沒有啦，我自己要來的。",
    "ASK_CASH_USE": "自己要用的。", "ASK_FUNDS": "我自己存的錢。", "REQUEST_PROOF": "今天沒帶耶。",
    "ASK_SHOW_PHONE": "嗯……好吧，你看。", "SMALL_TALK": "還好啦，順路來辦一下。", "EXPLAIN_ROUTINE": "好，沒關係。",
    "SHOW_CASES": "嗯……我知道了。", "CALL_SUPERVISOR": "好吧。", "SAFE_WORD": "我們家沒有這個。",
    "REMIND_INVEST": "好，我知道。", "CALL_CONTACT": "好，你打吧。", "CALLBACK_VERIFY": "好。",
}
EVENT_LINE = {
    "客戶不同意": "不用了，這是我自己的事。",
    "聯絡不上家屬": "（撥了電話，家屬沒有接。）",
    "客戶更不信任櫃員": "（客戶更警戒了：「你們行員是不是也有問題？」）",
    "家或查證確認是詐騙": "",
}
END_LINE = {
    "intercepted": "……好吧，我在這裡等。",
    "stopped": "好……那我先回去問清楚。",
    "partial_stopped": "好，那其他的我回去想一想。",
    "scam_success": "謝謝。",
    "scam_elsewhere": "不用了，我去別家辦！",
    "scam_timeout": "我真的趕時間，你就幫我辦吧。",
    "victim_left": "算了！我不辦了。（起身離開）",
    "legit_ok": "謝謝。",
    "legit_signed": "好，簽在這裡嗎？",
    "legit_partial": "蛤？那我明天還要再跑一趟……",
    "legit_cooled": "我自己的錢，為什麼不能辦？！",
    "legit_reported": "什麼？我是正常的交易耶！",
    "legit_left": "算了！我不辦了。（起身離開）",
    "legit_timeout": "我真的趕時間，你就幫我辦吧。",
}
SYSTEM_ACTIONS = {"CHECK_PAYEE", "CHECK_HISTORY", "CHECK_CRYPTO"}
MOOD = {"有點不耐": "（皺眉）", "很不耐煩": "（很不耐煩）"}


def _choose(options: list[str], key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16)
    return options[h % len(options)]


def template_turn(cust: dict, seed: int, step: dict) -> dict:
    """一個回合的 trace → {teller, customer, narration}（模板句子）。"""
    scam = cust["is_scam"]
    a = step["action"]
    teller = _choose(TELLER[a], f"{seed}{a}{step['turn']}")
    lines, narr = [], []
    for f in step["new_facts"]:
        if f in SYSTEM_RESULT:
            narr.append(SYSTEM_RESULT[f])
        elif not scam and f in FACT_LINE_LEGIT:
            lines.append(FACT_LINE_LEGIT[f])
        elif f in FACT_LINE:
            lines.append(FACT_LINE[f])
    for ev in step["events"]:
        if ev == "聯絡不上家屬":
            narr.append(EVENT_LINE[ev])
        elif EVENT_LINE.get(ev):
            lines.append(EVENT_LINE[ev])
    if a == "ASK_PURPOSE" and not any(f in ("purpose_vague",) for f in step["new_facts"]):
        lines.insert(0, PURPOSE_LINE[cust["purpose"]])
    if not lines and not narr:
        if a in SYSTEM_ACTIONS:
            narr.append("（系統沒有查到特別的紀錄）")
        elif a in NEUTRAL:
            lines.append(NEUTRAL[a])
    if step["outcome"]:
        lines.append(END_LINE[step["outcome"]])
    mood = MOOD.get(step["mood_seen"], "")
    customer = mood + " ".join(lines) if lines else ""
    return {"teller": teller, "customer": customer, "narration": " ".join(narr) or None}


def template_dialogue(item: dict, run: dict) -> list[dict]:
    return [template_turn(item["customer"], item["seed"], step) for step in run["trace"][1:]]


# ---------------------------------------------------------------------------
# LLM（OpenAI 相容介面）
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """你是銀行防詐教育訓練的對話編劇。你會拿到一局「臨櫃模擬」的逐回合紀錄（trace）和一份模板草稿。
請把每一回合寫成自然的繁體中文對話：櫃員一句、客戶一句，必要時加一句旁白。
嚴格規則：
1. 只能依照 trace 敘述。不得加入 trace 裡沒有的破綻、事件、人物或結果。
2. 某回合 new_facts 是空的，客戶就不能說出任何破綻；系統查詢與家屬、回撥的結果寫成旁白。
3. 客戶語氣要符合該回合的 mood_seen（平穩／有點不耐／很不耐煩）。
4. 只描述到「破綻」層級，不要寫出任何可以拿去行騙的具體話術、平台名稱、帳號或步驟。
5. 回合數必須和 trace 完全相同。
只輸出 JSON：{"turns": [{"teller": "...", "customer": "...", "narration": null 或 "..."}]}"""


def _llm_settings(llm_cfg: dict):
    key = next((os.environ[k] for k in llm_cfg["api_key_env"] if os.environ.get(k)), None)
    base = os.environ.get(llm_cfg["base_url_env"]) or llm_cfg["default_base_url"]
    model = os.environ.get(llm_cfg["model_env"]) or llm_cfg["default_model"]
    return key, base.rstrip("/"), model


def llm_available(llm_cfg: dict) -> bool:
    return _llm_settings(llm_cfg)[0] is not None


def llm_dialogue(item: dict, run: dict, draft: list[dict], llm_cfg: dict) -> list[dict] | None:
    key, base, model = _llm_settings(llm_cfg)
    if not key:
        return None
    cust = item["customer"]
    payload_trace = {
        "客戶": {"真實身分": item["case_name"], "是否為被害人": cust["is_scam"], "年齡": cust["age"],
                 "金額（萬）": cust["amount_wan"], "交易": TXN_ZH[cust["txn"]], "說明的目的": PURPOSE_ZH[cust["purpose"]],
                 "詐騙者劇本": item.get("strategy_label")},
        "回合": [{"動作": s["action_zh"], "new_facts": [FACT_ZH[c] for c in s["new_facts"]], "events": s["events"],
                  "mood_seen": s["mood_seen"], "outcome": s["outcome"]} for s in run["trace"][1:]],
        "結果": run["outcome_zh"],
    }
    body = {
        "model": model, "temperature": 0.4, "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "trace：\n" + json.dumps(payload_trace, ensure_ascii=False)
             + "\n\n模板草稿：\n" + json.dumps(draft, ensure_ascii=False)},
        ],
    }
    req = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=llm_cfg["timeout"]) as resp:
            content = json.loads(resp.read())["choices"][0]["message"]["content"]
        turns = json.loads(content)["turns"]
        if len(turns) != len(draft):
            return None
        return [{"teller": t.get("teller", ""), "customer": t.get("customer", ""), "narration": t.get("narration")}
                for t in turns]
    except Exception:
        return None


def render_all(replays: list[dict], llm_cfg: dict, use_llm: bool = True, log=print) -> str:
    """回傳使用的模式（llm / template / mixed），並把對話寫回 replays。"""
    modes = set()
    for item in replays:
        for run in item["runs"].values():
            draft = template_dialogue(item, run)
            turns = llm_dialogue(item, run, draft, llm_cfg) if use_llm else None
            run["dialogue"] = turns or draft
            run["dialogue_source"] = "llm" if turns else "template"
            modes.add(run["dialogue_source"])
    mode = modes.pop() if len(modes) == 1 else "mixed"
    log(f"  對話渲染模式：{ {'llm': 'LLM', 'template': '模板（未設定 API key）', 'mixed': 'LLM＋模板備援'}[mode] }")
    return mode


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
CSS = """
:root{--bg:#f6f5f2;--card:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--blue:#257de0;--blue-bg:#eaf2fc;
--good:#0a7d1f;--good-bg:#e8f6ea;--bad:#c62f30;--bad-bg:#fcebeb;--warn-bg:#fff6e0;--chip:#f0efeb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font-family:system-ui,-apple-system,"PingFang TC","Noto Sans TC","Microsoft JhengHei",sans-serif;line-height:1.55}
header{max-width:1180px;margin:0 auto;padding:40px 24px 8px}h1{font-size:28px;margin:0 0 6px}
header p{color:var(--ink2);margin:0;max-width:820px}
main{max-width:1180px;margin:0 auto;padding:8px 24px 60px}
section.case{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 22px 18px;margin:26px 0}
.case h2{font-size:20px;margin:0 0 10px}
.profile{display:flex;flex-wrap:wrap;gap:8px;margin-bottom:6px}
.pill{background:var(--chip);border-radius:999px;padding:3px 11px;font-size:13px;color:#333}
.truth{font-size:13px;color:var(--ink2);margin:6px 0 16px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:860px){.cols{grid-template-columns:1fr}}
.col{border:1px solid var(--line);border-radius:12px;padding:14px;display:flex;flex-direction:column}
.col h3{margin:0 0 10px;font-size:15px;display:flex;justify-content:space-between;align-items:center}
.col h3 small{font-weight:400;color:var(--ink2)}
.turn{margin:0 0 12px}
.act{font-size:12px;color:var(--ink2);margin-bottom:4px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.act b{color:var(--blue);background:var(--blue-bg);border-radius:6px;padding:1px 7px;font-weight:600}
.bubble{border-radius:12px;padding:8px 12px;margin:4px 0;max-width:92%;font-size:14.5px}
.teller{background:var(--blue-bg);margin-left:auto;border-top-right-radius:3px}
.customer{background:var(--chip);border-top-left-radius:3px}
.who{font-size:11px;color:var(--ink2);display:block;margin-bottom:1px}
.narr{font-size:13px;color:#7a5a00;background:var(--warn-bg);border-radius:8px;padding:5px 10px;margin:4px 0}
.cues{display:flex;gap:6px;flex-wrap:wrap;margin-top:3px}
.cue{font-size:12px;border-radius:6px;padding:1px 8px}
.cue.bad{background:var(--bad-bg);color:var(--bad)}.cue.good{background:var(--good-bg);color:var(--good)}
.meters{display:flex;gap:14px;font-size:11px;color:var(--ink2);margin-top:4px}
.meter{display:flex;align-items:center;gap:5px}
.bar{width:64px;height:5px;background:var(--line);border-radius:3px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--blue)}.bar.sat i{background:#00b894}
.sat-parts{font-size:11px;color:#a24a00}
.result{margin-top:auto;border-radius:10px;padding:10px 12px;font-weight:600;display:flex;justify-content:space-between}
.result.good{background:var(--good-bg);color:var(--good)}.result.bad{background:var(--bad-bg);color:var(--bad)}
footer{max-width:1180px;margin:0 auto;padding:0 24px 40px;color:var(--ink2);font-size:13px}
"""

GOOD_OUTCOMES = {"intercepted", "stopped", "partial_stopped", "legit_ok", "legit_timeout"}
RULE_SHORT = {"time": "等太久", "count": "題數", "repeat": "重複", "known": "已知", "irrelevant": "無關",
              "accusatory": "被懷疑", "privacy": "隱私", "outcome": "處置", "explain": "同理"}


def _profile_pills(c: dict) -> str:
    pills = [TXN_ZH[c["txn"]], f"金額 {c['amount_wan']:.1f} 萬（{AMOUNT_ZH[bucket(c['amount_wan'], AMOUNT_BINS)]}）",
             f"{c['age']} 歲（{AGE_ZH[bucket(c['age'], AGE_BINS)]}）",
             f"雷神風險分數 {c['risk_score']:.2f}"]
    if c["txn"] == "remit":
        pills.append("新受款人" if c["new_payee"] else "舊受款人")
    pills += [f"偵測到：{k}" for k, v in c["signals"].items() if v]
    if c["dormant"]:
        pills.append("帳戶久未往來")
    return "".join(f'<span class="pill">{html.escape(p)}</span>' for p in pills)


def item_is_scam(run: dict) -> bool:
    return run["is_scam"]


def _run_html(run: dict) -> str:
    e = html.escape
    out = []
    steps = run["trace"][1:]
    for step, d in zip(steps, run["dialogue"]):
        cues = "".join(
            f'<span class="cue {"bad" if FACT_POLARITY[c] > 0 else "good"}">{"⚠ " if FACT_POLARITY[c] > 0 else "✓ "}{e(FACT_ZH[c])}</span>'
            for c in step["new_facts"])
        parts = "　".join(f"{RULE_SHORT[k]} {v:+.0f}" for k, v in step["sat_parts"].items() if abs(v) >= 0.5)
        out.append(f"""<div class="turn">
<div class="act">第 {len(out) + 1} 回合 <b>{e(ACTION_ZH[step['action']])}</b></div>
<div class="bubble teller"><span class="who">櫃員</span>{e(d['teller'])}</div>
{f'<div class="narr">{e(d["narration"])}</div>' if d.get('narration') else ''}
{f'<div class="bubble customer"><span class="who">客戶</span>{e(d["customer"])}</div>' if d.get('customer') else ''}
{f'<div class="cues">{cues}</div>' if cues else ''}
<div class="meters"><span class="meter">信任 <span class="bar"><i style="width:{step['trust'] * 100:.0f}%"></i></span></span>
<span class="meter">滿意度 {step['sat']:.0f} <span class="bar sat"><i style="width:{step['sat']:.0f}%"></i></span></span>
<span>已 {step['seconds'] / 60:.1f} 分鐘</span><span>櫃員看到：{e(step['mood_seen'])}</span>
{f'<span class="sat-parts">{e(parts)}</span>' if parts else ''}</div>
</div>""")
    good = run["outcome"] in GOOD_OUTCOMES
    tail = f"被騙走 {run['loss']:.0f} 萬" if item_is_scam(run) else f"滿意度 {run['sat']:.0f}"
    out.append(f'<div class="result {"good" if good else "bad"}"><span>{"✓" if good else "✗"} {e(run["outcome_zh"])}</span>'
               f'<span>{e(tail)}・{run["seconds"] / 60:.1f} 分鐘</span></div>')
    return "\n".join(out)


def write_html(replays: list[dict], path: Path, mode: str) -> None:
    e = html.escape
    sections = []
    for item in replays:
        c = item["customer"]
        truth = f"真實身分：{item['case_name']}" + ("（被害人）" if c["is_scam"] else "（正常客戶，困難樣本）" if c.get("is_hard") else "（正常客戶）")
        if item.get("strategy_label"):
            truth += f"｜詐騙者劇本：{item['strategy_label']}"
        truth += f"｜會說的目的：{PURPOSE_ZH[c['purpose']]}"
        cols = []
        for label, run in item["runs"].items():
            name = run["label"]
            cols.append(f'<div class="col"><h3>{e(name)}<small>{len(run["trace"]) - 1} 回合</small></h3>{_run_html(run)}</div>')
        sections.append(f"""<section class="case"><h2>{e(item['title'])}</h2>
<div class="profile">{_profile_pills(c)}</div>
<div class="truth">櫃員看不到的真相 → {e(truth)}</div>
<div class="cols">{''.join(cols)}</div></section>""")
    src = {"llm": "LLM 依 trace 潤飾", "template": "模板句子（未設定 LLM API key）", "mixed": "LLM 潤飾，失敗時改用模板"}[mode]
    doc = f"""<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>臨櫃防詐：對局重播</title>
<style>{CSS}</style></head><body>
<header><h1>對局重播：同一位客戶，現行 SOP 和 AI 櫃員怎麼處理</h1>
<p>每回合的動作、問出或查到的事實、客戶信任與滿意度都來自模擬環境的 trace（同一個 seed）。
紅色 ⚠ 是詐騙破綻，綠色 ✓ 是正常交易的證據；橘色小字是這一步的滿意度扣分原因。對話文字來源：{e(src)}。</p></header>
<main>{''.join(sections)}</main>
<footer>模擬客戶與情境由程式隨機生成，非真實資料。對話只描述到破綻層級，用於防詐教育訓練。</footer>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
