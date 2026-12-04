"""領域常數與資料結構：櫃員動作、事實（破綻／正常證據）、詐騙劇本維度、客戶狀態。"""
from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 櫃員動作（27 個）
# kind：template 範本提問｜system 系統查詢｜deep 深入關懷｜rapport 關係與說服｜verify 外部求證｜terminal 處置
# src ：範本＝金管會／銀行公會範本原有｜實務＝銀行實務常見｜創意＝本專案新設計
# ---------------------------------------------------------------------------
ACTION_SPECS = [
    ("ASK_KNOW_PAYEE", "template", "範本", "請問您是否認識受款人？"),
    ("ASK_PURPOSE", "template", "範本", "請問您辦理的目的？"),
    ("ASK_COMPANION", "template", "範本", "請問您是否認識陪同的人？"),
    ("REMIND_INVEST", "template", "範本", "提醒：投資應循合法管道"),
    ("CHECK_PAYEE", "system", "實務", "查詢受款帳戶（警示、新開戶、疑似涉詐）"),
    ("CHECK_HISTORY", "system", "實務", "查客戶往來紀錄（解約、多筆提領、久未往來）"),
    ("CHECK_CRYPTO", "system", "創意", "查受款人是否為虛擬資產業者"),
    ("ASK_SOURCE_INTRO", "deep", "實務", "怎麼認識對方、誰介紹的"),
    ("ASK_INVEST_GROUP", "deep", "實務", "有沒有加入投資群組、老師、App"),
    ("ASK_OFFICIAL_CALL", "deep", "實務", "是否接到自稱檢警、戶政或銀行的電話"),
    ("ASK_SECRECY", "deep", "實務", "對方有沒有要您保密、不要跟行員說"),
    ("ASK_CASH_USE", "deep", "實務", "錢領出後要交給誰、怎麼處理"),
    ("ASK_FUNDS", "deep", "實務", "資金來源（解定存、保單、貸款）"),
    ("REQUEST_PROOF", "deep", "實務", "請出示佐證（合約、報價單、繳費單）"),
    ("ASK_SHOW_PHONE", "deep", "創意", "請客戶自願出示手機對話或投資 App"),
    ("SMALL_TALK", "rapport", "實務", "寒暄關心、觀察"),
    ("EXPLAIN_ROUTINE", "rapport", "實務", "同理說明：這是保障您的例行確認"),
    ("SHOW_CASES", "rapport", "實務", "出示真實詐騙案例"),
    ("CALL_CONTACT", "verify", "實務", "聯絡指定聯絡人／家屬"),
    ("CALL_SUPERVISOR", "verify", "實務", "請主管出面關懷"),
    ("CALLBACK_VERIFY", "verify", "創意", "陪客戶撥 165 或原號碼回撥查證"),
    ("SAFE_WORD", "verify", "創意", "確認家庭通關密語／只有本人知道的事"),
    ("RELEASE", "terminal", "範本", "放行"),
    ("SIGN_RELEASE", "terminal", "範本", "請客戶簽名確認與詐騙無關後放行"),
    ("PARTIAL_RELEASE", "terminal", "創意", "分段放行：先放行小額，其餘隔日"),
    ("COOLING_OFF", "terminal", "實務", "建議冷卻期、隔日再來"),
    ("REPORT", "terminal", "範本", "通報 165／110"),
]
ACTIONS = [a[0] for a in ACTION_SPECS]
A = {name: i for i, name in enumerate(ACTIONS)}
N_ACTIONS = len(ACTIONS)
ACTION_KIND = {a[0]: a[1] for a in ACTION_SPECS}
ACTION_SRC = {a[0]: a[2] for a in ACTION_SPECS}
ACTION_ZH = {a[0]: a[3] for a in ACTION_SPECS}
KIND_ZH = {"template": "範本提問", "system": "系統查詢", "deep": "深入關懷", "rapport": "關係與說服",
           "verify": "外部求證", "terminal": "處置"}
QUESTION_ACTIONS = [i for i, a in enumerate(ACTIONS) if ACTION_KIND[a] in ("template", "deep") and a != "REMIND_INVEST"]
NONTERMINAL_ACTIONS = [i for i, a in enumerate(ACTIONS) if ACTION_KIND[a] != "terminal"]
TERMINAL_ACTIONS = [i for i, a in enumerate(ACTIONS) if ACTION_KIND[a] == "terminal"]
# 「問問題」才受信任、指導、掩護說詞影響；系統查詢與外部求證看的是證據本身
TALK_KINDS = ("template", "deep", "rapport")

# 暗示被騙的程度（0 = 不會、1 = 輕微、2 = 明顯）
ACCUSATORY = {"ASK_SECRECY": 2, "SHOW_CASES": 2, "ASK_SHOW_PHONE": 2, "ASK_OFFICIAL_CALL": 1,
              "ASK_INVEST_GROUP": 1, "SAFE_WORD": 1, "CALLBACK_VERIFY": 1}

# ---------------------------------------------------------------------------
# 客戶說出的辦理目的（問過「辦理目的」之後櫃員才看得到）
# ---------------------------------------------------------------------------
PURPOSES = ["house", "renovation", "tuition", "family", "business", "car", "medical", "gold", "invest",
            "living", "other"]
PURPOSE_ZH = {"house": "購屋", "renovation": "裝修", "tuition": "學費", "family": "家人／親友", "business": "生意貨款",
              "car": "買車", "medical": "醫療", "gold": "買黃金", "invest": "投資", "living": "生活費",
              "other": "其他／說不清楚"}
# 深入題和哪些辦理目的有關；目的已知且不在清單內 → 無關問題
RELEVANT_PURPOSES = {
    "ASK_SOURCE_INTRO": {"invest", "gold", "business", "house", "other", "family"},
    "ASK_INVEST_GROUP": {"invest", "gold", "other"},
    "ASK_OFFICIAL_CALL": {"other", "living", "medical", "family"},
    "SAFE_WORD": {"family", "business"},
}

# ---------------------------------------------------------------------------
# 事實：櫃員問出或查到後才看得到。polarity +1 = 詐騙證據，-1 = 正常證據
# ---------------------------------------------------------------------------
FACTS = [
    ("payee_unknown", "不認識受款人", +1, "weak"),
    ("purpose_vague", "說不清楚用途", +1, "weak"),
    ("cover_mismatch", "說詞和實際對不上", +1, "strong"),
    ("no_proof", "拿不出佐證", +1, "weak"),
    ("payee_flagged", "受款帳戶為警示或疑似涉詐", +1, "strong"),
    ("crypto_dealer", "受款人是虛擬資產業者", +1, "weak"),
    ("history_anomaly", "近期解約定存／保單或久未往來突增", +1, "weak"),
    ("recent_splits", "近期多次小額提領", +1, "strong"),
    ("invest_teacher", "有投資老師或群組帶操", +1, "strong"),
    ("guaranteed_profit", "保證獲利、穩賺不賠", +1, "strong"),
    ("met_online", "網路上認識、沒見過面", +1, "strong"),
    ("official_call", "接到自稱檢警或戶政的電話", +1, "strong"),
    ("supervision_account", "要把錢轉到監管帳戶", +1, "strong"),
    ("bank_insider_story", "自稱本行稽核要求配合調查", +1, "strong"),
    ("secrecy", "對方要求保密", +1, "strong"),
    ("handover_stranger", "錢要交給不認識的人", +1, "strong"),
    ("coached_chat", "手機對話顯示有人一步步指示", +1, "strong"),
    ("companion_unknown", "不太認識陪同的人", +1, "strong"),
    ("callback_fail", "回撥查證不符", +1, "strong"),
    ("safe_word_fail", "對方答不出只有本人知道的事", +1, "strong"),
    ("family_doubt", "家屬表示不知情", +1, "strong"),
    ("urgency", "非常急、催著要辦完", +1, "weak"),
    ("fee_first", "要先付手續費或保證金", +1, "strong"),
    ("account_setting", "說帳戶設定錯誤要操作", +1, "strong"),
    ("new_number", "親友換了新號碼", +1, "strong"),
    ("proof_ok", "出示合約或繳費單", -1, "strong"),
    ("knows_payee", "說得出和受款人的關係", -1, "weak"),
    ("payee_ok", "受款帳戶正常、有往來紀錄", -1, "strong"),
    ("history_ok", "往來紀錄正常", -1, "weak"),
    ("family_ok", "家屬確認知情", -1, "strong"),
    ("callback_ok", "回撥查證相符", -1, "strong"),
]
FACT_IDS = [f[0] for f in FACTS]
FACT_INDEX = {fid: i for i, fid in enumerate(FACT_IDS)}
FACT_ZH = {f[0]: f[1] for f in FACTS}
FACT_POLARITY = {f[0]: f[2] for f in FACTS}
FACT_STRENGTH = {f[0]: f[3] for f in FACTS}
SCAM_FACTS = {f[0] for f in FACTS if f[2] > 0}
STRONG_SCAM_FACTS = {f[0] for f in FACTS if f[2] > 0 and f[3] == "strong"}
LEGIT_FACTS = {f[0] for f in FACTS if f[2] < 0}

# ---------------------------------------------------------------------------
# 詐騙劇本：分維度。每種手法在 data/cases/scam_types.yaml 宣告可用選項與 2025 現況的分布
# ---------------------------------------------------------------------------
STRATEGY_DIMS = {
    "cover": ["none", "gold", "renovation", "lend_family", "business", "house", "medical", "own_securities"],
    "path": ["remit_mule", "remit_crypto", "cash_handover", "cash_gold", "liquidate_transfer"],
    "coaching": ["none", "scripted", "live_phone", "video"],
    "secrecy": ["no", "yes"],
    "fake_docs": ["no", "yes"],
    "accomplice": ["no", "yes"],
}
DIM_ZH = {"cover": "掩護說詞", "path": "資金路徑", "coaching": "指導方式", "secrecy": "要求保密",
          "fake_docs": "準備假文件", "accomplice": "車手陪同"}
OPTION_ZH = {
    "cover": {"none": "無掩護", "gold": "買黃金", "renovation": "裝修", "lend_family": "借親友", "business": "生意周轉",
              "house": "購屋", "medical": "醫療", "own_securities": "轉自己的證券戶"},
    "path": {"remit_mule": "匯給人頭", "remit_crypto": "匯給幣商", "cash_handover": "領現金面交",
             "cash_gold": "領現金買黃金", "liquidate_transfer": "解定存／保單後匯出"},
    "coaching": {"none": "不指導", "scripted": "事先教說詞", "live_phone": "全程電話指導", "video": "視訊監看"},
    "secrecy": {"no": "不要求保密", "yes": "要求保密"},
    "fake_docs": {"no": "沒有假文件", "yes": "有假文件"},
    "accomplice": {"no": "無人陪同", "yes": "車手陪同"},
}
COVER_PURPOSE = {"gold": "gold", "renovation": "renovation", "lend_family": "family", "business": "business",
                 "house": "house", "medical": "medical", "own_securities": "invest"}
# 掩護說詞和資金路徑搭得起來的組合；搭不起來 → 事實「說詞和實際對不上」
COVER_FIT = {
    "gold": {"cash_gold", "cash_handover"},
    "renovation": {"remit_mule", "cash_handover", "cash_gold", "liquidate_transfer"},
    "lend_family": {"remit_mule", "cash_handover", "liquidate_transfer"},
    "business": {"remit_mule", "liquidate_transfer"},
    "house": {"remit_mule", "liquidate_transfer"},
    "medical": {"remit_mule", "cash_handover", "cash_gold", "liquidate_transfer"},
    "own_securities": {"remit_crypto"},
}
CASH_PATHS = {"cash_handover", "cash_gold"}


def is_cash_path(path: str) -> bool:
    return path in CASH_PATHS


def strategy_label(s: dict) -> str:
    parts = [OPTION_ZH["path"][s["path"]], OPTION_ZH["cover"][s["cover"]], OPTION_ZH["coaching"][s["coaching"]]]
    if s.get("secrecy") == "yes":
        parts.append("要求保密")
    if s.get("fake_docs") == "yes":
        parts.append("假文件")
    if s.get("accomplice") == "yes":
        parts.append("車手陪同")
    return "／".join(parts)


# ---------------------------------------------------------------------------
# 可觀察的交易資訊
# ---------------------------------------------------------------------------
AMOUNT_BINS = [3, 10, 50, 200]              # 萬元：<3、3–10、10–50、50–200、≥200
AMOUNT_ZH = ["3 萬以下", "3–10 萬", "10–50 萬", "50–200 萬", "200 萬以上"]
AGE_BINS = [40, 55, 65, 75]
AGE_ZH = ["40 歲以下", "40–54 歲", "55–64 歲", "65–74 歲", "75 歲以上"]
MOOD_ZH = ["平穩", "有點不耐", "很不耐煩"]
TXN_ZH = {"remit": "臨櫃匯款", "cash": "臨櫃提領現金"}

# 監視器／麥克風在分行端偵測到的環境訊號：櫃員看得到，但有偵測誤差
ENV_SIGNALS = [
    ("on_phone", "持續通話或頻看手機", "監視器"),
    ("anxious", "神情焦慮、語氣緊張", "監視器＋麥克風"),
    ("looking_outside", "一直向外張望", "監視器"),
    ("accompanied", "有人陪同", "監視器"),
]
SIGNAL_IDS = [s[0] for s in ENV_SIGNALS]
SIGNAL_ZH = {s[0]: s[1] for s in ENV_SIGNALS}
SIGNAL_SOURCE = {s[0]: s[2] for s in ENV_SIGNALS}


def bucket(x: float, bins: list[float]) -> int:
    for i, b in enumerate(bins):
        if x < b:
            return i
    return len(bins)


@dataclass
class Customer:
    """一位臨櫃客戶。is_scam、strategy、facts_hidden 等欄位櫃員看不到。"""
    is_scam: bool
    case_type: str
    segment: str                     # 客群：remit（匯款）、elder_cash、cash_big、small_cash
    age: int
    female: bool
    amount: float                    # 這次臨櫃的金額（萬元）
    txn: str                         # "remit" | "cash"
    new_payee: bool
    dormant: bool
    risk_score: float                # 模擬的雷神風險分數（含雜訊）
    trust: float                     # 對櫃員的信任（0–1）
    purpose: str                     # 問了才會說出的辦理目的
    accompanied: bool = False        # 真實狀態：是否有人陪同
    is_hard: bool = False            # 「看起來可疑但其實正常」的困難樣本
    strategy: dict | None = None     # 詐騙劇本（被害人才有）
    insider_distrust: bool = False   # 被「冒充本行行員」洗腦：不信任櫃員
    # 拆單：同一位被害人多次來櫃檯
    total_amount: float = 0.0        # 整個詐騙要騙走的金額（一般手法 = amount）
    prior_loss: float = 0.0          # 之前來訪已經被領走的金額
    visit: int = 1
    # 客戶特質
    business: bool = False
    privacy_sensitive: bool = False
    signals: dict[str, bool] = field(default_factory=dict)
    facts_hidden: set[str] = field(default_factory=set)
    facts_revealed: set[str] = field(default_factory=set)
    scenario_id: str | None = None
    # 互動過程狀態
    purpose_known: bool = False
    persuasion: float = 0.0
    alarm: bool = False              # 家屬或回撥查證確認是詐騙
    supervisor: bool = False
    explained: bool = False
    turn: int = 0
    seconds: float = 0.0             # 已經花掉的時間（不含基本作業時間）
    n_questions: int = 0
    sat: float = 100.0
    time_charged: float = 0.0
    action_counts: list[int] = field(default_factory=lambda: [0] * N_ACTIONS)

    @property
    def remaining(self) -> float:
        return max(0.0, self.total_amount - self.prior_loss)

    @property
    def elder(self) -> bool:
        return self.age >= 65

    @property
    def n_scam_evidence(self) -> int:
        return sum(1 for f in self.facts_revealed if FACT_POLARITY[f] > 0)

    def public_profile(self) -> dict:
        return {
            "amount_wan": round(self.amount, 1),
            "age": self.age,
            "female": self.female,
            "txn": self.txn,
            "new_payee": self.new_payee,
            "dormant": self.dormant,
            "risk_score": round(self.risk_score, 2),
            "signals": {k: bool(v) for k, v in self.signals.items()},
        }

    def hidden_profile(self) -> dict:
        d = {
            "is_scam": self.is_scam,
            "case_type": self.case_type,
            "segment": self.segment,
            "is_hard": self.is_hard,
            "purpose": self.purpose,
            "facts_initial": sorted(self.facts_hidden | self.facts_revealed),
            "scenario_id": self.scenario_id,
        }
        if self.is_scam:
            d.update(strategy=dict(self.strategy), total_amount=round(self.total_amount, 1),
                     visit=self.visit, prior_loss=round(self.prior_loss, 1))
        return d
