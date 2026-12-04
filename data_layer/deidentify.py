"""本地去識別化：在分行端（edge）處理，只保留特徵與文字摘要。

- 姓名、身分證字號、電話：移除；逐字稿中的姓名與號碼改成〔客戶〕〔號碼〕
- 客戶與帳號：改成加鹽雜湊的假名化代碼（同一人可以串接延遲標註，但無法回推身分）
- 精確年齡：改成年齡級距
- 原始影音：不入庫，只留監視器偵測到的環境訊號、麥克風的語氣與停頓特徵
"""
from __future__ import annotations

import hashlib
import re

from sim.entities import AGE_BINS, AGE_ZH, bucket

NUMBER = re.compile(r"\d[\d\-]{5,}\d")
REMOVED_FIELDS = [
    "姓名（逐字稿中改為〔客戶〕）",
    "身分證字號",
    "電話（逐字稿中改為〔號碼〕）",
    "存款帳號、收款帳號（改為加鹽雜湊的假名化代碼）",
    "精確年齡（改為年齡級距）",
    "精確時間（只留日期，用來接延遲標註）",
    "原始影音（只留偵測到的環境訊號、語氣與停頓特徵）",
]


def pseudonym(salt: str, value, n: int = 12) -> str:
    return hashlib.sha256(f"{salt}|{value}".encode()).hexdigest()[:n]


def redact(text: str, name: str) -> str:
    return NUMBER.sub("〔號碼〕", text.replace(name, "〔客戶〕"))


def deidentify(raw: dict, salt: str) -> dict:
    cust, txn = raw["customer"], raw["transaction"]
    return {
        "session_id": pseudonym(salt, raw["session_key"]),
        "customer_key": pseudonym(salt, cust["national_id"]),
        "branch": raw["branch"],
        "date": raw["timestamp"][:10],
        "age_band": AGE_ZH[bucket(cust["age"], AGE_BINS)],
        "age_band_idx": bucket(cust["age"], AGE_BINS),
        "transaction": {
            "type": txn["type"],
            "amount_wan": round(txn["amount_ntd"] / 10_000, 1),
            "payee_key": pseudonym(salt, txn["payee_account"]) if txn["payee_account"] else None,
            "new_payee": txn["new_payee"],
            "dormant": txn["dormant"],
            "raishen_score": round(txn["raishen_score"], 3),
        },
        "camera_features": dict(raw["camera"]["signals"]) | {"duration_sec": raw["camera"]["duration_sec"]},
        "audio_features": {"tone": raw["microphone"]["tone"], "long_pauses": raw["microphone"]["long_pauses"]},
        "transcript_summary": [redact(t, cust["name"]) for t in raw["microphone"]["transcript"]],
        "teller": dict(raw["teller"]),
    }
