"""單頁 Streamlit demo（加分項）：瀏覽 run_demo.py 的結果。先跑 `python run_demo.py` 產生 outputs/，再：

    streamlit run demo/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

from sim.config import OUTPUTS, case_name, load_cases  # noqa: E402

st.set_page_config(page_title="臨櫃防詐 AI 對抗訓練", page_icon="🏦", layout="wide")

if not (OUTPUTS / "metrics.json").exists():
    st.error("找不到 outputs/metrics.json，請先執行 `python run_demo.py`。")
    st.stop()

metrics = json.loads((OUTPUTS / "metrics.json").read_text(encoding="utf-8"))
cases = load_cases()
base, final = metrics["baselines"], metrics["final"]

st.title("🏦 臨櫃防詐：AI 對抗訓練（華南 2025 測試環境）")
st.caption("櫃員 agent（MaskablePPO）和詐騙 agent（分維度 policy gradient）在模擬臨櫃環境中交替訓練 10 代。"
           "所有客戶都是程式生成的模擬資料；環境依華南 2025 公開數字與推估校準。")

for w, title in (("A", "測試集 A：2025 華南（潛在詐騙 13.3 億）"), ("B", "測試集 B：加入三種創意手法")):
    st.subheader(title)
    cols = st.columns(3)
    s, a = base["SOP"][w], final[w]
    cols[0].metric("被成功詐騙率", f"{a['success_rate']:.1%}", f"{(a['success_rate'] - s['success_rate']) * 100:+.1f} 個百分點",
                   delta_color="inverse")
    cols[1].metric("被成功詐騙總金額", f"{a['loss_wan'] / 1e4:.2f} 億", f"{(a['loss_wan'] - s['loss_wan']) / 1e4:+.2f} 億",
                   delta_color="inverse")
    cols[2].metric("正常客戶客訴（人／年）", f"{a['complaints_per_year']:,.0f}",
                   f"{a['complaints_per_year'] - s['complaints_per_year']:+,.0f}", delta_color="inverse")
    st.caption(f"相對於現行 SOP（金管會範本）：被騙率 {s['success_rate']:.1%}、{s['loss_wan'] / 1e4:.2f} 億、"
               f"客訴 {s['complaints_per_year']:,.0f} 件／年；平均滿意度 SOP {s['satisfaction']:.2f}、AI {a['satisfaction']:.2f}")

st.subheader("各手法的被成功詐騙率")
rows = []
for t in cases["scam"]:
    r = {"手法": case_name(cases, t)}
    for w in "AB":
        for who, m in (("SOP", base["SOP"][w]), ("AI", final[w])):
            bt = m["by_type"].get(t)
            r[f"{w}：{who}"] = f"{bt['success_rate']:.0%}" if bt else "—"
    rows.append(r)
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

tabs = st.tabs(["三個數字", "10 代對抗", "詐騙者換劇本", "創意手法", "櫃員動作", "滿意度", "取捨曲線", "對局重播"])
images = ["results.png", "generations.png", "scammer_evolution.png", "novel_types.png", "teller_actions.png",
          "satisfaction.png", "tradeoff.png"]
for tab, img in zip(tabs, images):
    with tab:
        p = OUTPUTS / img
        if p.exists():
            st.image(str(p), use_container_width=True)
        else:
            st.info(f"找不到 {img}")
with tabs[-1]:
    p = OUTPUTS / "replay.html"
    if p.exists():
        components.html(p.read_text(encoding="utf-8"), height=1400, scrolling=True)
