PY ?= .venv/bin/python

.PHONY: setup demo quick reuse report test app clean

setup:            ## 建立虛擬環境並安裝套件
	python3.11 -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements-app.txt

demo:             ## 完整流程（MacBook Air CPU 約 6 分鐘）
	$(PY) run_demo.py

quick:            ## 煙霧測試（約 1.5 分鐘）
	$(PY) run_demo.py --quick --out outputs_quick

reuse:            ## 沿用已訓練的模型，只重跑評估、出圖、重播、手冊
	$(PY) run_demo.py --reuse

report:           ## 重新產生訓練紀錄 docs/TRAINING_REPORT.md
	$(PY) -m eval.training_report

test:
	$(PY) -m pytest -q

app:              ## Streamlit：瀏覽結果
	$(PY) -m streamlit run demo/app.py

clean:
	rm -rf outputs_quick .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
