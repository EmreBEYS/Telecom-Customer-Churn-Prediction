# Telecom Customer Churn Prediction Using XGBoost

IBM Telco Customer Churn verisi üzerinde veri sızıntısını önleyen, yeniden üretilebilir ve modüler sınıflandırma projesi. Kod Python; akademik açıklamalar Türkçedir.

## Kurulum

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/download_data.py
python main.py --stage all
python -m pytest -v
python -m ruff check .
```

Ham veri ve üretilen büyük modeller Git'e eklenmez. Tüm bölmeler `random_state=42` ve stratification kullanır; nihai test kümesi Sprint 00-06'da kullanılmaz.

