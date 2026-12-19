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

## Mimari ve modeller

Akış: şema doğrulama → stratified bölme → fold-içi ön işleme → isteğe bağlı alan öznitelikleri → referans/XGBoost model → doğrulama. Yedi referans model ve dört XGBoost deneyi aynı veri bölümlerini kullanır. Ana seçim metriği Average Precision'dır. XGBoost ikinci derece gradyan bilgisi ve düzenlileştirilmiş ağaç boosting kullanır; ayrıntılar [kuram belgesindedir](docs/XGBOOST_THEORY.md).

## İlerleme

Sprint 00-01–00-06 tamamlandı: 6/12 (%50). Sonraki çalışma Sprint 00-07 hiperparametre optimizasyonudur.

