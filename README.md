# Telecom Churn Analytics

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-175883) ![XGBoost](https://img.shields.io/badge/XGBoost-TreeSHAP-007873) ![Sürüm](https://img.shields.io/badge/sürüm-1.0.0rc1-334466)

IBM Telco örneklemindeki 7.043 müşterinin 1.869’u ayrıldı. Bu çalışma, elde tutma görüşmesi için müşteri sıralamasını ve geniş bir arama listesinin maliyetini inceler. **Yunus Emre KUL**, İnönü Üniversitesi Bilgisayar Mühendisliği, Veri Madenciliği.

[Akademik teslimler](deliverables/README.md) · [CI sonuçları](https://github.com/EmreBEYS/Telecom-Customer-Churn-Prediction/actions/runs/50590478692) · [Sprintler](ROADMAP.md) · [Kullanım](docs/DASHBOARD_GUIDE.md)

![Genel Bakış](docs/screenshots/page0.png)

## Kurulum

Python 3.12 ile proje kökünde çalışın. Windows PowerShell için

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS Apple Silicon için

```bash
brew install libomp
python3.12 -m venv .venv
source .venv/bin/activate
```

Ardından iki platformda da

```bash
python -m pip install -e . -r requirements.txt
python scripts/download_data.py
python main.py --stage validate
python main.py --stage evaluate
streamlit run app.py
```

Ham veri ve joblib dosyaları yerel tutulur. Kayıtlı sonuçları bulunan temiz kopyada evaluate, seçilen parametrelerle modeli eğitim bölümünde yeniden kurar ve test sonuçlarını korur. Arayüzün on sayfası veri keşfi, model karşılaştırması, XGBoost laboratuvarı, SHAP, tekil ve toplu tahmini kapsar.

```bash
python predict.py --input examples/customer.json
python predict.py --input examples/sample_customers.csv --batch
python -m pytest -v --cov=telecom_churn
python -m ruff check .
```

## Deney akışı

```mermaid
flowchart LR
 A[IBM Telco] --> B[Tabakalı bölme]
 B --> C[4930 eğitim ve katlama içi ön işleme]
 C --> D[RandomizedSearchCV ve Optuna]
 D --> E[1056 doğrulama ve F2 eşiği]
 E --> F[1057 nihai test]
 E --> G[Pipeline ve TreeSHAP]
 G --> H[Streamlit ve CLI]
```

`python main.py --stage` sonrasında validate, preprocess, eda, features, baseline, xgboost, optimize, evaluate, explain veya all kullanılır. İlk all çalışması maliyetlidir. Optimize yerel model ve sonuç tablosu varsa aramayı atlar. [XGBoost](docs/XGBOOST_THEORY.md) her adımda gradyan ve Hessian ile düzenlileştirilmiş bir düzeltme öğrenir. [Arama](docs/HYPERPARAMETER_OPTIMIZATION.md) yalnız eğitim verisini kullanır.

## Test sonuçları

|Model|AP|ROC-AUC|F1 (0,50)|
|---|---:|---:|---:|
|optimized|0.6673|0.8422|0.5667|
|gradient_boosting|0.6610|0.8343|0.5432|
|logistic_regression|0.6576|0.8447|0.5968|
|default|0.6154|0.8114|0.5202|
|random_forest|0.6153|0.8176|0.5380|
|weighted|0.6151|0.8140|0.5898|
|gaussian_nb|0.6091|0.8066|0.5830|
|knn|0.5980|0.8195|0.5541|
|decision_tree|0.5927|0.8089|0.5545|
|engineered|0.5874|0.8026|0.5123|
|dummy|0.2658|0.5000|0.0000|

Doğrulamada seçilen 0,10 eşiğinde optimize model 262 kaybı belirledi, 19’unu kaçırdı ve 378 yanlış alarm verdi. Bu eşiğin ticari yararı maliyet ve müdahale deneyi gerektirir. [Hata analizi](docs/ERROR_ANALYSIS.md) · [Sınırlılıklar](docs/FINAL_EVALUATION.md)

![ROC, PR ve hata karşılaştırması](reports/figures/evaluation/comparison.png)

![Doğrulama kümesinde SHAP katkıları](reports/figures/shap/summary.png)

## Proje düzeni

src/telecom_churn modelleme ve tahmin kodunu, configs deney ayarlarını, notebooks dokuz analizi, dashboard arayüzü, reports ölçümleri ve tests otomatik kontrolleri içerir. [Test raporu](docs/TEST_REPORT.md) · [IBM verisi](docs/DATASET.md) · [SHAP kaynakları](docs/SHAP_THEORY.md) · [Akademik kaynakça](deliverables/academic-report/XGBoost_Akademik_Rapor.pdf)

