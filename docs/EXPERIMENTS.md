# Deneyler

Tüm deneyler aynı `random_state=42` bölmeleri ve aynı stratified fold stratejisini kullanır. `scale_pos_weight`, yalnız ilgili eğitim bölümündeki negatif/pozitif oranıdır. Eşik başlangıçta 0,50'dir. GridSearchCV, RandomizedSearchCV, Optuna ve SHAP kapsam dışıdır; sırasıyla Sprint 00-07 ve 00-09'a bırakılmıştır.

