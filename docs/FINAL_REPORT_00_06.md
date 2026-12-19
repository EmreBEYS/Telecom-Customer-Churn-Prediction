# Sprint 00-01–00-06 Final Doğrulama Raporu

## Veri ve bölmeler

- Veri: IBM Telco Customer Churn, 7.043 satır × 21 sütun
- SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`
- `TotalCharges` sayısallaştırmasında 11 boş değer; pipeline içinde eğitim medyanıyla tamamlanır
- Eğitim/doğrulama/test: 4.930 / 1.056 / 1.057
- Alan öznitelikleri: 10; genişletilmiş model girdisi `customerID` hariç 29 ham alan
- Nihai test kümesi model seçimi veya raporlanan metrikler için kullanılmadı

## Doğrulama performansı

| Model/deney | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 0,8021 | 0,6578 | 0,5286 | 0,5861 | 0,8478 | **0,6406** |
| Logistic Regression | 0,8059 | 0,6459 | 0,5929 | **0,6182** | 0,8453 | 0,6307 |
| Decision Tree | 0,7822 | 0,5906 | 0,5821 | 0,5863 | 0,8359 | 0,6136 |
| Random Forest | 0,7831 | 0,6076 | 0,5143 | 0,5571 | 0,8206 | 0,5877 |
| GaussianNB | 0,6913 | 0,4559 | **0,8500** | 0,5935 | 0,8076 | 0,5817 |
| KNN | 0,7784 | 0,5777 | 0,6107 | 0,5938 | 0,8254 | 0,5759 |
| Dummy | 0,7348 | 0 | 0 | 0 | 0,5000 | 0,2652 |
| XGBoost yapılandırılmış + genişletilmiş | 0,7822 | 0,6050 | 0,5143 | 0,5560 | 0,8319 | **0,6171** |
| XGBoost yapılandırılmış + orijinal | 0,7850 | 0,6100 | 0,5250 | 0,5643 | 0,8299 | 0,6161 |
| XGBoost ağırlıklı + genişletilmiş | 0,7519 | 0,5236 | 0,7143 | **0,6042** | 0,8303 | 0,6132 |
| XGBoost varsayılan + orijinal | 0,7746 | 0,5882 | 0,5000 | 0,5405 | 0,8191 | 0,6057 |

Ana ölçüt Average Precision'a göre genel lider Gradient Boosting (0,6406), XGBoost deneyleri içinde lider yapılandırılmış/genişletilmiş modeldir (0,6171). Ağırlıklı XGBoost recall'u 0,7143'e yükseltirken precision ve accuracy düşürmüştür.

## Overfitting ve öznitelik önemi

Seçilen XGBoost modelinde eğitim Average Precision 0,9491, doğrulama Average Precision 0,6171 ve fark 0,3320'dir. Bu belirgin overfitting işaretidir; v0.6.0 modeli final kabul edilmemeli, Sprint 00-07'de düzenlileştirme, ağaç derinliği ve erken durdurma doğrulama temelli ayarlanmalıdır.

Gain tabanlı ilk on öznitelik: `Contract_Month-to-month`, `IsMonthToMonth`, `InternetService_Fiber optic`, `OnlineSecurity_No`, `InternetService_DSL`, `TenureGroup_0-12`, `TechSupport_No`, `Contract_Two year`, `StreamingMovies_Yes`, `tenure`. Bu sıralama nedensel etki göstermez. `Contract_Month-to-month` ile `IsMonthToMonth` aynı bilgiyi tekrar ettiği için sonraki sprintte biri çıkarılarak karşılaştırılmalıdır.

## Kalite kapıları

- 36 otomatik test: 36 başarılı, 0 başarısız
- Ruff: hatasız
- Altı notebook: baştan sona hatasız çalıştırıldı
- `validate`, `preprocess`, `eda`, `features`, `baseline`, `xgboost`, `all`: çalıştırıldı
- Model kaydetme/yükleme tahminleri birebir aynı
- 20 PNG ve 20 SVG EDA grafiği üretildi
- Demo müşteri tahmini: churn olasılığı 0,8064, yüksek risk

Risk eşikleri yalnız demo amaçlıdır; doğrulanmış ticari karar kuralları değildir. Ham veri ve büyük referans model dosyaları Git dışında tutulur.
