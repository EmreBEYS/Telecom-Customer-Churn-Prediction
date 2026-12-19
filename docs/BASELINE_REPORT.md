# Referans Model Raporu

Dummy, Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, KNN ve GaussianNB aynı eğitim/doğrulama bölmeleriyle değerlendirilir. Beş katlı stratified CV yalnızca eğitim verisinde yürür; ön işlem her fold içinde yeniden öğrenilir. Ana karşılaştırma ölçütleri Average Precision, ROC-AUC, F1 ve recall'dır. Test bölümü kullanılmaz. Gerçek sonuçlar `reports/metrics/baseline_metrics.*` altında pipeline tarafından oluşturulur.

