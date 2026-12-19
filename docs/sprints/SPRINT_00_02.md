# Sprint 00-02 — Veri Temizleme ve Ön İşleme

`TotalCharges` sayısallaştırıldı; boş değerler yalnızca eğitim verisinden öğrenilen medyanla tamamlanır. `customerID` model matrisinden çıkarılır, hedef 0/1 kodlanır ve `SeniorCitizen` kategorik ele alınır. Veri önce stratified %70/%15/%15 bölünür. OneHotEncoder bilinmeyen kategorileri yok sayar; doğrusal modeller ölçeklenir, ağaç modelleri için ölçekleme kapatılabilir.

