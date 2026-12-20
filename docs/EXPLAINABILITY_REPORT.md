# Yerel ve genel açıklamalar

Doğrulamada abonelik süresi ortalama 0,383 mutlak katkı ve 22 bölünmeyle öne çıktı. Aylık sözleşme kuklası tek bölünmede 418,5 gain aldı. Gain ortalama kazancı, weight kullanım sayısını, cover Hessian toplamının ortalamasını ölçer. Permütasyon AP kaybını ölçer. Birbirini tekrarlayan sözleşme sütunları ve tek tek karıştırılan kuklalar bu ölçüleri etkiler. Etkileşim tablosu ilk 100 doğrulama satırına aittir.

|Örnek|Gerçek/tahmin|Risk|Yorum|
|---|---|---|---|
|Yüksek|1/1|%91,45|Süre katkısı yaş göstergesinin azaltıcı etkisini aştı.|
|Düşük|0/0|%1,33|Hizmet başına ücret artırsa da aylık sözleşme göstergesi riski düşürdü.|
|Sınır|1/1|%10,01|Aylık sözleşme artırdı, fiber göstergesi azalttı. Karar eşiğe çok yakın.|
|Yanlış pozitif|0/1|%84,02|Süre katkısı güçlü olsa da müşteri kaldı. Çoklu hat göstergesi ters yönde çalıştı.|
|Yanlış negatif|1/0|%2,09|Sözleşme etkisi çoklu hat katkısını bastırdı. Düşük puan kaybı dışlamaz.|

[Grafikler](../reports/figures/shap)
