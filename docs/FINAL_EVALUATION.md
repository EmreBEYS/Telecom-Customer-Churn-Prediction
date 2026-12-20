# Kilitli test

4.930 eğitim kaydıyla öğrenilen modeller 1.056 doğrulama kaydından ayrı tutuldu. Genişletme doğrulama AP değerini 0,64412'den 0,64595'e taşıdı. Ham olasılıklar korundu, ek kalibrasyon uygulanmadı. Güvenilirlik tablosu doğrulama verisindendir. Optimize XGBoost ve F2'yi en yüksek yapan 0,10 eşiği testten önce kaydedildi.

1.057 test kaydında AP 0,6673 oldu (1.000 bootstrap tekrarıyla %95 aralık 0,6083–0,7243). Gradient Boosting 0,6610 aldı. Bu fark kesin üstünlük kanıtı değildir. Karşılaştırma satırlarında eşik 0,50, son satırda doğrulamanın seçtiği eşik kullanıldı. Bayt sayısı bellekte serileştirilmiş pipeline boyutudur. Kayıtlı sonuçlar varsa evaluate testi yinelemez.
