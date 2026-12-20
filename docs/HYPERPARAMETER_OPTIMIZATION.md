# Hiperparametre seçimi

4.930 eğitim kaydında beş katlı tabakalı AP kullanıldı. Her katlamada medyan ve kategoriler yeniden öğrenildi. 00-06 ağırlıklı CV hesabında tüm eğitim sınıflarının oranı kullanılıyordu. Düzeltilen sınıflandırıcı her fit çağrısında oranı yeniler. Test kayıtları her iki aramanın dışında kaldı.

40 adaylı rastgele arama 0,67286, TPE 0,67246 ortalama AP verdi. Fark çok küçük. 50 TPE denemesinin 23'ü tamamlandı, 27'si ara AP ile durduruldu. Rastgele aramanın seçtiği modelin doğrulama AP değeri 0,64595 oldu. Orijinal varsayılan modelde 0,60569, aynı genişletilmiş girdilerle varsayılan modelde 0,59475 ölçüldü. Ağırlıklandırma optimize modelde AP'yi 0,63154'e düşürdü.

[Dokuz karşılaştırma grafiği](../reports/figures/optimization/search.png) için scripts/optimization_plots.py çalıştırılır. Süre tek fit içindir. Eski sonuçlarda CV dahildir. SQLite ve arama önbelleği yereldir. Yeni veri veya yapılandırma için temiz çalışma kopyası kullanın.
