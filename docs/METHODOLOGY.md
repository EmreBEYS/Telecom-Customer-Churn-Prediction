# Yöntem

Ham veri şema doğrulamasından sonra stratified %70/%15/%15 bölünür. Öğrenilen tüm imputing/encoding adımları yalnız eğitim üzerinde fit edilir. EDA eğitim verisiyle, model seçimi eğitim ve doğrulama ile yürütülür; test kümesi v0.6.0 boyunca saklıdır. Ana seçim metriği sınıf dengesizliğine uygun Average Precision'dır.

