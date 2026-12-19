# XGBoost: Kuram ve Uygulama

## Topluluk öğrenmesi

Bagging, modelleri paralel örneklemler üzerinde eğitip varyansı düşürür; Random Forest buna rastgele sütun seçimi ekler. Boosting ise zayıf öğrenicileri ardışık kurar. AdaBoost yanlış sınıflanan gözlemlerin ağırlığını artırırken Gradient Boosting kayıp fonksiyonunun negatif gradyanını izler. XGBoost, ikinci derece bilgiyi, düzenlileştirmeyi, budamayı, satır/sütun örneklemeyi ve etkili histogram algoritmalarını birleştirir.

İkili problemde skorun olasılığa dönüşümü $p_i=\sigma(\hat y_i)=1/(1+e^{-\hat y_i})$ ve çapraz entropi kaybı $l_i=-[y_i\log p_i+(1-y_i)\log(1-p_i)]$ olur. Yeni ağaç $f_t$ için amaç:

$$\mathcal L^{(t)}\approx\sum_i[g_i f_t(x_i)+\tfrac12 h_i f_t(x_i)^2]+\gamma T+\tfrac12\lambda\sum_jw_j^2+\alpha\sum_j|w_j|$$

Burada $g_i=\partial l/\partial\hat y=p_i-y_i$ gradyan, $h_i=\partial^2l/\partial\hat y^2=p_i(1-p_i)$ Hessian, $T$ yaprak sayısı; $\gamma$, $\lambda$ ve $\alpha$ sırasıyla bölünme, L2 ve L1 cezalarıdır. Bir yaprağın optimum ağırlığı (L1 yokken) $w_j^*=-G_j/(H_j+\lambda)$; bölünme kazancı

$$Gain=\tfrac12[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}]-\gamma$$

olur. `learning_rate` ağaç katkısını küçültür; `subsample` ve `colsample_bytree` çeşitlilik sağlar; `min_child_weight`, `gamma`, sığ ağaçlar ve düzenlileştirme overfitting'i sınırlar. Eksik değerler, her bölünmede öğrenilen varsayılan yöne gönderilir. Avantajları doğruluk, hız ve eksik-değer desteği; dezavantajları hiperparametre duyarlılığı, açıklama güçlüğü ve küçük veride overfitting riskidir. Önem skorları nedensel etki değildir.

## Sekiz kayıtlık elle örnek

Etiketler `[0,0,0,0,1,1,1,1]`, başlangıç skoru 0 ve $p=0.5$ olsun. Her kayıt için $h=0.25$; ilk dörtte $g=0.5$, son dörtte $g=-0.5$ olur. Ortadan bölme ve $\lambda=1$ ile sol yaprak $-2/(1+1)=-1$, sağ yaprak $+1$; kazanç $2$'dir. Öğrenme oranı $0.1$ ise yeni skorlar $-0.1/+0.1$, olasılıklar yaklaşık $0.4750/0.5250$ olur ve toplam log-loss azalır. Bu hesap `manual_boosting_example` ile Python'da doğrulanır.

## Kaynakça

- Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD. https://arxiv.org/abs/1603.02754
- XGBoost Developers. *XGBoost Documentation*. https://xgboost.readthedocs.io/

