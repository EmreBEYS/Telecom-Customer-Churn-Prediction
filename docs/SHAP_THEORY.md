# Kararın açıklanması

Birçok ağacın ortak kararını doğrudan okumak zor olduğundan model bir kara kutu gibi davranabilir. Açıklanabilir yapay zekâ, tekil kararları ve genel örüntüleri inceler. Oyun teorisinde oyuncular özellikler, koalisyon değeri $v(S)$ ise bilinen özelliklerle beklenen çıktıdır. Shapley değeri tüm giriş sıralarında marjinal katkının ortalamasıdır.

$$\phi_i=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!(n-|S|-1)!}{n!}[v(S\cup\{i\})-v(S)]$$

Başlangıç 0, A tek başına 2, B tek başına 1 ve birlikte 5 ise A için (2+4)/2=3, B için (1+3)/2=2 bulunur. TreeSHAP ağaç yollarından yararlanarak bu hesabı hızlandırır. Yerel katkılar taban değere eklenir. $f(x)=\phi_0+\sum_i\phi_i$ burada log-odds ölçeğindedir. Olasılık $1/(1+e^{-f(x)})$ ile bulunur. Genel önem ortalama mutlak katkıdır ve yönü göstermez.

[Lundberg ve Lee, 2017](https://arxiv.org/abs/1705.07874) · [Lundberg ve diğerleri, TreeSHAP](https://arxiv.org/abs/1802.03888)
