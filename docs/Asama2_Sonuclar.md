# Aşama 2: Rakipler (4 bağımsız test akışı × 90 gün)

> **Düzeltme (Aşama 5):** Bu belgede EDF "elle yazılabilecek en güçlü sezgisel" olarak geçer. Sonradan EDF'nin yük zamanlamasını saat bazlı batarya programıyla birleştiren bir kural 4.584,0 TL/gün ile EDF'den (4.659,8) iyi çıktı; en güçlü kural odur. Güncel tablo: `Notlar.md`.


Çalıştırma: `python -m mikro_sebeke.deney_asama2 --cikti cikti_v3` (~3 dk, 4 işlemci). Ham tablolar `cikti_v3/` içinde.
Ayar yeri: eşik/EDF ızgarası ve MPC terminal değeri **doğrulama akışında** (tohum 2000, 60 gün; MPC için ilk 20 gün). Test akışları (3000–3003) ayar sırasında görülmedi. Eşik, EDF ve MPC **aynı kalkan ayarıyla** (tepe + teslim) çalışır; "Kontrolsüz (kalkansız)" kalkansızdır.

## Ortalama sonuç (TL/gün, düşük iyi)

| Yöntem | Toplam | Fatura | Tepe cezası | Yıpranma | Tepe kW | Kontrolsüze göre kazanç | EV hedef | Geciken iş |
|---|---|---|---|---|---|---|---|---|
| Kontrolsüz (kalkansız) | 4.975,4 | 4.260,4 | 715,0 | 0 | 214,5 | 0 | %100 | 0 |
| Kontrolsüz + kalkanlar | 4.775,9 | 4.271,7 | 504,2 | 0 | 151,3 | 199,5 | %100 | 0 |
| Eşik kuralı (ayarlı) | 4.698,9 | 4.111,5 | 537,5 | 49,9 | 161,3 | 276,5 | %100 | 0 |
| EDF zamanlayıcı (ayarlı) | 4.659,5 | 4.085,6 | 509,5 | 64,4 | 152,9 | 315,9 | %100 | 0 |
| **MPC (MILP, 24 saat)** | **4.494,4** | 3.891,0 | 467,2 | 136,1 | 140,2 | 481,0 | %100 | 0 |
| Üst sınır (LP, mükemmel bilgi) | 4.331,7 | | | | 118,5 | 643,7 | | |

Akış bazında toplam:

| Yöntem | 3000 | 3001 | 3002 | 3003 |
|---|---|---|---|---|
| Kontrolsüz (kalkansız) | 4.948,0 | 4.928,9 | 5.004,9 | 5.019,8 |
| Kontrolsüz + kalkanlar | 4.725,7 | 4.761,1 | 4.801,8 | 4.815,2 |
| Eşik kuralı | 4.659,8 | 4.696,8 | 4.676,9 | 4.762,1 |
| EDF zamanlayıcı | 4.638,5 | 4.637,5 | 4.642,7 | 4.719,5 |
| MPC | 4.470,3 | 4.465,6 | 4.482,6 | 4.559,1 |
| Üst sınır | 4.323,8 | 4.302,5 | 4.322,0 | 4.378,4 |

Ayarlanan parametreler (`cikti_v3/asama2_ayarlar.json`): eşik kuralı ucuz 2,2 / pahalı 4,0 / yarım şarj / yarım deşarj; EDF eşik 3,4, marj 4 saat, tavan 175 kW, batarya ucuz 2,0 / pahalı 3,5; MPC terminal batarya değeri 3,0 TL/kWh. MPC çözüm hatası: 0.

## Ne söylüyor?

- Üst sınır ile kontrolsüz arası **644 TL/gün** "alınabilir kazanç". EDF bunun **%49**'unu, MPC **%75**'ini alıyor. Kalan ~163 TL (MPC ile sınır arası) büyük ölçüde geleceği (yarınki fiyat, gelecek araç varışları) bilmemekten gelir.
- **Çıta yüksek:** ayarlı eşik kuralı bile kontrolsüzden günde 277 TL (%5,6), EDF 316 TL (%6,4) ucuz. Ajan için gerçek rakip EDF (en iyi elle yazılan sezgisel) ve MPC (sahada baskın yöntem). Önceki projede ajanın kuralı geçtiği marj %0,25'ti; bu çıta orada ölçülenin çok üstünde bir fark taşıyor.
- Tüm yöntemler hizmeti korudu (EV hedefi %100, geciken iş 0). Fark sadece maliyette, "ucuz ama hizmeti bozan" bir çözüm yok.
- MPC bataryayı en çok kullanıyor (yıpranma 136 TL) ve faturayı en çok düşürüyor; kural ve EDF bataryayı az kullanıyor.
- Tepe cezası: kalkanlar tek başına 211 TL düşürüyor (715 → 504). Yani kontrolsüze göre kazancın büyük kısmı kalkandan geliyor ve bu **kural/EDF/MPC/ajan hepsinde ortak** olacak.

## Dürüstlük notları

- **Üst sınır bir LP gevşetmesidir** (makineler kesirli, yıpranma alttan yaklaşık): gerçek bir politikanın ulaşamayacağı bir tavan. İlk ayda başlangıç bataryası bedava (tüm yöntemler için aynı).
- **MPC bilgisi sınırlı:** gelecek araç varışlarını bilmez, fiyat/yük/GES'i nominal profil ve bugünkü gözlenen orandan tahmin eder; gün-öncesi tahmin yok (o Aşama 4'te bilgi kademesi olarak eklenecek). MPC'nin terminal batarya değeri {1, 2, 3} ızgarasından seçildi; sonradan doğrulama akışında {4, 5, 6} denendi: 4,0 değeri 15 TL/gün iyi çıktı, 5,0 daha kötü (gürültü düzeyi, <%0,4), sıralamayı değiştirmez, yeniden koşturulmadı.
- **EDF ve eşik kuralı** ızgara aramasıyla ayarlandı (doğrulama akışında). Test akışlarında EDF eşik kuralını 4 akışın 4'ünde geçti.
- Tüm yöntemlerin ortak kalkan ayarı: `tepe_kalkani=True, teslim_kalkani=True`.
