# Aşama 3 notları: A planı (güç bütçesi + EDF dağıtıcı) — ara durum

Tüm sayılar **doğrulama akışında** (tohum 2000, 60 gün, TL/gün, gerçek dünya + iki kalkan), tek tohum, Q-Learning. Test akışlarına henüz dokunulmadı. Karşılaştırma için aynı 60 günde:

| Referans | TL/gün |
|---|---|
| Kontrolsüz + kalkanlar | 4.640 |
| Sabit eylem "bütçe 90 kW, batarya bekle" | 4.643 |
| Aynı 24 eylem uzayında elle yazılmış fiyat kuralı (2,6/3,5 + batarya) | **4.567** |
| Ayarlı eşik kuralı / ayarlı EDF | 4.531 / 4.519 |

## Önce ifade gücü kontrolü

Ajan kötü çıkınca ilk soru "eylem uzayı yetersiz mi?" idi. Cevap **hayır**: aynı 24 eylemle elle yazılmış basit bir fiyat kuralı 4.567'ye iniyor. Yani kötü sonuç öğrenmeden geliyor.

## Denenenler (50k gün, tek tohum, doğrulama)

İlk ajan (16.200 durum x 24 eylem, γ=0,95): **4.851–4.864**. Sabit bir eylemden ve kontrolsüz+kalkandan *kötü*.

| Deneme | Sonuç | Yorum |
|---|---|---|
| 200k gün, öğrenme hızı, yıpranma çarpanı | 4.804–4.831 | Etkisiz |
| γ 0,9 / 0,99 / 0,995 / 1,0 | 4.902 / 4.776 / 4.821 / 4.755 | Yüksek γ yardım ediyor (erteleme "ucuz" görünmüyor) ama gürültülü; γ=1 sürekli görevde ilkesel değil |
| Ay başı tepeyi 150/120 kW'tan başlatmak (ödül gürültüsü) | 4.780 / 4.774 | Etkisiz |
| Tepe cezasını ödülden çıkarmak (×0) | 4.816 | Ödül gürültüsü sorun değil |
| Tablo boyutu: orta (1.620 durum) 24 / 12 eylem | 4.769 / 4.794 | Etkisiz; hücre başı medyan 2–5 ziyaret |
| Tablo boyutu: küçük (108 durum) 24 / 12 eylem | **4.688** / 4.751 | En iyi, ama hâlâ sabit eylemin (4.643) ve fiyat kuralının (4.567) gerisinde |

Okuma: ziyaret azlığı gerçek bir etken (tablo küçüldükçe iyileşiyor), tek etken değil. 108 durumda hücre başı ~37 ziyaret var, ama fiyat kuralını (aynı durum bilgisiyle ifade edilebilir) bulamıyor.

Tablo-ziyaret tespiti plan §4'ün uyarısını doğruluyor: durum sayısı büyüdükçe denenen hücre oranı düşüyor (16.200 durumda %10, 1.620'de %23–29, 108'de %67–74).

## Bulgu: saat-başı ajan yanlış tasarımdı; hiyerarşiyi kısaltmak zararı kapattı

Q değerleri ~+400…690 TL iken eylemler arası farklar 1–5 TL. Anlamlı kararlarda (gündüz, orta/yüksek fiyat) Q(bütçe 90) ≈ Q(bütçe 0): ajan neredeyse yazı-tura atıyordu, pahalıda batarya şarjı gibi rastgele eylemler yiyordu. Erteleme kararının bedeli saatler sonra ödendiği için kredi atama hem uzun hem gürültülüydü. Denenip **işe yaramayanlar** (hepsi saat-başı tasarım, doğrulama 60 gün): ödül gürültüsünü azaltmak (ay başı tepe ayarı, tepe cezasını ödülden çıkarmak), indirimsiz (diferansiyel) Q-Learning, tablo boyutu, topluluk (5 tablo), 150k gün. Hepsi 4.690–4.890; sabit "bütçe 90" eyleminden (4.643) bile kötü.

**İşe yarayan:** *blok ajanı* (`mikro_sebeke/blok_ajan.py`). Ajan 6 saatte bir 12 hazır EDF ayarından (eşik x güç tavanı) birini seçer, alt düzeyde EDF çalışır, ödül bloğun 6 saatlik toplamıdır. Doğrulama: saat-başı 4.690–4.775 → blok ajanı **4.546–4.563**, tohumlar arası fark ~10 TL (saat-başında 30–50). Ama aynı doğrulamada sabit çapa EDF ayarı 4.521, Aşama 2'nin ayarlı EDF'si 4.519. Temkinli açgözlü (çapadan yalnızca Q farkı > 40 TL ise sap) 4.533'e kadar iniyor, yani çapaya yaklaşıyor, geçmiyor.

## Resmi test sonucu (4 akış x 90 gün, 5 tohum, TL/gün)

| Yöntem | Toplam | Fatura | Tepe cezası | Yıpranma | EV hedef | Geciken iş |
|---|---|---|---|---|---|---|
| Kontrolsüz + kalkanlar (Aşama 2) | 4.775,9 | 4.271,7 | 504,2 | 0 | %100 | 0 |
| Eşik kuralı (ayarlı) | 4.698,9 | 4.111,5 | 537,5 | 49,9 | %100 | 0 |
| **EDF zamanlayıcı (ayarlı)** | **4.659,5** | 4.085,6 | 509,5 | 64,4 | %100 | 0 |
| Blok ajanı Q-Learning, tek ajan (düz) | 4.675,5 ± 10,2 | 4.103,2 | 508,3 | 64,0 | %100 | 0 |
| Blok ajanı Q-Learning, topluluk (düz) | 4.674,6 | 4.098,0 | 512,4 | 64,2 | %100 | 0 |
| Blok ajanı Q-Learning, tek ajan (temkinli) | 4.667,6 ± 12,2 | 4.096,7 | 506,9 | 64,0 | %100 | 0 |
| Blok ajanı Q-Learning, topluluk (temkinli) | 4.677,4 | 4.100,9 | 512,4 | 64,2 | %100 | 0 |
| Blok ajanı SARSA, tek ajan (düz / temkinli) | 4.673,2 / 4.669,7 | 4.102,8 / 4.098,6 | 506,6 / 507,2 | 63,8 / 63,9 | %100 | 0 |
| Blok ajanı SARSA, topluluk (düz / temkinli) | 4.673,7 / 4.672,1 | | | | %100 | 0 |
| MPC (Aşama 2) | 4.494,4 | 3.891,0 | 467,2 | 136,1 | %100 | 0 |
| Üst sınır (LP) | 4.331,7 | | | | | |

Akış bazında EDF: 4.638,5 / 4.637,5 / 4.642,7 / 4.719,5. Ajan EDF'yi 4 akışın **en fazla 1'inde** geçti (ölçüt: ≥3), MPC'yi hiçbirinde.

## Ön-yazılı ölçüte göre karar: **karşılanmadı**

- Ajan ayarlı EDF'nin **~8–18 TL/gün (%0,2–0,4)** gerisinde; kuralı geçemedi. Eşik kuralını (4.698,9) ise **~25–30 TL** geçiyor ve kontrolsüz+kalkanlardan **~100 TL** iyi.
- Hizmet kalitesi bozulmadı: EV hedefi %100, geciken iş 0.
- Topluluk bu tasarımda tek ajandan iyi değil (blok ajanında zaten tohum gürültüsü düşük).
- **Neden kuralı geçemiyor:** ajanın seçtiği ayar ailesi (EDF eşik x tavan) zaten Aşama 2'de doğrulama akışında ızgara aramasıyla ayarlanmış kuralı içeriyor; ajanın bağlama göre ayarı değiştirmesinin getirisi, tahmin gürültüsünü aşacak kadar büyük değil. Mevcut gözlemle (anlık fiyat, SoC, bekleyen iş) kural + ayar yeterince iyi.
- **B planı (cihaz başına ajanlar) yapılmadı.** Saat-başı tasarımın gürültü bulgusu, ortak ödüllü cihaz-başı ajanların daha da kötü olacağını düşündürüyor (kredi atama daha zor); ölçmedik, "beklenti" olarak işaretlendi.
- Kalan boşluk: kontrolsüze göre alınabilir kazancın (644 TL) ajan %**~48**'ini, EDF %49'unu, MPC %75'ini alıyor. MPC'nin farkı ileriye dönük plandan geliyor; ajanın bunu yakalaması için ileriye dair **bilgiye** ihtiyaç var (Aşama 4: gün-öncesi fiyat/PV ve gelecek araç varışı tahmini).
