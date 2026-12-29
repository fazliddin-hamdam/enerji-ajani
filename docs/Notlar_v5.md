# v5 notları: işleri kendisi yöneten derin ajan (son sürüm)

Bu belge projenin son halidir. Veri ve dünya v4 ile aynıdır (`Notlar_v4.md`, `veri/KAYNAKLAR.md`). Sayılar `cikti_v5/`
dosyalarından; yeniden üretmek için önce `python -m mikro_sebeke.deney_v4 --asama hepsi`, sonra
`python -m mikro_sebeke.deney_v5 --asama hepsi` (~45 dk).

## Özet

Derin öğrenme ajanı iş yerini **kendisi yönetiyor**: her saat 8 şarj noktası, 3 makine, batarya ve soğuk depo için kararı
veriyor; elle yazılmış bir zamanlayıcı yok. 2023 – Ekim 2026'nın 1.400 gerçek test gününde:

- mekanik kuraldan günde **192 TL (%2,7)** ucuz,
- elle yazılmış zamanlayıcıyı (akıllı kural) **4 yılın 4'ünde** geçiyor,
- 2023 ve 2025'te optimizasyon yöntemini (MPC) de geçiyor,
- gerçekçi yöntemler içinde **en düşük ay zirvesi** (182 kW),
- hizmet **%100**: araçların hepsi doldu, geciken iş yok, depo bandı aşılmadı,
- 3 tohum arasındaki fark yalnızca ±9 TL/gün.

## Sonuç (test 2023-01-01 … 2026-10-31, TL/gün)

| Yöntem | Toplam | Mekanik kurala göre | Fatura | Zirve cezası | Yıpranma | Hizmet cezası | Ay zirvesi (kW) |
|---|---|---|---|---|---|---|---|
| Mekanik kural (saat programı) | 7.104,7 | — | 6.338 | 766 | 0 | 0 | 233 |
| Ajan: tablo, zamanlayıcının ayarını seçer | 6.971,2 | −133 | 6.303 | 616 | 41 | 11 | 188 |
| Akıllı kural (elle yazılmış zamanlayıcı) | 6.933,2 | −171 | 6.283 | 643 | 3 | 3 | 196 |
| Ajan: derin blok, zamanlayıcının ayarını seçer | 6.917,4 | −187 | 6.233 | 662 | 12 | 9 | 202 |
| **Ajan: işleri kendisi yönetir (3 tohum ort.)** | **6.912,5 ± 8,8** | **−192** | 6.281 | **599** | 32 | **0** | **182** |
| Ajan: işleri kendisi yönetir (doğrulamada en iyi) | 6.904,7 | −200 | 6.280 | 587 | 38 | 0 | 179 |
| MPC (24 saatlik optimizasyon) | 6.869,3 | −235 | 5.977 | 806 | 64 | 22 | 245 |
| Üst sınır (yarını bilen ideal plan) | 6.539,3 | −565 | | | | | 141 |

Yıllara göre (TL/gün):

| | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|
| Mekanik kural | 6.964 | 7.402 | 6.894 | 7.168 |
| Akıllı kural | 6.791 | 7.232 | 6.704 | 7.020 |
| **Ajan: işleri kendisi yönetir** | **6.778** | **7.220** | **6.684** | **6.978** |
| MPC | 6.805 | 7.209 | 6.712 | 6.726 |

## Ajan ne yapıyor?

2025 iş günleri ortalaması (`cikti_v5/profil_2025.json`):
- Araç + makine yükü sabah 08'de 75 kW'tan en fazla ~42 kW'a yayıldı; işler öğleden sonraya kaydırıldı.
- Batarya gece ve öğleden sonra doluyor, sabah ve öğle zirvelerinde boşalıyor (zirve kesme).
- Şebekeden çekilen günlük tepe ortalaması 150 kW'tan 111 kW'a indi; ay zirvesi 233 → 182 kW.

## Ajan

| | |
|---|---|
| Karar | Her saat 13 karar. 8 şarj noktası: yetişmek için gereken en az güç / +1 kademe / +2 kademe / tam güç. 3 makine: şimdi çalış / pay bitince çalış. Batarya: bekle / güvenli şarj / zirve kes / zirve kes + güvenli şarj / yarım deşarj. Depo: termostat hedefi 1,6–4,4 °C. "En az gereken" yalnızca aritmetik (kalan enerji ÷ kalan süre). |
| Ağ | 53 genel özellik → 256 → 256; araç başı ([gövde, o noktanın 7 özelliği] → 128 → 4; 8 noktada aynı ağ), makine başı (aynı fikir), batarya ve depo başları; dueling. 151.194 parametre. |
| Ödül | Her cihazın kendi **fark ödülü** (Wolpert ve Tumer 2002): "bu saatte ben çalışmasaydım fatura ve zirve cezası ne kadar değişirdi" + kendi cezası. Batarya ve depoda depolanan enerjinin değeri potansiyel tabanlı şekillendirmeyle eklenir (Ng vd. 1999; en iyi politikayı değiştirmez). Ölçüm her zaman gerçek maliyetle. |
| Öğrenme | Araç ve makine: o aracın ayrılana / işin bitene kadar gerçekleşen toplam (Monte Carlo). Batarya ve depo: Double DQN (γ = 0,99). |
| Öğretmenle başlama | Eğitimin ilk %40'ında kararların bir kısmı akıllı kuraldan gelir (olasılık 1 → 0), sonra ajan tamamen kendi kararlarıyla devam eder. DQfD marj kaybı (Hester vd. 2018): ajan öğretmenden, kendi değer tahmini açıkça daha iyi bir seçenek gösterdiğinde sapar. Sonuç: öğretmenini 4 yılın 4'ünde geçiyor. |
| Eğitim | 10.000 gün (eğitim yılları ~4,6 tur) = 240.000 saatlik karar; Adam 2·10⁻⁴; parti 128; havuz 300.000; tohum başına ~41 dk (dizüstü, yalnız işlemci); 3 tohum; en iyi ağ 2022 doğrulama yılına göre. |

Doğrulama yılında (2022) öğrenme eğrisi: ilk 1.000 günde 7.163–7.185 TL/gün (öğretmen 7.186), 10.000. günde
7.152–7.172. Mekanik kural 2022'de 7.360.

## Geliştirme süreci (hepsi 2022 doğrulama yılında)

| Adım | Çözdüğü problem |
|---|---|
| Her cihaza kendi ödülü (fark ödülü) | 13 kararın etkisi tek ortak ödülde birbirine karışıyordu |
| Araç ve makinede indirimsiz hedef | İndirim, ajana "sonra ödemek ucuz" gösteriyordu |
| Gerçekleşen maliyeti hedef almak (Monte Carlo) | Kendi tahminine dayanan hedefin iyimserliği |
| Yetişebilir seçenekler (en az gereken + ek kademe) | Hizmet %100 oldu, ajan zamanlamaya odaklandı |
| Depolanan enerjinin değeri | Batarya ve depo kararlarının faydası günler sonra geliyordu |
| Öğretmenle başlama + marj kaybı | Ajan iyi bir yerden başlayıp öğretmenini geçti |

Model düzeltmesi: soğuk depo fiziksel olarak −5 °C'nin altına inemez (kuralların ve MPC'nin sonuçlarını değiştirmedi).

## Sonraki adımlar

- MPC'nin 2026'daki üstünlüğü (öğle–akşam fiyat farkının açılması): ajana daha uzun ufuklu fiyat bilgisi ve daha uzun eğitim.
- Üst sınıra kalan pay: öğrenme ile optimizasyonu birleştirmek (ör. MPC'ye ajanın öğrendiği değerleri vermek).
- Gerçek bir iş yerinin kendi verisiyle, önce öneri modunda doğrulama.
- Varsayımlar: makine işleri ve depo parametreleri model; ceza değerleri varsayım.
