# Sunum için soru-cevap notu (son sürüm: işleri kendisi yöneten ajan)

Kod açılmayacak; bu not slaytlara sığmayan ayrıntıları kısa cevaplarla toplar. Sayılar `cikti_v5/` dosyalarından.
Ayrıntılı özet: `docs/Notlar_v5.md`; veri ve dünya: `docs/Notlar_v4.md`, `veri/KAYNAKLAR.md`.

## 30 saniyelik özet
Bir iş yerinin elektrik maliyetini gerçek veriyle (EPİAŞ fiyatı 2016-2026, gerçek hava, bina ve şarj ölçümleri) simüle
ettim. Derin öğrenme ajanı işleri kendisi yönetiyor: her saat 8 şarj noktası, 3 makine, batarya ve soğuk depo için kararı
veriyor. 2023-2026'nın 1.400 gerçek test gününde mekanik kuraldan günde 192 TL (%2,7) ucuz, elle yazılmış
zamanlayıcıyı 4 yılın 4'ünde geçiyor, 2023 ve 2025'te optimizasyonu (MPC) da geçiyor ve hizmeti hiç bozmuyor.

## Ajan
**Ne karar veriyor?** Her saat 13 karar: her şarj noktası için "yetişmek için gereken en az güç / +1 kademe / +2 kademe /
tam güç"; her makine için "şimdi çalış / pay bitince çalış"; batarya modu (bekle, güvenli şarj, zirve kes, zirve kes +
güvenli şarj, yarım deşarj); depo hedef sıcaklığı (1,6-4,4 °C).

**"En az gereken" nedir?** Aritmetik: kalan enerji ÷ kalan süre. Aracın yetişmesini garanti eder; ne zaman fazladan şarj
edileceğine, hangi makinenin öne alınacağına ajan karar verir.

**Ağ nasıl?** 53 genel özellik → 256 → 256 (ortak gövde). Araç başı: gövde + o noktanın 7 özelliği → 128 → 4; 8 noktada aynı
ağ. Makine başı aynı fikir. Batarya ve depo başları. Dueling. 151.194 parametre ("dallanan DQN", Tavakoli vd. 2018).

**Ödül?** Her cihazın kendi fark ödülü (Wolpert ve Tumer 2002): "bu saatte ben çalışmasaydım fatura ve zirve cezası ne kadar
değişirdi" + kendi cezası (araç yarım kalırsa 10 TL/kWh, iş gecikirse 150 TL/saat, depo bant dışı 40 TL/°C·saat, batarya
yıpranması). Batarya ve depoda depolanan enerjinin değeri potansiyel olarak eklenir (Ng vd. 1999). Ölçüm her zaman
gerçek maliyetle.

**Nasıl öğreniyor?** Deneyim havuzu (300.000). Araç ve makine için hedef: o aracın ayrılana / işin bitene kadar gerçekte
ödediği toplam (Monte Carlo). Batarya ve depo için Double DQN (γ = 0,99).

**Öğretmenle başlama nedir?** Eğitimin ilk %40'ında kararların bir kısmı elle yazılmış kuraldan gelir (olasılık 1 → 0).
Ajan öğretmenin kararlarının gerçek sonuçlarını öğrenir; DQfD marj kaybı (Hester vd. 2018) sayesinde öğretmenden, kendi
değer tahmini açıkça daha iyi bir seçenek gösterdiğinde sapar. Sonra öğretmen tamamen devreden çıkar. AlphaGo da insan
oyunlarından başlayıp kendi oyunlarıyla onları geçmişti. Sonuç: ajan öğretmenini 4 yılın 4'ünde geçiyor.

## Eğitim
**Kaç epoch?** Bir bölüm = bir gün. 10.000 gün = eğitim yıllarının (2.192 gün) ~4,6 turu; 240.000 saatlik karar anı (her
birinde 13 cihaz), ~120.000 gradyan adımı (parti 128). Adam, öğrenme hızı 2·10⁻⁴. Keşif %10'dan %3'e.

**Ne kadar sürdü?** Tohum başına ~41 dakika, dizüstü bilgisayar, yalnız işlemci. 3 tohum. En iyi ağ 2022 doğrulama yılına
göre seçildi; test yıllarına hiç bakılmadı.

**Öğrenme eğrisi?** İlk 1.000 günde öğretmen düzeyine (7.163-7.185; öğretmen 7.186) geliyor, sonra onu geçiyor
(10.000. günde 7.152-7.172). Mekanik kural 2022'de 7.360.

**Geliştirme süreci?** Her adım bir problemi çözdü: cihaz ödülü (etkiler karışmasın), indirimsiz hedef (erteleme
yanlılığı olmasın), gerçekleşen maliyet (iyimser tahmin olmasın), yetişebilir seçenekler (hizmet %100), depolanan enerjinin
değeri (batarya ve depo geleceği görsün), öğretmenle başlama (iyi bir yerden başla, sonra geç). Hepsi 2022'de denendi.

## Sonuç
**Tablo (test, TL/gün):** mekanik kural 7.105; tablo ajanı 6.971; akıllı kural 6.933; derin blok ajanı 6.917; **ajan
(işleri kendisi yönetir) 6.912** (3 tohum ort., ±9; en iyi tohum 6.905); MPC 6.869; üst sınır 6.539.

**Yıllara göre ajan:** 2023: 6.778, 2024: 7.220, 2025: 6.684, 2026: 6.978. Akıllı kuraldan her yıl, MPC'den 2023 ve 2025'te
ucuz.

**Kazanç nereden?** Zirveden ve iş kaydırmadan: sabah araç ve makine yükü 75 kW'tan ~42 kW'a yayıldı; batarya zirvede
boşalıyor; ay zirvesi 233 → 182 kW (gerçekçi yöntemler içinde en düşük); zirve cezası günde ~167 TL az; fatura ~57 TL az.

**Hizmet?** Araçların %100'ü hedefe doldu, geciken iş yok, depo bandı aşılmadı.

**MPC neden 2026'da önde?** 2026'da öğle-akşam fiyat farkı çok açıldı; MPC 24 saatlik planla yükleri öğleye yığıyor. Ajan
için sonraki adım: daha uzun ufuklu fiyat bilgisi ve daha uzun eğitim.

**Neden mekanik kural bataryayı kullanmıyor?** 2022'de en iyi saat programı "bataryayı kullanma" çıktı: gerçek fiyat farkı
gece al-akşam sat ticaretinin yıpranmasını karşılamıyor. Bataryanın değeri zirve kesmekte; ajan bunu yapıyor.

## Veri ve güvenilirlik
Veri soruları için `Sunum_Soru_Cevap_v4.md` (fiyatın ölçeklenmesi, 14:00 kuralı, takvim eşleme, lisanslar).
Tekrarlanabilirlik: `python -m mikro_sebeke.deney_v4 --asama hepsi`, sonra `python -m mikro_sebeke.deney_v5 --asama hepsi`;
sabit tohumlar; 76 test. Gerçek bir iş yerine geçişte önce öneri modunda, gerçek ölçümle doğrulanmalı. Makine işleri ve
depo parametreleri model, ceza değerleri varsayımdır.
