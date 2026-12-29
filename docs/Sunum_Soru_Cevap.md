# Sunum için soru-cevap notu

Kod açılmayacak; bu not slaytlara sığmayan ayrıntıları kısa cevaplarla toplar. Tüm sayılar projedeki sonuç dosyalarından (`cikti_v3/`) ve koddan doğrulandı.

## 30 saniyelik özet
Bir iş yerinin elektrik faturasını tablo tabanlı yapay zekâ ile (Q-Learning, SARSA; derin öğrenme yok) düşürdük. Hiçbir güvenlik filtresi yokken ajan, saate bakan basit kuraldan günde yaklaşık 55 TL (%1) ucuz çıktı ve zirveyi 214 kW'tan 141 kW'a indirdi. Ama iyi yazılmış bir kural (%1) ve optimizasyon (%3) daha ucuz; yani ajan her zaman en iyisi değil.

## Eğitim
**Kaç epoch?** Tablo yöntemlerinde "epoch" yerine "bölüm" (episode) denir. Bir bölüm = bir sanal gün. Her ajan 50.000 gün yaşadı; 5 ajan var, toplam 250.000 gün. Ajan başına 1,2 milyon saatlik adım ve 300.000 karar (4 saatte bir).

**Hangi ayarlar?** Keşif ε: %100 ile başlar, ilk 25.000 günde %5'e iner, sonra %5. Öğrenme hızı α: 0,3 ile başlar, bir hücre denendikçe azalır, en az 0,01. Gelecek ağırlığı γ = 0,9 (4 saatlik blok başına).

**Ne kadar sürdü, hangi bilgisayar?** Ajan başına yaklaşık 1,5 dakika; sıradan bir bilgisayar, yalnızca işlemci.

**Q-Learning nedir?** Ajan her kararın değerini bir tabloya yazar. Güncelleme: yeni değer = eski değer + α × (4 saatlik ödül + γ × sonraki durumdaki en iyi değer − eski değer). SARSA'da "en iyi değer" yerine gerçekten seçilen sonraki karar kullanılır. İkisi de denendi, sonuçlar benzer (4.759 ve 4.764 TL/gün).

**Q tablosundaki sayı ne demek?** O durumda o kararın beklenen toplam (indirimli) ödülü. Ödül maliyetin eksisi olduğu için sayılar negatif; sıfıra yakın olan daha ucuz.

**Neden 5 ajan?** Tek ajanın sonucu eğitim şansına göre oynuyor (tohumlar arası ±15 ile ±37 TL/gün). 5 tablonun ortalaması bu oynamayı azaltıyor.

## Neler oldu? (problem → çözüm)
1. **Saatlik karar başarısız:** kararlar arası fark 1-5 TL, Q değerleri ~600 TL; ajan yazı-tura atıyordu. Ödül gürültüsünü azaltmak, γ, tablo boyutu, 150 bin gün işe yaramadı (4.690-4.890). Çözüm: blok kararı (önce 6 saat), ödül = blok toplamı → doğrulamada 4.851 → 4.551 TL/gün.
2. **Blok ajanı EDF'yi geçemedi** (4.668-4.677'ye karşı 4.660). Çözüm: batarya ayrı ajan, blok 4 saat → 4.631, EDF'yi 4/4 dönemde geçti (filtreli dünya).
3. **Filtre cezayı saklıyordu:** teslim filtresi hizmeti zorla koruduğu için ceza neredeyse hiç yazılmadı. Çözüm: filtreler kapatılıp yeniden eğitim → filtresiz dünyada araçların %99,7'si doldu, geciken iş yok.
4. **Şans faktörü:** tek ajan tohumlar arası 15-37 TL/gün sapıyor. Çözüm: 5 ajanın tablo ortalaması → Q-Learning 4.795 → 4.759.

## Neden ajan? (mekanik kurala göre)
- Günde ~55 TL (%1) ucuz, 4/4 dönemde önde; yılda ~20 bin TL (günlük fark × 365, ayrı ölçülmedi).
- Zirve 214,5 → 140,5 kW (−%34), zirve cezası 715 → 468 TL/gün; filtre yokken cezadan öğrendi.
- Kural faturada daha iyi (4.009'a karşı 4.288): ajanın kazancı bataryadan değil zirveden; batarya yıpranması 3 TL/gün (kuralda 94).
- Ajanın alt düzeyindeki sıralayıcı (teslimi en yakın iş önce) elle yazıldı; ajan onun ayarını seçiyor.
- Ceza büyüdükçe ajan hizmeti daha çok koruyor (105 → 58 → 41 makine-saati) ama aynı deneyde yeniden ayarlanan kural daha iyi korudu (25); üstünlük olarak sunulmadı.
- "Q tablosu" slaytındaki 5 satır gerçek ama düzenli olanlar seçildi; 108 satırın tamamında davranış karışık.

## İş yönetimi (ajan sadece şarj/deşarj yapmıyor)
Ölçüm: `python sunum/is_yonetimi_olc.py` → `cikti_v3/is_yonetimi_saatlik.json` (filtresiz dünya, 4 test akışı × 90 gün ortalaması).

- **Kim neyi yönetiyor?** Mekanik kural yalnızca bataryayı saate göre yönetir; araçlar gelir gelmez tam güçle şarj olur, makineler hazır olunca çalışır. Ajan işleri ve bataryayı yönetir. MPC her saat 24 saatlik planla bataryayı, araç şarjını ve makine işlerini birlikte planlar.
- **Ajan işi nasıl yönetiyor?** Yük ajanı her 4 saatte bir fiyat eşiği (2,4 / 3,0 / 3,6 / 4,2 TL) ve güç tavanı (140 / 170 / 200 kW) seçer. Fiyat eşiğin altındaysa ya da işin teslimine 3 saatten az kaldıysa iş çalışır, yoksa bekler; toplam çekiş tavanı aşmaz. Sıra: teslimi en yakın iş önce.
- **Ne oldu?** Kuralda makineler sabah 06-10 arası 41-50 kW çekiyor, şebeke çekişi saat 8'de ortalama 142 kW. Ajan sabah makineleri bekletiyor (9-15 kW), sabahları çoğunlukla 140 kW tavanı seçiyor, işleri 11-16 arasına (30-36 kW), güneşin en güçlü saatlerine (82-100 kW) kaydırıyor. Ortalama günün en yüksek saatlik çekişi 96 kW; ayın zirvesi 214,5 → 140,5 kW.
- **Aynı iş yapıldı mı?** Evet: günde 90 kWh araç şarjı ve 282 kWh makine işi iki yöntemde de aynı; geciken iş yok, araçların %99,7'si hedefe doldu.
- **Bedeli:** işlerin %9,4'ü akşam pahalı saatlere (17-21) kaydı, kuralda %2,5. Faturanın kuraldan yüksek olmasının bir nedeni bu.

## Yapı
**Durumlar nasıl kovalandı?** Saat bloğu 6 (4'er saat); fiyat 3 (tarifenin altında / yakın / üstünde); batarya doluluğu 3 (%30 altı, %30-65, %65 üstü); zirve payı 2 (40 kW'tan az / çok); bekleyen iş 3 (40 kWh altı, 40-120, 120 üstü); hafta sonu 2. Yük ajanı bunların hepsini, batarya ajanı hafta sonu ve bekleyen iş hariç dördünü kullanır.

**Neden 4 saatlik bloklar?** İlk tasarımda ajan her saat karar veriyordu ve kararlar arasındaki fark (1-5 TL), tablodaki değerlere (~600 TL) göre çok küçüktü; ajan neredeyse yazı-tura atıyordu. Kararı bloklara bölünce sonuç çabuk görünür oldu.

**Tablonun hepsi öğrenildi mi?** Ana sonuçtaki (filtresiz) tablolarda yük tablosundaki durumların ~%48'i, batarya tablosunun %96'sı denendi (`python sunum/karar_suresi_olc.py`). Denenmemiş durumda ajan güvenli bir varsayılan ayar kullanır.

## Ödül ve ceza
**Ödül nasıl?** Ödül = −[(fatura − hiçbir şey yönetmeseydik ödeyeceğimiz fatura) + zirve cezası + 2 × batarya yıpranması + araç cezası + gecikme cezası]. Fark alınması, fiyat sıçramasının ajanın suçu sayılmamasını sağlar. Yıpranma eğitimde 2 kat (bataryayı boşuna çevirmesin); ölçüm hep gerçek maliyetle.

**Ceza değerleri nereden?** Varsayım: zirve 100 TL/kW (tarife), araç 10 TL/kWh (yolda hızlı şarj fiyatı gibi), gecikme 150 TL/makine-saat (üretim kaybı gibi). Ceza büyüdükçe ajan hizmeti daha çok koruyor (geciken makine-saati 105 → 58 → 41); bu, tepe filtresi açık dünyada ölçüldü.

## Karşılaştırma
**Kural adil mi?** Kuralın saat pencereleri ve parametreleri ayrı bir doğrulama döneminde (60 gün) ızgara aramasıyla ayarlandı; test günlerini hiç görmedi. Test: 4 bağımsız dönem × 90 gün.

**"Mekanik kural" ne?** Şarj 01-06, boşalt 17-22 (yarım güç); araçlar ve makineler hemen çalışır. Saate bakar, durumu görmez.

**MPC nedir?** Her saat önümüzdeki 24 saati tahminlerle planlayan bir optimizasyon (karma tam sayılı doğrusal programlama).

**Üst sınır nedir?** Yarını önceden bilen ideal plan (gevşetilmiş doğrusal program). Hedef değil, tavan.

**Güvenlik filtresi nedir, hile mi?** Zirveyi otomatik kısan ve teslimi yaklaşan işi zorla çalıştıran filtreler. Ana karşılaştırmada ikisi de KAPALI: ajan zirveyi ve hizmeti kendi öğrendi, ceza gerçekten yazıldı. Filtre açıkken sonuç değişiyor: basit saat kuralı da ajandan iyi çıkıyor (sunumda "Ama dürüst olalım" slaytında yazıyor).

**Neden sadece %1 fark?** Basit kural bu iş yerinde zaten fena değil. Ajanın kazancı zirveyi düşürmekten geliyor (tepe cezası: 715 → ~470 TL/gün); fatura daha yüksek, batarya neredeyse hiç kullanılmıyor.

**Ajan en iyisi değil, o zaman ne işe yarıyor?** Elle kural yazmadan ödül ve cezadan öğreniyor, basit kuralı geçiyor, karar çok hızlı (yaklaşık 0,005 ms; MPC yaklaşık 60 ms; bu bilgisayarda `python sunum/karar_suresi_olc.py` ile ölçüldü). Ama iyi yazılmış kural ve MPC bu problemde daha ucuz: önce basit kural kurulmalı, ajan ona karşı denenmeli.

## Güvenilirlik
**Gerçek hayatta çalışır mı?** Garanti yok; bu bir simülasyon ve veriler sentetik. Gerçeğe geçişte önce yalnızca öneri verip gerçek ölçümlerle doğrulamak gerekir.

**Tekrarlanabilir mi?** Evet: tüm rastgele tohumlar sabit. Kod ve sonuçlar: https://github.com/fazliddin-hamdam/enerji-ajani (şimdilik private). 67 test: `python -m pytest tests -q`.

**Neyi yapmadık?** Cihaz başına ayrı ajanlar, termal yük, gerçek veriyle doğrulama. Daha akıllı el yapımı kuralı (EDF + saat bataryası) filtresiz dünyada ölçmedik.
