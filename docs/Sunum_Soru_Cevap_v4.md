# Sunum için soru-cevap notu (v4: gerçek veri + derin öğrenme)

Kod açılmayacak; bu not slaytlara sığmayan ayrıntıları kısa cevaplarla toplar. Sayılar `cikti_v4/` dosyalarından.
Ayrıntılı özet: `docs/Notlar_v4.md`. Önceki sürümün notu: `docs/Sunum_Soru_Cevap.md`.

## 30 saniyelik özet
Bir iş yerinin elektrik maliyetini gerçek veriyle (EPİAŞ fiyatı 2016-2026, gerçek hava, bina ve şarj ölçümleri)
simüle ettim ve 7 yöntemi 2023-2026'nın 1.400 gerçek gününde karşılaştırdım. Hiç yönetilmezse günde 7.105 TL.
Derin öğrenme ajanı (DQN) 6.917, tablo ajanı 6.971, iyi yazılmış kural 6.906, optimizasyon (MPC) 6.869 TL. Yani
derin öğrenme tablodan açıkça iyi ama iyi bir kuralla başa baş; en ucuzu MPC. Saate bakan batarya programı gerçek
fiyatlarla para kaybettiriyor.

## Veri
**Veri gerçek mi?** Fiyat (EPİAŞ PTF), güneş ve sıcaklık (Open-Meteo, Gebze), bina tüketimi (gerçek bir ofis binası,
BDG2) ve araç şarjı (Utrecht'te bir ofis otoparkının 6 şarj noktası) gerçek ölçüm. Makine işleri ve soğuk depo
parametreleri model/varsayım.

**Neden bina ve araç verisi başka ülkeden?** Türkiye için açık, saatlik ofis sayacı ve şarj oturumu verisi bulamadım.
Takvimle eşledim: aynı hafta günü ve mevsim. Resmî tatiller modellenmedi.

**Fiyat nasıl hesaplandı?** Fiyat = 1,2 TL (dağıtım, vergi gibi sabit kısım) + 2,0 × PTF / PTF'nin 31 günlük ortalaması.
PTF 2016'da ~140, 2025'te ~2.600 TL/MWh; bölme enflasyonu ayıklıyor, gün içi ve günler arası oynama gerçek kalıyor.

**Yarının fiyatı biliniyor mu?** EPİAŞ gün öncesi fiyatı ~14:00'te yayımlıyor. Simülasyonda da öyle: 14:00'ten önce
yarının saatleri bilinmiyor, yerine bugünün aynı saati kullanılıyor.

**Gerçek veride ne şaşırttı?** Güneş kurulumu arttıkça öğle fiyatı düştü, akşam fiyatı yükseldi (2026'da öğlen ~2,0,
akşam ~5,4 TL/kWh). Bir de batarya ticareti (gece al, akşam kullan) gerçek fiyat farklarıyla yıpranmayı karşılamıyor.

**Kaç gün, kaç oturum?** 3.957 gün (94.968 saat). Eğitim 2016-2021: 2.192 gün, 12.010 şarj oturumu. Doğrulama 2022:
365 gün. Test 2023-Ekim 2026: 1.400 gün, 7.642 oturum. Oturumların ~%10'u saatlik çakışma yüzünden 8 noktaya sığmadı
(tüm yöntemlerde aynı).

## Eğitim
**Kaç epoch?** Pekiştirmeli öğrenmede "bölüm" denir; bir bölüm bir gün. Derin ajan 30.000 gün yaşadı: eğitim
yıllarının (2.192 gün) ~13,7 turu, 180.000 karar, ~176.000 gradyan adımı. Tablo ajanı 50.000 gün (~22,8 tur).

**Ağ nasıl?** 46 özellik (bugün/yarın 24 saatlik fiyat eğrisi, batarya, zirve payı, ay günü, bekleyen iş, depo ve dış
sıcaklık, ...) → 256 → 256 nöron (ReLU) → üç çıkış başı: yük 12, batarya 6, depo 3. 83.221 parametre. "Dallanan DQN"
(Tavakoli vd. 2018).

**Hangi ayarlar?** Double DQN hedefi (başların ortalaması), Huber kaybı, Adam (3·10⁻⁴), parti 128, deneyim havuzu
200.000, yumuşak hedef ağı τ = 0,005, γ = 0,9 (4 saatlik blok başına), ε ilk 90.000 kararda 1 → 0,05, ödül/100.

**Ne kadar sürdü?** Tohum başına ~15 dakika, sıradan dizüstü bilgisayar, yalnız işlemci (GPU kullanılmadı). Tablo
ajanı ~2-3 dakika. Tüm deney (ayar + eğitim + test) ~30 dakika.

**Model nasıl seçildi?** Her 2.500 eğitim gününde ağ 2022 doğrulama yılında ölçüldü; en iyi ağ seçildi. Test yıllarına
hiç bakılmadı.

**Öğrenme eğrisi neden düz?** Ağ iyi bir genel davranışı ilk 2.500 günde buluyor (2022'de ~7.200 TL/gün), sonra
doğrulamada belirgin iyileşmiyor. İnce ayarı öğrenemedi. Muhtemel nedenler: kararlar yalnız 4 saatte bir, alt düzey
parçalar (EDF, termostat) aynı; ödül gürültülü.

**Neden 4 saatte bir karar?** Önceki sürümde saat başı karar veren ajan öğrenemedi. Saatlik tepkiyi alt düzey veriyor.

## Sonuç
**Ana tablo (TL/gün, test):** referans 7.105; mekanik kural 7.105; tablo ajanı 6.971 (SARSA topluluğu) / 6.993
(Q-Learning tek); derin ajan 6.917 (en iyi tohum 6.905); akıllı kural 6.906; MPC 6.869; üst sınır 6.539.

**Neden mekanik kural referansla aynı?** 2022'de denenen saat programları arasında en iyisi "bataryayı kullanma" çıktı.
En iyi bataryalı program (02-06 şarj, 18-20 deşarj) testte günde 19 TL daha pahalı.

**Derin ajan kuralı geçti mi?** Hayır, başa baş (6.917'ye karşı 6.906; tohumlar arası sapma ±20). 2025'te önde,
2024'te geride.

**Derin öğrenme neye yaradı?** Tablo ajanından günde ~54 TL (3 tohum ort.) iyi. Ağ fiyat eğrisini ve sıcaklığı sürekli
değer olarak görüyor; tablo ise fiyatı 3 kovaya bölüyor.

**MPC neden kazandı?** Faturayı günde ~362 TL düşürüyor (araç, makine ve depoyu ucuz saate kaydırıyor), zirveyi bilerek
245 kW'a çıkarıyor. Fatura zirve cezasından ~8 kat büyük. Farkın çoğu 2026'dan (442 TL/gün tasarruf).

**Hizmet bozuldu mu?** Kurallarda araçların %100'ü, MPC'de %99'u, ajanlarda %96-97'si hedefe doldu (ajanlarda günde
~0,9 kWh eksik). Geciken makine işi yok. MPC depo bandını günde ~4 saat küçük miktarda aşıyor.

**v4.0 neydi?** İlk koşuda batarya kararı 4 saat sabitti; DQN 6.911, kural 6.933'tü (DQN önde). Doğrulamada başa baş
görünce bataryaya saatlik tepki veren modlar eklendi; kurala da aynı zirve hesabı verilip yeniden ayarlandı. Kural
6.906'ya indi, DQN 6.917'de kaldı. Sonuçlar `cikti_v4/v40/`.

**Üst sınır nedir?** Her ayı önceden bilen ideal plan (doğrusal program). Gerçekte ulaşılamaz; payın ne kadar olduğunu
gösterir: referanstan %8 ucuz, MPC bu payın ~%42'sini alıyor.

## Güvenilirlik
**Tekrarlanabilir mi?** Evet: `python veri/hazirla.py` (veri) ve `python -m mikro_sebeke.deney_v4 --asama hepsi`
(~30 dk); tüm tohumlar sabit; 75 otomatik test.

**Gerçekte çalışır mı?** Garanti yok. Önce yalnız öneri veren bir modda gerçek ölçümlerle doğrulamak gerekir.

**Ne yapılmadı?** Saatlik karar veren derin ajan, sürekli eylemli yöntemler (PPO, SAC), öğrenme + optimizasyon karması;
makine işleri ve depo için gerçek veri.
