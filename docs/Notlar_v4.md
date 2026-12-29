# v4 notları: gerçek veri, soğuk depo ve derin öğrenme

> **Son sürüm v5'tir** (`Notlar_v5.md`): akıllı kurala v4.1'de eklenen güçlendirme geri alındı ve işleri kendisi
> yöneten bir ajan eklendi. Aşağıdaki v4.1 tablosundaki akıllı kural (6.906) artık kullanılmıyor; güncel değer 6.933.

Bu belge v4'ün tam ve dürüst özetidir. v3 (sentetik veri, tablo ajanı) için `Notlar.md`'ye bakın. Tüm sayılar
`cikti_v4/` içindeki dosyalardan; yeniden üretmek için `python -m mikro_sebeke.deney_v4 --asama hepsi` (~30 dk).

## Ne değişti?

| | v3 | v4 |
|---|---|---|
| Fiyat | Sentetik üç zamanlı tarife + gürültü | **Gerçek EPİAŞ PTF**, 2016-2026, saatlik |
| GES | Sabit profil, rastgele bulut | **Gerçek hava** (Open-Meteo, Gebze) ile 100 kWp |
| Bina yükü | Sabit profil + gürültü | **Gerçek ofis sayacı** (BDG2) |
| Araçlar | Poisson ile üretilen, 4 nokta | **Gerçek şarj oturumları** (Utrecht ofis otoparkı), 8 nokta, 5 kademeli akım |
| Termal yük | Yok | **Soğuk depo**: dış sıcaklığa bağlı, ısıl kütleyle önceden soğutulabilir |
| Bölme | Rastgele tohumlar | **Zamana göre**: eğitim 2016-21, doğrulama 2022, test 2023-2026 |
| Ajan | Tablo (Q-Learning, SARSA) | Tablo **ve derin öğrenme** (dallanan DQN) |
| Rakipler | Kontrolsüz, saat kuralı (+ filtreli dünyada EDF, MPC) | Hepsi aynı filtresiz dünyada: saat kuralı, **akıllı kural**, MPC, üst sınır |

Veri kaynakları ve lisanslar: `veri/KAYNAKLAR.md`. Makine işleri hâlâ modeldir (gerçek veri değil).

## Sonuç (test: 2023-01-01 … 2026-10-31, 1.400 gerçek gün, TL/gün)

| Yöntem | Toplam | Fatura | Zirve cezası | Yıpranma | Hizmet cezası | Ay zirvesi (kW) |
|---|---|---|---|---|---|---|
| Referans: hiçbir şey yönetilmiyor | 7.104,7 | 6.338,3 | 766,4 | 0 | 0 | 233,3 |
| Mekanik kural (saat programı) | 7.104,7 | aynı | | | | |
| Ajan, tablo, Q-Learning (5 tohum ort.) | 6.992,5 ± 28,3 | 6.291,6 | 629,1 | 63,9 | 8,0 | 191,5 |
| Ajan, tablo, SARSA (topluluk) | 6.971,2 | 6.303,2 | 616,3 | 40,6 | 11,1 | 187,6 |
| **Ajan, derin (DQN, 3 tohum ort.)** | **6.917,4 ± 20,3** | 6.233,3 | 662,5 | 12,4 | 9,3 | 201,6 |
| Ajan, derin (DQN, doğrulamada en iyi tohum) | 6.904,7 | 6.229,1 | 655,6 | 11,5 | 8,5 | 199,5 |
| Akıllı kural (EDF + zirve kesme + ön soğutma) | 6.906,3 | 6.257,9 | 622,0 | 26,4 | 0,0 | 189,3 |
| MPC (24 saatlik optimizasyon) | **6.869,3** | 5.976,7 | 806,4 | 64,3 | 22,0 | 245,4 |
| Üst sınır (yarını bilen ideal plan) | 6.539,3 | | | | | 141,3 |

Hizmet: kurallarda araçların %100'ü, MPC'de %99'u, ajanlarda %96-97'si hedefe doldu (ajanlarda eksik günde
ortalama ~0,9 kWh, ceza ~9 TL/gün). Geciken makine işi yok (MPC'de ihmal edilebilir). Depo bandı kurallarda ve
ajanlarda hiç aşılmadı; MPC günde ortalama ~4 saat küçük sapmalarla aşıyor (~0,4 °C·saat/gün, 15 TL/gün). Gerçek
oturumların ~%10'u saatlik çakışma yüzünden 8 noktaya sığmadı (tüm yöntemlerde aynı, cezasız).

Yıllara göre referansa göre tasarruf (TL/gün):

| | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|
| Akıllı kural | 171 | 214 | 199 | 213 |
| Derin ajan (DQN) | 167 | 165 | 217 | 203 |
| MPC | 159 | 193 | 182 | **442** |

## Dürüst okuma

1. **Saate bakan batarya programı gerçek fiyatlarla para kaybettirir.** 2022'de ayarlanan en iyi saat programı
   "bataryayı hiç kullanma" çıktı; mekanik kural bu yüzden referansla aynıdır. Bataryalı en iyi program
   (02-06 şarj, 18-20 deşarj) testte günde 19 TL daha pahalı. Sebep: gerçek PTF'de gece-akşam farkı, verim kaybı ve
   yıpranmayı karşılamıyor. Gerçek veride bataryanın kârlı işi **zirve kesmek**.
2. **Derin öğrenme tablodan açıkça iyi.** DQN tablo ajanından günde ~55-75 TL ucuz. Ağ fiyatı 3 kova yerine
   yarının 24 saatlik eğrisi olarak, sıcaklığı, zirve payını ve ay içindeki günü sürekli değer olarak görüyor.
3. **Ama DQN iyi yazılmış bir kuralı geçmiyor; başa baş.** Akıllı kural 6.906, DQN 6.917 (en iyi tohum 6.905).
   DQN 2025'te önde, 2024'te geride. İkisi de aynı alt düzey parçaları (EDF, termostat, zirve kesen batarya) kullanıyor;
   bu da tavanlarını benzer kılıyor.
4. **MPC en ucuz** (−%3,3). Farkın çoğu 2026'dan: güneş arttıkça öğle fiyatı düştü, akşam fiyatı yükseldi (2026'da
   öğlen ~2,0, akşam ~5,4 TL/kWh). MPC araç, makine ve depoyu ucuz saate kaydırıp faturayı ~360 TL düşürüyor, zirveyi ise
   bilerek yükseltiyor (245 kW). Kural ve ajanlar zirveyi koruyor ama faturada daha az kazanıyor.
5. **Önemli pay kaldı.** Üst sınır referanstan %8 ucuz; en iyi gerçek yöntem (MPC) bu payın ~%42'sini alıyor.
6. **DQN öğrenme eğrisi düz.** Doğrulama maliyeti ilk 2.500 günde ~7.200'e iniyor, sonra 27.500 gün boyunca anlamlı
   iyileşmiyor. Seçilen en iyi ağlar 2.500., 15.000. ve 27.500. günden geldi. Ağ, iyi bir sabit davranışı çabuk
   buluyor ama ince ayarı öğrenemiyor.

## v4.0 → v4.1 (açıkça kayıt)

İlk koşuda (v4.0, sonuçlar `cikti_v4/v40/`) ajanın batarya kararı 4 saatlik blok boyunca sabitti (bekle / şarj /
deşarj). v4.0'da DQN 6.910,9, akıllı kural 6.933,2, MPC 6.869,3 idi; yani DQN kuralı ~22 TL geçiyordu. Doğrulamada DQN
ile kuralın başa baş olduğunu görünce (test sonucunu görmeden önce) bataryaya saatlik tepki veren modlar eklendi
(ör. "zirve kes": çekiş aylık tepeye yaklaşınca aşan kadar deşarj). Adil olsun diye akıllı kural da aynı zirve hesabını
kullanacak şekilde güncellendi ve 2022'de yeniden ayarlandı. Sonuç: değişiklik en çok kurala yaradı (6.933 → 6.906),
DQN yerinde kaldı (6.911 → 6.917). Ana sonuç olarak v4.1 raporlanır; v4.0'daki "DQN kuralı geçti" sonucu daha
zayıf bir kurala karşıydı.

## Yöntem ayrıntıları

**Dünya.** Saatlik adım, gün 24 adım; batarya (200 kWh, 50 kW), depo sıcaklığı ve makine iş kuyruğu günler arası
taşınır; aylık zirve gerçek takvim ayının başında sıfırlanır. Fiyat = 1,2 + 2,0 × PTF / (PTF'nin 31 günlük
ortalaması) TL/kWh; zirve 100 TL/kW; eksik şarj 10 TL/kWh; makine gecikmesi 150 TL/saat; depo bant (1-5 °C) dışı
40 TL/°C·saat. Gün öncesi fiyat gerçektir; yarının fiyatı 14:00'te yayımlanır (öncesinde bugünün aynı saati kullanılır).
Hiçbir güvenlik filtresi yok.

**Soğuk depo.** T' = T + (UA·(T_ortam − T) − COP(T_dış)·P)/C; C = 60 kWh/°C, UA 0,7 (iş saatinde 1,6) kW/°C,
kompresör 25 kW (5 kademe), COP dış sıcaklıkla 4,5'ten 1,5'e düşer. Depo bina içinde (ortam ≥ 10 °C).

**Kararlar (her 4 saatte bir).** Yük ayarı 12 (EDF'nin gün öncesi fiyat yüzdeliği q ∈ {0,2; 0,35; 0,5; 0,7} ×
güç tavanı {180, 210, 240} kW), batarya modu 6, depo modu 3 (hedef 1,8 / 3,0 / 4,4 °C). Alt düzey saat saat çalışır.

**Tablo ajanı.** Yük 648, batarya 108, depo 324 durum; Q-Learning ve SARSA; 50.000 gün (eğitim yılları ~23 tur);
α 0,3 → 0,01 (denendikçe), γ 0,9, ε 1 → 0,05 (ilk 25.000 gün). 5 tohum; topluluk = Q ortalaması.
Yük tablosunun ~%41'i, batarya %92'si, depo %85'i denendi.

**Derin ajan (dallanan DQN).** 46 özellik → 256 → 256 → üç çıkış başı (12 + 6 + 3); 83.221 parametre. Double DQN
hedefi (başların ortalaması), Huber kaybı, Adam (öğrenme hızı 3·10⁻⁴), parti 128, deneyim havuzu 200.000, yumuşak hedef
ağı (τ = 0,005), γ 0,9, ödül/100. 30.000 gün = 180.000 karar ≈ 176.000 gradyan adımı; eğitim yılları ~13,7 tur
("epoch"). ε ilk 90.000 kararda 1 → 0,05. Her 2.500 günde 2022'de ölçülür; en iyi ağ seçilir. 3 tohum; tohum başına
~15 dakika (sıradan dizüstü bilgisayar, yalnız işlemci).

**Akıllı kural.** EDF (q = 0,5, marj 6 saat, tavan 210 kW) + zirve kesme (çekiş ≥ %95 tepe) + yeni tepe yaratmayan
ucuz saatte şarj (rezerv %30) + depo: günün en ucuz %25'inde ön soğut, en pahalı %25'inde gevşe. 864 kombinasyon
arasından 2022'de seçildi.

**MPC.** Her saat 24 saatlik MILP (HiGHS). Bildikleri: gün öncesi fiyat (yayın kuralıyla), GES ve sıcaklık (cömertçe
gerçek değer: mükemmel hava tahmini), bina yükü tahmini (aynı türden önceki gün), bağlı araçlar ve makine iş şablonu.
Gelecek araçları bilmez.

**Üst sınır.** Her takvim ayı tek LP: her şeyi önceden bilir, makineler kesirli çalışabilir. Gerçekte ulaşılamaz.

## Yapılmayanlar / sınırlar

- Makine işleri gerçek veri değil; depo parametreleri varsayım.
- Bina (ABD) ve araç (Hollanda) verisi Türkiye takvimine eşlendi; resmî tatiller yok.
- Saatlik karar veren DQN, sürekli eylemli yöntemler (PPO, SAC) ve öğrenme + optimizasyon karması denenmedi.
- Fiyatın düzeyi (sabit 1,2 TL + enerji bileşeni) bir varsayımdır; gerçek fatura kalemleri modellenmedi.
