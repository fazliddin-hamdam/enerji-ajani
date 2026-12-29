# Notlar: eski → yeni hikâyesi, işe yarayanlar/yaramayanlar, dürüst sonuç (v3 iş yeri)

Bu belge projenin sonunda yazıldı. Ayrıntılar: `Dunya_Tasarimi.md` (Aşama 1), `Asama2_Sonuclar.md`, `Asama3_Notlar.md`, `Basari_Olcutu.md`. Tüm sayılar `cikti_v3/ozet_sonuclar.csv` ve `cikti_v3/sunum_verisi.json` içinde; sunum ve video metni bu dosyalardan okundu.

## Kısaca

Önceki projede (tek batarya) tablo tabanlı Q-Learning ajanı ayarlı basit kuralla başa baş gitmişti. Bu projede "kuralın zorlandığı" bir dünya kurduk: sabit yük, güneş, batarya, 4 EV şarj noktası, 3 ertelenebilir makine, değişken fiyat, tepe cezası, hizmet cezaları. Derin öğrenme yok (kullanıcı kararı): yalnızca tablo tabanlı Q-Learning ve SARSA.

**Sonuç (4 bağımsız test akışı × 90 gün, TL/gün, hepsinde araç hedefi %100, geciken iş 0):**

| Yöntem | TL/gün | Kontrolsüze göre | Alınabilir kazancın payı |
|---|---|---|---|
| Kontrolsüz (kalkansız) | 4.975,4 | 0 | %0 |
| Saat programı (mekanik kural, kalkansız) | 4.817,4 | 158,0 | %24,5 |
| Kontrolsüz + kalkanlar | 4.775,9 | 199,5 | %31,0 |
| Eşik kuralı (fiyat) | 4.698,9 | 276,5 | %43,0 |
| EDF zamanlayıcı (fiyat eşikli batarya) | 4.659,8 | 315,6 | %49,0 |
| **Ajan (Q-Learning, topluluk)** | **4.630,8** | **344,6** | **%53,5** |
| **Ajan (SARSA, tek, 5 tohum ort.)** | **4.629,2 ± 21,2** | 346,2 | %53,8 |
| Ajan (Q-Learning, tek, 5 tohum ort.) | 4.655,8 ± 30,8 | 319,6 | %49,6 |
| Saat programı + kalkanlar | 4.591,9 | 383,5 | %59,6 |
| EDF + saat bataryası (en güçlü kural) | 4.584,0 | 391,4 | %60,8 |
| MPC (MILP, 24 saat) | 4.494,4 | 481,0 | %74,7 |
| Üst sınır (LP, mükemmel bilgi, gevşetilmiş) | 4.331,7 | 643,7 | %100 |

## Dürüst sonuç

- Ajan **kontrolsüzü, eşik kuralını ve fiyat eşikli EDF'yi geçti** (kalkansız saat programını da geçti ama bu karşılaştırma adil değil, aşağıya bak) (EDF'yi Q topluluğu 4/4 akışta, SARSA tek ve Q tek 3/4). Ön-yazılı başarı ölçütü (`Basari_Olcutu.md`: ayarlı EDF'yi ≥3/4 akışta, hizmeti bozmadan geçmek) **harfiyen karşılandı**.
- Ama Aşama 5'te **daha güçlü bir elle yazılmış kural** bulundu (EDF yük zamanlaması + saat bazlı batarya): ajandan 46,8 TL/gün (%1) iyi ve ajan onu 4 akışın **hiçbirinde** geçemedi. Saat programı + aynı kalkanlar da (4.591,9) ajandan iyi. MPC ajandan 136,4 TL/gün (%3) iyi. **Bu problemde ajan en iyi çözüm değil.**
- Kontrolsüze göre kazancın büyük bölümü **güvenlik kalkanlarından** (tepe + teslim; 199,5 TL) ve batarya programından geliyor; bu yüzden "kalkansız mekanik kural" ile ajanı karşılaştırmak haksız olurdu. Adil karşılaştırma kalkanlı satırlardır.
- Kullanıcı isteği: "ajan mekanik kurallardan iyi olmalı". Doğru çıkmadı: ajan fiyat eşik kuralını ve kontrolsüzü geçti, ama saat bazlı mekanik kural (saat programı) aynı kalkanlarla ajandan 38,9 TL/gün iyi (4.591,9 vs 4.630,8); teslim kalkanı kapalı dünyada da saat programı ajandan iyi (4.657 vs 4.680-4.798). Ajan yalnızca kalkansız saat programını geçti (4.817) ki o adil değil. Sonuçlar bu yönde zorlanmadı.

## Aşama 6: kalkansız dünya (ceza gerçekten yazılırken)

**Hata ve düzeltme:** Teslim kalkanı açıkken hizmeti zorla koruyordu; araç ve gecikme cezaları eğitimde neredeyse hiç yazılmadı. Yani ajan hizmeti cezadan öğrenmiyordu, kalkan garanti ediyordu; ceza katsayısı duyarlılığı da anlamsızdı. Bu yüzden teslim kalkanı kapatıldı (tepe kalkanı açık), kurallar yeniden ayarlandı, ajan yeniden eğitildi (`deney_asama6.py`).

Ana karşılaştırma (4 akış × 90 gün, TL/gün; son sütun araç + gecikme cezası, tüm yöntemlerde hizmet kusursuz değil):

| Yöntem | Toplam | Araç + gecikme cezası |
|---|---|---|
| Kontrolsüz | 4.988 | 334 |
| Eşik kuralı | 5.099 | 624 |
| EDF zamanlayıcı | 4.839 | 294 |
| Saat programı (mekanik) | 4.657 | 76 |
| EDF + saat bataryası | 4.653 | 76 |
| MPC | 4.594 | 150 |
| Ajan SARSA (tek / topluluk) | 4.765 ± 74 / 4.680 | 165 / 119 |
| Ajan Q-Learning (tek / topluluk) | 4.798 ± 28 / 4.818 | 182 / 202 |

- Ajan **cezadan öğreniyor**: kontrolsüze göre araç + gecikme cezası %39-64 (yaklaşık yarı yarıya), toplam 170-310 TL/gün düşüyor.
- Ceza katsayısı duyarlılığı (2 akış × 60 gün, Q-Learning 3 tohum, kural yeniden ayarlı): ceza düşük/orta/yüksek iken ajanın geciken makine-saati 105/58/41 (kontrolsüz hep 123): ajan ceza büyüdükçe hizmeti daha çok koruyor. Toplam maliyet: düşük 4.815 (kural 4.607), orta 4.811 (4.648), yüksek 4.857 (4.728). Kural her cezada ajandan 100-190 TL iyi.
- Bu dünyada saat programı ve saat bataryalı kural ajandan 23-140 TL/gün iyi; MPC en ucuz ama araç cezasını göze alıyor (araç hedef oranı düşük).
- Not: bu dünyada tepe kalkanı hâlâ açık (yük kısınca hizmet cezası yazılabilir).

## Aşama 7: hiç filtre yokken yalnızca mekanik kural ve ajan

İstek: başka rakip eklemeden, mekanik kural (saat programı) ile kalkansız eğitilmiş ajanı karşılaştır. Burada **hem tepe hem teslim filtresi kapalı** (`deney_asama7.py`): mekanik kural doğrulamada ayarlı (şarj 01-06, boşalt 17-22, yarım güç), ajan filtresiz yeniden eğitildi (Q-Learning ve SARSA, 5 tohum). Referans: hiçbir şey yönetilmiyor. 4 akış × 90 gün, ceza orta.

| | TL/gün | Tepe kW | Araç + gecikme cezası |
|---|---|---|---|
| Referans (hiçbir şey yönetilmiyor) | 4.975,4 | 214,5 | 0 |
| Mekanik kural (saat programı) | 4.817,4 | 214,5 | 0 |
| Ajan Q-Learning, tek (5 tohum ort.) | 4.794,9 ± 37,2 | 146,3 | 0,5 |
| Ajan Q-Learning, topluluk | 4.759,1 | 140,5 | 0,5 |
| Ajan SARSA, tek (5 tohum ort.) | 4.774,1 ± 15,2 | 144,6 | 0,5 |
| Ajan SARSA, topluluk | 4.763,6 | 141,5 | 0,5 |

- Ajan mekanik kuraldan **22-58 TL/gün (%0,5-1,2) ucuz** ve **4 akışın 4'ünde de önde** (dört ajan varyantı da). Hizmet bozulmadı (araçların %99,7'si hedefe doldu, geciken iş 0, ceza ~0,5 TL).
- **Kazancın kaynağı tepe:** mekanik kural yalnızca bataryayı saate göre yönetir, yükleri hemen çalıştırır, tepe 214,5 kW kalır (tepe cezası 715 TL/gün). Ajan yükleri kaydırıp tepeyi ~141 kW'a (tepe cezası ~470 TL/gün) indiriyor; faturası daha yüksek (4.288 vs 4.009) ve bataryayı neredeyse hiç kullanmıyor (yıpranma 2-10 vs 94 TL).
- **Sınır:** bu karşılaştırmada bilerek tek mekanik kural var. Daha akıllı el yapımı kural (EDF + saat bataryası) bu tamamen filtresiz dünyada **ölçülmedi**; tepe filtresi açıkken (Aşama 6) o kural ve saat programı ajandan iyiydi. Ajanın alt düzeyi (EDF zamanlayıcı + batarya modu menüsü) elle tasarlanmış bir yapıdır; "kalkansız" yalnızca ortam filtrelerinin kapalı olması demektir.
- Yani: **filtre yokken ajan basit mekanik kuralı geçiyor; tepe filtresi açıkken geçmiyor.** İkisi birlikte okunmalı.

## Eski → yeni hikâye

1. **Dünya (Aşama 1):** v2 gerçekçi dünyası + EV + makineler + hizmet cezaları. Hile engeli ölçüldü: her şeyi kapatan politika 15.168 TL/gün (30 gün keşif).
2. **Rakipler (Aşama 2):** kontrolsüz, eşik, EDF, MPC, üst sınır. Kural ayarları doğrulama akışında (kenar uyarısıyla genişletilmiş ızgaralarla).
3. **Ajan, ilk tasarım (Aşama 3):** saat başı "güç bütçesi + öncelik modu" (24 eylem, 16.200 durum) **başarısız**: 4.690-4.890 TL/gün, hiçbir şey yapmayan sabit eylemden (4.643) bile kötü. Teşhis: eylemler arası fark 1-5 TL, Q değerleri ~600 TL; erteleme bedeli saatler sonra ödendiği için kredi atama uzun ve gürültülü.
4. **Çözüm:** kararı 4-6 saatlik bloğa taşımak, ödülü blok toplamı yapmak, yük kararını önceden hazırlanmış EDF ayarlarına (eşik × tavan) indirgemek (blok ajanı: 4.668-4.677), sonra batarya kararını da ayrı bir ajana vermek (faktörlü ajan: 4.629-4.656).
5. **Bilgi (Aşama 4):** gün-öncesi fiyat ve araç varış tahmini verildiğinde kural (−57 TL) ve MPC (−26/−30 TL) kazandı, ilk blok ajanı kazanmadı. Bu deney **ilk blok ajanıyla** yapıldı, faktörlü ajanla tekrarlanmadı.
6. **Duyarlılık (Aşama 4):** araç yoğunluğu ve fiyat oynaklığı değişse de sıralama aynı kaldı (ilk blok ajanıyla). Ceza katsayısı duyarlılığı **anlamsız çıktı**: kalkanlar cezayı sıfırladığı için hiçbir yöntem ceza yemedi; sağlamlık kanıtı sayılmaz.

## İşe yarayanlar

- Kararı kısa bloğa taşımak ve ödülü blok toplamı yapmak (saat başı 4.851 → blok 4.551, doğrulama).
- Batarya kararını ayrı bir ajana vermek (blok 4.668 → faktörlü 4.630, test).
- Göreli ödül, yıpranma ×2 (eğitimde), azalan öğrenme hızı, çoklu tohum.
- Güvenlik kalkanları (kural ve ajan için ortak).
- Rakibi güçlendirmek: kenar uyarısı → geniş ızgara (EDF değişmedi, güçlü kural keşfedildi).

## İşe yaramayanlar

- Saat başı ajan: ödül gürültüsünü azaltmak (ay başı tepe ayarı, tepe cezasını ödülden çıkarmak), γ değişimi, indirimsiz (diferansiyel) Q-Learning, tablo boyutu (16.200 → 108), topluluk (5 tablo), 150k gün. Hepsi 4.690-4.890.
- Temkinli açgözlü (çapa ayardan yalnızca Q farkı büyükse sap): küçük kazanç (doğrulamada ~5-15 TL), çapa kuralı geçmedi.
- 150k gün eğitim blok ajanında fark yaratmadı.

## Sınırlar ve bilinen eksikler

- **B planı (cihaz başına bağımsız ajanlar, ortak ödül) denenmedi.** Faktörlü ajan (yük ajanı + batarya ajanı) bunun bir bölümü sayılabilir ama plandaki B planı değil (EV noktası/makine başına ajan yok).
- Termal yük (konfor bandı) yapılmadı.
- Bilgi kademeleri ve duyarlılık ilk blok ajanıyla ölçüldü; faktörlü ajan ve en güçlü kuralla tekrarlanmadı. Güçlü kuralın gün-öncesi bilgiyle nasıl değiştiği bilinmiyor.
- Ceza katsayıları (EV 10 TL/kWh, gecikme 150 TL/saat) varsayım. Kalkanlı dünyada ceza yazılmadığı için orada duyarlılık anlamsızdı; anlamlı ölçüm Aşama 6'da (kalkansız).
- Üst sınır gevşetilmiş bir LP (makineler kesirli, yıpranma alttan yaklaşık); ilk ay başlangıç bataryası bedava (tüm yöntemler için aynı).
- Çoklu karşılaştırma: ajan seçimleri doğrulama akışında (60 gün) yapıldı; test akışlarına dokunulmadı. Ancak ayar adayları (temkinli/düz, 4 ve 6 saatlik blok, tablo boyutu) çok sayıda denendiği için "çoklu karşılaştırma" etkisi var; ajan lehine küçük bir iyimserlik olabilir, sonuç yine de ajan aleyhine.
- Dış kaynak özetleri kontrol edildi, tam metinler okunmadı (arXiv 2609.14776, 2605.31044, 2012.14624).
- Sunum taşma için kontrol edildi: slaytlar yerel olarak 1920×1080'de render edilip her slaytın alt/sağ kenarı ölçüldü; 7 slayt kısaltıldı (hizmet, saat, eğitim, dürüst okuma, bilgi, neden, kaynak), hepsi güvenli alan içinde, en küçük yazı 26 px. Bu ölçüm tarayıcı yaklaşımıdır; Slides motorunun tablo çizimi biraz farklı olabilir, bu yüzden yayında bir kez göz at. Önizleme için: `python sunum/onizleme_olustur.py`.

## Sonraki adım (beklenti, ölçülmedi)

1. Ajanı en güçlü kuralla başlatıp yalnızca Q farkı yeterince büyükse sapmasına izin vermek.
2. Daha zengin durum bilgisi / farklı öğrenme yöntemi (derin olmayan kısıt dışında) ile gün-öncesi bilgiden yararlanma.
3. Gerçek veriyle doğrulama; gerçeğe geçişte yalnızca öneri modu, kalkanlar açık.
