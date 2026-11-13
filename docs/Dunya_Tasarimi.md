# Dünya Tasarımı (Aşama 1 çıktısı)

Bu belge, Aşama 1'de kurulan iş yeri dünyasını ve **varsayımları** anlatır. Aşama 2+ (rakipler, ajan) bu arayüze yazılır.

## Ne var?

| Parça | Dosya | Not |
|---|---|---|
| Ayarlar (`EVCfg`, `MakineCfg`, `teslim_kalkani`, `isyeri_yapilandirma()`) | `mikro_sebeke/config.py` | Hepsi varsayılan **kapalı**; eski dünya bozulmadı |
| EV ve makine modelleri, kontrolsüz profiller | `mikro_sebeke/esnek_yuk.py` | Saf hesap, ortamdan bağımsız |
| Veri üretici (araç varışları, makine işleri, akış tohumları) | `mikro_sebeke/veri_uretici.py` | EV/makine ayrı rastgele akış → fiyat/yük/GES eski tohumla birebir aynı |
| Çok cihazlı simülatör, kalkanlar, göreli ödül | `mikro_sebeke/isyeri_simulator.py` | Eski `simulator.py` yerinde duruyor (Aşama 3'te ajan bağlanınca emekli edilir) |
| Testler | `tests/test_v3_dunya.py` | 26 yeni test; eski 8 test de geçiyor |

## Dünyanın kuralları (insan diliyle)

- **Adım:** 1 saat, gün 24 adım. Batarya doluluğu, aylık tepe ve **bitmemiş makine işleri ertesi güne devam eder.**
- **Sabit yük + GES + fiyat:** v2'deki gerçekçi dünya (fiyat günlük çarpan σ=0,3, saatlik gürültü, ara sıra ×1,8 sıçrama; tepe cezası 100 TL/kW artımlı).
- **EV istasyonu:** 4 nokta × 11 kW, seviyeler {0, %50, %100}. Araçlar saatlik Poisson ile gelir (hafta içi ≈3,4 araç/gün, hafta sonu ×0,3), varış %15–50, hedef %80–95, kalış 4–9 saat. Dolu ise araç **reddedilir** (raporlanır, ceza yok). Araç gün içinde ayrılır.
  - Hedef **her zaman ulaşılabilir** üretilir (kalış ≥ tam güç şarj süresi + 1 saat; gün sonuna sığmazsa hedef düşürülür). Eksik enerji yalnızca kötü yönetimden doğar.
- **Makineler:** 3 adet (fırın 30 kW / pres 20 kW / yıkama 15 kW), günlük 5/6/4 saatlik iş (±1), pencereler 6–18 / 6–22 / 8–20. Çalışırken sabit güç, çalışmazken 0,5 kW bekleme. Hafta sonu %30 olasılıkla yarım iş. İş kesilip sürdürülebilir; hazır işler **teslimi en yakın önce** (EDF) işlenir.
- **Gecikme:** bir makinede teslimi geçmiş bitmemiş iş varken geçen her saat = 1 *gecikmiş makine-saati*.
- **Batarya:** önceki model aynen (200 kWh / 50 kW / SoC 0,1–0,9 / η 0,95 / yıpranma).

## Maliyet ve cezalar

```
maliyet = fatura + tepe_artim_cezasi + batarya_yipranma
        + 10 TL/kWh  * (hedefe ulasamayan EV kWh)
        + 150 TL/saat * (geciken makine-saati)
```

Bu iki ceza katsayısı **varsayımdır**, ölçülmüş veri değildir (Aşama 4'te düşük/orta/yüksek duyarlılık tablosu gelecek):

- **EV 10 TL/kWh:** eksik enerji yolda hızlı DC şarjla (~8–10 TL/kWh) tamamlanır; bu dünyadaki en pahalı tarifenin (4 TL) ~2,5 katı. Müşteri memnuniyetsizliği payı dahil.
- **Gecikme 150 TL/makine-saat:** fiyata göre kaydırmanın bir makine-saatinde en çok kazancı ≈ 2,5 TL/kWh × 30 kW = 75 TL. Ceza bunun 2 katı, yani teslimden sonra "ucuza çalıştırmak" kârlı olmaz.

**Hile engeli:** her şeyi kapatmak ucuz değildir (aşağıdaki keşif tablosu). Hizmet metrikleri (`bolum_ozeti()`: `ev_hedef_orani`, `ev_eksik_kwh`, `makine_gecikme_saat`, `is_tamamlanan`) ayrıca raporlanır.

## Arayüz (rakipler ve ajan için)

```python
cfg = isyeri_yapilandirma(tepe_kalkani=True, teslim_kalkani=True, odul_goreli=True)
gunler = isyeri_gunleri(cfg, AKIS_TOHUMLARI["test"][0], 90)
env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gunler)
gozlem = env.reset(0)
gozlem, odul, bitti = env.step(IsyeriEylemi(ev=(2, 2, 0, 1), makine=(1, 0, 1), batarya=2))
env.bolum_ozeti()   # maliyet bileşenleri + hizmet kalitesi
```

- **Eylem:** nokta başına seviye indeksi, makine başına 0/1, batarya 0..4 (eski 5 seviye).
- **Gözlem:** SoC, tüketim, GES, gözlenen fiyat, saat, aylık tepe + dolu noktalar (`kalan_kwh`, `kalan_saat`) + makineler (`hazir`, `kalan_saat`, `teslime_saat`).
- **Kalkanlar** dünyanın değil politikanın parçasıdır (bayrak): kontrolsüz politika kalkansız çalışmalı; kural ve ajan aynı kalkan ayarıyla karşılaştırılmalı.
  - `teslim_kalkani`: sıfır payı kalan EV'yi gereken seviyeye çıkarır, sıfır payı kalan işi çalıştırır.
  - `tepe_kalkani`: yeni aylık tepe yaratacak çekişi önce batarya şarjını, sonra payı en çok olan kritik olmayan yükleri kısarak engeller. Zorunlu yük ve sabit yük kısılmaz.
- **Göreli ödül:** `fatura − referans` (referans = bataryasız, kontrolsüz EV + makine). Referans yalnızca günün verisine bağlıdır, en iyi politika değişmez.
- **Veri akışları** (`AKIS_TOHUMLARI`, değerlendirme protokolü için eğitimden önce sabitlendi): eğitim 1000, doğrulama 2000, test 3000–3003.

## Keşif ölçümü (sağlama, sonuç değil)

30 gün, tek test akışı (tohum 3000), batarya bekliyor, TL/gün. Bu tablo **dünyanın makul davrandığını** gösterir; hiçbir yöntemin başarısı hakkında iddia taşımaz.

| Politika | Toplam | Fatura | Tepe cezası | EV+gecikme cezası | Tepe kW | EV hedefi |
|---|---|---|---|---|---|---|
| Kontrolsüz (referans) | 4.873 | 4.153 | 721 | 0 | 216 | 88/88 |
| Hiçbir şey yapma, kalkansız | 15.168 | 3.272 | 407 | 11.489 | 122 | 0/88 |
| Hiçbir şey yapma + teslim kalkanı | 4.944 | 4.364 | 580 | 0 | 174 | 88/88 |
| Kontrolsüz + yalnız tepe kalkanı | 4.966 | 4.160 | 407 | 399 | 122 | 81/88 |
| Kontrolsüz + iki kalkan | 4.696 | 4.160 | 536 | 0 | 161 | 88/88 |

Okuma: (1) kapatma hilesi çalışmıyor; (2) yalnız tepe kalkanı hizmeti bozuyor, teslim kalkanı olmadan işe yaramıyor; (3) iki kalkanla bile hiçbir zeka olmadan kontrolsüzden günde ~180 TL (%3,6) ucuz. **Yani Aşama 2'deki eşik/EDF/MPC rakipleri bu tabanın üstüne kurulacak ve ajan için çıta bu kadar yüksek.** Hız: ~40–48 bin adım/sn (100 bin gün ≈ 1 dk yalnızca simülatör).

## Bilinen sınırlar ve açık kararlar

- **Termal yük** (konfor bandı) yapılmadı; plan onu "opsiyonel, ikinci aşama" demişti.
- **Bilgi seviyeleri** (gün-öncesi fiyat/PV tahmini, gelecek EV varışı tahmini) veri üreticide henüz yok; Aşama 4'te eklenecek. Yeni akışlar ayrı `spawn_key` ile eklenirse mevcut günler değişmez.
- Makine işi kesilebilir (kesintisiz çalışma şartı yok) ve makine gücü ikili (aç/kapa). Kısmi güç ve minimum çalışma süresi eklenmedi.
- Araçlar aynı gün içinde ayrılır (gece boyu park yok). Dolu istasyona gelen araç sessizce reddedilir ve ceza yazmaz; sayısı raporlanır.
- `isyeri_simulator.py` eski `simulator.py`'den ayrı dosya. `egitim.py` / `ajanlar.py` henüz yeni ortama bağlı değil (Aşama 3'te "güç bütçesi + dağıtıcı" sarmalayıcısı bunu yapacak).
- Ceza katsayıları varsayımdır (yukarıda).
