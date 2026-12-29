# Enerji Ajanı: İş Yerinde Yapay Zekâ mı, Kural mı? (gerçek veri + derin öğrenme)

Bir iş yerinin elektrik faturasını pekiştirmeli öğrenmeyle düşürme projesi. İş yerinde ofis binası, güneş paneli
(100 kWp), batarya (200 kWh), 8 noktalı araç şarj otoparkı, 3 ertelenebilir makine ve bir soğuk depo var. Dünya
**gerçek veriyle** kuruldu: EPİAŞ saatlik elektrik fiyatı (2016-2026), Gebze'nin saatlik hava verisi, gerçek bir ofis
binasının sayacı ve gerçek bir ofis otoparkının şarj oturumları. Son sürümde (v5) **derin öğrenme ajanı işleri kendisi
yönetiyor**: her saat, her araç, makine, batarya ve depo için kararı ajan veriyor; elle yazılmış zamanlayıcı yok.

## Sonuç

Zamana göre bölme: eğitim 2016-2021, ayar 2022, **test 2023-01-01 … 2026-10-31 (1.400 gerçek gün)**. Güvenlik
filtresi yok; kurallar 2022'deki ayarlarıyla. TL/gün:

| Yöntem | Günlük maliyet | Mekanik kurala göre | Ay zirvesi (kW) |
|---|---|---|---|
| Mekanik kural (saat programı) | 7.105 | — | 233 |
| Ajan: tablo, elle yazılmış zamanlayıcının ayarını seçer | 6.971 | −133 | 188 |
| Akıllı kural (elle yazılmış EDF zamanlayıcı) | 6.933 | −171 | 196 |
| Ajan: derin blok, elle yazılmış zamanlayıcının ayarını seçer | 6.917 | −187 | 202 |
| **Ajan: işleri kendisi yönetir (derin, saatlik, cihaz başına; 3 tohum ort.)** | **6.912** | **−192 (−%2,7)** | **182** |
| MPC (24 saatlik optimizasyon) | 6.869 | −235 | 245 |
| Üst sınır (yarını bilen ideal plan) | 6.539 | −565 | 141 |

**Öne çıkanlar**
- İşleri kendisi yöneten ajan, elle yazılmış zamanlayıcıyı (akıllı kural) ve mekanik kuralı 4 test yılının 4'ünde
  geçiyor; 2023 ve 2025'te MPC'yi de geçiyor. Gerçekçi yöntemler içinde en düşük ay zirvesi.
- Hizmet %100: araçların hepsi doldu, geciken iş yok, depo bandı aşılmadı. Tohumlar arası fark ±9 TL/gün.
- Ajan sabah araç ve makine yığılmasını yayıyor ve bataryayı zirve kesmek için kullanıyor.
- Gerçek fiyatlarla saate bakan batarya programı kârlı değil; değer zirve kesmekte ve iş kaydırmakta.

Ayrıntılı özet: [`docs/Notlar_v5.md`](docs/Notlar_v5.md) (son sürüm), [`docs/Notlar_v4.md`](docs/Notlar_v4.md)
(gerçek veri ve v4 ajanları). Veri kaynakları: [`veri/KAYNAKLAR.md`](veri/KAYNAKLAR.md). Sentetik sürüm (v3):
[`docs/Notlar.md`](docs/Notlar.md).

## Teslim

| | |
|---|---|
| Video sunum (3 dk) | YouTube: *bağlantı eklenecek* |
| Makale | [`makale/main.tex`](makale/main.tex) (IEEE biçimi, Türkçe); Overleaf paketi: [`makale_overleaf.zip`](makale_overleaf.zip) |
| Sunum | [`sunum/Enerji_Ajani_Sunum_v5.pptx`](sunum/Enerji_Ajani_Sunum_v5.pptx) (24 slayt, konuşmacı notlu) |
| Kaynak kod | bu depo |

## Kurulum ve çalıştırma

```bash
pip install -r requirements-dev.txt          # PyTorch dahil (yalnız işlemci sürümü yeter)
python -m pytest tests -q                    # 76 test, ~35 sn
python veri/hazirla.py                       # ham veriyi indirir (~200 MB) ve veri/islenmis/ tablolarını üretir
python -m mikro_sebeke.deney_v4 --asama hepsi    # ayar + eğitim + test, ~30 dk -> cikti_v4/
python -m mikro_sebeke.sunum_verisi_v4       # sunumdaki ek ölçümler -> cikti_v4/sunum_verisi_v4.json
python -m mikro_sebeke.deney_v5 --asama hepsi    # işleri kendisi yöneten ajan + tüm yöntemlerin testi, ~45 dk -> cikti_v5/
```

İşlenmiş veri (`veri/islenmis/`) repoda olduğu için `hazirla.py` çalıştırmadan da deney yapılabilir. Deney en fazla 4
işçi kullanır (8 GB bellek). Tüm tohumlar sabittir.

v3 (sentetik veri) deneyleri de çalışır: `python -m mikro_sebeke.deney_asama7 --cikti cikti_v3`.

## Klasörler

| Klasör | İçeriği |
|---|---|
| `mikro_sebeke/` | Simülatör (`isyeri_simulator.py`, soğuk depo: `soguk_depo.py`), gerçek veri yükleyici (`gercek_veri.py`), v4 rakipleri (`rakipler_v4.py`), ajanlar (`ajan_v4.py`: tablo + blok DQN; `ajan_v5.py`: işleri kendisi yöneten DQN), planlayıcı/MPC (`planlayici.py`), deneyler (`deney_v4.py`, `deney_v5.py`; v3: `deney_asama*.py`) |
| `veri/` | `hazirla.py` (indirme + işleme), `islenmis/` (saatlik tablo, şarj oturumları), `KAYNAKLAR.md` |
| `tests/` | 76 test |
| `cikti_v5/` | Son sonuçlar: tablo, işleri kendisi yöneten ajanın modelleri ve öğrenme eğrisi, denemelerin logları |
| `cikti_v4/` | v4 sonuçları: tablolar, ayarlar, eğitilmiş modeller, DQN öğrenme eğrisi; `v40/` ilk koşu (kural ayarları buradan) |
| `cikti_v3/` | v3 (sentetik) sonuçları |
| `docs/` | Notlar (v5, v4, v3), dünya tasarımı, başarı ölçütü, video metni, sunum soru-cevap notları |
| `makale/` | Makale (LaTeX), kaynakça ve şekiller; şekilleri üretmek için `python makale/sekil_uret.py` |
| `sunum/` | PowerPoint sunumları (son: `Enerji_Ajani_Sunum_v5.pptx`; önceki: `_v4`, v3: `Enerji_Ajani_Sunum.pptx`), HTML sunum kaynakları, ölçüm betikleri |

## Yöntem (kısaca)

- **Ajan (v5, işleri kendisi yönetir):** her saat; her araç için "yetişmek için gereken en az güç / +1 / +2 kademe / tam
  güç", her makine için "şimdi çalış / pay bitince çalış", batarya modu (bekle, güvenli şarj, zirve kes, ...) ve depo
  termostat hedefi. Tek sinir ağı, cihaz başına çıkış başları (8 şarj noktası ve 3 makine kendi içinde ağırlık paylaşır);
  151.194 parametre. Her cihaz kendi **fark ödülünü** görür; batarya ve depoda depolanan enerjinin değeri potansiyel
  olarak eklenir. Araç ve makine için hedef gerçekleşen toplam maliyet (Monte Carlo), batarya ve depo için Double DQN.
  Eğitimin başında akıllı kuralı öğretmen olarak izler (DQfD marj kaybı), sonra kendi kararlarıyla devam eder.
  10.000 eğitim günü (≈ 4,6 tur), 3 tohum, en iyi ağ 2022'ye göre.
- **v4 ajanları:** her 4 saatte bir elle yazılmış EDF zamanlayıcının ayarını, batarya ve depo modunu seçer (tablo ve blok
  DQN).
- **Varsayımlar:** zirve 100 TL/kW, eksik şarj 10 TL/kWh, makine gecikmesi 150 TL/saat, depo bant dışı 40 TL/°C·saat;
  makine işleri ve depo parametreleri modeldir. Ölçüm her zaman gerçek maliyetle.
