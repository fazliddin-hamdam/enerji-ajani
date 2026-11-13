# Enerji Ajanı: İş Yerinde Yapay Zekâ mı, Kural mı?

Bir iş yerinin (batarya, elektrikli araç şarjı, ertelenebilir makineler, değişken elektrik fiyatı, zirve cezası) elektrik faturasını
**tablo tabanlı pekiştirmeli öğrenme** (Q-Learning ve SARSA; derin öğrenme yok) ile düşürme projesi. Ajan, basit mekanik kurallarla,
bir öncelikli zamanlayıcıyla ve bir optimizasyon yöntemiyle (MPC) aynı simülasyonda karşılaştırıldı.

## Sonuç

Hiçbir güvenlik filtresi yokken (4 bağımsız test akışı × 90 gün, TL/gün):

| Yöntem | Günlük maliyet | Tepe (kW) | Hizmet |
|---|---|---|---|
| Hiçbir şey yönetilmiyor (referans) | 4.975 | 214,5 | %100 |
| Mekanik kural (saat programı) | 4.817 | 214,5 | %100 |
| **Ajan** (Q-Learning / SARSA, topluluk) | **4.759 / 4.764** | 140,5 / 141,5 | %100 |

Ajan, basit saat kuralından günde yaklaşık 55 TL (%1) ucuz, 4 test akışının 4'ünde önde ve zirveyi kendisi düşürüyor.

**Dürüst notlar**
- Daha akıllı el yapımı kural (EDF zamanlayıcı + saat bataryası) ajandan yaklaşık %1, optimizasyon (MPC) yaklaşık %3 daha ucuz çıktı.
- Zirveyi otomatik kısan güvenlik filtresi açıkken basit saat kuralı da ajandan iyiydi.
- Daha akıllı kural, filtresiz dünyada ölçülmedi. Cihaz başına ayrı ajanlar (B planı) ve termal yük yapılmadı.
- Veriler tamamen sentetik (simülasyon); gerçek veriyle doğrulanmadı.

Tam, ayrıntılı ve dürüst özet: [`docs/Notlar.md`](docs/Notlar.md).

## Kurulum ve çalıştırma

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q                                  # 67 test, ~15 sn
python -m mikro_sebeke.deney_asama7 --cikti cikti_v3       # mekanik kural vs ajan (ana sonuç), ~3 dk
python -m mikro_sebeke.deney_asama6 --mod ana --cikti cikti_v3   # teslim filtresi kapalı dünya, ~5 dk
```

Çok işlemli deneyler en fazla 5 işçi kullanır (8 GB bellekte 12 işçi bellek hatası verdi). Tüm tohumlar sabittir; sonuçlar tekrarlanabilir.

## Klasörler

| Klasör | İçeriği |
|---|---|
| `mikro_sebeke/` | Kod: simülatör (`isyeri_simulator.py`), rakipler (`rakipler.py`), planlayıcı/MPC (`planlayici.py`), ajanlar (`ajanlar.py`, `blok_ajan2.py`), deneyler (`deney_asama*.py`) |
| `tests/` | 67 test |
| `cikti_v3/` | Tüm sonuç tabloları (CSV, JSON) ve kayıtlı Q tabloları |
| `docs/` | Notlar, dünya tasarımı, aşama sonuçları, başarı ölçütü, video metni |
| `sunum/` | 12 slaytlık sunumun kaynak dosyaları |

## Yöntem (kısaca)

- **Ajan:** her 4 saatte iki karar: yük ajanı (araç/makineler ne kadar seçici çalışsın) ve batarya ajanı (doldur/boşalt/bekle). Alt düzeyde teslime en yakın işi önce çalıştıran bir zamanlayıcı vardır.
- **Ödül:** `-(fatura − hiçbir şey yönetilmeseydi ödenecek fatura + zirve cezası + 2 × batarya yıpranması + araç cezası + gecikme cezası)`. Ölçüm her zaman gerçek maliyetle yapılır.
- **Eğitim:** 50.000 sanal gün × 5 tohum; kural ayarı ve test akışları eğitimden ayrı tohumlarla.
- **Ceza katsayıları varsayımdır:** araç 10 TL/kWh, makine gecikmesi 150 TL/saat, zirve 100 TL/kW.
