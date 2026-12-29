# Veri kaynakları (v4, gerçek veri)

Ham dosyalar `veri/ham/` altına indirilir (~200 MB, repoda yok). İşlenmiş tablolar `veri/islenmis/` altındadır ve
`python veri/hazirla.py` ile yeniden üretilir.

| Bileşen | Kaynak | Dönem, çözünürlük | Lisans | Nasıl kullanıldı |
|---|---|---|---|---|
| Elektrik fiyatı | EPİAŞ Şeffaflık Platformu, gün öncesi piyasa takas fiyatı (PTF). Erişim: işlenmiş panel, Zenodo [10.5281/zenodo.24473839](https://doi.org/10.5281/zenodo.24473839) ("Variable Renewable Energy and Spread Dynamics in an Emerging Electricity Market"), dosya `data/processed/panel_hourly.csv.gz` | 2016-01-01 … 2026-10-31, saatlik (94.968 saat) | CC BY 4.0 (EPİAŞ verisi kaynak gösterilerek kullanılabilir) | Fiyat = 1,2 TL/kWh (dağıtım, vergi vb. sabit bileşen) + 2,0 × PTF / PTF'nin 31 günlük ortalaması. Gün içi ve günler arası oynama gerçek; enflasyon ve 2021-22 düzey sıçraması ayıklanır. |
| Hava: sıcaklık ve güneş | Open-Meteo Historical Weather API (ERA5 yeniden analizi), Gebze (40,80 K; 29,43 D) | 2016-2026, saatlik | CC BY 4.0 ("Weather data by Open-Meteo.com") | 30° eğik, güneye bakan yüzey ışınımından 100 kWp GES üretimi (kayıp %14, sıcaklık katsayısı −%0,4/°C). Dış sıcaklık soğuk depoyu etkiler. |
| Bina tüketimi | Building Data Genome Project 2 (Miller vd., 2020), ofis binası `Hog_office_Elke`, [github.com/buds-lab/building-data-genome-project-2](https://github.com/buds-lab/building-data-genome-project-2) | 2016-2017, saatlik | CC BY 4.0 | ×1,2 ölçeklendi. Her simülasyon günü için aynı hafta gününde, yılın en yakın günü seçilir (çift yıllar 2016'dan, tek yıllar 2017'den). |
| Araç şarjı | Utrecht'te bir ofis otoparkı (a.s.r., SmoothEMS met GridShield), 4TU [10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13](https://doi.org/10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13) | 2020-08 … 2024-10, oturum bazında (55.379 oturum) | CC BY-NC-SA 4.0 (ticari olmayan kullanım) | Aynı hattaki 6 şarj noktasının gerçek oturumları (geliş, ayrılış, enerji). Her iş günü için aynı ay ve hafta gününden bir kaynak gün seçilir; eğitim/doğrulama günleri yılın tek günlerinden, test günleri çift günlerinden. Hafta sonu otopark kapalı. |

## Gerçek olmayan (varsayım) parçalar

- **Makine işleri** (fırın, pres, yıkama): önceki sürümdeki iş modeli, her gün için sabit tohumla üretilir.
- **Soğuk depo**: fiziksel model (ısıl kütle, ısı geçirgenliği, COP); parametreler varsayımdır (`DepoCfg`).
- **Ceza katsayıları**: zirve 100 TL/kW, eksik şarj 10 TL/kWh, makine gecikmesi 150 TL/saat, depo bant dışı 40 TL/°C·saat.
- **Takvim eşleme**: bina (ABD, 2016-17) ve araç (Hollanda, 2020-24) verisi Türkiye takvimine hafta günü ve
  mevsimle eşlenir; Türkiye'deki resmî tatiller ayrıca modellenmedi.

## Atıf

- EPİAŞ Şeffaflık Platformu, https://seffaflik.epias.com.tr
- Zippenfenig, P. (2023). Open-Meteo.com Weather API. https://doi.org/10.5281/zenodo.7970649 ; Hersbach vd. (2020), ERA5.
- Miller, C. vd. (2020). The Building Data Genome Project 2. Scientific Data 7, 368.
- Project Consortium SmoothEMS met GridShield (2024). Electric Vehicle Charging Session Data of Large Office Parking Lot. 4TU.ResearchData.
