"""Gerçek veri hazırlama (v4): ham kaynakları indirir ve iş yeri simülasyonu için saatlik tabloya çevirir.

Kaynaklar (ayrıntı ve lisanslar: veri/KAYNAKLAR.md):
  1. Elektrik fiyatı  : EPİAŞ gün öncesi piyasa takas fiyatı (PTF), 2016-01 .. 2026-10, saatlik.
                        Zenodo 10.5281/zenodo.24473839 içindeki işlenmiş panel (CC BY 4.0).
  2. Hava (GES, sıcaklık): Open-Meteo Historical Weather API (ERA5), Gebze (40,80 K; 29,43 D), saatlik
                        sıcaklık ve 30° eğik, güneye bakan yüzeye gelen ışınım (CC BY 4.0).
  3. Bina tüketimi   : Building Data Genome Project 2, ofis binası "Hog_office_Elke", 2016-2017 saatlik
                        elektrik sayacı (CC BY 4.0).
  4. Araç şarjı      : Utrecht'te bir ofis otoparkı (a.s.r., SmoothEMS met GridShield), 2020-2024 şarj
                        oturumları; 4TU 10.4121/80ef3824-3f5d-4e45-8794-3b8791efbd13 (CC BY-NC-SA 4.0).

Kaynaklar farklı yer ve yıllardan geldiği için TAKVİMLE eşlenir: simülasyon takvimi PTF'nin takvimidir
(2016-01-01 .. 2026-10-31, İstanbul saati). Bina ve araç günleri, aynı hafta günü ve yakın yılın aynı dönemi
seçilerek bu takvime yerleştirilir (ayrıntı aşağıda). Hiçbir ölçüm sentetik olarak üretilmez; yalnızca
ölçek (bina gücü, GES kurulu gücü, fiyat düzeyi) iş yerine uyarlanır.

Çıktılar (veri/islenmis/):
  saatlik.csv.gz      : tarih_saat, ptf_tl_mwh, fiyat_tl_kwh, dis_sicaklik_c, gti_w_m2, ges_kw, bina_kw,
                        bina_kaynak_tarih
  ev_oturumlari.csv   : tarih, varis_saat, ayrilis_saat, enerji_kwh, kaynak_tarih, kaynak_evse

Çalıştırma: python veri/hazirla.py         (ham dosyalar yoksa indirir; ~200 MB, veri/ham/ altına)
"""
from __future__ import annotations

import json
import pathlib
import urllib.request
import zipfile

import numpy as np
import pandas as pd

KOK = pathlib.Path(__file__).resolve().parent
HAM = KOK / "ham"
CIKTI = KOK / "islenmis"

# --- İş yerine uyarlama (VARSAYIM, belgelenmiş) ---
BINA = "Hog_office_Elke"
BINA_OLCEK = 1.2              # gece ~48 kW, hafta içi öğlen ~137 kW: önceki projenin bina büyüklüğüne yakın
GES_KWP = 100.0               # kurulu GES gücü
GES_KAYIP = 0.86              # inverter, kablo, kirlenme
GES_SICAKLIK_KATSAYI = -0.004  # 1/°C, kristal silisyum
GES_NOCT = 45.0
FIYAT_SABIT = 1.2             # TL/kWh: dağıtım + vergi + YEKDEM gibi saatten bağımsız bileşenler
FIYAT_ENERJI = 2.0            # TL/kWh: 31 günlük ortalama PTF'ye karşılık gelen enerji bileşeni
EV_NOKTALARI = (1802580, 1802661, 1802663, 1802654, 1802658, 1802553)   # aynı hattaki (E) 6 şarj noktası
EV_HAVUZ = ("2021-12-01", "2024-10-01")   # 6 noktanın birlikte çalıştığı dönem
NOKTA_GUC, SARJ_VERIMI = 11.0, 0.95
TOHUM = 4242

URL = {
    "zenodo_vre_code_results.zip": "https://zenodo.org/api/records/24473839/files/VRE_TR_2016_2026_code_results.zip/content",
    "bdg2_electricity_cleaned.csv": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/meters/cleaned/electricity_cleaned.csv",
    "bdg2_metadata.csv": "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/metadata/metadata.csv",
    "ev_ofis_utrecht.csv": "https://data.4tu.nl/file/80ef3824-3f5d-4e45-8794-3b8791efbd13/f2e3498b-1f30-45ac-a440-25215e83f94d",
    "ev_ofis_utrecht_README.txt": "https://data.4tu.nl/file/80ef3824-3f5d-4e45-8794-3b8791efbd13/f2dbd7cf-0647-45c5-8e44-ab3b6d35ad6a",
}
HAVA_URL = ("https://archive-api.open-meteo.com/v1/archive?latitude=40.80&longitude=29.43&start_date={b}&end_date={s}"
            "&hourly=temperature_2m,shortwave_radiation,global_tilted_irradiance&tilt=30&azimuth=0"
            "&timezone=Europe%2FIstanbul")
PANEL = "VRE_Replication_2016_2026/data/processed/panel_hourly.csv.gz"


def indir():
    HAM.mkdir(parents=True, exist_ok=True)
    for ad, url in URL.items():
        if not (HAM / ad).exists():
            print("indiriliyor:", ad, flush=True)
            urllib.request.urlretrieve(url, HAM / ad)
    for y in range(2016, 2027):
        yol = HAM / f"hava_gebze_{y}.json"
        if not yol.exists():
            print("indiriliyor: hava", y, flush=True)
            urllib.request.urlretrieve(HAVA_URL.format(b=f"{y}-01-01", s="2026-10-31" if y == 2026 else f"{y}-12-31"), yol)


def fiyat_serisi() -> pd.DataFrame:
    with zipfile.ZipFile(HAM / "zenodo_vre_code_results.zip") as z, z.open(PANEL) as f:
        p = pd.read_csv(f, compression="gzip", usecols=["datetime", "ptf_nominal"], parse_dates=["datetime"])
    p = p.set_index("datetime").sort_index()
    assert p.index.is_unique and len(p) == 94968, len(p)
    ptf = p["ptf_nominal"].interpolate().clip(lower=0.0)     # 2016 yaz saati geçişinde tek eksik saat
    # Enflasyonu ve 2021-2022'deki düzey sıçramasını ayıklamak için PTF, kendi 31 günlük (ortalanmış) hareketli
    # ortalamasına bölünür: gün içi ve günler arası oynama ile ani sıçramalar (ör. Aralık 2016 doğalgaz krizi)
    # gerçek kalır, TL düzeyi yıllar arasında karşılaştırılabilir olur.
    ort31 = ptf.rolling(31 * 24, center=True, min_periods=7 * 24).mean()
    fiyat = FIYAT_SABIT + FIYAT_ENERJI * ptf / ort31
    return pd.DataFrame({"ptf_tl_mwh": ptf, "fiyat_tl_kwh": fiyat.round(4)})


def hava_serisi(index) -> pd.DataFrame:
    parca = []
    for y in range(2016, 2027):
        h = json.load(open(HAM / f"hava_gebze_{y}.json"))["hourly"]
        parca.append(pd.DataFrame({"t": pd.to_datetime(h["time"]), "ta": h["temperature_2m"],
                                   "gti": h["global_tilted_irradiance"]}))
    h = pd.concat(parca).set_index("t")
    assert len(h) == len(index) and (h.index == index).all()
    gti = h["gti"].clip(lower=0.0)
    tc = h["ta"] + gti * (GES_NOCT - 20.0) / 800.0
    ges = GES_KWP * gti / 1000.0 * GES_KAYIP * (1.0 + GES_SICAKLIK_KATSAYI * (tc - 25.0))
    return pd.DataFrame({"dis_sicaklik_c": h["ta"].round(2), "gti_w_m2": gti.round(1),
                         "ges_kw": ges.clip(lower=0.0).round(3)})


def bina_serisi(gunler: pd.DatetimeIndex) -> tuple[np.ndarray, list]:
    """Her simülasyon günü için 2016/2017'den AYNI HAFTA GÜNÜNDE, yılın en yakın gününü seçer (çift yıl -> 2016)."""
    e = pd.read_csv(HAM / "bdg2_electricity_cleaned.csv", usecols=["timestamp", BINA], parse_dates=["timestamp"],
                    index_col="timestamp")[BINA]
    e = e.interpolate(limit=6).ffill().bfill() * BINA_OLCEK
    kaynak_gunler = {y: pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="D") for y in (2016, 2017)}
    sat, kaynak = [], []
    for d in gunler:
        y = 2016 if d.year % 2 == 0 else 2017
        aday = kaynak_gunler[y][kaynak_gunler[y].dayofweek == d.dayofweek]
        hedef = pd.Timestamp(year=y, month=d.month, day=min(d.day, 28))
        k = aday[np.argmin(np.abs((aday - hedef).days))]
        v = e.loc[k:k + pd.Timedelta(hours=23)].to_numpy()
        assert len(v) == 24, (d, k)
        sat.append(v)
        kaynak.append(k.date())
    return np.concatenate(sat), kaynak


def ev_oturumlari(gunler: pd.DatetimeIndex) -> pd.DataFrame:
    """Seçilen 6 şarj noktasının gerçek oturumları; her simülasyon günü için aynı hafta gününde ve aynı ayda bir
    kaynak gün seçilir. Eğitim/doğrulama günleri (<= 2022) yılın TEK günlerinden, test günleri ÇİFT günlerinden
    seçilir: test, eğitimde kullanılmamış gerçek günlerle yapılır. Hafta sonu ofis otoparkı kapalıdır (veride de
    hafta sonu oturumu yok)."""
    d = pd.read_csv(HAM / "ev_ofis_utrecht.csv", sep=";", parse_dates=["start_datetime", "end_datetime"])
    d = d[d.evse_uid.isin(EV_NOKTALARI)].copy()
    d["gun"] = d.start_datetime.dt.normalize()
    havuz = pd.date_range(*EV_HAVUZ, freq="D")
    havuz = havuz[havuz.dayofweek < 5]
    gruplu = {g: x for g, x in d.groupby("gun")}
    rng = np.random.default_rng(TOHUM)
    sat = []
    for t in gunler:
        if t.dayofweek >= 5:
            continue
        test = t.year >= 2023
        aday = havuz[(havuz.dayofweek == t.dayofweek) & (havuz.month == t.month)
                     & ((havuz.dayofyear % 2 == 0) == test)]
        k = aday[rng.integers(len(aday))]
        x = gruplu.get(k)
        if x is None:
            continue
        for r in x.sort_values("start_datetime").itertuples():
            bas = r.start_datetime.hour + r.start_datetime.minute / 60
            son = r.end_datetime.hour + r.end_datetime.minute / 60
            varis = int(np.floor(bas))
            ayrilis = int(min(24, max(varis + 1, np.ceil(son))))
            enerji = min(float(r.total_energy), (ayrilis - varis) * NOKTA_GUC * SARJ_VERIMI)
            sat.append((t.date(), varis, ayrilis, round(enerji, 3), k.date(), r.evse_uid))
    return pd.DataFrame(sat, columns=["tarih", "varis_saat", "ayrilis_saat", "enerji_kwh", "kaynak_tarih",
                                      "kaynak_evse"])


def main():
    indir()
    CIKTI.mkdir(parents=True, exist_ok=True)
    f = fiyat_serisi()
    h = hava_serisi(f.index)
    gunler = pd.date_range(f.index[0].normalize(), f.index[-1].normalize(), freq="D")
    bina, kaynak = bina_serisi(gunler)
    s = f.join(h)
    s["bina_kw"] = np.round(bina, 3)
    s["bina_kaynak_tarih"] = np.repeat([str(k) for k in kaynak], 24)
    s.index.name = "tarih_saat"
    s.to_csv(CIKTI / "saatlik.csv.gz", compression="gzip")
    ev = ev_oturumlari(gunler)
    ev.to_csv(CIKTI / "ev_oturumlari.csv", index=False)
    print(f"saatlik: {len(s)} satır, {len(gunler)} gün | EV oturumu: {len(ev)}")
    print(s[["ptf_tl_mwh", "fiyat_tl_kwh", "dis_sicaklik_c", "ges_kw", "bina_kw"]].describe().round(2).to_string())
    print("yıllık ortalama fiyat:", s.fiyat_tl_kwh.groupby(s.index.year).mean().round(2).to_dict())
    print("iş günü başına oturum:", round(len(ev) / (gunler.dayofweek < 5).sum(), 2),
          "| ort. enerji:", round(ev.enerji_kwh.mean(), 1))


if __name__ == "__main__":
    main()
