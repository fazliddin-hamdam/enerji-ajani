"""Gerçek veri dünyası (v4): ``veri/islenmis`` tablolarını ``GunVerisi`` listesine çevirir.

Kaynaklar ve işleme: ``veri/hazirla.py`` ve ``veri/KAYNAKLAR.md``. Bu modül yalnızca okur:

* Fiyat (EPİAŞ PTF'den), GES (Open-Meteo ışınımından), dış sıcaklık ve bina yükü (BDG2 ofis binası) saatlik
  tablodan gelir. Gün öncesi fiyat gerçektir ve bir gün önceden bilinir (yarının fiyatı 14:00'ten sonra).
* Araçlar: 6 gerçek şarj noktasının oturumları (Utrecht ofis otoparkı). Saatlik çözünürlükte art arda gelen
  oturumlar aynı saate düşüp çakışabildiği için 8 noktaya geliş sırasıyla atanır; boş nokta yoksa araç reddedilir.
* Makine işleri gerçek veri DEĞİLDİR: önceki sürümdeki iş modeli (``esnek_yuk.is_uret``) her gün için sabit
  tohumla üretilir. Bu yüzden atölye kısmı bir varsayımdır.

Dönemler zamana göre ayrılır (gelecek hiç görülmez): eğitim 2016-2021, doğrulama (kural ayarı) 2022,
test 2023, 2024, 2025 ve 2026 (Ocak-Ekim).
"""

from __future__ import annotations

import datetime as dt
import functools
import pathlib
from dataclasses import replace

import numpy as np
import pandas as pd

from .config import isyeri_yapilandirma
from .esnek_yuk import Arac, is_uret
from .veri_uretici import GunVerisi

VERI = pathlib.Path(__file__).resolve().parents[1] / "veri" / "islenmis"
BASLANGIC = dt.date(2016, 1, 1)
DONEMLER = {
    "egitim": ("2016-01-01", "2021-12-31"),
    "dogrulama": ("2022-01-01", "2022-12-31"),
    "test_2023": ("2023-01-01", "2023-12-31"),
    "test_2024": ("2024-01-01", "2024-12-31"),
    "test_2025": ("2025-01-01", "2025-12-31"),
    "test_2026": ("2026-01-01", "2026-10-31"),
}
TEST_DONEMLERI = ("test_2023", "test_2024", "test_2025", "test_2026")
_MAKINE_TOHUM = 777


def gercek_cfg(**ortam):
    """Gerçek veri dünyası: 8 şarj noktası (akım ayarlı: 0/25/50/75/100 %), soğuk depo, gün öncesi fiyat (bilgi 1, yarın 14:00'te), filtresiz.

    Göreli ödül ve eğitimde 2x yıpranma yalnızca ÖDÜLÜ şekillendirir; ölçülen maliyet değişmez.
    """
    c = isyeri_yapilandirma(ev={"nokta_sayisi": 8, "seviyeler": (0.0, 0.25, 0.5, 0.75, 1.0)}, **{
        "soc_devret": True, "bilgi_seviyesi": 1, "gunoncesi_saat": 14, "ay_uzunlugu_gun": 31,
        "tepe_kalkani": False, "teslim_kalkani": False, "odul_goreli": True, "yipranma_egitim_carpan": 2.0,
        "fiyat_tahmin_hatasi_std": 0.0, **ortam})
    return replace(c, depo=replace(c.depo, etkin=True)).dogrula()


@functools.lru_cache(maxsize=1)
def _tablolar():
    s = pd.read_csv(VERI / "saatlik.csv.gz", parse_dates=["tarih_saat"])
    ev = pd.read_csv(VERI / "ev_oturumlari.csv", parse_dates=["tarih"])
    gun = s.tarih_saat.dt.date.to_numpy()[::24]
    a = {k: s[k].to_numpy(float).reshape(-1, 24) for k in ("fiyat_tl_kwh", "ges_kw", "bina_kw", "dis_sicaklik_c")}
    ev_gun = {d.date(): x for d, x in ev.groupby("tarih")}
    return gun, a, ev_gun


def _araclar(x, nokta_sayisi: int) -> tuple:
    if x is None:
        return ()
    serbest = [0] * nokta_sayisi
    out = []
    for r in x.sort_values(["varis_saat", "ayrilis_saat"]).itertuples():
        nokta = -1
        for i, s in enumerate(serbest):
            if s <= r.varis_saat:
                nokta, serbest[i] = i, int(r.ayrilis_saat)
                break
        out.append(Arac(int(r.varis_saat), int(r.ayrilis_saat), 0.0, 0.0, float(r.enerji_kwh), nokta))
    return tuple(out)


def gunler(cfg, donem: str) -> list[GunVerisi]:
    """``DONEMLER[donem]`` aralığındaki ardışık gerçek günler."""
    bas, son = (dt.date.fromisoformat(t) for t in DONEMLER[donem])
    tarihler, a, ev_gun = _tablolar()
    i0 = (bas - BASLANGIC).days
    i1 = (son - BASLANGIC).days
    assert tarihler[i0] == bas and tarihler[i1] == son
    out = []
    for i in range(i0, i1 + 1):
        d = tarihler[i]
        hs = d.weekday() >= 5
        j = i - 1                                   # bina tahmini: aynı türden (iş günü / hafta sonu) önceki gün
        while j >= 0 and (tarihler[j].weekday() >= 5) != hs:
            j -= 1
        tahmin = a["bina_kw"][max(j, 0)].copy()
        r_mk = np.random.default_rng(np.random.SeedSequence(_MAKINE_TOHUM, spawn_key=(i,)))
        fiyat = a["fiyat_tl_kwh"][i].copy()
        out.append(GunVerisi(
            tuketim_kw=a["bina_kw"][i].copy(), ges_kw=a["ges_kw"][i].copy(),
            gercek_fiyat=fiyat, gozlenen_fiyat=fiyat, bulutlu=False, hafta_sonu=hs,
            gun_indeksi=i, ay_gunu=d.day - 1,
            araclar=_araclar(ev_gun.get(d), cfg.ev.nokta_sayisi),
            isler=is_uret(r_mk, cfg.makine, hs),
            gunoncesi_fiyat=fiyat, gunoncesi_varis=np.zeros(24),
            dis_sicaklik=a["dis_sicaklik_c"][i].copy(), ay_anahtari=(d.year, d.month),
            tuketim_tahmini=tahmin, tarih=d,
        ))
    return out
