"""Aşama 4b: duyarlılık. Ceza katsayıları, EV yoğunluğu, fiyat oynaklığı (bilgi seviyesi 0, aynı kalkanlar).

Her varyantta kural (EDF) o dünyanın DOĞRULAMA akışında yeniden ayarlanır, blok ajanı o dünyada yeniden
eğitilir (3 tohum, 50k gün), MPC aynı dünyada çalışır. Ölçüm: test akışları 3000-3001, 60 gün.
Çalıştırma: python -m mikro_sebeke.deney_asama4_duyarlilik --cikti cikti_v3
"""
from __future__ import annotations

import argparse
import itertools
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .blok_ajan import BlokAjanPolitikasi, blok_egit
from .config import EVCfg, isyeri_yapilandirma
from .hiyerarsik import egitim_cfg
from .rakipler import EDFPolitikasi, KontrolsuzPolitika, MPCPolitikasi, degerlendir
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN_TEST, GUN_DOGRULAMA, GUN_EGITIM, TOHUMLAR = 60, 60, 50000, range(3)
AKISLAR = AKIS_TOHUMLARI["test"][:2]
IZGARA = dict(esik=(2.6, 3.2, 3.8, 4.4), tavan_kw=(150.0, 175.0, 200.0), marj=(2.0, 4.0))
_V = tuple(EVCfg().varis_ortalama_hafta_ici)
VARYANTLAR = {
    "ceza düşük (EV 5, gecikme 75)": dict(ev={"ceza_tl_kwh": 5.0}, makine={"gecikme_ceza_tl_saat": 75.0}),
    "ceza yüksek (EV 20, gecikme 300)": dict(ev={"ceza_tl_kwh": 20.0}, makine={"gecikme_ceza_tl_saat": 300.0}),
    "EV seyrek (x0,5)": dict(ev={"varis_ortalama_hafta_ici": tuple(x * 0.5 for x in _V)}),
    "EV yoğun (x1,5)": dict(ev={"varis_ortalama_hafta_ici": tuple(x * 1.5 for x in _V)}),
    "fiyat oynaklığı düşük": dict(ortam=dict(fiyat_gun_std=0.15, fiyat_saat_std=0.04, fiyat_sicrama_olasiligi=0.1)),
    "fiyat oynaklığı yüksek": dict(ortam=dict(fiyat_gun_std=0.45, fiyat_saat_std=0.12, fiyat_sicrama_olasiligi=0.3)),
    "ana dünya (referans)": dict(),
}


def _varyant(ad):
    v = VARYANTLAR[ad]
    ev, mk, ort = v.get("ev"), v.get("makine"), v.get("ortam", {})
    cfg = egitim_cfg(ort, ev=ev, makine=mk)                       # kalkanlı
    cfg0 = isyeri_yapilandirma(ev=ev, makine=mk, **ort)           # kalkansız (kontrolsüz referans)
    dog = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], GUN_DOGRULAMA)
    adlar = list(IZGARA)
    en_iyi = None
    for d in itertools.product(*(IZGARA[k] for k in adlar)):
        p = dict(zip(adlar, d))
        t = degerlendir(EDFPolitikasi(cfg, ucuz=2.0, pahali=3.5, **p), cfg, dog)["toplam"]
        if en_iyi is None or t < en_iyi[1]:
            en_iyi = (p, t)
    edf_p = en_iyi[0]
    tab = [blok_egit("q_learning", t, GUN_EGITIM, bilgi=0, cfg_bayraklar=ort, ev=ev, makine=mk)[:2] for t in TOHUMLAR]
    sat = []
    for ak in AKISLAR:
        g = isyeri_gunleri(cfg, ak, GUN_TEST)
        r = {"Kontrolsüz (kalkansız)": degerlendir(KontrolsuzPolitika(cfg0), cfg0, g),
             "Kontrolsüz + kalkanlar": degerlendir(KontrolsuzPolitika(cfg), cfg, g),
             "EDF (yeniden ayarlı)": degerlendir(EDFPolitikasi(cfg, ucuz=2.0, pahali=3.5, **edf_p), cfg, g),
             "MPC": degerlendir(MPCPolitikasi(cfg, terminal_deger=3.0), cfg, g)}
        for vad, vkw in (("düz", dict(min_ziyaret=5, marj_tl=0.0)), ("temkinli", dict(min_ziyaret=30, marj_tl=40.0))):
            tek = [degerlendir(BlokAjanPolitikasi(cfg, q, n, **vkw), cfg, g) for q, n in tab]
            r[f"Blok ajanı ({vad})"] = {k: float(np.mean([x[k] for x in tek]))
                                         for k in ("toplam", "ev_hedef_orani", "makine_gecikme_saat")}
        for y, s in r.items():
            sat.append({"varyant": ad, "yontem": y, "akis": ak, "toplam": s["toplam"],
                        "ev_hedef_orani": s["ev_hedef_orani"], "makine_gecikme_saat": s["makine_gecikme_saat"]})
    return sat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    ap.add_argument("--isci", type=int, default=5)
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(a.isci) as ex:
        satirlar = [r for s in ex.map(_varyant, list(VARYANTLAR)) for r in s]
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(a.cikti, "tablo_asama4_duyarlilik_akis_bazinda.csv"), index=False)
    ort = df.groupby(["varyant", "yontem"], sort=False)[["toplam", "ev_hedef_orani", "makine_gecikme_saat"]].mean()
    ort.to_csv(os.path.join(a.cikti, "tablo_asama4_duyarlilik.csv"))
    pd.set_option("display.width", 220)
    print(df.pivot_table(index="varyant", columns="yontem", values="toplam", sort=False).round(1).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
