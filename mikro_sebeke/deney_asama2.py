"""Aşama 2 deneyi: rakipler (kontrolsüz, eşik, EDF, MPC, üst sınır) 4 bağımsız 90 günlük test akışında.

Ayar yeri: eşik/EDF ızgarası ve MPC terminal değeri DOĞRULAMA akışında (tohum 2000) seçilir; test
akışları (3000-3003) ayar sırasında hiç görülmez. Kural, EDF ve MPC aynı kalkan ayarıyla çalışır.

Çalıştırma:  python -m mikro_sebeke.deney_asama2 --cikti cikti_v3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import isyeri_yapilandirma
from .rakipler import (EDFPolitikasi, EsikPolitikasi, KontrolsuzPolitika, MPCPolitikasi, degerlendir,
                       edf_ayarla, esik_ayarla, ust_sinir)
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN = 90
DOGRULAMA_GUN = 60
MPC_AYAR_GUN = 20
SUTUNLAR = ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "tepe_kw",
            "ev_hedef_orani", "ev_eksik_kwh", "makine_gecikme_saat", "ev_reddedilen")


def _satir(ad, akis, s):
    return {"yontem": ad, "akis": akis, **{k: s[k] for k in SUTUNLAR if k in s}}


def _test_akisi(args):
    akis, esik_p, edf_p, mpc_terminal = args
    cfg_k = isyeri_yapilandirma(tepe_kalkani=True, teslim_kalkani=True)
    cfg_0 = isyeri_yapilandirma()
    g = isyeri_gunleri(cfg_k, akis, GUN)
    satirlar = [
        _satir("Kontrolsüz (kalkansız)", akis, degerlendir(KontrolsuzPolitika(cfg_0), cfg_0, g)),
        _satir("Kontrolsüz + kalkanlar", akis, degerlendir(KontrolsuzPolitika(cfg_k), cfg_k, g)),
        _satir("Eşik kuralı (ayarlı)", akis, degerlendir(EsikPolitikasi(cfg_k, **esik_p), cfg_k, g)),
        _satir("EDF zamanlayıcı (ayarlı)", akis, degerlendir(EDFPolitikasi(cfg_k, **edf_p), cfg_k, g)),
    ]
    mpc = MPCPolitikasi(cfg_k, terminal_deger=mpc_terminal)
    s = degerlendir(mpc, cfg_k, g)
    s["mpc_cozum_hatasi"] = mpc.cozum_hatalari
    satirlar.append(_satir("MPC (MILP, 24 saat)", akis, s))
    ub = ust_sinir(cfg_k, g)
    satirlar.append({"yontem": "Üst sınır (LP, mükemmel bilgi)", "akis": akis, "toplam": ub["toplam"],
                     "tepe_kw": ub["tepe_kw"]})
    return satirlar, mpc.cozum_hatalari


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    ap.add_argument("--isci", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.cikti, exist_ok=True)
    t0 = time.time()

    cfg_k = isyeri_yapilandirma(tepe_kalkani=True, teslim_kalkani=True)
    dog = isyeri_gunleri(cfg_k, AKIS_TOHUMLARI["dogrulama"], DOGRULAMA_GUN)
    esik_p, esik_tablo = esik_ayarla(cfg_k, dog)
    edf_p, edf_tablo = edf_ayarla(cfg_k, dog)
    mpc_tablo = []
    for tv in (1.0, 2.0, 3.0):
        s = degerlendir(MPCPolitikasi(cfg_k, terminal_deger=tv), cfg_k, dog[:MPC_AYAR_GUN])
        mpc_tablo.append({"terminal_deger": tv, "toplam": s["toplam"]})
    mpc_tv = min(mpc_tablo, key=lambda r: r["toplam"])["terminal_deger"]
    print(f"[ayar {time.time() - t0:.0f} sn] esik={esik_p} edf={edf_p} mpc_terminal={mpc_tv}", flush=True)
    pd.DataFrame(esik_tablo).to_csv(os.path.join(a.cikti, "ayar_esik_dogrulama.csv"), index=False)
    pd.DataFrame(edf_tablo).to_csv(os.path.join(a.cikti, "ayar_edf_dogrulama.csv"), index=False)
    pd.DataFrame(mpc_tablo).to_csv(os.path.join(a.cikti, "ayar_mpc_dogrulama.csv"), index=False)

    isler = [(ak, esik_p, edf_p, mpc_tv) for ak in AKIS_TOHUMLARI["test"]]
    with ProcessPoolExecutor(max_workers=a.isci) as ex:
        sonuc = list(ex.map(_test_akisi, isler))
    satirlar = [r for s, _ in sonuc for r in s]
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(a.cikti, "tablo_asama2_akis_bazinda.csv"), index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    ort = df.groupby("yontem", sort=False)[[c for c in df.columns if c not in ("yontem", "akis")]].mean().loc[sira]
    ort.to_csv(os.path.join(a.cikti, "tablo_asama2_rakipler.csv"))
    with open(os.path.join(a.cikti, "asama2_ayarlar.json"), "w", encoding="utf-8") as f:
        json.dump({"esik": esik_p, "edf": edf_p, "mpc_terminal_deger": mpc_tv, "mpc_cozum_hatalari": [h for _, h in sonuc],
                   "test_akislari": list(AKIS_TOHUMLARI["test"]), "gun": GUN}, f, indent=2, ensure_ascii=False)
    pd.set_option("display.width", 200)
    print(ort.round(1).to_string())
    pivot = df.pivot(index="yontem", columns="akis", values="toplam").loc[sira]
    print(pivot.round(1).to_string())
    print(f"toplam süre {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
