"""v5 ana deney: işleri KENDİSİ yöneten derin ajan (saatlik, cihaz başına) + tüm rakipler, gerçek veri, filtresiz.

Kurallar güçlendirilmez: mekanik kural (saat programı) ve elle yazılmış akıllı kural v4.0 ayarlarıyla (2022'de
ayarlanmış, ``cikti_v4/v40/ayarlar.json``) kalır. v4 ajanları (EDF ayarı seçen tablo ve blok DQN) ``cikti_v4/modeller.pkl``
dosyasından okunur. Yeni ajan burada eğitilir: eğitimin başında akıllı kuralı öğretmen olarak izler (DQfD), sonra
kendi kararlarıyla devam eder; batarya ve depoda depolanan enerjinin değeri potansiyel olarak eklenir.

Çalıştırma: python -m mikro_sebeke.deney_v5 --asama hepsi        (önce: deney_v4; ~45 dk)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .ajan_v4 import DQNPolitikasi, TabloPolitikasi, topluluk
from .ajan_v5 import CihazDQNAyar, CihazDQNPolitikasi, egit
from .deney_v4 import SUT
from .gercek_veri import TEST_DONEMLERI, gercek_cfg, gunler
from .rakipler import KontrolsuzPolitika, SaatProgramiPolitikasi
from .rakipler_v4 import AkilliKuralPolitikasi, MPCGercekPolitikasi, degerlendir, ust_sinir

KOK = pathlib.Path(__file__).resolve().parents[1]
CIKTI = KOK / "cikti_v5"
ISCI = 4
TOHUMLAR = range(3)


def _isci():
    import torch
    torch.set_num_threads(1)


def _egit(t):
    import torch
    torch.set_num_threads(3)
    cfg = gercek_cfg()
    ayar = json.load(open(KOK / "cikti_v4" / "v40" / "ayarlar.json"))
    ogretmen = AkilliKuralPolitikasi(cfg, **ayar["akilli"])        # öğretmenle başlama (eğitimin ilk %40'ı, 1 -> 0)
    return t, egit(cfg, t, CihazDQNAyar(), ogretmen=ogretmen)


def asama_egit():
    t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        sonuc = dict(ex.map(_egit, TOHUMLAR))
    modeller = [sonuc[t] for t in TOHUMLAR]
    pickle.dump(modeller, open(CIKTI / "cihaz_dqn_modeller.pkl", "wb"))
    pd.DataFrame([{"tohum": t, "gun": g, "dogrulama_toplam": v, "ev_hedef_orani": e, "gecikme_saat": m}
                  for t, r in enumerate(modeller) for g, v, e, m in r["egri"]]).to_csv(
        CIKTI / "cihaz_dqn_ogrenme_egrisi.csv", index=False)
    print(f"[eğitim {time.time() - t0:.0f} sn] en iyi gün: {[r['en_iyi_gun'] for r in modeller]}", flush=True)
    return modeller


def politikalar(cfg, cihaz):
    ayar = json.load(open(KOK / "cikti_v4" / "v40" / "ayarlar.json"))
    v4 = pickle.load(open(KOK / "cikti_v4" / "modeller.pkl", "rb"))
    tabs = [r["tablolar"] for r in v4["sarsa"]]
    en = min(cihaz, key=lambda r: min(e[1] for e in r["egri"]))
    return [("Referans: hiçbir şey yönetilmiyor", KontrolsuzPolitika(cfg)),
            ("Mekanik kural (saat programı)", SaatProgramiPolitikasi(cfg, **ayar["saat"])),
            ("Akıllı kural (elle yazılmış EDF zamanlayıcı)", AkilliKuralPolitikasi(cfg, **ayar["akilli"])),
            ("Ajan tablo (EDF ayarı seçer, SARSA topluluk)", TabloPolitikasi(cfg, topluluk(tabs))),
            ("Ajan derin blok (EDF ayarı seçer, 3 tohum ort.)", [DQNPolitikasi(cfg, r["durum_sozlugu"]) for r in v4["dqn"]]),
            ("Ajan derin, işleri kendisi yönetir (3 tohum ort.)", [CihazDQNPolitikasi(cfg, r["durum_sozlugu"]) for r in cihaz]),
            ("Ajan derin, işleri kendisi yönetir (doğrulamada en iyi)", CihazDQNPolitikasi(cfg, en["durum_sozlugu"])),
            ("MPC (24 saatlik optimizasyon)", MPCGercekPolitikasi(cfg))]


def _test(arg):
    donem, cihaz = arg
    _isci()
    cfg = gercek_cfg()
    g = gunler(cfg, donem)
    sat = []
    for ad, pol in politikalar(cfg, cihaz):
        if isinstance(pol, list):
            ss = [degerlendir(p, cfg, g) for p in pol]
            s = {k: float(np.mean([x[k] for x in ss])) for k in SUT}
            s["toplam_std"] = float(np.std([x["toplam"] for x in ss]))
        else:
            s = degerlendir(pol, cfg, g)
        sat.append({"yontem": ad, "donem": donem, "gun": len(g), **{k: s[k] for k in SUT},
                    "toplam_std": s.get("toplam_std", np.nan)})
    u = ust_sinir(cfg, g)
    sat.append({"yontem": "Üst sınır (yarını bilen ideal plan)", "donem": donem, "gun": len(g),
                "toplam": u["toplam"], "tepe_kw": u["tepe_kw"]})
    print(f"[test {donem} bitti]", flush=True)
    return sat


def asama_test(cihaz):
    t0 = time.time()
    with ProcessPoolExecutor(ISCI, initializer=_isci) as ex:
        sat = [r for s in ex.map(_test, [(d, cihaz) for d in TEST_DONEMLERI]) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(CIKTI / "tablo_v5_donem.csv", index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    sut = [c for c in (*SUT, "toplam_std") if c in df.columns]
    ort = df.groupby("yontem", sort=False).apply(
        lambda x: pd.Series({c: np.average(x[c], weights=x["gun"]) if x[c].notna().all() else np.nan for c in sut}),
        include_groups=False).loc[sira]
    ort.to_csv(CIKTI / "tablo_v5.csv")
    pd.set_option("display.width", 250)
    print(ort[["toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "depo_ceza", "ev_hedef_orani",
               "makine_gecikme_saat", "tepe_kw", "toplam_std"]].round(2).to_string())
    print(df.pivot(index="yontem", columns="donem", values="toplam").loc[sira].round(1).to_string())
    print(f"[test {time.time() - t0:.0f} sn]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", default="hepsi", choices=("egit", "test", "hepsi"))
    a = ap.parse_args()
    CIKTI.mkdir(exist_ok=True)
    t0 = time.time()
    cihaz = asama_egit() if a.asama in ("egit", "hepsi") else pickle.load(open(CIKTI / "cihaz_dqn_modeller.pkl", "rb"))
    if a.asama in ("test", "hepsi"):
        asama_test(cihaz)
    print(f"toplam süre {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
