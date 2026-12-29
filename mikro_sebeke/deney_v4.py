"""v4 ana deney: GERÇEK veriyle iş yeri enerji yönetimi (filtresiz dünya).

Dönemler (zamana göre, gelecek görülmez): eğitim 2016-2021, doğrulama 2022, test 2023 / 2024 / 2025 / 2026 (Oca-Eki).

Yöntemler:
  Referans: hiçbir şey yönetilmiyor (araç gelince tam güç, iş hazır olunca çalış, depo normal termostat)
  Mekanik kural: saat programlı batarya; saat pencereleri 2022'de ayarlanır ("batarya kullanma" seçeneği dahil)
  Akıllı kural: EDF + zirve kesen batarya + ön soğutan depo; 2022'de ızgara aramasıyla ayarlanır
  Ajan (tablo): Q-Learning ve SARSA, 3 tablo, 5 tohum, 50.000 gün (eğitim yılları döngüyle)
  Ajan (derin, DQN): dallanan DQN, 3 tohum, 30.000 gün; en iyi ağ 2022'ye göre seçilir
  MPC: her saat 24 saatlik MILP
  Üst sınır: yarını bilen ideal plan (aylık LP)

Çalıştırma (aşamalar ayrı ayrı da çalışır; sonuçlar cikti_v4/ altına):
  python -m mikro_sebeke.deney_v4 --asama hepsi
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .ajan_v4 import DQNAyar, DQNPolitikasi, TabloPolitikasi, dqn_egit, tablo_egit, topluluk
from .gercek_veri import TEST_DONEMLERI, gercek_cfg, gunler
from .rakipler import KontrolsuzPolitika, SaatProgramiPolitikasi
from .rakipler_v4 import (IZ_AKILLI, AkilliKuralPolitikasi, MPCGercekPolitikasi, degerlendir, izgara,
                          saat_izgarasi, ust_sinir)

CIKTI = pathlib.Path(__file__).resolve().parents[1] / "cikti_v4"
ISCI = 4                       # 8 GB bellek için güvenli işçi sayısı
TABLO_GUN, TABLO_TOHUM = 50000, range(5)
DQN_GUN, DQN_TOHUM = 30000, range(3)
SUT = ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "depo_ceza", "ev_hedef_orani",
       "ev_eksik_kwh", "ev_reddedilen", "makine_gecikme_saat", "depo_ihlal_saat", "depo_kwh", "tepe_kw")


def _isci_baslat():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
def _dene(arg):
    tur, p = arg
    cfg = gercek_cfg()
    g = gunler(cfg, "dogrulama")
    pol = SaatProgramiPolitikasi(cfg, **p) if tur == "saat" else AkilliKuralPolitikasi(cfg, **p)
    return tur, p, degerlendir(pol, cfg, g)["toplam"]


def asama_ayar():
    t0 = time.time()
    isler = [("saat", p) for p in saat_izgarasi()] + [("akilli", p) for p in izgara(IZ_AKILLI)]
    with ProcessPoolExecutor(ISCI, initializer=_isci_baslat) as ex:
        sonuc = list(ex.map(_dene, isler, chunksize=8))
    tablo = pd.DataFrame([{"tur": t, **p, "toplam": v} for t, p, v in sonuc])
    tablo.to_csv(CIKTI / "ayar_dogrulama_2022.csv", index=False)
    ayar = {tur: min([(p, v) for t, p, v in sonuc if t == tur], key=lambda r: r[1])[0] for tur in ("saat", "akilli")}
    json.dump(ayar, open(CIKTI / "ayarlar.json", "w"), indent=1)
    print(f"[ayar {time.time() - t0:.0f} sn] {json.dumps(ayar)}", flush=True)
    return ayar


# ---------------------------------------------------------------------------
def _egit(arg):
    tur, t = arg
    cfg = gercek_cfg()
    if tur == "dqn":
        import torch
        torch.set_num_threads(2)
        r = dqn_egit(cfg, t, DQNAyar(gun=DQN_GUN))
        return tur, t, r
    tab, sure = tablo_egit(cfg, tur, t, TABLO_GUN)
    return tur, t, dict(tablolar=tab, sure_sn=sure)


def asama_egit():
    t0 = time.time()
    isler = [("dqn", t) for t in DQN_TOHUM] + [(tur, t) for tur in ("q_learning", "sarsa") for t in TABLO_TOHUM]
    with ProcessPoolExecutor(ISCI, initializer=_isci_baslat) as ex:
        sonuc = list(ex.map(_egit, isler))
    modeller = {"q_learning": [], "sarsa": [], "dqn": []}
    for tur, t, r in sorted(sonuc, key=lambda x: (x[0], x[1])):
        modeller[tur].append(r)
    with open(CIKTI / "modeller.pkl", "wb") as f:
        pickle.dump(modeller, f)
    egri = [{"tohum": t, "gun": gn, "dogrulama_toplam": v} for t, r in enumerate(modeller["dqn"]) for gn, v in r["egri"]]
    pd.DataFrame(egri).to_csv(CIKTI / "dqn_ogrenme_egrisi.csv", index=False)
    sure = {tur: [round(r["sure_sn"]) for r in rs] for tur, rs in modeller.items()}
    print(f"[eğitim {time.time() - t0:.0f} sn] süreler: {sure}; DQN en iyi gün: "
          f"{[r['en_iyi_gun'] for r in modeller['dqn']]}", flush=True)
    return modeller


# ---------------------------------------------------------------------------
def politikalar(cfg, ayar, modeller, mpc=True):
    """(ad, politika ya da politika listesi) — liste: tohumların ortalaması raporlanır."""
    out = [("Referans: hiçbir şey yönetilmiyor", KontrolsuzPolitika(cfg)),
           ("Mekanik kural (saat programı)", SaatProgramiPolitikasi(cfg, **ayar["saat"])),
           ("Akıllı kural (EDF + zirve + ön soğutma)", AkilliKuralPolitikasi(cfg, **ayar["akilli"]))]
    for tur, ad in (("q_learning", "Q-Learning"), ("sarsa", "SARSA")):
        tabs = [r["tablolar"] for r in modeller[tur]]
        out.append((f"Ajan tablo {ad} - tek (5 tohum ort.)", [TabloPolitikasi(cfg, t) for t in tabs]))
        out.append((f"Ajan tablo {ad} - topluluk", TabloPolitikasi(cfg, topluluk(tabs))))
    dq = modeller["dqn"]
    out.append(("Ajan derin DQN - tek (3 tohum ort.)", [DQNPolitikasi(cfg, r["durum_sozlugu"]) for r in dq]))
    en = min(dq, key=lambda r: min(v for _, v in r["egri"]))
    out.append(("Ajan derin DQN - doğrulamada en iyi tohum", DQNPolitikasi(cfg, en["durum_sozlugu"])))
    if mpc:
        out.append(("MPC (24 saatlik optimizasyon)", MPCGercekPolitikasi(cfg)))
    return out


def _test(arg):
    donem, ayar, modeller = arg
    _isci_baslat()
    cfg = gercek_cfg()
    g = gunler(cfg, donem)
    sat = []
    for ad, pol in politikalar(cfg, ayar, modeller):
        t0 = time.perf_counter()
        if isinstance(pol, list):
            ss = [degerlendir(p, cfg, g) for p in pol]
            s = {k: float(np.mean([x[k] for x in ss])) for k in SUT}
            s["toplam_std"] = float(np.std([x["toplam"] for x in ss]))
        else:
            s = degerlendir(pol, cfg, g)
        sat.append({"yontem": ad, "donem": donem, "gun": len(g), **{k: s[k] for k in SUT},
                    "toplam_std": s.get("toplam_std", np.nan), "sure_sn": time.perf_counter() - t0})
    u = ust_sinir(cfg, g)
    sat.append({"yontem": "Üst sınır (yarını bilen ideal plan)", "donem": donem, "gun": len(g),
                "toplam": u["toplam"], "tepe_kw": u["tepe_kw"]})
    print(f"[test {donem} bitti]", flush=True)
    return sat


def asama_test(ayar, modeller):
    t0 = time.time()
    with ProcessPoolExecutor(ISCI, initializer=_isci_baslat) as ex:
        sat = [r for s in ex.map(_test, [(d, ayar, modeller) for d in TEST_DONEMLERI]) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(CIKTI / "tablo_v4_donem.csv", index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    sut = [c for c in (*SUT, "toplam_std") if c in df.columns]
    ort = df.groupby("yontem", sort=False).apply(
        lambda x: pd.Series({c: np.average(x[c], weights=x["gun"]) if x[c].notna().all() else np.nan for c in sut}),
        include_groups=False).loc[sira]
    ort.to_csv(CIKTI / "tablo_v4.csv")
    pd.set_option("display.width", 250)
    print(ort[["toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "depo_ceza", "ev_hedef_orani",
               "tepe_kw", "toplam_std"]].round(1).to_string())
    print(df.pivot(index="yontem", columns="donem", values="toplam").loc[sira].round(1).to_string())
    print(f"[test {time.time() - t0:.0f} sn]")
    return ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asama", default="hepsi", choices=("ayar", "egit", "test", "hepsi"))
    a = ap.parse_args()
    CIKTI.mkdir(exist_ok=True)
    t0 = time.time()
    ayar = asama_ayar() if a.asama in ("ayar", "hepsi") else json.load(open(CIKTI / "ayarlar.json"))
    if a.asama in ("egit", "hepsi"):
        modeller = asama_egit()
    elif a.asama == "test":
        modeller = pickle.load(open(CIKTI / "modeller.pkl", "rb"))
    if a.asama in ("test", "hepsi"):
        asama_test(ayar, modeller)
    print(f"toplam süre {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
