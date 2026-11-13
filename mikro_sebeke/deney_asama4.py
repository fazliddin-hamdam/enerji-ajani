"""Aşama 4a: kademeli bilgi deneyi (PLAN §6). "Daha çok bilgiyle ajanın farkı büyüyor mu?" ölçülür.

Seviye 0 (anlık gözlem): Aşama 2/3 sonuçları. Seviye 1: + gürültülü gün-öncesi fiyat (24 saat).
Seviye 2: + gelecek araç varışı tahmini (24 saat). Her seviyede: ayarlı kural (EDF, gün-öncesi yüzdelikli;
doğrulama akışında ayarlanır), MPC (tahminlerle), blok ajanı (5 tohum, Q-Learning). Aynı kalkanlar.
Çalıştırma: python -m mikro_sebeke.deney_asama4 --cikti cikti_v3
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .blok_ajan import BlokAjanPolitikasi, blok_egit
from .hiyerarsik import egitim_cfg
from .rakipler import EDFBilgiPolitikasi, MPCPolitikasi, degerlendir
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN_EGITIM, GUN_TEST, GUN_DOGRULAMA, TOHUMLAR = 50000, 90, 60, range(5)
IZGARA = dict(q=(0.25, 0.4, 0.55, 0.7), tavan_kw=(150.0, 175.0, 200.0), ucuz_q=(0.15, 0.3), pahali_q=(0.7, 0.85))
VARYANT = {"düz": dict(min_ziyaret=5, marj_tl=0.0), "temkinli": dict(min_ziyaret=30, marj_tl=40.0)}
SUT = ("toplam", "fatura", "demant", "yipranma", "ev_hedef_orani", "makine_gecikme_saat", "tepe_kw")


def _dene(p):
    cfg = egitim_cfg({"bilgi_seviyesi": 1})
    g = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], GUN_DOGRULAMA)
    return p, degerlendir(EDFBilgiPolitikasi(cfg, **p), cfg, g)["toplam"]


def _egit(args):
    bilgi, t = args
    Q, N, _ = blok_egit("q_learning", t, GUN_EGITIM, bilgi=bilgi)
    return bilgi, t, Q, N


def _olc(args):
    akis, bilgi, edf_p, Qs, Ns = args
    cfg = egitim_cfg({"bilgi_seviyesi": bilgi})
    g = isyeri_gunleri(cfg, akis, GUN_TEST)
    sat = []
    s = degerlendir(EDFBilgiPolitikasi(cfg, **edf_p), cfg, g)
    sat.append({"yontem": "Ayarlı kural (EDF + gün-öncesi)", "akis": akis, "bilgi": bilgi, **{k: s[k] for k in SUT}})
    s = degerlendir(MPCPolitikasi(cfg, terminal_deger=3.0), cfg, g)
    sat.append({"yontem": "MPC (MILP, tahminli)", "akis": akis, "bilgi": bilgi, **{k: s[k] for k in SUT}})
    for vad, vkw in VARYANT.items():
        tek = [degerlendir(BlokAjanPolitikasi(cfg, q, n, bilgi=bilgi, **vkw), cfg, g) for q, n in zip(Qs, Ns)]
        ens = degerlendir(BlokAjanPolitikasi(cfg, np.mean(Qs, 0), np.sum(Ns, 0), bilgi=bilgi, **vkw), cfg, g)
        sat.append({"yontem": f"Blok ajanı ({vad}) - tek ajan", "akis": akis, "bilgi": bilgi,
                    **{k: float(np.mean([x[k] for x in tek])) for k in SUT}})
        sat.append({"yontem": f"Blok ajanı ({vad}) - topluluk", "akis": akis, "bilgi": bilgi, **{k: ens[k] for k in SUT}})
    return sat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    a = ap.parse_args()
    t0 = time.time()
    adlar = list(IZGARA)
    kombo = [dict(zip(adlar, d)) for d in itertools.product(*(IZGARA[k] for k in adlar))]
    with ProcessPoolExecutor(5) as ex:
        tablo = list(ex.map(_dene, kombo))
    edf_p = min(tablo, key=lambda r: r[1])[0]
    pd.DataFrame([{**p, "toplam": t} for p, t in tablo]).to_csv(os.path.join(a.cikti, "ayar_edf_bilgi_dogrulama.csv"), index=False)
    print(f"[kural ayari {time.time() - t0:.0f} sn] {edf_p}", flush=True)
    with ProcessPoolExecutor(5) as ex:
        egit = list(ex.map(_egit, [(b, t) for b in (1, 2) for t in TOHUMLAR]))
    print(f"[egitim bitti {time.time() - t0:.0f} sn]", flush=True)
    isler = []
    for b in (1, 2):
        Qs = [e[2] for e in egit if e[0] == b]
        Ns = [e[3] for e in egit if e[0] == b]
        for ak in AKIS_TOHUMLARI["test"]:
            isler.append((ak, b, edf_p, Qs, Ns))
    with ProcessPoolExecutor(4) as ex:
        satirlar = [r for s in ex.map(_olc, isler) for r in s]
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(a.cikti, "tablo_asama4_bilgi_akis_bazinda.csv"), index=False)
    ort = df.groupby(["bilgi", "yontem"], sort=False)[list(SUT)].mean()
    ort.to_csv(os.path.join(a.cikti, "tablo_asama4_bilgi.csv"))
    json.dump({"edf_bilgi_ayari": edf_p}, open(os.path.join(a.cikti, "asama4_ayarlar.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(ort.round(1).to_string())
    pv = df.pivot_table(index=["bilgi", "yontem"], columns="akis", values="toplam", sort=False)
    print(pv.round(1).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
