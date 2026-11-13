"""Aşama 7: TAMAMEN kalkansız dünyada (tepe ve teslim kalkanı KAPALI) yalnızca iki şey: mekanik kural ve ajan.

Mekanik kural = saat programı (saate bakar; gece şarj, akşam boşalt; araç ve makineler kendi hâlinde); saat pencereleri
doğrulama akışında ayarlanır. Ajan = faktörlü blok ajanı (yük ajanı + batarya ajanı), bu filtresiz dünyada
yeniden eğitilir (Q-Learning ve SARSA, 5 tohum). Referans olarak yalnızca "hiçbir şey yönetilmiyor" (kontrolsüz).
Ceza orta (araç 10 TL/kWh, gecikme 150 TL/saat, tepe 100 TL/kW). Test: 4 akış x 90 gün.

Çalıştırma: python -m mikro_sebeke.deney_asama7 --cikti cikti_v3
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .blok_ajan2 import Blok2AjanPolitikasi, blok2_egit
from .deney_asama6 import IZ_ANA, SUT, _kombo
from .hiyerarsik import egitim_cfg
from .rakipler import KontrolsuzPolitika, SaatProgramiPolitikasi, degerlendir
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

BAYRAK = {"teslim_kalkani": False, "tepe_kalkani": False}
GUN_EGITIM, TOHUMLAR = 50000, range(5)


def _cfg():
    return egitim_cfg(BAYRAK)


def _dene(p):
    cfg = _cfg()
    g = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], 60)
    return p, degerlendir(SaatProgramiPolitikasi(cfg, **p), cfg, g)["toplam"]


def _egit(args):
    tur, t = args
    Qf, Nf, Qb, Nb, _ = blok2_egit(tur, t, GUN_EGITIM, cfg_bayraklar=BAYRAK)
    return tur, t, (Qf, Nf, Qb, Nb)


def _topluluk(tabs):
    return (np.mean([t[0] for t in tabs], 0), np.sum([t[1] for t in tabs], 0),
            np.mean([t[2] for t in tabs], 0), np.sum([t[3] for t in tabs], 0))


def _test(args):
    akis, ayar, tablolar = args
    cfg = _cfg()
    g = isyeri_gunleri(cfg, akis, 90)
    sat = []

    def ekle(ad, pol, extra=None):
        s = degerlendir(pol, cfg, g)
        sat.append({"yontem": ad, "akis": akis, **{k: s[k] for k in SUT}, **(extra or {})})

    ekle("Referans: hiçbir şey yönetilmiyor", KontrolsuzPolitika(cfg))
    ekle("Mekanik kural (saat programı)", SaatProgramiPolitikasi(cfg, **ayar))
    for tur, tabs in tablolar.items():
        tek = [degerlendir(Blok2AjanPolitikasi(cfg, *t), cfg, g) for t in tabs]
        sat.append({"yontem": f"Ajan {tur} - tek ajan (5 tohum ort.)", "akis": akis,
                    **{k: float(np.mean([x[k] for x in tek])) for k in SUT},
                    "toplam_std": float(np.std([x["toplam"] for x in tek]))})
        ekle(f"Ajan {tur} - topluluk", Blok2AjanPolitikasi(cfg, *_topluluk(tabs)))
    return sat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    a = ap.parse_args()
    t0 = time.time()
    with ProcessPoolExecutor(5) as ex:
        sonuc = list(ex.map(_dene, _kombo(IZ_ANA["saat"]), chunksize=16))
    ayar = min(sonuc, key=lambda r: r[1])[0]
    print(f"[ayar {time.time() - t0:.0f} sn] {json.dumps(ayar)}", flush=True)
    turler = ("q_learning", "sarsa")
    with ProcessPoolExecutor(5) as ex:
        egit = list(ex.map(_egit, [(tur, t) for tur in turler for t in TOHUMLAR]))
    print(f"[egitim bitti {time.time() - t0:.0f} sn]", flush=True)
    tablolar = {tur: [e[2] for e in egit if e[0] == tur] for tur in turler}
    with ProcessPoolExecutor(4) as ex:
        sat = [r for s in ex.map(_test, [(ak, ayar, tablolar) for ak in AKIS_TOHUMLARI["test"]]) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(os.path.join(a.cikti, "tablo_asama7_akis_bazinda.csv"), index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    ort = df.groupby("yontem", sort=False)[[c for c in df.columns if c not in ("yontem", "akis")]].mean().loc[sira]
    ort.to_csv(os.path.join(a.cikti, "tablo_asama7.csv"))
    json.dump(ayar, open(os.path.join(a.cikti, "asama7_ayar.json"), "w"), indent=1)
    pd.set_option("display.width", 240)
    print(ort[[c for c in (*SUT, "toplam_std") if c in ort.columns]].round(1).to_string())
    print(df.pivot(index="yontem", columns="akis", values="toplam").loc[sira].round(1).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
