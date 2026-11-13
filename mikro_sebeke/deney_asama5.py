"""Aşama 5: güçlendirilmiş rakip kural ve faktörlü blok ajanı (bilgi seviyesi 0), 4 test akışı x 90 gün.

(i) "EDF + saat bataryası" kuralı doğrulama akışında (tohum 2000) geniş ızgarayla ayarlanır.
(ii) Faktörlü blok ajanı (yük ajanı + batarya ajanı, 4 saatlik bloklar) Q-Learning ve SARSA ile 5 tohum eğitilir;
     test akışlarında tek ajan (5 tohum ort.) ve topluluk (Q ortalaması) ölçülür.
Çalıştırma: python -m mikro_sebeke.deney_asama5 --cikti cikti_v3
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

from .blok_ajan2 import Blok2AjanPolitikasi, blok2_egit
from .hiyerarsik import egitim_cfg
from .rakipler import EDFSaatBataryaPolitikasi, degerlendir
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN_EGITIM, GUN_TEST, GUN_DOGRULAMA, TOHUMLAR = 50000, 90, 60, range(5)
IZGARA = dict(esik=(2.6, 3.4, 4.2), marj=(2.0, 4.0, 6.0), tavan_kw=(150.0, 200.0), sarj_bas=(1, 2), sarj_bit=(5, 6),
              desarj_bas=(16, 17), desarj_bit=(21, 22), sarj_idx=(0, 1), desarj_idx=(3, 4))
SUT = ("toplam", "fatura", "demant", "yipranma", "ev_hedef_orani", "makine_gecikme_saat", "tepe_kw")


def _dene(p):
    cfg = egitim_cfg()
    g = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], GUN_DOGRULAMA)
    return p, degerlendir(EDFSaatBataryaPolitikasi(cfg, **p), cfg, g)["toplam"]


def _egit(args):
    tur, t = args
    Qf, Nf, Qb, Nb, _ = blok2_egit(tur, t, GUN_EGITIM)
    return tur, t, Qf, Nf, Qb, Nb


def _olc(args):
    akis, tur, tab, kural_p = args
    cfg = egitim_cfg()
    g = isyeri_gunleri(cfg, akis, GUN_TEST)
    sat = []
    if tur == "kural":
        s = degerlendir(EDFSaatBataryaPolitikasi(cfg, **kural_p), cfg, g)
        return [{"yontem": "EDF + saat bataryası (ayarlı kural)", "akis": akis, **{k: s[k] for k in SUT}}]
    tek = [degerlendir(Blok2AjanPolitikasi(cfg, *t), cfg, g) for t in tab]
    Qf = np.mean([t[0] for t in tab], 0); Nf = np.sum([t[1] for t in tab], 0)
    Qb = np.mean([t[2] for t in tab], 0); Nb = np.sum([t[3] for t in tab], 0)
    ens = degerlendir(Blok2AjanPolitikasi(cfg, Qf, Nf, Qb, Nb), cfg, g)
    ad = f"Faktörlü blok ajanı {tur}"
    sat.append({"yontem": ad + " - tek ajan (5 tohum ort.)", "akis": akis,
                **{k: float(np.mean([x[k] for x in tek])) for k in SUT},
                "toplam_std": float(np.std([x["toplam"] for x in tek]))})
    sat.append({"yontem": ad + " - topluluk", "akis": akis, **{k: ens[k] for k in SUT}})
    return sat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    a = ap.parse_args()
    t0 = time.time()
    adlar = list(IZGARA)
    kombo = [dict(zip(adlar, d)) for d in itertools.product(*(IZGARA[k] for k in adlar))]
    with ProcessPoolExecutor(5) as ex:
        tablo = list(ex.map(_dene, kombo, chunksize=16))
    kural_p = min(tablo, key=lambda r: r[1])[0]
    pd.DataFrame([{**p, "toplam": t} for p, t in tablo]).to_csv(os.path.join(a.cikti, "ayar_edf_saat_bataryasi_dogrulama.csv"), index=False)
    kenar = [k for k, v in kural_p.items() if len(IZGARA[k]) > 1 and v in (min(IZGARA[k]), max(IZGARA[k]))]
    print(f"[kural ayari {time.time() - t0:.0f} sn] {kural_p} | kenarda: {kenar} | dogrulama {min(t for _, t in tablo):.1f}", flush=True)
    turler = ("q_learning", "sarsa")
    with ProcessPoolExecutor(5) as ex:
        egit = list(ex.map(_egit, [(tur, t) for tur in turler for t in TOHUMLAR]))
    print(f"[egitim bitti {time.time() - t0:.0f} sn]", flush=True)
    np.savez_compressed(os.path.join(a.cikti, "q_tablolari_faktorlu_q_learning.npz"),
                        **{f"{n}_{e[1]}": e[i] for e in egit if e[0] == "q_learning" for n, i in (("Qf", 2), ("Nf", 3), ("Qb", 4), ("Nb", 5))})
    tablolar = {tur: [e[2:] for e in egit if e[0] == tur] for tur in turler}
    isler = [(ak, "kural", None, kural_p) for ak in AKIS_TOHUMLARI["test"]]
    isler += [(ak, tur, tablolar[tur], None) for ak in AKIS_TOHUMLARI["test"] for tur in turler]
    with ProcessPoolExecutor(4) as ex:
        satirlar = [r for s in ex.map(_olc, isler) for r in s]
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(a.cikti, "tablo_asama5_akis_bazinda.csv"), index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    ort = df.groupby("yontem", sort=False)[[c for c in df.columns if c not in ("yontem", "akis")]].mean().loc[sira]
    ort.to_csv(os.path.join(a.cikti, "tablo_asama5.csv"))
    json.dump({"kural": kural_p, "kenarda": kenar}, open(os.path.join(a.cikti, "asama5_ayarlar.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(ort[list(SUT)].round(1).to_string())
    print(df.pivot(index="yontem", columns="akis", values="toplam").loc[sira].round(1).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
