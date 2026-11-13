"""Aşama 4a düzeltmesi: (i) kural rakiplerini GENİŞ ızgarayla yeniden ayarla, (ii) seviye 2'yi daha iyi varış tahminiyle koş.

(i) İlk turda birkaç kural parametresi ızgara kenarında seçilmişti (rakip yeterince aranmamış olabilir). Burada ızgara
genişletilir; seviye 0 (EDF, eşik kuralı) ve seviye 1 (EDF + gün-öncesi) yeniden ayarlanır ve test akışlarında ölçülür.
(ii) İlk tur seviye 2 varış tahmini zayıftı (hata std 0,7 adet; korelasyon 0,63). Burada std 0,3 (korelasyon 0,90):
MPC ve blok ajanı yeniden ölçülür. İlk tur sonuçları da raporda kalır.
Çalıştırma: python -m mikro_sebeke.deney_asama4b --cikti cikti_v3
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
from .rakipler import EDFBilgiPolitikasi, EDFPolitikasi, EsikPolitikasi, MPCPolitikasi, degerlendir
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN_EGITIM, GUN_TEST, GUN_DOGRULAMA, TOHUMLAR = 50000, 90, 60, range(5)
VARIS_STD = 0.3
IZ_EDF0 = dict(esik=(3.0, 3.4, 3.8, 4.2, 4.6), marj=(2.0, 4.0, 6.0, 8.0), tavan_kw=(150.0, 175.0, 200.0),
               ucuz=(1.6, 2.0, 2.4), pahali=(3.0, 3.5, 4.0))
IZ_ESIK0 = dict(ucuz=(1.4, 1.8, 2.2, 2.6), pahali=(3.5, 4.0, 4.5, 5.0, 5.5), sarj_idx=(0, 1), desarj_idx=(3, 4))
IZ_EDF1 = dict(q=(0.6, 0.7, 0.8, 0.9, 1.0), tavan_kw=(150.0, 175.0, 200.0), ucuz_q=(0.1, 0.15, 0.25),
               pahali_q=(0.8, 0.85, 0.9, 0.95), marj=(3.0, 5.0))
VARYANT = {"düz": dict(min_ziyaret=5, marj_tl=0.0), "temkinli": dict(min_ziyaret=30, marj_tl=40.0)}
SUT = ("toplam", "fatura", "demant", "yipranma", "ev_hedef_orani", "makine_gecikme_saat", "tepe_kw")


def _kombo(iz):
    ad = list(iz)
    return [dict(zip(ad, d)) for d in itertools.product(*(iz[k] for k in ad))]


def _fab(tur, cfg, p):
    return {"edf0": EDFPolitikasi, "esik0": EsikPolitikasi, "edf1": EDFBilgiPolitikasi}[tur](cfg, **p)


def _dene(args):
    tur, bilgi, p = args
    cfg = egitim_cfg({"bilgi_seviyesi": bilgi})
    g = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], GUN_DOGRULAMA)
    return tur, p, degerlendir(_fab(tur, cfg, p), cfg, g)["toplam"]


def _kural_test(args):
    tur, bilgi, p, akis = args
    cfg = egitim_cfg({"bilgi_seviyesi": bilgi})
    s = degerlendir(_fab(tur, cfg, p), cfg, isyeri_gunleri(cfg, akis, GUN_TEST))
    return {"tur": tur, "bilgi": bilgi, "akis": akis, **{k: s[k] for k in SUT}}


def _egit(t):
    Q, N, _ = blok_egit("q_learning", t, GUN_EGITIM, bilgi=2, cfg_bayraklar={"varis_tahmin_std": VARIS_STD})
    return Q, N


def _olc(args):
    akis, Qs, Ns = args
    cfg = egitim_cfg({"bilgi_seviyesi": 2, "varis_tahmin_std": VARIS_STD})
    g = isyeri_gunleri(cfg, akis, GUN_TEST)
    sat = []
    s = degerlendir(MPCPolitikasi(cfg, terminal_deger=3.0), cfg, g)
    sat.append({"yontem": "MPC (MILP, tahminli)", "akis": akis, **{k: s[k] for k in SUT}})
    for vad, vkw in VARYANT.items():
        tek = [degerlendir(BlokAjanPolitikasi(cfg, q, n, bilgi=2, **vkw), cfg, g) for q, n in zip(Qs, Ns)]
        ens = degerlendir(BlokAjanPolitikasi(cfg, np.mean(Qs, 0), np.sum(Ns, 0), bilgi=2, **vkw), cfg, g)
        sat.append({"yontem": f"Blok ajanı ({vad}) - tek ajan", "akis": akis,
                    **{k: float(np.mean([x[k] for x in tek])) for k in SUT}})
        sat.append({"yontem": f"Blok ajanı ({vad}) - topluluk", "akis": akis, **{k: ens[k] for k in SUT}})
    return sat


def _kenar(iz, p):
    """Seçilen değer ızgaranın uç değerindeyse (ve ızgarada birden çok değer varsa) parametre adını döndürür."""
    return [k for k, v in p.items() if len(iz[k]) > 1 and (v == min(iz[k]) or v == max(iz[k]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    a = ap.parse_args()
    t0 = time.time()
    isler = ([("edf0", 0, p) for p in _kombo(IZ_EDF0)] + [("esik0", 0, p) for p in _kombo(IZ_ESIK0)]
             + [("edf1", 1, p) for p in _kombo(IZ_EDF1)])
    with ProcessPoolExecutor(5) as ex:
        sonuc = list(ex.map(_dene, isler, chunksize=8))
    iz = {"edf0": IZ_EDF0, "esik0": IZ_ESIK0, "edf1": IZ_EDF1}
    en_iyi, ayar_tablo = {}, []
    for tur in iz:
        satir = [(p, t) for tr, p, t in sonuc if tr == tur]
        en_iyi[tur] = min(satir, key=lambda r: r[1])[0]
        ayar_tablo += [{"tur": tur, **p, "toplam": t} for p, t in satir]
    pd.DataFrame(ayar_tablo).to_csv(os.path.join(a.cikti, "ayar_kural_genis_dogrulama.csv"), index=False)
    kenar = {t: _kenar(iz[t], en_iyi[t]) for t in iz}
    print(f"[ayar {time.time() - t0:.0f} sn] {en_iyi} | hala kenarda: {kenar}", flush=True)
    bilgi_of = {"edf0": 0, "esik0": 0, "edf1": 1}
    with ProcessPoolExecutor(4) as ex:
        kural = list(ex.map(_kural_test, [(t, bilgi_of[t], en_iyi[t], ak) for t in iz for ak in AKIS_TOHUMLARI["test"]]))
    kdf = pd.DataFrame(kural)
    kdf.to_csv(os.path.join(a.cikti, "tablo_asama4b_kural_akis_bazinda.csv"), index=False)
    print(kdf.groupby("tur")[list(SUT)].mean().round(1).to_string(), flush=True)
    with ProcessPoolExecutor(5) as ex:
        egit = list(ex.map(_egit, TOHUMLAR))
    print(f"[seviye 2 egitim bitti {time.time() - t0:.0f} sn]", flush=True)
    Qs, Ns = [e[0] for e in egit], [e[1] for e in egit]
    with ProcessPoolExecutor(4) as ex:
        sat = [r for s in ex.map(_olc, [(ak, Qs, Ns) for ak in AKIS_TOHUMLARI["test"]]) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(os.path.join(a.cikti, "tablo_asama4b_seviye2_akis_bazinda.csv"), index=False)
    ort = df.groupby("yontem", sort=False)[list(SUT)].mean()
    ort.to_csv(os.path.join(a.cikti, "tablo_asama4b_seviye2.csv"))
    json.dump({"en_iyi": en_iyi, "kenarda": kenar, "varis_std": VARIS_STD}, open(os.path.join(a.cikti, "asama4b_ayarlar.json"), "w"), indent=2)
    pd.set_option("display.width", 220)
    print(ort.round(1).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
