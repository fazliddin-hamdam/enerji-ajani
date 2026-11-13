"""Aşama 6: KALKANSIZ dünyada (teslim kalkanı KAPALI) ceza gerçekten yazılır; ajan hizmeti cezadan öğrenmek zorunda.

Önceki turlarda teslim kalkanı hizmeti zorla koruduğu için araç ve gecikme cezaları eğitimde neredeyse hiç yazılmadı;
yani ajan hizmeti cezadan değil kalkandan "öğrenmiş" sayılırdı ve ceza katsayısı duyarlılığı anlamsızdı. Bu deneyde teslim
kalkanı kapalıdır (tepe kalkanı açık kalır; yük kısınca hizmet cezası yazılabilir). Kurallar bu dünyada yeniden ayarlanır,
ajan yeniden eğitilir, MPC aynı dünyada çalışır.

  --mod ana : ceza orta (EV 10, gecikme 150); 4 test akışı x 90 gün; kural/MPC/ajan karşılaştırması
  --mod ceza: ceza düşük / orta / yüksek; 2 test akışı x 60 gün; kural (yeniden ayarlı) ve ajan (yeniden eğitilmiş)

Çalıştırma: python -m mikro_sebeke.deney_asama6 --mod ana --cikti cikti_v3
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
from .rakipler import (EDFPolitikasi, EDFSaatBataryaPolitikasi, EsikPolitikasi, KontrolsuzPolitika, MPCPolitikasi,
                       SaatProgramiPolitikasi, degerlendir)
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN_EGITIM, TOHUMLAR = 50000, range(5)
CEZA = {
    "düşük (EV 5, gecikme 75)": dict(ev={"ceza_tl_kwh": 5.0}, makine={"gecikme_ceza_tl_saat": 75.0}),
    "orta (EV 10, gecikme 150)": dict(),
    "yüksek (EV 20, gecikme 300)": dict(ev={"ceza_tl_kwh": 20.0}, makine={"gecikme_ceza_tl_saat": 300.0}),
}
ORTA = "orta (EV 10, gecikme 150)"
SUT = ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "ev_hedef_orani", "ev_eksik_kwh",
       "makine_gecikme_saat", "tepe_kw")
IZ_ANA = {
    "edf0": dict(esik=(2.6, 3.4, 4.2), marj=(2.0, 4.0, 6.0, 8.0), tavan_kw=(140.0, 175.0, 200.0), ucuz=(2.0, 2.4), pahali=(3.5, 4.0)),
    "esik0": dict(ucuz=(1.4, 1.8, 2.2, 2.6), pahali=(3.5, 4.0, 4.5, 5.0, 5.5), sarj_idx=(0, 1), desarj_idx=(3, 4)),
    "edfsb": dict(esik=(2.6, 3.4), marj=(4.0, 6.0, 8.0), tavan_kw=(175.0, 200.0), sarj_bas=(2, 3), sarj_bit=(5, 6),
                  desarj_bas=(16, 17), desarj_bit=(21, 22), sarj_idx=(0, 1), desarj_idx=(3, 4)),
    "saat": dict(sarj_bas=(1, 2, 3), sarj_bit=(5, 6, 7), desarj_bas=(16, 17, 18), desarj_bit=(20, 21, 22),
                 sarj_idx=(0, 1), desarj_idx=(3, 4)),
}
IZ_KUCUK = {
    "edf0": dict(esik=(2.6, 3.4, 4.2), marj=(2.0, 4.0, 8.0), tavan_kw=(175.0, 200.0), ucuz=(2.0,), pahali=(3.5,)),
    "edfsb": dict(esik=(2.6, 3.4), marj=(4.0, 8.0), tavan_kw=(200.0,), sarj_bas=(2,), sarj_bit=(5, 6), desarj_bas=(16,),
                  desarj_bit=(21, 22), sarj_idx=(0, 1), desarj_idx=(3,)),
}


def cfg_dunya(ceza_ad):
    d = CEZA[ceza_ad]
    return egitim_cfg({"teslim_kalkani": False}, ev=d.get("ev"), makine=d.get("makine"))


def _fab(tur, cfg, p):
    return {"edf0": EDFPolitikasi, "esik0": EsikPolitikasi, "edfsb": EDFSaatBataryaPolitikasi,
            "saat": SaatProgramiPolitikasi}[tur](cfg, **p)


def _kombo(iz):
    ad = list(iz)
    return [dict(zip(ad, d)) for d in itertools.product(*(iz[k] for k in ad))]


def ayarla(tur, ceza_ad, iz, gun=60):
    """Doğrulama akışında ızgara arama (tek işlem). Dönüş: en iyi parametreler."""
    cfg = cfg_dunya(ceza_ad)
    g = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], gun)
    en = None
    for p in _kombo(iz):
        t = degerlendir(_fab(tur, cfg, p), cfg, g)["toplam"]
        if en is None or t < en[1]:
            en = (p, t)
    return en[0]


def _dene(args):
    tur, ceza_ad, p = args
    cfg = cfg_dunya(ceza_ad)
    g = isyeri_gunleri(cfg, AKIS_TOHUMLARI["dogrulama"], 60)
    return tur, p, degerlendir(_fab(tur, cfg, p), cfg, g)["toplam"]


def _egit(args):
    tur, ceza_ad, t = args
    d = CEZA[ceza_ad]
    Qf, Nf, Qb, Nb, _ = blok2_egit(tur, t, GUN_EGITIM, cfg_bayraklar={"teslim_kalkani": False}, ev=d.get("ev"), makine=d.get("makine"))
    return tur, t, (Qf, Nf, Qb, Nb)


def _ajan_pol(cfg, tab):
    return Blok2AjanPolitikasi(cfg, *tab)


def _topluluk(tabs):
    return (np.mean([t[0] for t in tabs], 0), np.sum([t[1] for t in tabs], 0),
            np.mean([t[2] for t in tabs], 0), np.sum([t[3] for t in tabs], 0))


def _test_ana(args):
    akis, ayar, tablolar = args
    cfg = cfg_dunya(ORTA)
    g = isyeri_gunleri(cfg, akis, 90)
    sat = []

    def ekle(ad, pol):
        s = degerlendir(pol, cfg, g)
        sat.append({"yontem": ad, "akis": akis, **{k: s[k] for k in SUT}})

    ekle("Kontrolsüz", KontrolsuzPolitika(cfg))
    ekle("Saat programı (mekanik)", _fab("saat", cfg, ayar["saat"]))
    ekle("Eşik kuralı", _fab("esik0", cfg, ayar["esik0"]))
    ekle("EDF zamanlayıcı", _fab("edf0", cfg, ayar["edf0"]))
    ekle("EDF + saat bataryası", _fab("edfsb", cfg, ayar["edfsb"]))
    ekle("MPC (MILP)", MPCPolitikasi(cfg, terminal_deger=3.0))
    for tur, tabs in tablolar.items():
        tek = [degerlendir(_ajan_pol(cfg, t), cfg, g) for t in tabs]
        sat.append({"yontem": f"Ajan {tur} - tek (5 tohum ort.)", "akis": akis,
                    **{k: float(np.mean([x[k] for x in tek])) for k in SUT}, "toplam_std": float(np.std([x["toplam"] for x in tek]))})
        ekle(f"Ajan {tur} - topluluk", _ajan_pol(cfg, _topluluk(tabs)))
    return sat


def ana(cikti):
    t0 = time.time()
    isler = [(tur, ORTA, p) for tur, iz in IZ_ANA.items() for p in _kombo(iz)]
    with ProcessPoolExecutor(5) as ex:
        sonuc = list(ex.map(_dene, isler, chunksize=16))
    ayar, ayar_tablo = {}, []
    for tur in IZ_ANA:
        satir = [(p, t) for tr, p, t in sonuc if tr == tur]
        ayar[tur] = min(satir, key=lambda r: r[1])[0]
        ayar_tablo += [{"tur": tur, **p, "toplam": t} for p, t in satir]
    pd.DataFrame(ayar_tablo).to_csv(os.path.join(cikti, "ayar_asama6_dogrulama.csv"), index=False)
    print(f"[ayar {time.time() - t0:.0f} sn] {json.dumps(ayar)}", flush=True)
    turler = ("q_learning", "sarsa")
    with ProcessPoolExecutor(5) as ex:
        egit = list(ex.map(_egit, [(tur, ORTA, t) for tur in turler for t in TOHUMLAR]))
    print(f"[egitim bitti {time.time() - t0:.0f} sn]", flush=True)
    tablolar = {tur: [e[2] for e in egit if e[0] == tur] for tur in turler}
    with ProcessPoolExecutor(4) as ex:
        sat = [r for s in ex.map(_test_ana, [(ak, ayar, tablolar) for ak in AKIS_TOHUMLARI["test"]]) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(os.path.join(cikti, "tablo_asama6_ana_akis_bazinda.csv"), index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    ort = df.groupby("yontem", sort=False)[[c for c in df.columns if c not in ("yontem", "akis")]].mean().loc[sira]
    ort.to_csv(os.path.join(cikti, "tablo_asama6_ana.csv"))
    json.dump(ayar, open(os.path.join(cikti, "asama6_ayarlar.json"), "w"), indent=1)
    pd.set_option("display.width", 240)
    print(ort[list(SUT)].round(1).to_string())
    print(df.pivot(index="yontem", columns="akis", values="toplam").loc[sira].round(1).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


def _ceza_isi(ceza_ad):
    cfg = cfg_dunya(ceza_ad)
    d = CEZA[ceza_ad]
    p_edf = ayarla("edf0", ceza_ad, IZ_KUCUK["edf0"])
    p_sb = ayarla("edfsb", ceza_ad, IZ_KUCUK["edfsb"])
    tabs = [blok2_egit("q_learning", t, GUN_EGITIM, cfg_bayraklar={"teslim_kalkani": False}, ev=d.get("ev"), makine=d.get("makine"))[:4]
            for t in range(3)]
    sat = []
    for akis in AKIS_TOHUMLARI["test"][:2]:
        g = isyeri_gunleri(cfg, akis, 60)
        r = {"Kontrolsüz": degerlendir(KontrolsuzPolitika(cfg), cfg, g),
             "EDF zamanlayıcı (yeniden ayarlı)": degerlendir(EDFPolitikasi(cfg, **p_edf), cfg, g),
             "EDF + saat bataryası (yeniden ayarlı)": degerlendir(EDFSaatBataryaPolitikasi(cfg, **p_sb), cfg, g)}
        tek = [degerlendir(_ajan_pol(cfg, t), cfg, g) for t in tabs]
        r["Ajan Q-Learning (yeniden eğitilmiş, 3 tohum ort.)"] = {k: float(np.mean([x[k] for x in tek])) for k in SUT}
        for y, s in r.items():
            sat.append({"ceza": ceza_ad, "yontem": y, "akis": akis, **{k: s[k] for k in SUT}})
    return sat


def ceza(cikti):
    t0 = time.time()
    with ProcessPoolExecutor(3) as ex:
        sat = [r for s in ex.map(_ceza_isi, list(CEZA)) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(os.path.join(cikti, "tablo_asama6_ceza_akis_bazinda.csv"), index=False)
    ort = df.groupby(["ceza", "yontem"], sort=False)[list(SUT)].mean()
    ort.to_csv(os.path.join(cikti, "tablo_asama6_ceza.csv"))
    pd.set_option("display.width", 240)
    print(df.pivot_table(index="ceza", columns="yontem", values="toplam", sort=False).round(1).to_string())
    print(df.pivot_table(index="ceza", columns="yontem", values="ev_hedef_orani", sort=False).round(3).to_string())
    print(f"toplam sure {time.time() - t0:.0f} sn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", choices=("ana", "ceza"), required=True)
    ap.add_argument("--cikti", default="cikti_v3")
    a = ap.parse_args()
    (ana if a.mod == "ana" else ceza)(a.cikti)


if __name__ == "__main__":
    main()
