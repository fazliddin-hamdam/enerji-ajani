"""Aşama 3 resmi ölçümü: blok ajanı (Q-Learning ve SARSA, 5 tohum) 4 bağımsız 90 günlük test akışında.

Yapılandırmalar DOĞRULAMA akışında seçildi ve burada sabit: eğitim 50k gün, düz açgözlü (min_ziyaret=5, marj=0)
ve temkinli açgözlü (min_ziyaret=30, marj=40 TL). Test akışları (3000-3003) ayar sırasında görülmedi.
Ön-yazılı başarı ölçütü: docs/Basari_Olcutu.md. Çalıştırma: python -m mikro_sebeke.deney_asama3
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .blok_ajan import BlokAjanPolitikasi, blok_egit
from .hiyerarsik import egitim_cfg
from .rakipler import degerlendir
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

GUN_EGITIM, GUN_TEST, TOHUMLAR = 50000, 90, range(5)
VARYANT = {"düz": dict(min_ziyaret=5, marj_tl=0.0), "temkinli": dict(min_ziyaret=30, marj_tl=40.0)}
SUT = ("toplam", "fatura", "demant", "yipranma", "ev_hedef_orani", "makine_gecikme_saat", "tepe_kw")


def _egit(args):
    tur, t = args
    Q, N, sn = blok_egit(tur, t, GUN_EGITIM)
    return tur, t, Q, N


def _olc(args):
    akis, tur, Qs, Ns = args
    cfg = egitim_cfg()
    g = isyeri_gunleri(cfg, akis, GUN_TEST)
    satirlar = []
    for vad, vkw in VARYANT.items():
        tek = [degerlendir(BlokAjanPolitikasi(cfg, q, n, **vkw), cfg, g) for q, n in zip(Qs, Ns)]
        ens = degerlendir(BlokAjanPolitikasi(cfg, np.mean(Qs, 0), np.sum(Ns, 0), **vkw), cfg, g)
        ad = f"Blok ajanı {tur} ({vad})"
        satirlar.append({"yontem": ad + " - tek ajan (5 tohum ort.)", "akis": akis,
                         **{k: float(np.mean([s[k] for s in tek])) for k in SUT},
                         "toplam_std": float(np.std([s["toplam"] for s in tek]))})
        satirlar.append({"yontem": ad + " - topluluk", "akis": akis, **{k: float(ens[k]) for k in SUT}})
    return satirlar


def main(cikti="cikti_v3"):
    t0 = time.time()
    turler = ("q_learning", "sarsa")
    with ProcessPoolExecutor(5) as ex:
        sonuc = list(ex.map(_egit, [(tur, t) for tur in turler for t in TOHUMLAR]))
    print(f"[egitim bitti {time.time() - t0:.0f} sn]", flush=True)
    tablolar = {tur: ([s[2] for s in sonuc if s[0] == tur], [s[3] for s in sonuc if s[0] == tur]) for tur in turler}
    isler = [(ak, tur, *tablolar[tur]) for ak in AKIS_TOHUMLARI["test"] for tur in turler]
    with ProcessPoolExecutor(4) as ex:
        satirlar = [r for s in ex.map(_olc, isler) for r in s]
    df = pd.DataFrame(satirlar)
    df.to_csv(os.path.join(cikti, "tablo_asama3_akis_bazinda.csv"), index=False)
    sira = list(dict.fromkeys(df["yontem"]))
    ort = df.groupby("yontem", sort=False)[[c for c in df.columns if c not in ("yontem", "akis")]].mean().loc[sira]
    ort.to_csv(os.path.join(cikti, "tablo_asama3_ajan.csv"))
    ref = pd.read_csv(os.path.join(cikti, "tablo_asama2_akis_bazinda.csv"))
    edf = ref[ref["yontem"].str.startswith("EDF")].set_index("akis")["toplam"]
    mpc = ref[ref["yontem"].str.startswith("MPC")].set_index("akis")["toplam"]
    kazan = {}
    for yontem in sira:
        t = df[df["yontem"] == yontem].set_index("akis")["toplam"]
        kazan[yontem] = {"edf_gecilen_akis": int((t < edf).sum()), "mpc_gecilen_akis": int((t < mpc).sum())}
    with open(os.path.join(cikti, "asama3_olcut.json"), "w", encoding="utf-8") as f:
        json.dump({"gun_egitim": GUN_EGITIM, "varyantlar": VARYANT, "edf_toplam": edf.to_dict(),
                   "mpc_toplam": mpc.to_dict(), "kazanim": kazan}, f, indent=2, ensure_ascii=False)
    pd.set_option("display.width", 220)
    print(ort[["toplam", "fatura", "demant", "yipranma", "ev_hedef_orani", "makine_gecikme_saat", "tepe_kw"]].round(1).to_string())
    print("EDF (Aşama 2) akış bazında:", edf.round(1).to_dict())
    for y, k in kazan.items():
        print(f"  {y}: EDF'yi geçtiği akış {k['edf_gecilen_akis']}/4, MPC'yi geçtiği {k['mpc_gecilen_akis']}/4")
    print(f"toplam süre {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
