"""Filtresiz dünyada (tepe ve teslim filtresi KAPALI) eğitilen Q-Learning ajanının tablolarını kaydeder (sunum için).

Aşama 7 ile aynı ayarlar ve tohumlar (deterministik): aynı ajanlar yeniden üretilir. Çıktılar (cikti_v3/):
q_tablolari_filtresiz_q_learning.npz, q_tablo_filtresiz_batarya.csv (batarya ajanı tablosunun tamamı, 5 tohum ortalaması).
Çalıştırma: python -m mikro_sebeke.q_tablo_filtresiz
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .blok_ajan2 import BAT_ADLARI, blok2_egit

BAYRAK = {"teslim_kalkani": False, "tepe_kalkani": False}


def _egit(t):
    Qf, Nf, Qb, Nb, _ = blok2_egit("q_learning", t, 50000, cfg_bayraklar=BAYRAK)
    return t, Qf, Nf, Qb, Nb


def main(cikti="cikti_v3"):
    with ProcessPoolExecutor(5) as ex:
        sonuc = list(ex.map(_egit, range(5)))
    kayit = {}
    for t, Qf, Nf, Qb, Nb in sonuc:
        kayit.update({f"Qf_{t}": Qf, f"Nf_{t}": Nf, f"Qb_{t}": Qb, f"Nb_{t}": Nb})
    np.savez_compressed(os.path.join(cikti, "q_tablolari_filtresiz_q_learning.npz"), **kayit)
    Qb = np.mean([s[3] for s in sonuc], 0)
    Nb = np.sum([s[4] for s in sonuc], 0)
    blok = ("00-04", "04-08", "08-12", "12-16", "16-20", "20-24")
    fiyat = ("ucuz", "normal", "pahalı")
    doluluk = ("düşük", "orta", "yüksek")
    satir = []
    for i in range(Qb.shape[0]):
        t = i % 2
        s = (i // 2) % 3
        f = (i // 6) % 3
        b = i // 18
        en = int(np.argmax(np.where(Nb[i] >= 5, Qb[i], -np.inf)))
        satir.append({"saat_blogu": blok[b], "fiyat": fiyat[f], "batarya_doluluk": doluluk[s],
                      "tepe_payi_var": bool(t), **{BAT_ADLARI[j]: round(float(Qb[i, j]), 1) for j in range(5)},
                      "secilen": BAT_ADLARI[en], "ziyaret": int(Nb[i].sum())})
    pd.DataFrame(satir).to_csv(os.path.join(cikti, "q_tablo_filtresiz_batarya.csv"), index=False)
    print("kaydedildi:", len(satir), "satir")


if __name__ == "__main__":
    main()
