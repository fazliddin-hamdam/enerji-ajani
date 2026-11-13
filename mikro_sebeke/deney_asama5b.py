"""Aşama 5 düzeltmesi: en güçlü kuralı (EDF + saat bataryası) daha geniş ızgarayla yeniden ayarla ve test akışlarında ölç.

İlk ayarda esik ve marj ızgara kenarındaydı (rakip yeterince aranmamış olabilirdi). Burada ızgara genişletilir.
Çalıştırma: python -m mikro_sebeke.deney_asama5b --cikti cikti_v3
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from .deney_asama5 import SUT, _dene, _olc
from .veri_uretici import AKIS_TOHUMLARI

IZGARA = dict(esik=(1.8, 2.2, 2.6, 3.0), marj=(6.0, 8.0, 12.0), tavan_kw=(200.0,), sarj_bas=(1, 2, 3), sarj_bit=(4, 5, 6),
              desarj_bas=(15, 16, 17), desarj_bit=(21, 22, 23), sarj_idx=(0, 1), desarj_idx=(3, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", default="cikti_v3")
    a = ap.parse_args()
    t0 = time.time()
    adlar = list(IZGARA)
    kombo = [dict(zip(adlar, d)) for d in itertools.product(*(IZGARA[k] for k in adlar))]
    with ProcessPoolExecutor(5) as ex:
        tablo = list(ex.map(_dene, kombo, chunksize=16))
    p, t = min(tablo, key=lambda r: r[1])
    kenar = [k for k, v in p.items() if len(IZGARA[k]) > 1 and v in (min(IZGARA[k]), max(IZGARA[k]))]
    pd.DataFrame([{**q, "toplam": s} for q, s in tablo]).to_csv(os.path.join(a.cikti, "ayar_edf_saat_bataryasi_genis_dogrulama.csv"), index=False)
    print(f"[ayar {time.time() - t0:.0f} sn] {p} | dogrulama {t:.1f} | kenarda: {kenar}", flush=True)
    with ProcessPoolExecutor(4) as ex:
        sat = [r for s in ex.map(_olc, [(ak, "kural", None, p) for ak in AKIS_TOHUMLARI["test"]]) for r in s]
    df = pd.DataFrame(sat)
    df.to_csv(os.path.join(a.cikti, "tablo_asama5b_kural_akis_bazinda.csv"), index=False)
    json.dump({"kural": p, "kenarda": kenar, "dogrulama_toplam": t}, open(os.path.join(a.cikti, "asama5b_ayarlar.json"), "w"), indent=1)
    print(df[["akis", *SUT]].round(1).to_string(index=False))
    print("ORT", round(df["toplam"].mean(), 1))
    print(f"toplam sure {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
