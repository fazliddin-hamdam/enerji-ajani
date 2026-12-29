"""v4 sunum verisi: deney_v4 çıktılarından sunumda gösterilecek ek ölçümler (eğitim yapmaz).

1. Bataryalı en iyi saat programı (2022'de bataryalı pencereler arasında en ucuzu) test yıllarında: "saate bakan
   batarya programı gerçek fiyatlarla zarar ettirir" bulgusunu göstermek için.
2. Örnek hafta (2025 temmuzunun sıcak bir haftası): referans, akıllı kural, derin ajan ve MPC'nin saat saat şebeke
   çekişi, batarya doluluğu, depo sıcaklığı ve fiyat.
3. Yıllara göre öğle ve akşam fiyatı (güneşin fiyatı nasıl değiştirdiği).

Çalıştırma: python -m mikro_sebeke.sunum_verisi_v4      (önce: python -m mikro_sebeke.deney_v4 --asama hepsi)
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from .ajan_v4 import DQNPolitikasi
from .deney_v4 import CIKTI, SUT
from .gercek_veri import TEST_DONEMLERI, VERI, gercek_cfg, gunler
from .rakipler import KontrolsuzPolitika, SaatProgramiPolitikasi
from .rakipler_v4 import AkilliKuralPolitikasi, MPCGercekPolitikasi, degerlendir

HAFTA = ("2025-07-21", "2025-07-27")


def main():
    cfg = gercek_cfg()
    ayar = json.load(open(CIKTI / "ayarlar.json"))
    modeller = pickle.load(open(CIKTI / "modeller.pkl", "rb"))
    out = {}

    # 1) bataryalı en iyi saat programı
    tab = pd.read_csv(CIKTI / "ayar_dogrulama_2022.csv")
    s = tab[(tab.tur == "saat") & (tab.sarj_bit > tab.sarj_bas)].sort_values("toplam").iloc[0]
    p = {k: int(s[k]) for k in ("sarj_bas", "sarj_bit", "desarj_bas", "desarj_bit", "sarj_idx", "desarj_idx")}
    sat = []
    for d in TEST_DONEMLERI:
        g = gunler(cfg, d)
        r = degerlendir(SaatProgramiPolitikasi(cfg, **p), cfg, g)
        sat.append({"donem": d, "gun": len(g), **{k: r[k] for k in SUT}})
    df = pd.DataFrame(sat)
    out["bataryali_saat_programi"] = {"ayar": p, "dogrulama_2022": float(s["toplam"]),
                                      "test_toplam": float(np.average(df.toplam, weights=df.gun)),
                                      "test_yipranma": float(np.average(df.yipranma, weights=df.gun)),
                                      "donem": df.set_index("donem").toplam.round(1).to_dict()}

    # 2) örnek hafta
    g = gunler(cfg, "test_2025")
    i0 = next(i for i, x in enumerate(g) if str(x.tarih) == HAFTA[0])
    hafta = g[i0 - 1:i0 + 7]                          # bir gün öncesinden başla (batarya/depo durumu otursun)
    dq = min(modeller["dqn"], key=lambda r: min(v for _, v in r["egri"]))
    pols = {"Referans": KontrolsuzPolitika(cfg), "Akıllı kural": AkilliKuralPolitikasi(cfg, **ayar["akilli"]),
            "Derin ajan (DQN)": DQNPolitikasi(cfg, dq["durum_sozlugu"]), "MPC": MPCGercekPolitikasi(cfg)}
    seri = {}
    for ad, pol in pols.items():
        r = degerlendir(pol, cfg, hafta, saatlik=True)
        k = r["saatlik"][24:]
        seri[ad] = {"cekis_kw": [round(x["cekis_kw"], 1) for x in k], "soc": [round(x["soc"], 3) for x in k],
                    "depo_c": [round(x["depo_sicaklik"], 2) for x in k], "ev_kw": [round(x["ev_kw"], 1) for x in k],
                    "makine_kw": [round(x["makine_kw"], 1) for x in k], "batarya_kw": [round(x["batarya_kw"], 1) for x in k],
                    "toplam_tl_gun": float(np.mean(r["gunluk_toplam"][1:]))}
    fiyat = np.concatenate([x.gercek_fiyat for x in hafta[1:]]).round(3).tolist()
    out["ornek_hafta"] = {"tarih": HAFTA, "fiyat": fiyat, "seri": seri,
                          "dis_sicaklik": np.concatenate([x.dis_sicaklik for x in hafta[1:]]).round(1).tolist()}

    # 3) yıllara göre gün içi fiyat
    s = pd.read_csv(VERI / "saatlik.csv.gz", parse_dates=["tarih_saat"])
    s["yil"], s["saat"] = s.tarih_saat.dt.year, s.tarih_saat.dt.hour
    prof = s.groupby(["yil", "saat"]).fiyat_tl_kwh.mean().unstack()
    out["fiyat_profili"] = {int(y): prof.loc[y].round(3).tolist() for y in prof.index}
    json.dump(out, open(CIKTI / "sunum_verisi_v4.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out["bataryali_saat_programi"], ensure_ascii=False))
    print({k: round(v["toplam_tl_gun"], 1) for k, v in seri.items()})


if __name__ == "__main__":
    main()
