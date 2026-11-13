"""Sunum ve video metni için tüm sayıları tek yerden, deney CSV'lerinden toplar (elle sayı yazılmaz).

Çıktılar (cikti_v3/): ozet_sonuclar.csv, sunum_verisi.json, q_tablo_batarya_ornek.csv, q_tablo_yuk_ornek.csv, ornek_saat.json.
Çalıştırma: python -m mikro_sebeke.sunum_verisi
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .blok_ajan import AYARLAR
from .blok_ajan2 import BAT_ADLARI
from .ornek_saat import ornek

C = "cikti_v3"
TEST = (3000, 3001, 3002, 3003)


def _akis(df, ad_kismi, kolon="toplam", sut="yontem"):
    d = df[df[sut].str.contains(ad_kismi, regex=False)].set_index("akis")[kolon]
    return d.reindex(TEST)


def main():
    a2 = pd.read_csv(f"{C}/tablo_asama2_akis_bazinda.csv")
    a3 = pd.read_csv(f"{C}/tablo_asama3_akis_bazinda.csv")
    a4b = pd.read_csv(f"{C}/tablo_asama4b_kural_akis_bazinda.csv")
    a4c = pd.read_csv(f"{C}/tablo_asama4c_saat_programi_akis_bazinda.csv")
    a5 = pd.read_csv(f"{C}/tablo_asama5_akis_bazinda.csv")
    a5b = pd.read_csv(f"{C}/tablo_asama5b_kural_akis_bazinda.csv")
    bilgi = pd.read_csv(f"{C}/tablo_asama4_bilgi_akis_bazinda.csv")
    s2 = pd.read_csv(f"{C}/tablo_asama4b_seviye2_akis_bazinda.csv")
    duy = pd.read_csv(f"{C}/tablo_asama4_duyarlilik.csv")

    seri = {
        "Kontrolsüz (kalkansız)": _akis(a2, "Kontrolsüz (kalkansız)"),
        "Saat programı (mekanik kural, kalkansız)": a4c[a4c["ayar"] == "kalkansiz"].set_index("akis")["toplam"].reindex(TEST),
        "Kontrolsüz + kalkanlar": _akis(a2, "Kontrolsüz + kalkanlar"),
        "Eşik kuralı (fiyat eşiği)": a4b[a4b["tur"] == "esik0"].set_index("akis")["toplam"].reindex(TEST),
        "EDF zamanlayıcı (fiyat eşikli batarya)": a4b[a4b["tur"] == "edf0"].set_index("akis")["toplam"].reindex(TEST),
        "Saat programı + kalkanlar": a4c[a4c["ayar"] == "kalkanli"].set_index("akis")["toplam"].reindex(TEST),
        "EDF + saat bataryası (en güçlü kural)": a5b.set_index("akis")["toplam"].reindex(TEST),
        "Ajan: Q-Learning tek (5 tohum ort.)": _akis(a5, "q_learning - tek"),
        "Ajan: Q-Learning topluluk": _akis(a5, "q_learning - topluluk"),
        "Ajan: SARSA tek (5 tohum ort.)": _akis(a5, "sarsa - tek"),
        "Ajan: SARSA topluluk": _akis(a5, "sarsa - topluluk"),
        "MPC (MILP)": _akis(a2, "MPC"),
        "Üst sınır (LP)": _akis(a2, "Üst sınır"),
    }
    tablo = pd.DataFrame(seri).T
    tablo["ortalama"] = tablo.mean(axis=1)
    tablo.to_csv(f"{C}/ozet_sonuclar.csv")
    kontrolsuz, ust = tablo.loc["Kontrolsüz (kalkansız)", "ortalama"], tablo.loc["Üst sınır (LP)", "ortalama"]
    alinabilir = kontrolsuz - ust
    pay = {k: float((kontrolsuz - v) / alinabilir) for k, v in tablo["ortalama"].items()}
    guclu = tablo.loc["EDF + saat bataryası (en güçlü kural)"]
    edf = tablo.loc["EDF zamanlayıcı (fiyat eşikli batarya)"]
    galibiyet = {}
    for ad in ("Ajan: Q-Learning topluluk", "Ajan: SARSA tek (5 tohum ort.)", "Ajan: Q-Learning tek (5 tohum ort.)", "Ajan: SARSA topluluk"):
        r = tablo.loc[ad, list(TEST)]
        galibiyet[ad] = {"edf_zamanlayici_gecilen": int((r < edf[list(TEST)]).sum()),
                         "en_guclu_kural_gecilen": int((r < guclu[list(TEST)]).sum())}

    # Bilgi kademeleri (eski blok ajanı: batarya sabit fiyat kuralı; kural: EDF + gün-öncesi)
    b = bilgi.groupby(["bilgi", "yontem"], sort=False)["toplam"].mean()
    bilgi_ozet = {
        "seviye1_kural": float(b.loc[(1, "Ayarlı kural (EDF + gün-öncesi)")]),
        "seviye1_mpc": float(b.loc[(1, "MPC (MILP, tahminli)")]),
        "seviye1_ajan_temkinli_tek": float(b.loc[(1, "Blok ajanı (temkinli) - tek ajan")]),
        "seviye1_ajan_duz_tek": float(b.loc[(1, "Blok ajanı (düz) - tek ajan")]),
        "seviye2_zayif_mpc": float(b.loc[(2, "MPC (MILP, tahminli)")]),
        "seviye2_zayif_ajan_temkinli_tek": float(b.loc[(2, "Blok ajanı (temkinli) - tek ajan")]),
    }
    s2m = s2.groupby("yontem", sort=False)["toplam"].mean()
    bilgi_ozet["seviye2_iyi_mpc"] = float(s2m["MPC (MILP, tahminli)"])
    bilgi_ozet["seviye2_iyi_ajan_temkinli_tek"] = float(s2m["Blok ajanı (temkinli) - tek ajan"])

    # Gerçek Q tablosu parçaları (faktörlü ajan, Q-Learning, 5 tohum ortalaması)
    d = np.load(f"{C}/q_tablolari_faktorlu_q_learning.npz")
    Qb = np.mean([d[f"Qb_{t}"] for t in range(5)], 0); Nb = np.sum([d[f"Nb_{t}"] for t in range(5)], 0)
    Qf = np.mean([d[f"Qf_{t}"] for t in range(5)], 0); Nf = np.sum([d[f"Nf_{t}"] for t in range(5)], 0)
    blok_ad = ("00-04", "04-08", "08-12", "12-16", "16-20", "20-24")
    fiyat_ad = ("ucuz", "normal", "pahalı"); soc_ad = ("düşük", "orta", "yüksek")
    satirlar = []
    for blok, f, s in ((0, 1, 2), (1, 0, 1), (3, 0, 1), (4, 0, 2), (4, 1, 1), (4, 2, 2), (5, 2, 1)):
        i = ((blok * 3 + f) * 3 + s) * 2 + 1
        en = int(np.argmax(np.where(Nb[i] >= 5, Qb[i], -np.inf)))
        satirlar.append({"saat_blogu": blok_ad[blok], "fiyat": fiyat_ad[f], "batarya_doluluk": soc_ad[s],
                         **{BAT_ADLARI[j]: round(float(Qb[i, j]), 1) for j in range(5)},
                         "secilen": BAT_ADLARI[en], "ziyaret": int(Nb[i].sum())})
    pd.DataFrame(satirlar).to_csv(f"{C}/q_tablo_batarya_ornek.csv", index=False)

    yuk_ad = [f"eşik {a['esik']} / tavan {int(a['tavan_kw'])} kW" for a in AYARLAR]
    yuk_satir = []
    for i in np.argsort(-Nf.sum(1))[:6]:
        en = int(np.argmax(np.where(Nf[i] >= 5, Qf[i], -np.inf)))
        yuk_satir.append({"durum_no": int(i), "ziyaret": int(Nf[i].sum()), "secilen": yuk_ad[en],
                          "en_iyi_Q": round(float(Qf[i, en]), 1), "en_kotu_Q": round(float(np.where(Nf[i] >= 5, Qf[i], np.inf).min()), 1)})
    pd.DataFrame(yuk_satir).to_csv(f"{C}/q_tablo_yuk_ornek.csv", index=False)

    ornek_8, ornek_10 = ornek(2, 8), ornek(2, 10)
    json.dump({"saat8": ornek_8, "saat10": ornek_10}, open(f"{C}/ornek_saat.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    cikti = {
        "ortalama_test_toplam": {k: round(float(v), 1) for k, v in tablo["ortalama"].items()},
        "akis_bazinda": {k: [round(float(x), 1) for x in tablo.loc[k, list(TEST)]] for k in tablo.index},
        "alinabilir_kazanc_tl": round(float(alinabilir), 1),
        "alinabilir_kazanc_payi": {k: round(v, 3) for k, v in pay.items()},
        "galibiyet": galibiyet,
        "ajan_q_topluluk_std_tek": round(float(a5[a5["yontem"].str.contains("q_learning - tek")]["toplam_std"].mean()), 1),
        "ajan_sarsa_std_tek": round(float(a5[a5["yontem"].str.contains("sarsa - tek")]["toplam_std"].mean()), 1),
        "bilgi": {k: round(v, 1) for k, v in bilgi_ozet.items()},
        "hucre_q_batarya": [int(Qb.shape[0]), int(Qb.shape[1])], "hucre_q_yuk": [int(Qf.shape[0]), int(Qf.shape[1])],
        "dolu_hucre_batarya": round(float((Nb > 0).mean()), 2), "dolu_hucre_yuk": round(float((Nf > 0).mean()), 2),
        "duyarlilik": duy.pivot_table(index="varyant", columns="yontem", values="toplam", sort=False).round(1).to_dict("index"),
    }
    json.dump(cikti, open(f"{C}/sunum_verisi.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    pd.set_option("display.width", 240); pd.set_option("display.max_colwidth", 50)
    print(tablo.round(1).to_string())
    print(json.dumps({k: cikti[k] for k in ("alinabilir_kazanc_tl", "alinabilir_kazanc_payi", "galibiyet", "ajan_q_topluluk_std_tek", "ajan_sarsa_std_tek", "bilgi", "dolu_hucre_batarya", "dolu_hucre_yuk")}, ensure_ascii=False, indent=1))
    print(pd.read_csv(f"{C}/q_tablo_batarya_ornek.csv").to_string(index=False))
    print(pd.read_csv(f"{C}/q_tablo_yuk_ornek.csv").to_string(index=False))


if __name__ == "__main__":
    main()
