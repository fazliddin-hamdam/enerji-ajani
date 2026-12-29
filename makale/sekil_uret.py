"""Makale şekilleri: sonuç dosyalarından (cikti_v4, cikti_v5) PDF şekilleri üretir.

Çalıştırma: python makale/sekil_uret.py      -> makale/sekiller/*.pdf
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

KOK = pathlib.Path(__file__).resolve().parents[1]
CIKTI = pathlib.Path(__file__).resolve().parent / "sekiller"
CIKTI.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
MOR, TEAL, GRI, ACIK, TURUNCU = "#7C3AED", "#0F766E", "#64748B", "#CBD5E1", "#C2410C"
W = 3.45   # IEEE sütun genişliği (inç)

# 1) Yıllara göre gün içi fiyat profili
sv = json.load(open(KOK / "cikti_v4" / "sunum_verisi_v4.json", encoding="utf-8"))
fig, ax = plt.subplots(figsize=(W, 2.0))
for y, c in (("2016", ACIK), ("2020", GRI), ("2023", TEAL), ("2026", TURUNCU)):
    ax.plot(range(24), sv["fiyat_profili"][y], color=c, lw=1.6, label=y)
ax.set_xlabel("Saat")
ax.set_ylabel("Ortalama fiyat (TL/kWh)")
ax.set_xticks(range(0, 24, 3))
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7)
fig.tight_layout()
fig.savefig(CIKTI / "fiyat_profili.pdf")

# 2) Öğrenme eğrisi (doğrulama yılı 2022)
e = pd.read_csv(KOK / "cikti_v5" / "cihaz_dqn_ogrenme_egrisi.csv")
fig, ax = plt.subplots(figsize=(W, 2.0))
for t, c in zip(sorted(e.tohum.unique()), (MOR, "#A78BFA", "#C4B5FD")):
    x = e[e.tohum == t]
    ax.plot(x.gun / 1000, x.dogrulama_toplam, marker="o", ms=2.5, lw=1.3, color=c, label=f"Tohum {t + 1}")
ax.axhline(7185.8, color=GRI, lw=1.3, ls="--", label="Öğretmen (akıllı kural)")
ax.set_xlabel("Eğitim günü (bin)")
ax.set_ylabel("Doğrulama maliyeti (TL/gün)")
ax.set_ylim(7120, 7200)
ax.legend(ncol=2, loc="lower left", fontsize=6.5)
fig.tight_layout()
fig.savefig(CIKTI / "ogrenme_egrisi.pdf")

# 3) Test tasarrufu (mekanik kurala göre)
t = pd.read_csv(KOK / "cikti_v5" / "tablo_v5.csv", index_col=0)
ref = t.loc["Mekanik kural (saat programı)", "toplam"]
satir = [("Ajan: tablo", "Ajan tablo (EDF ayarı seçer, SARSA topluluk)", ACIK),
         ("Akıllı kural", "Akıllı kural (elle yazılmış EDF zamanlayıcı)", GRI),
         ("Ajan: derin blok", "Ajan derin blok (EDF ayarı seçer, 3 tohum ort.)", GRI),
         ("Ajan: işleri kendisi\nyönetir (önerilen)", "Ajan derin, işleri kendisi yönetir (3 tohum ort.)", MOR),
         ("MPC", "MPC (24 saatlik optimizasyon)", TEAL)]
fig, ax = plt.subplots(figsize=(W, 1.9))
for i, (ad, k, c) in enumerate(satir):
    v = ref - t.loc[k, "toplam"]
    ax.barh(i, v, color=c, height=0.62)
    ax.text(v + 3, i, f"{v:.0f}", va="center", fontsize=7.5, fontweight="bold")
ax.set_yticks(range(len(satir)), [s[0] for s in satir])
ax.invert_yaxis()
ax.set_xlabel("Günlük tasarruf (TL), mekanik kurala göre")
ax.set_xlim(0, 270)
ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(CIKTI / "tasarruf.pdf")

# 4) 2025 saatlik profil: şebekeden çekiş ve esnek yük
p = json.load(open(KOK / "cikti_v5" / "profil_2025.json"))
fig, ax = plt.subplots(figsize=(W, 2.1))
ax.plot(range(24), p["Referans"]["cekis"], color=GRI, lw=1.6, label="Şebeke çekişi, mekanik kural")
ax.plot(range(24), p["Ajan"]["cekis"], color=MOR, lw=1.6, label="Şebeke çekişi, ajan")
ax.plot(range(24), p["Referans"]["yuk"], color=GRI, lw=1.1, ls="--", label="Araç + makine, mekanik kural")
ax.plot(range(24), p["Ajan"]["yuk"], color=MOR, lw=1.1, ls="--", label="Araç + makine, ajan")
ax.set_xlabel("Saat")
ax.set_ylabel("Güç (kW)")
ax.set_xticks(range(0, 24, 3))
ax.set_ylim(0, 175)
ax.legend(loc="upper right", fontsize=6.5)
fig.tight_layout()
fig.savefig(CIKTI / "profil_2025.pdf")
print("şekiller:", sorted(x.name for x in CIKTI.glob("*.pdf")))
