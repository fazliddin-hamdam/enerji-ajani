"""Görselleştirme: Matplotlib ile öğrenme eğrileri ve zaman serisi grafikleri.

Tüm fonksiyonlar ekransız (``Agg``) çalışır, üst klasörü gerekirse oluşturur,
PNG'yi sabit ``DPI`` ile kaydeder ve belleği boşaltmak için şekli kapatır.
Rastgelelik kullanılmaz; aynı girdi aynı grafiği üretir.
"""

from __future__ import annotations

from numbers import Integral, Real
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .ayriklastirma import EYLEM_ADLARI  # noqa: E402
from .config import GecersizGunHatasi  # noqa: E402

__all__ = [
    "DPI", "ogrenme_egrisi_ciz", "gunluk_iz_ciz", "karsilastirmali_gunluk_iz_ciz",
    "politika_isi_haritasi_ciz", "maliyet_karsilastirma_ciz", "duyarlilik_ciz",
]

DPI = 120
_VERI_YOK = "veri yok"
_EYLEM_RENKLERI = ("#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b")
_EYLEM_KISA = ("T.şarj", "Y.şarj", "Bekle", "Y.deşarj", "T.deşarj")
_DILIM_SIRASI = ("gece", "gun", "puant")


def _kaydet(sekil, yol) -> Path:
    """Şekli PNG olarak kaydeder ve kapatır."""
    yol = Path(yol)
    try:
        yol.parent.mkdir(parents=True, exist_ok=True)
        sekil.savefig(yol, dpi=DPI, format="png", bbox_inches="tight")
    finally:
        plt.close(sekil)
    return yol


def _gun_dogrula(gun, n: int) -> int:
    if isinstance(gun, bool) or not isinstance(gun, Integral) or not 0 <= gun < n:
        raise GecersizGunHatasi(f"gün 0..{n - 1} olmalı, gelen: {gun!r}")
    return int(gun)


def _hareketli_ortalama(dizi, pencere: int) -> np.ndarray:
    """Geçerli (kısmi pencereli başlangıç) hareketli ortalama; uzunluk korunur."""
    d = np.asarray(dizi, dtype=float)
    p = max(1, min(int(pencere), len(d)))
    kum = np.concatenate(([0.0], np.cumsum(d)))
    sonuc = np.empty(len(d))
    for i in range(len(d)):
        a = max(0, i + 1 - p)
        sonuc[i] = (kum[i + 1] - kum[a]) / (i + 1 - a)
    return sonuc


def ogrenme_egrisi_ciz(egriler: dict, yol, pencere: int = 100) -> Path:
    """Q-Learning ve SARSA öğrenme eğrilerini aynı grafikte çizer.

    ``egriler``: ``{yöntem: (ortalama, std)}`` (bölüm başına, tohumlar arası).
    Ortalama ve ±std bandı ``pencere`` bölümlük hareketli ortalamayla yumuşatılır.
    """
    sekil, ax = plt.subplots(figsize=(9, 5))
    for ad, (ort, std) in egriler.items():
        ort_h = _hareketli_ortalama(ort, pencere)
        std_h = _hareketli_ortalama(std, pencere)
        x = np.arange(1, len(ort_h) + 1)
        cizgi, = ax.plot(x, ort_h, label=str(ad), linewidth=1.8)
        ax.fill_between(x, ort_h - std_h, ort_h + std_h, color=cizgi.get_color(), alpha=0.2)
    ax.set_xlabel("Bölüm")
    ax.set_ylabel("Toplam ödül (TL)")
    ax.set_title(f"Öğrenme eğrisi ({pencere} bölümlük hareketli ortalama, ±1 std)")
    ax.grid(alpha=0.3)
    ax.legend()
    return _kaydet(sekil, yol)


_IZ_SERILERI = (
    ("soc_yuzde", "SoC (%)"),
    ("batarya_kw", "Batarya gücü (kW)"),
    ("sebeke_kw", "Şebeke gücü (kW)"),
    ("ges_kw", "GES üretimi (kW)"),
    ("tuketim_kw", "Tüketim (kW)"),
    ("fiyat", "Fiyat (TL/kWh)"),
)


def gunluk_iz_ciz(sonuc, gun: int, yol) -> Path:
    """Seçilen günün 6 saatlik serisini alt grafiklerde çizer.

    Geçersiz ``gun`` için hiçbir şekil/dosya oluşturulmadan ``GecersizGunHatasi`` fırlatır.
    """
    g = _gun_dogrula(gun, len(sonuc.izler))
    iz = sonuc.izler[g]
    sekil, eksenler = plt.subplots(len(_IZ_SERILERI), 1, figsize=(9, 11), sharex=True)
    saat = np.asarray(iz["saat"], dtype=float)
    for ax, (anahtar, etiket) in zip(eksenler, _IZ_SERILERI):
        ax.plot(saat, np.asarray(iz[anahtar], dtype=float), marker="o", markersize=3)
        ax.set_ylabel(etiket)
        ax.grid(alpha=0.3)
    eksenler[-1].set_xlabel("Saat")
    eksenler[0].set_title(f"{getattr(sonuc, 'ad', 'Politika')} - gün {g} saatlik iz")
    sekil.tight_layout()
    return _kaydet(sekil, yol)


def karsilastirmali_gunluk_iz_ciz(sonuclar: dict, gun: int, yol) -> Path:
    """Birkaç yöntemin SoC ve şebeke gücünü aynı günde üst üste çizer."""
    if not sonuclar:
        raise ValueError("sonuclar boş olamaz")
    n = min(len(s.izler) for s in sonuclar.values())
    g = _gun_dogrula(gun, n)
    sekil, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ad, s in sonuclar.items():
        iz = s.izler[g]
        saat = np.asarray(iz["saat"], dtype=float)
        ax1.plot(saat, np.asarray(iz["soc_yuzde"], dtype=float), label=str(ad))
        ax2.plot(saat, np.asarray(iz["sebeke_kw"], dtype=float), label=str(ad))
    ax1.set_ylabel("SoC (%)")
    ax2.set_ylabel("Şebeke gücü (kW)")
    ax2.set_xlabel("Saat")
    ax1.set_title(f"Yöntemlerin karşılaştırması - gün {g}")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
    ax1.legend()
    sekil.tight_layout()
    return _kaydet(sekil, yol)


def politika_isi_haritasi_ciz(satirlar, yol) -> Path:
    """Politika ısı haritası: satır = fiyat dilimi, sütun = SoC kovası, renk = eylem.

    ``satirlar``: ``politika_haritasi`` çıktısı. Verisi olmayan hücreler gri ve
    "veri yok" olarak gösterilir.
    """
    satirlar = list(satirlar)
    dilimler = [d for d in _DILIM_SIRASI if any(s["fiyat_dilimi"] == d for s in satirlar)]
    for s in satirlar:  # bilinmeyen etiketler (ör. saat_0) sırayla eklenir
        if s["fiyat_dilimi"] not in dilimler:
            dilimler.append(s["fiyat_dilimi"])
    kovalar = sorted({int(s["soc_kovasi"]) for s in satirlar})
    # Değer: -1 = veri yok, 0..4 = eylem indeksi
    mat = np.full((len(dilimler), len(kovalar)), -1, dtype=int)
    for s in satirlar:
        if s["eylem"] in EYLEM_ADLARI:
            mat[dilimler.index(s["fiyat_dilimi"]), kovalar.index(int(s["soc_kovasi"]))] = \
                EYLEM_ADLARI.index(s["eylem"])
    renkler = ["#bdbdbd", *_EYLEM_RENKLERI]
    cmap = ListedColormap(renkler)

    sekil, ax = plt.subplots(figsize=(max(6, 1.1 * len(kovalar) + 2), 1.0 * len(dilimler) + 3))
    ax.imshow(mat + 1, cmap=cmap, vmin=0, vmax=len(renkler) - 1, aspect="auto")
    for i in range(len(dilimler)):
        for j in range(len(kovalar)):
            v = mat[i, j]
            metin = _VERI_YOK if v < 0 else _EYLEM_KISA[v]
            ax.text(j, i, metin, ha="center", va="center", fontsize=8,
                    color="#444444" if v < 0 else "black")
    ax.set_xticks(range(len(kovalar)), [str(k) for k in kovalar])
    ax.set_yticks(range(len(dilimler)), dilimler)
    ax.set_xlabel("SoC kovası")
    ax.set_ylabel("Fiyat dilimi")
    ax.set_title("Öğrenilen politika (en iyi eylem)")
    kulce = [Patch(facecolor=_EYLEM_RENKLERI[i], edgecolor="gray", label=EYLEM_ADLARI[i])
             for i in range(len(EYLEM_ADLARI))]
    kulce.append(Patch(facecolor=renkler[0], edgecolor="gray", label=_VERI_YOK))
    ax.legend(handles=kulce, loc="center left", bbox_to_anchor=(1.02, 0.5), title="Eylem")
    return _kaydet(sekil, yol)


def _sayi_mi(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(float(x))


def maliyet_karsilastirma_ciz(ozet_satirlari, yol) -> Path:
    """Yöntem başına ortalama günlük maliyet çubuk grafiği (DP sayısalsa yatay çizgi)."""
    satirlar = list(ozet_satirlari)
    adlar = [str(s["yontem"]) for s in satirlar]
    degerler = [float(s["ortalama_gunluk_maliyet_tl"]) for s in satirlar]
    sekil, ax = plt.subplots(figsize=(max(7, 1.2 * len(adlar) + 2), 5))
    cubuklar = ax.bar(adlar, degerler, color="#4c78a8")
    ax.bar_label(cubuklar, fmt="%.2f", fontsize=8)
    dp = [s.get("dp_ust_sinir_tl") for s in satirlar if _sayi_mi(s.get("dp_ust_sinir_tl"))]
    if dp:
        ax.axhline(float(dp[0]), color="#d62728", linestyle="--", label="DP üst sınırı")
        ax.legend()
    ax.set_ylabel("Ortalama günlük maliyet (TL)")
    ax.set_xlabel("Yöntem")
    ax.set_title("Yöntemlerin maliyet karşılaştırması")
    ax.grid(axis="y", alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    sekil.tight_layout()
    return _kaydet(sekil, yol)


def duyarlilik_ciz(satirlar, x_anahtar: str, y_anahtar: str, yol,
                   std_anahtar: str | None = None, baslik: str = "",
                   seri_anahtar: str | None = None) -> Path:
    """Duyarlılık deneyi için genel çizgi grafiği (std varsa hata çubuğuyla).

    ``seri_anahtar`` verilirse satırlar bu anahtarın değerine göre gruplanır ve her
    grup (ör. ajan) ayrı bir çizgi olarak çizilir (sıra ilk görülme sırasıdır).
    """
    satirlar = list(satirlar)
    xs = [s[x_anahtar] for s in satirlar]
    sayisal = all(_sayi_mi(x) for x in xs)
    gruplar = {}
    for s in satirlar:
        gruplar.setdefault(s[seri_anahtar] if seri_anahtar else None, []).append(s)
    sekil, ax = plt.subplots(figsize=(8, 5))
    if sayisal:
        for ad, grup in gruplar.items():
            konum = np.asarray([float(s[x_anahtar]) for s in grup])
            ys = np.asarray([float(s[y_anahtar]) for s in grup])
            hata = (np.asarray([float(s[std_anahtar]) for s in grup]) if std_anahtar else None)
            ax.errorbar(konum, ys, yerr=hata, marker="o", capsize=4, linewidth=1.8,
                        label=None if ad is None else str(ad))
    else:
        etiketler = list(dict.fromkeys(str(x) for x in xs))
        for ad, grup in gruplar.items():
            konum = np.asarray([etiketler.index(str(s[x_anahtar])) for s in grup])
            ys = np.asarray([float(s[y_anahtar]) for s in grup])
            hata = (np.asarray([float(s[std_anahtar]) for s in grup]) if std_anahtar else None)
            ax.errorbar(konum, ys, yerr=hata, marker="o", capsize=4, linewidth=1.8,
                        label=None if ad is None else str(ad))
        ax.set_xticks(np.arange(len(etiketler)), etiketler)
    if seri_anahtar:
        ax.legend()
    ax.set_xlabel(str(x_anahtar))
    ax.set_ylabel(str(y_anahtar))
    ax.set_title(baslik or f"{y_anahtar} - {x_anahtar} duyarlılığı")
    ax.grid(alpha=0.3)
    sekil.tight_layout()
    return _kaydet(sekil, yol)
