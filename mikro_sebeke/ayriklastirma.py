"""Ayrıklaştırma: Sürekli gözlemlerin küçük ayrık durum indeksine dönüştürülmesi.

Her sürekli değişken ``[alt, üst]`` aralığında eşit genişlikli kovalara bölünür:
``kova = clip(floor((x - alt) / (üst - alt) * n), 0, n - 1)``. Aralık dışı değer
en yakın uç kovaya gider; NaN veya sayı olmayan değer ``AyriklastirmaHatasi``
üretir ve hiçbir indeks döndürülmez (Gereksinim 7).

Birleşik indeks karışık tabanlı sayı sistemidir; sıra: SoC, tüketim, GES, fiyat,
tepe payı, saat. Aynı gözlem her zaman aynı indeksi verir ve indeks
``[0, durum_sayisi - 1]`` aralığındadır.

Q tablosu boyutu (varsayılan kova sayıları): SoC 5 x tüketim 2 x GES 2 x fiyat 2
x tepe payı 3 x saat 12 (2 saatlik kova) = 5*2*2*2*3*12 = 1440 durum; 5 eylemle
1440 x 5 = 7200 hücre. Saat modu ``"dilim"`` (3 dilim) ile eski varsayılan
5*3*3*3*3*3 = 1215 durumdu. Bu tablolar 8 GB RAM'li bir dizüstü bilgisayarda
rahatça tutulur.
"""

from __future__ import annotations

import math

from .config import AyriklastirmaCfg, AyriklastirmaHatasi
from .simulator import BEKLE_EYLEMI, EYLEM_SAYISI, EYLEM_SEVIYELERI, Gozlem
from .tarife import Tarife

__all__ = [
    "EYLEM_SEVIYELERI", "EYLEM_SAYISI", "BEKLE_EYLEMI", "EYLEM_ADLARI", "Ayriklastirici",
    "tepe_payi",
]

# simulator.py'deki eylem sabitleri yeniden dışa aktarılır (burada yeniden tanımlanmaz).
EYLEM_ADLARI = ("tam şarj", "yarım şarj", "bekle", "yarım deşarj", "tam deşarj")

# Kovalanan sürekli değişkenler; indeks sırası ile aynıdır (saat en sonda).
_DEGISKENLER = ("soc", "tuketim", "ges", "fiyat", "tepe_payi")
_ALANLAR = {
    "soc": "soc", "tuketim": "tuketim_kw", "ges": "ges_kw",
    "fiyat": "gozlenen_fiyat", "tepe_payi": None,  # tepe_payi gözlemden hesaplanır
}
_DILIM_SIRASI = {"gece": 0, "gun": 1, "puant": 2}


def tepe_payi(g: Gozlem):
    """Tepe payı (kW) = aylık tepe - (tüketim - GES).

    Mevcut aylık tepe ile anlık net yük arasındaki boşluktur. Negatifse net yük tek
    başına tepeyi zaten aşıyor (yeni tepe riski); büyükse şarj güvenle yapılabilir.
    Sayı olmayan girdide ``TypeError``, NaN girdide NaN döner.
    """
    return g.aylik_tepe_kw - (g.tuketim_kw - g.ges_kw)


class Ayriklastirici:
    """Sürekli ``Gozlem`` nesnesini tek bir tamsayı durum indeksine çevirir.

    Parametreler:
        cfg: ``AyriklastirmaCfg``; oluşturulurken ``cfg.dogrula()`` çağrılır.
        tarife: ``Tarife``; yalnızca ``saat_modu == "dilim"`` iken saat dilimi için kullanılır.
    """

    def __init__(self, cfg: AyriklastirmaCfg, tarife: Tarife):
        cfg.dogrula()
        self._cfg = cfg
        self._tarife = tarife
        # Değişken başına (alt, ölçek = n/(üst-alt), n) önceden hesaplanır.
        self._n = tuple(getattr(cfg, f"{d}_kova") for d in _DEGISKENLER)
        self._alt = tuple(float(getattr(cfg, f"{d}_aralik")[0]) for d in _DEGISKENLER)
        self._ust = tuple(float(getattr(cfg, f"{d}_aralik")[1]) for d in _DEGISKENLER)
        self._olcek = tuple(n / (u - a) for n, a, u in zip(self._n, self._alt, self._ust))
        self._saat_dilim = cfg.saat_modu == "dilim"
        self._saat_kova = 3 if self._saat_dilim else cfg.saat_kova
        # Saat -> kova tablosu (0..23); sıcak döngüde yalnızca liste erişimi yapılır.
        if self._saat_dilim:
            self._saat_tablo = tuple(_DILIM_SIRASI[tarife.dilim(s)] for s in range(24))
        else:
            self._saat_tablo = tuple(
                min(s * cfg.saat_kova // 24, cfg.saat_kova - 1) for s in range(24))
        self._durum_sayisi = cfg.durum_sayisi()
        # v2: göreli fiyat modu için her saatin tarife fiyatı.
        self._goreli_fiyat = cfg.fiyat_modu == "goreli"
        self._tarife_fiyat = tuple(float(tarife.alis_fiyati(s)) for s in range(24))

    def _fiyat_degeri(self, g: Gozlem):
        """Durumda kullanılan fiyat bilgisi: mutlak (TL/kWh) ya da göreli (tarifeye oran)."""
        if self._goreli_fiyat:
            try:
                return g.gozlenen_fiyat / self._tarife_fiyat[int(g.saat)]
            except (TypeError, ValueError, IndexError):
                return g.gozlenen_fiyat
        return g.gozlenen_fiyat

    @property
    def durum_sayisi(self) -> int:
        """Toplam ayrık durum sayısı (Q tablosunun satır sayısı)."""
        return self._durum_sayisi

    def _kova(self, i: int, x) -> int:
        """``i``. değişkenin değerini kovaya çevirir; NaN/sayı olmayan değerde hata verir."""
        try:
            t = (x - self._alt[i]) * self._olcek[i]
        except TypeError:
            raise AyriklastirmaHatasi(
                f"{_DEGISKENLER[i]} sayı olmalı, gelen: {x!r}") from None
        if t > 0:
            n = self._n[i]
            return int(t) if t < n else n - 1
        if t != t:
            raise AyriklastirmaHatasi(f"{_DEGISKENLER[i]} NaN olamaz; indeks üretilmedi")
        return 0

    def _saat_kovasi(self, saat) -> int:
        """Saat değerini (0..23) saat bileşeninin kovasına çevirir."""
        try:
            if saat != saat:
                raise AyriklastirmaHatasi("saat NaN olamaz; indeks üretilmedi")
            s = int(saat)
        except (TypeError, ValueError, OverflowError):
            raise AyriklastirmaHatasi(f"saat sayı olmalı, gelen: {saat!r}") from None
        if not 0 <= s <= 23:
            raise AyriklastirmaHatasi(f"saat 0..23 olmalı, gelen: {saat!r}")
        return self._saat_tablo[s]

    def _deger(self, degisken: str, g: Gozlem):
        """Bir değişkenin gözlemdeki sürekli değerini döndürür (tepe payı hesaplanır)."""
        if degisken == "tepe_payi":
            return tepe_payi(g)
        if degisken == "fiyat":
            return self._fiyat_degeri(g)
        return getattr(g, _ALANLAR[degisken])

    def kovalar(self, g: Gozlem) -> tuple:
        """Gözlemin değişken başına kovalarını döndürür (SoC, tüketim, GES, fiyat, tepe payı, saat).

        Politika ısı haritaları için kullanılır; NaN için ``AyriklastirmaHatasi``.
        """
        return (
            self._kova(0, g.soc), self._kova(1, g.tuketim_kw), self._kova(2, g.ges_kw),
            self._kova(3, self._fiyat_degeri(g)), self._kova(4, tepe_payi(g)),
            self._saat_kovasi(g.saat),
        )

    def durum_indeksi(self, g: Gozlem) -> int:
        """Gözlemi ``[0, durum_sayisi - 1]`` aralığında tek bir tamsayıya çevirir.

        Karışık tabanlı sayı sistemi, elle tamsayı aritmetiğiyle hesaplanır (eğitim
        döngüsünde ~1M kez çağrıldığı için hafif tutulmuştur). NaN girdide
        ``AyriklastirmaHatasi`` fırlatılır.
        """
        n = self._n
        k = self._kova
        idx = k(0, g.soc)
        idx = idx * n[1] + k(1, g.tuketim_kw)
        idx = idx * n[2] + k(2, g.ges_kw)
        idx = idx * n[3] + k(3, self._fiyat_degeri(g))
        idx = idx * n[4] + k(4, tepe_payi(g))
        return idx * self._saat_kova + self._saat_kovasi(g.saat)

    def kova_merkezi(self, degisken: str, kova: int) -> float:
        """Bir kovanın orta noktasını döndürür.

        Parametreler: ``degisken`` ("soc", "tuketim", "ges", "fiyat", "tepe_payi") ve ``kova``
        indeksi. Geçersiz ad veya aralık dışı kova için ``AyriklastirmaHatasi``.
        """
        if degisken not in _ALANLAR:
            raise AyriklastirmaHatasi(
                f"bilinmeyen değişken: {degisken!r}; beklenen: {_DEGISKENLER}")
        i = _DEGISKENLER.index(degisken)
        if isinstance(kova, bool) or not isinstance(kova, int) or not 0 <= kova < self._n[i]:
            raise AyriklastirmaHatasi(
                f"{degisken} kovası 0..{self._n[i] - 1} olmalı, gelen: {kova!r}")
        genislik = (self._ust[i] - self._alt[i]) / self._n[i]
        return self._alt[i] + (kova + 0.5) * genislik

    def ayriklastirma_kaybi(self, ornekler) -> dict:
        """Her değişken için ortalama ``|x - kova_merkezi(kova(x))|`` değerini hesaplar.

        Parametre: ``Gozlem`` listesi. Dönüş: ``{değişken: ortalama mutlak hata}``;
        boş listede değerler 0.0'dır. Aralık dışı değerler uç kova merkezine uzaklıkla ölçülür.
        """
        toplam = {d: 0.0 for d in _DEGISKENLER}
        sayi = 0
        for g in ornekler:
            for i, d in enumerate(_DEGISKENLER):
                x = self._deger(d, g)
                b = self._kova(i, x)
                toplam[d] += abs(x - self.kova_merkezi(d, b))
            sayi += 1
        if sayi == 0:
            return toplam
        return {d: v / sayi for d, v in toplam.items()}
