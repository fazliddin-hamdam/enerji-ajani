"""Değerlendirme: ortak gün kümesinde politika karşılaştırması, metrikler ve CSV yazımı.

Tüm politikalar AYNI ``GunVerisi`` listesinde (tek ay, ardışık günler) çalıştırılır;
aylık tepe günler arasında taşınır (Gereksinim 8.4, 10.1). Üretilen metrikler:

* ortalama günlük maliyet (2 basamak) ve bataryasıza göre % değişim,
* aylık tepe güç ve tepe azalma yüzdesi (1 basamak),
* toplam yıpranma (TL) ve tam döngü sayısı (2 basamak),
* DP üst sınırı (günlük ortalama) ya da "DP hesaplanmadı".

CSV yazımı bayt düzeyinde tekrarlanabilirdir: sabit sütun sırası, ondalıklar
``f"{x:.6f}"``, satır sonu ``\\n``, UTF-8 (Gereksinim 10.10, 12.7).

Politika arayüzü: ``.ad`` özelliği ve ``.eylem(gozlem) -> int`` metodu olan her nesne.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np

from .ayriklastirma import EYLEM_ADLARI
from .config import MikroSebekeHatasi
from .simulator import MikroSebekeOrtami

BATARYASIZ_ADI = "Bataryasız"
VERI_YOK = "veri yok"
DP_HESAPLANMADI = "DP hesaplanmadı"

# Saatlik iz sütunları (gunluk_iz_*.csv).
IZ_SUTUNLARI = ("saat", "soc_yuzde", "batarya_kw", "sebeke_kw", "ges_kw", "tuketim_kw", "fiyat")
OZET_SUTUNLARI = ("yontem", "ortalama_gunluk_maliyet_tl", "bataryasiza_gore_yuzde",
                  "dp_ust_sinir_tl")
TEPE_SUTUNLARI = ("yontem", "aylik_tepe_kw", "tepe_azalma_yuzde")
YIPRANMA_SUTUNLARI = ("yontem", "yipranma_tl", "tam_dongu_sayisi")
HARITA_SUTUNLARI = ("fiyat_dilimi", "soc_kovasi", "eylem", "ziyaret")


# ----------------------------------------------------------------------
# Politika sarmalayıcı ve sonuç nesnesi
# ----------------------------------------------------------------------
class AjanPolitikasi:
    """Eğitilmiş bir ``TabloAjan``'ı politika arayüzüne uyarlar (açgözlü, keşifsiz).

    Parametreler:
        ajan: ``eylem_sec(s, kesif=False)`` sunan tablo ajanı.
        ayriklastirici: ``durum_indeksi(gozlem)`` sunan ``Ayriklastirici``.
        ad: Raporlarda görünen yöntem adı.
    """

    def __init__(self, ajan, ayriklastirici, ad: str) -> None:
        self.ajan = ajan
        self.ayriklastirici = ayriklastirici
        self.ad = ad

    def eylem(self, gozlem) -> int:
        """Gözlemi ayrıklaştırır ve açgözlü (keşifsiz) eylemi döndürür."""
        return self.ajan.eylem_sec(self.ayriklastirici.durum_indeksi(gozlem), kesif=False)


@dataclass
class PolitikaSonucu:
    """Bir politikanın ortak gün kümesindeki değerlendirme çıktısı.

    Alanlar (gün başına listeler aynı sırada ``gunler`` ile eşleşir):
        ad: Yöntem adı.
        gunluk_fatura, gunluk_demant, gunluk_yipranma, gunluk_toplam: TL/gün.
        gun_baslangic_tepe_kw: Her günün başındaki aylık tepe (DP başlangıç koşulu).
        aylik_tepe_kw: Son günün sonundaki aylık tepe.
        toplam_desarj_kwh: Toplam batarya deşarj enerjisi (``son_bilgi['batarya_kw']`` > 0
            değerlerinin toplamı; 1 saatlik adımda kW = kWh).
        tam_dongu_sayisi: ``toplam_desarj_kwh / (C * (soc_max - soc_min))``.
        toplam_yipranma_tl: Günlük yıpranma toplamı.
        izler: Gün başına saatlik iz sözlüğü (``IZ_SUTUNLARI`` anahtarları, 24'lük listeler).
    """

    ad: str
    gunluk_fatura: list = field(default_factory=list)
    gunluk_demant: list = field(default_factory=list)
    gunluk_yipranma: list = field(default_factory=list)
    gunluk_toplam: list = field(default_factory=list)
    gun_baslangic_tepe_kw: list = field(default_factory=list)
    aylik_tepe_kw: float = 0.0
    toplam_desarj_kwh: float = 0.0
    tam_dongu_sayisi: float = 0.0
    toplam_yipranma_tl: float = 0.0
    izler: list = field(default_factory=list)


def degerlendir(politika, cfg, tarife, batarya, gunler: list) -> PolitikaSonucu:
    """Politikayı ``gunler`` listesinde sırayla, yeni bir ortamda çalıştırır.

    Günler ardışık olmalı ve ``ay_gunu == 0`` ile başlamalıdır; aylık tepe günler
    arasında taşınır (ortam ``reset(i)`` ile tepeyi korur). Saatlik izlerde:

    * ``soc_yuzde``: adım SONRASI SoC x 100,
    * ``batarya_kw``: uygulanan güç (+ deşarj, - şarj),
    * ``sebeke_kw``: ``cekis - satis`` (net şebeke gücü; + çekiş, - şebekeye satış),
    * ``fiyat``: maliyette kullanılan GERÇEK fiyat.

    Parametreler: ``politika`` (``.ad``, ``.eylem``), ``cfg`` (``Yapilandirma``),
    ``tarife``, ``batarya``, ``gunler`` (``list[GunVerisi]``).
    Dönüş: ``PolitikaSonucu``. Boş liste veya ilk günün ``ay_gunu != 0`` olması
    ``MikroSebekeHatasi`` verir.
    """
    if not gunler:
        raise MikroSebekeHatasi(f"'{getattr(politika, 'ad', '?')}': değerlendirme günleri boş")
    if gunler[0].ay_gunu != 0:
        raise MikroSebekeHatasi(
            f"günler ay başından (ay_gunu=0) başlamalı, gelen: {gunler[0].ay_gunu}")

    ortam = MikroSebekeOrtami(cfg, tarife, batarya, list(gunler))
    bc = cfg.batarya
    kullanilabilir = float(bc.kapasite_kwh) * (float(bc.soc_max) - float(bc.soc_min))
    sonuc = PolitikaSonucu(ad=str(politika.ad))
    desarj = 0.0

    for i in range(len(gunler)):
        g = ortam.reset(i)
        sonuc.gun_baslangic_tepe_kw.append(float(ortam.aylik_tepe_kw))
        iz = {k: [] for k in IZ_SUTUNLARI}
        bitti = False
        while not bitti:
            saat = g.saat
            g, _odul, bitti = ortam.step(int(politika.eylem(g)))
            b = ortam.son_bilgi
            iz["saat"].append(saat)
            iz["soc_yuzde"].append(float(b["soc"]) * 100.0)
            iz["batarya_kw"].append(float(b["batarya_kw"]))
            iz["sebeke_kw"].append(float(b["cekis_kw"]) - float(b["satis_kw"]))
            iz["ges_kw"].append(float(b["ges_kw"]))
            iz["tuketim_kw"].append(float(b["tuketim_kw"]))
            iz["fiyat"].append(float(b["gercek_fiyat"]))
            if b["batarya_kw"] > 0.0:
                desarj += float(b["batarya_kw"])
        o = ortam.bolum_ozeti()
        sonuc.gunluk_fatura.append(float(o["fatura"]))
        sonuc.gunluk_demant.append(float(o["demant"]))
        sonuc.gunluk_yipranma.append(float(o["yipranma"]))
        sonuc.gunluk_toplam.append(float(o["toplam"]))
        sonuc.izler.append(iz)

    sonuc.aylik_tepe_kw = float(ortam.aylik_tepe_kw)
    sonuc.toplam_desarj_kwh = desarj
    sonuc.tam_dongu_sayisi = desarj / kullanilabilir if kullanilabilir > 0 else 0.0
    sonuc.toplam_yipranma_tl = float(sum(sonuc.gunluk_yipranma))
    return sonuc


# ----------------------------------------------------------------------
# Özet tablosu
# ----------------------------------------------------------------------
def _gecerli_mi(s) -> bool:
    """Sonuç nesnesi okunabilir ve en az bir günlük veri içeriyor mu?"""
    return isinstance(s, PolitikaSonucu) and len(s.gunluk_toplam) > 0


def ozet_tablosu_kontrollu(sonuclar: dict, dp_maliyetleri=None,
                           bataryasiz_adi: str = BATARYASIZ_ADI, strict: bool = False):
    """Özet satırlarını ve hata listesini birlikte döndürür: ``(satirlar, hatalar)``.

    Eksik/okunamayan (``None`` ya da boş) yöntem sonuçları atlanır, hata mesajı o
    yöntemin adını içerir; diğer yöntemler için satırlar üretilmeye devam eder
    (Gereksinim 10.7). ``strict=True`` ise ilk hata ``MikroSebekeHatasi`` olarak
    fırlatılır. Bataryasız referans yoksa yüzde sütunları ``None`` (CSV'de boş) olur.

    ``dp_maliyetleri``: gün başına DP maliyeti; ``None`` ise "DP hesaplanmadı".
    Satır sütunları: yontem, ortalama_gunluk_maliyet_tl (2 basamak),
    bataryasiza_gore_yuzde, aylik_tepe_kw, tepe_azalma_yuzde (1 basamak),
    yipranma_tl, tam_dongu_sayisi (2 basamak), dp_ust_sinir_tl.
    """
    hatalar: list = []
    gecerli = {}
    for ad, s in sonuclar.items():
        if _gecerli_mi(s):
            gecerli[ad] = s
        else:
            hatalar.append(f"'{ad}' yöntemi için sonuç eksik veya okunamadı")
    if strict and hatalar:
        raise MikroSebekeHatasi(hatalar[0])

    ref = gecerli.get(bataryasiz_adi)
    if ref is None and gecerli:
        hatalar.append(f"'{bataryasiz_adi}' referans sonucu yok; yüzde sütunları boş bırakıldı")
        if strict:
            raise MikroSebekeHatasi(hatalar[-1])
    ref_maliyet = float(np.mean(ref.gunluk_toplam)) if ref is not None else None
    ref_tepe = ref.aylik_tepe_kw if ref is not None else None

    if dp_maliyetleri is None:
        dp_deger = DP_HESAPLANMADI
    else:
        dp_deger = round(float(np.mean(dp_maliyetleri)), 2)

    satirlar = []
    for ad, s in gecerli.items():
        ort = float(np.mean(s.gunluk_toplam))
        if ref_maliyet is None or ref_maliyet == 0.0:
            yuzde = None if ref_maliyet is None else 0.0
        else:
            yuzde = (ort - ref_maliyet) / ref_maliyet * 100.0
        if ref_tepe is None:
            azalma = None
        elif ref_tepe == 0.0:
            azalma = 0.0
        else:
            azalma = (ref_tepe - s.aylik_tepe_kw) / ref_tepe * 100.0
        satirlar.append({
            "yontem": ad,
            "ortalama_gunluk_maliyet_tl": round(ort, 2),
            "bataryasiza_gore_yuzde": yuzde,
            "aylik_tepe_kw": float(s.aylik_tepe_kw),
            "tepe_azalma_yuzde": None if azalma is None else round(azalma, 1),
            "yipranma_tl": float(s.toplam_yipranma_tl),
            "tam_dongu_sayisi": round(float(s.tam_dongu_sayisi), 2),
            "dp_ust_sinir_tl": dp_deger,
        })
    return satirlar, hatalar


def ozet_tablosu(sonuclar: dict, dp_maliyetleri=None, hatalar: list | None = None) -> list:
    """Yöntem başına özet satırlarını döndürür (bkz. ``ozet_tablosu_kontrollu``).

    Geçersiz yöntemler atlanır. ``hatalar`` olarak bir liste verilirse hata
    mesajları oraya eklenir; böylece eksik yöntemin adı kaybolmaz.
    """
    satirlar, h = ozet_tablosu_kontrollu(sonuclar, dp_maliyetleri)
    if hatalar is not None:
        hatalar.extend(h)
    return satirlar


# ----------------------------------------------------------------------
# Politika haritası
# ----------------------------------------------------------------------
def politika_haritasi(ajan, ayriklastirici) -> list:
    """(fiyat dilimi x SoC kovası) hücreleri için açgözlü eylemi hesaplar.

    Durum boyutlarının geri kalanı (tüketim, GES, fiyat, tepe; "dilim" modunda
    saat bileşeni fiyat dilimidir) üzerinden her eylem için ``N`` ağırlıklı Q
    ortalaması alınır: ``sum(N*Q) / sum(N)``. Hiç denenmemiş eylemler dışlanır;
    eşitlikte en küçük indeksli eylem seçilir. Hücrede hiç ziyaret yoksa eylem
    ``"veri yok"`` yazılır. ``ziyaret`` hücredeki toplam ``N`` değeridir.

    Dönüş: sütunları ``HARITA_SUTUNLARI`` olan sözlük listesi (dilim, SoC sırasıyla).
    """
    n = ayriklastirici._n          # (soc, tuketim, ges, fiyat, tepe) kova sayıları
    saat_kova = ayriklastirici._saat_kova
    eylem_sayisi = ajan.Q.shape[1]
    sekil = tuple(n) + (saat_kova, eylem_sayisi)
    Q = ajan.Q.reshape(sekil)
    N = ajan.N.reshape(sekil).astype(float)
    # Eksenler: 0=soc, 1..4=tuketim/ges/fiyat/tepe, 5=saat, 6=eylem
    diger = (1, 2, 3, 4)
    nq = (N * Q).sum(axis=diger)            # (soc, saat, eylem)
    nn = N.sum(axis=diger)

    if ayriklastirici._saat_dilim:
        etiketler = ["gece", "gun", "puant"]
    else:
        etiketler = [f"saat_{k}" for k in range(saat_kova)]

    satirlar = []
    for k in range(saat_kova):
        for b in range(n[0]):
            sayac = nn[b, k]
            ziyaret = int(round(float(sayac.sum())))
            if ziyaret == 0:
                eylem_adi = VERI_YOK
            else:
                ort = np.full(eylem_sayisi, -np.inf)
                gorulen = sayac > 0
                ort[gorulen] = nq[b, k][gorulen] / sayac[gorulen]
                eylem_adi = EYLEM_ADLARI[int(np.argmax(ort))]
            satirlar.append({"fiyat_dilimi": etiketler[k], "soc_kovasi": b,
                             "eylem": eylem_adi, "ziyaret": ziyaret})
    return satirlar


# ----------------------------------------------------------------------
# CSV yazımı
# ----------------------------------------------------------------------
def _hucre(x) -> str:
    """Bir değeri CSV metnine çevirir: ondalık 6 basamak, tam sayı olduğu gibi, None boş."""
    if x is None:
        return ""
    if isinstance(x, (bool, np.bool_)):
        return str(int(x))
    if isinstance(x, Integral):
        return str(int(x))
    if isinstance(x, Real):
        return f"{float(x):.6f}"
    s = str(x)
    if any(c in s for c in ',"\n\r'):
        s = '"' + s.replace('"', '""') + '"'
    return s


def csv_yaz(yol: str, satirlar: list, sutunlar) -> None:
    """Satırları sabit sütun sırasıyla CSV'ye yazar (bayt düzeyinde tekrarlanabilir).

    Ondalıklar ``f"{x:.6f}"``, tam sayılar olduğu gibi, metinler ham (gerekirse
    tırnaklı), satır sonu ``\\n``, kodlama UTF-8. Üst klasör yoksa oluşturulur.
    Yazım önce bellekte hazırlanır; böylece biçim hatasında yarım dosya kalmaz.
    """
    sutunlar = tuple(sutunlar)
    parcalar = [",".join(sutunlar)]
    for s in satirlar:
        parcalar.append(",".join(_hucre(s[c]) for c in sutunlar))
    veri = "\n".join(parcalar) + "\n"
    klasor = os.path.dirname(os.path.abspath(yol))
    os.makedirs(klasor, exist_ok=True)
    with open(yol, "w", encoding="utf-8", newline="") as f:
        f.write(veri)


def _dosya_adi(metin: str) -> str:
    """Yöntem adını dosya adına uygun hale getirir (harf/rakam dışı -> '_')."""
    return re.sub(r"[^\w]+", "_", str(metin), flags=re.UNICODE).strip("_")


def ozet_csvleri_yaz(klasor: str, sonuclar: dict, dp_maliyetleri=None) -> list:
    """``ozet_maliyet.csv``, ``tepe_guc.csv`` ve ``yipranma_dongu.csv`` dosyalarını yazar.

    Eksik yöntemler atlanır, diğerleri yazılır. Dönüş: hata mesajları listesi
    (eksik yöntem adlarını içerir).
    """
    satirlar, hatalar = ozet_tablosu_kontrollu(sonuclar, dp_maliyetleri)
    csv_yaz(os.path.join(klasor, "ozet_maliyet.csv"), satirlar, OZET_SUTUNLARI)
    csv_yaz(os.path.join(klasor, "tepe_guc.csv"), satirlar, TEPE_SUTUNLARI)
    csv_yaz(os.path.join(klasor, "yipranma_dongu.csv"), satirlar, YIPRANMA_SUTUNLARI)
    return hatalar


def gunluk_iz_yaz(klasor: str, sonuc: PolitikaSonucu, gun: int) -> str:
    """``gunluk_iz_<yontem>_<gun>.csv`` dosyasını yazar; dosya yolunu döndürür.

    ``gun``: ``sonuc.izler`` içindeki gün sırası. Geçersizse ``GecersizGunHatasi``.
    """
    from .config import GecersizGunHatasi
    if isinstance(gun, bool) or not isinstance(gun, Integral) or not 0 <= gun < len(sonuc.izler):
        raise GecersizGunHatasi(f"gün 0..{len(sonuc.izler) - 1} olmalı, gelen: {gun!r}")
    iz = sonuc.izler[gun]
    satirlar = [{k: iz[k][h] for k in IZ_SUTUNLARI} for h in range(len(iz["saat"]))]
    yol = os.path.join(klasor, f"gunluk_iz_{_dosya_adi(sonuc.ad)}_{int(gun)}.csv")
    csv_yaz(yol, satirlar, IZ_SUTUNLARI)
    return yol


def politika_haritasi_yaz(klasor: str, ajan, ayriklastirici) -> str:
    """``politika_haritasi.csv`` dosyasını yazar; dosya yolunu döndürür."""
    yol = os.path.join(klasor, "politika_haritasi.csv")
    csv_yaz(yol, politika_haritasi(ajan, ayriklastirici), HARITA_SUTUNLARI)
    return yol
