"""Yapılandırma: istisna sınıfları ve tüm parametreleri tutan dataclass'lar.

Bu modül projedeki tek "sayı kaynağıdır". Tarife, batarya, ortam, ayrıklaştırma,
öğrenme, temel politika, esnek yük ve DP ızgarası parametreleri burada durur.
Tüm yapılandırma sınıfları ``frozen=True`` olduğundan oluşturulduktan sonra
değiştirilemez; geçersiz bir değer ``dogrula()`` ile ``YapilandirmaHatasi``
olarak reddedilir ve önceki geçerli yapılandırma olduğu gibi kalır.

Varsayılan değerler hafif bir makine (yalnızca CPU, 8 GB RAM) için seçilmiştir:
Q tablosu 1440 durum x 5 eylem (7200 hücre) boyutundadır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real

# ---------------------------------------------------------------------------
# İstisna sınıfları
# ---------------------------------------------------------------------------


class MikroSebekeHatasi(Exception):
    """Projedeki tüm özel hataların ortak üst sınıfı."""


class YapilandirmaHatasi(MikroSebekeHatasi):
    """Geçersiz veya aralık dışı yapılandırma parametresi için fırlatılır."""


class GecersizEylemHatasi(MikroSebekeHatasi):
    """Geçersiz eylem indeksi (aralık dışı, NaN, sayısal olmayan) için fırlatılır."""


class BolumBittiHatasi(MikroSebekeHatasi):
    """Bölüm bittikten sonra ``step`` çağrılırsa fırlatılır."""


class MaliyetHatasi(MikroSebekeHatasi):
    """Bir maliyet bileşeni NaN veya sonsuz çıkarsa fırlatılır."""


class VeriHatasi(MikroSebekeHatasi):
    """Gerçek veri dosyası okunamadığında veya hatalı olduğunda fırlatılır."""


class AyriklastirmaHatasi(MikroSebekeHatasi):
    """Ayrıklaştırılamayan değer (örn. NaN) için fırlatılır."""


class UstSinirIhlali(MikroSebekeHatasi):
    """DP üst sınırı bir politikanın maliyetinden yüksek çıkarsa fırlatılır."""


class GecersizGunHatasi(MikroSebekeHatasi):
    """Değerlendirme verisinde bulunmayan gün seçilirse fırlatılır."""


# ---------------------------------------------------------------------------
# Doğrulama yardımcıları
# ---------------------------------------------------------------------------

DILIMLER = ("gece", "gun", "puant")


def _hata(parametre: str, deger: object, beklenen: str) -> YapilandirmaHatasi:
    """Standart Türkçe hata nesnesi üretir.

    Parametreler: ihlal edilen parametre adı, bulunan değer, beklenen aralık/koşul.
    Dönüş: ``YapilandirmaHatasi`` (fırlatmak çağırana aittir).
    """
    return YapilandirmaHatasi(
        f"Geçersiz parametre '{parametre}': değer={deger!r}, beklenen={beklenen}"
    )


def _sayi_mi(x: object) -> bool:
    """``x`` sonlu bir gerçek sayı mı (bool hariç)? Dönüş: bool."""
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(float(x))


def _tam_sayi_mi(x: object) -> bool:
    """``x`` bool olmayan bir tam sayı mı? Dönüş: bool."""
    return isinstance(x, int) and not isinstance(x, bool)


def _aralik(ad: str, x: object, alt: float, ust: float,
            alt_dahil: bool = True, ust_dahil: bool = True) -> None:
    """``x`` değerinin [alt, ust] aralığında olduğunu denetler.

    Parametreler: parametre adı, değer, sınırlar ve sınırların dahil olup olmadığı.
    Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
    """
    a = "[" if alt_dahil else "("
    u = "]" if ust_dahil else ")"
    beklenen = f"{a}{alt}, {ust}{u} aralığında sonlu sayı"
    if not _sayi_mi(x):
        raise _hata(ad, x, beklenen)
    v = float(x)
    alt_ok = v >= alt if alt_dahil else v > alt
    ust_ok = v <= ust if ust_dahil else v < ust
    if not (alt_ok and ust_ok):
        raise _hata(ad, x, beklenen)


def _profil(ad: str, p: object, negatif_olabilir: bool = False) -> None:
    """24 elemanlı, sonlu, (varsayılan) negatif olmayan profil denetimi.

    Parametreler: ad, profil, negatif izni. Dönüş: yok; ihlalde hata fırlatır.
    """
    if not isinstance(p, (tuple, list)) or len(p) != 24:
        raise _hata(ad, p, "24 elemanlı dizi (saat 0-23)")
    for i, v in enumerate(p):
        if not _sayi_mi(v) or (not negatif_olabilir and float(v) < 0):
            raise _hata(f"{ad}[{i}]", v, "0 veya üzeri sonlu sayı")


# ---------------------------------------------------------------------------
# Yapılandırma bölümleri
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TarifeCfg:
    """Tarife parametreleri (Gereksinim 3.8).

    Alanlar: saatlik dilim atamaları (24), dilim alış fiyatları (TL/kWh),
    satış fiyatı (TL/kWh) ve birim demant fiyatı (TL/kW).
    """

    dilim_of_saat: tuple = (
        ("gece",) * 6 + ("gun",) * 11 + ("puant",) * 4 + ("gun",) * 1 + ("gece",) * 2
    )
    fiyat: dict = field(default_factory=lambda: {"gece": 1.5, "gun": 2.5, "puant": 4.0})
    satis_fiyati: float = 1.0
    birim_demant_fiyati: float = 100.0

    def dogrula(self) -> None:
        """Dilim atamalarını, puant > gün > gece sırasını ve satış fiyatını denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        d = self.dilim_of_saat
        if not isinstance(d, (tuple, list)) or len(d) != 24:
            raise _hata("tarife.dilim_of_saat", d,
                        "24 elemanlı dizi; her saat tam olarak bir dilime atanmalı")
        for i, x in enumerate(d):
            if x not in DILIMLER:
                raise _hata(f"tarife.dilim_of_saat[{i}]", x, f"{DILIMLER} içinden biri")
        if not isinstance(self.fiyat, dict) or set(self.fiyat) != set(DILIMLER):
            raise _hata("tarife.fiyat", self.fiyat, f"anahtarları tam olarak {DILIMLER}")
        for k, v in self.fiyat.items():
            _aralik(f"tarife.fiyat[{k}]", v, 0.0, math.inf, alt_dahil=False)
        f = self.fiyat
        if not (f["puant"] > f["gun"] > f["gece"]):
            raise _hata("tarife.fiyat", dict(f), "puant > gün > gece (kesin)")
        _aralik("tarife.satis_fiyati", self.satis_fiyati, 0.0, min(f.values()),
                alt_dahil=False, ust_dahil=False)
        _aralik("tarife.birim_demant_fiyati", self.birim_demant_fiyati, 0.0, math.inf)


@dataclass(frozen=True)
class BataryaCfg:
    """Batarya parametreleri (Gereksinim 4.8)."""

    kapasite_kwh: float = 200.0
    p_max_kw: float = 50.0
    soc_min: float = 0.1
    soc_max: float = 0.9
    soc_baslangic: float = 0.5
    verim_sarj: float = 0.95
    verim_desarj: float = 0.95
    yipranma_katsayisi_tl: float = 2.0
    yipranma_ussu: float = 1.5

    def dogrula(self) -> None:
        """0 <= SoC_min < SoC_max <= 1, güç, verim ve yıpranma aralıklarını denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        _aralik("batarya.kapasite_kwh", self.kapasite_kwh, 0.0, math.inf, alt_dahil=False)
        _aralik("batarya.p_max_kw", self.p_max_kw, 0.0, math.inf, alt_dahil=False)
        _aralik("batarya.soc_min", self.soc_min, 0.0, 1.0)
        _aralik("batarya.soc_max", self.soc_max, 0.0, 1.0)
        if not self.soc_min < self.soc_max:
            raise _hata("batarya.soc_min", self.soc_min, f"soc_max ({self.soc_max}) değerinden küçük")
        _aralik("batarya.soc_baslangic", self.soc_baslangic, self.soc_min, self.soc_max)
        _aralik("batarya.verim_sarj", self.verim_sarj, 0.0, 1.0, alt_dahil=False)
        _aralik("batarya.verim_desarj", self.verim_desarj, 0.0, 1.0, alt_dahil=False)
        _aralik("batarya.yipranma_katsayisi_tl", self.yipranma_katsayisi_tl, 0.0, math.inf)
        _aralik("batarya.yipranma_ussu", self.yipranma_ussu, 1.0, math.inf, alt_dahil=False)


# Vardiya düzeni: 00-06 gece (düşük), 06-14 1. vardiya, 14-22 2. vardiya, 22-24 düşük.
_HAFTA_ICI = (
    40.0, 40.0, 40.0, 40.0, 40.0, 50.0,
    100.0, 120.0, 130.0, 130.0, 130.0, 110.0, 120.0, 130.0,
    110.0, 110.0, 105.0, 105.0, 100.0, 100.0, 90.0, 80.0,
    50.0, 40.0,
)
# Hafta sonu: tek kısa vardiya, genel olarak düşük.
_HAFTA_SONU = (
    30.0, 30.0, 30.0, 30.0, 30.0, 30.0,
    30.0, 35.0, 55.0, 60.0, 60.0, 60.0, 50.0, 50.0,
    55.0, 50.0, 40.0, 35.0, 35.0, 35.0, 30.0, 30.0,
    30.0, 30.0,
)
# Güneşli gün GES profili (kW): 06:00-19:00 arası çan eğrisi, tepe 100 kW.
_GES = (
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    5.0, 20.0, 40.0, 62.0, 82.0, 95.0, 100.0, 95.0,
    82.0, 62.0, 40.0, 20.0, 5.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
)


@dataclass(frozen=True)
class OrtamCfg:
    """Ortam ve belirsizlik parametreleri (Gereksinim 5)."""

    bulutlu_olasiligi: float = 0.3
    bulutlu_azalma_orani: float = 0.5
    gurultu_orani: float = 0.05
    fiyat_tahmin_hatasi_std: float = 0.1
    ay_uzunlugu_gun: int = 30
    baslangic_hafta_gunu: int = 0
    tuketim_hafta_ici: tuple = _HAFTA_ICI
    tuketim_hafta_sonu: tuple = _HAFTA_SONU
    ges_gunesli: tuple = _GES
    # --- v2: gerçekçi (değişken) fiyat. Hepsi 0 ise fiyat eski dünyadaki gibi sabit tarifedir. ---
    fiyat_gun_std: float = 0.0            # günlük fiyat çarpanının log-std'si (0.3 = günler arası ~%30 oynama)
    fiyat_saat_std: float = 0.0           # saatlik rastgele oynama (log-std)
    fiyat_sicrama_olasiligi: float = 0.0  # günde bir kez ani pahalılaşma olasılığı
    fiyat_sicrama_carpani: float = 1.8    # sıçrama saatlerinde fiyatın çarpanı
    fiyat_alt_sinir: float = 1.1          # fiyat satış fiyatının (1.0) altına inmesin
    fiyat_ust_sinir: float = 8.0
    # --- v2: batarya bir günden ertesi güne devam eder (False: her gün %50 "bedava" doluluk) ---
    soc_devret: bool = False
    # --- v2: ajanın hayatını kolaylaştıran iki ortam ayarı (ikisi de kapalıyken eski dünya) ---
    # tepe_kalkani: şarj, aylık tepeyi yeni bir rekora çıkaracaksa otomatik kısılır (güvenlik filtresi).
    tepe_kalkani: bool = False
    # odul_goreli: ödül = "hiçbir şey yapmasaydım ödeyeceğimden ne kadar az ödedim" (bataryasız
    # fatura çıkarılır). Politikayı değiştirmez ama öğrenmeyi çok kolaylaştırır (bkz. simulator.step).
    odul_goreli: bool = False
    # v2: eğitimde yıpranma cezasını bu çarpanla büyüt (yalnızca ÖDÜL şekillendirme; ölçülen maliyet değişmez)
    yipranma_egitim_carpan: float = 1.0
    # v3: son teslimi yaklaşan EV/makine için "zorunlu çalıştır" filtresi (isyeri_simulator).
    # tepe_kalkani (yukarıda) v3'te esnek yükleri de kapsar: kritik olmayan yükler kısılır.
    teslim_kalkani: bool = False
    # v3 EĞİTİM-dünyası ayarları (ölçüm dünyasında varsayılan kalır): ay başında aylık tepenin başlangıcı
    # (kW; 0 = gerçek) ve eğitim ödülünde tepe cezası çarpanı (ölçülen maliyet değişmez). Amaç: ay başı
    # tepe yığılmalarının ödül gürültüsünü azaltmak.
    tepe_baslangic_kw: float = 0.0
    demant_egitim_carpan: float = 1.0
    # v3 bilgi kademeleri (PLAN §6): 0 = yalnızca anlık gözlem; 1 = + gürültülü gün-öncesi fiyat
    # (önümüzdeki 24 saat); 2 = + gelecek araç varışı tahmini (önümüzdeki 24 saat, saatlik adet).
    bilgi_seviyesi: int = 0
    gunoncesi_fiyat_std: float = 0.10     # gün-öncesi fiyat tahmininin log-hatası
    varis_tahmin_std: float = 0.7         # saatlik varış adedi tahmin hatası (adet)
    # v4 (gerçek veri): yarının gün-öncesi fiyatı bu saatten itibaren bilinir (EPİAŞ PTF'yi ~14:00'te yayımlar).
    # Önceki saatlerde yarının bilinmeyen saatleri bugünün aynı saatiyle doldurulur. 0 = yarın hep biliniyor (v3).
    gunoncesi_saat: int = 0

    def dogrula(self) -> None:
        """Olasılık, oran, ay uzunluğu ve 24 saatlik profilleri denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        if not _tam_sayi_mi(self.bilgi_seviyesi) or not 0 <= self.bilgi_seviyesi <= 2:
            raise _hata("ortam.bilgi_seviyesi", self.bilgi_seviyesi, "0, 1 veya 2")
        _aralik("ortam.gunoncesi_fiyat_std", self.gunoncesi_fiyat_std, 0.0, 2.0)
        _aralik("ortam.varis_tahmin_std", self.varis_tahmin_std, 0.0, 10.0)
        if not _tam_sayi_mi(self.gunoncesi_saat) or not 0 <= self.gunoncesi_saat <= 24:
            raise _hata("ortam.gunoncesi_saat", self.gunoncesi_saat, "0..24 arası tam sayı")
        _aralik("ortam.tepe_baslangic_kw", self.tepe_baslangic_kw, 0.0, math.inf)
        _aralik("ortam.demant_egitim_carpan", self.demant_egitim_carpan, 0.0, math.inf)
        _aralik("ortam.fiyat_gun_std", self.fiyat_gun_std, 0.0, 2.0)
        _aralik("ortam.fiyat_saat_std", self.fiyat_saat_std, 0.0, 1.0)
        _aralik("ortam.fiyat_sicrama_olasiligi", self.fiyat_sicrama_olasiligi, 0.0, 1.0)
        _aralik("ortam.fiyat_sicrama_carpani", self.fiyat_sicrama_carpani, 1.0, 10.0)
        _aralik("ortam.fiyat_alt_sinir", self.fiyat_alt_sinir, 0.0, math.inf, alt_dahil=False)
        _aralik("ortam.fiyat_ust_sinir", self.fiyat_ust_sinir, self.fiyat_alt_sinir, math.inf)
        _aralik("ortam.bulutlu_olasiligi", self.bulutlu_olasiligi, 0.0, 1.0)
        _aralik("ortam.bulutlu_azalma_orani", self.bulutlu_azalma_orani, 0.1, 0.9)
        _aralik("ortam.gurultu_orani", self.gurultu_orani, 0.0, 0.5)
        _aralik("ortam.fiyat_tahmin_hatasi_std", self.fiyat_tahmin_hatasi_std, 0.0, math.inf)
        if not _tam_sayi_mi(self.ay_uzunlugu_gun) or not 1 <= self.ay_uzunlugu_gun <= 31:
            raise _hata("ortam.ay_uzunlugu_gun", self.ay_uzunlugu_gun, "1..31 arası tam sayı")
        if not _tam_sayi_mi(self.baslangic_hafta_gunu) or not 0 <= self.baslangic_hafta_gunu <= 6:
            raise _hata("ortam.baslangic_hafta_gunu", self.baslangic_hafta_gunu,
                        "0..6 arası tam sayı (0 = Pazartesi)")
        _profil("ortam.tuketim_hafta_ici", self.tuketim_hafta_ici)
        _profil("ortam.tuketim_hafta_sonu", self.tuketim_hafta_sonu)
        _profil("ortam.ges_gunesli", self.ges_gunesli)
        if tuple(self.tuketim_hafta_ici) == tuple(self.tuketim_hafta_sonu):
            raise _hata("ortam.tuketim_hafta_sonu", "hafta içi ile aynı",
                        "hafta içi profilinden farklı olmalı (Gereksinim 5.4)")


@dataclass(frozen=True)
class AyriklastirmaCfg:
    """Ayrıklaştırma parametreleri (Gereksinim 7).

    Varsayılan kova sayıları: SoC 5, tüketim 2, GES 2, fiyat 2, tepe payı 3 ve saat
    modu ``"saat"`` ile 12 saat kovası (2 saatlik): 5*2*2*2*3*12 = 1440 durum, yani
    1440 x 5 = 7200 Q hücresi. Saat kovası çiftleri (0-1, 2-3, ..., 22-23) gece/gün/puant
    ayrımını ve günün başı ile sonunu ayırt edebilmeyi sağlar; ``"dilim"`` modunda
    gece 0-5 ile 22-23 aynı durumdu ve ajan günün öncesini sonundan ayıramıyordu.
    Aralıklar ``(alt, üst)`` çiftleridir; dışındaki değerler uç kovaya gider.

    ``tepe_payi`` = aylık tepe - (tüketim - GES): mevcut aylık tepe ile anlık net yük
    arasındaki pay (kW). Negatif olabilir (net yük zaten tepeyi aşıyor). Varsayılan
    aralık (-50, 100) ve 3 kova: [-50,0) yeni tepe riski, [0,50) şarj tepe yaratabilir,
    [50,100] güvenle şarj edilebilir (50 kW = P_max).
    """

    soc_kova: int = 5
    tuketim_kova: int = 2
    ges_kova: int = 2
    fiyat_kova: int = 2
    tepe_payi_kova: int = 3
    saat_modu: str = "saat"
    saat_kova: int = 12
    soc_aralik: tuple = (0.0, 1.0)
    tuketim_aralik: tuple = (0.0, 150.0)
    ges_aralik: tuple = (0.0, 100.0)
    fiyat_aralik: tuple = (1.0, 5.0)
    tepe_payi_aralik: tuple = (-50.0, 100.0)
    # v2: "mutlak" = gözlenen fiyat (TL/kWh); "goreli" = gözlenen fiyat / o saatin tarife fiyatı
    # ("bugün normalden ne kadar ucuz/pahalı?"). Göreli mod için aralığı (0.5, 2.0) gibi seçin.
    fiyat_modu: str = "mutlak"

    def dogrula(self) -> None:
        """Kova sayıları [2, 100] tam sayı mı, saat modu ve aralıklar geçerli mi denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        if self.fiyat_modu not in ("mutlak", "goreli"):
            raise _hata("ayriklastirma.fiyat_modu", self.fiyat_modu, "'mutlak' veya 'goreli'")
        for ad in ("soc", "tuketim", "ges", "fiyat", "tepe_payi"):
            k = getattr(self, f"{ad}_kova")
            if not _tam_sayi_mi(k) or not 2 <= k <= 100:
                raise _hata(f"ayriklastirma.{ad}_kova", k, "2..100 arası tam sayı")
            a = getattr(self, f"{ad}_aralik")
            if (not isinstance(a, (tuple, list)) or len(a) != 2
                    or not all(_sayi_mi(v) for v in a) or not a[0] < a[1]):
                raise _hata(f"ayriklastirma.{ad}_aralik", a, "(alt, üst) ve alt < üst")
        if self.saat_modu not in ("dilim", "saat"):
            raise _hata("ayriklastirma.saat_modu", self.saat_modu, "'dilim' veya 'saat'")
        if not _tam_sayi_mi(self.saat_kova) or not 1 <= self.saat_kova <= 24:
            raise _hata("ayriklastirma.saat_kova", self.saat_kova, "1..24 arası tam sayı")

    def durum_sayisi(self) -> int:
        """Toplam ayrık durum sayısını hesaplar.

        Dönüş: kova sayıları ve saat bileşeninin (3 dilim veya ``saat_kova``) çarpımı.
        """
        saat = 3 if self.saat_modu == "dilim" else self.saat_kova
        return (self.soc_kova * self.tuketim_kova * self.ges_kova
                * self.fiyat_kova * self.tepe_payi_kova * saat)


#: Epsilon'un minimuma ulaştığı bölüm oranı (varsayılan takvim ve --hizli için ortak).
EPSILON_ORANI = 0.5


def _epsilon_carpani(baslangic: float, minimum: float, bolum: int, oran: float) -> float:
    """Epsilon'un bölümlerin ``oran`` kısmında ``minimum`` değerine ulaşacağı çarpanı bulur.

    Parametreler: başlangıç ve minimum epsilon, bölüm sayısı, ulaşma oranı.
    Dönüş: bölüm başına kullanılacak çarpan (0, 1].
    """
    return (minimum / baslangic) ** (1.0 / (bolum * oran))


@dataclass(frozen=True)
class OgrenmeCfg:
    """Öğrenme parametreleri (Gereksinim 9.6).

    Varsayılan: 10000 bölüm, 5 Tohum (sırayla çalıştırılır). Epsilon 1.0'dan
    0.05'e bölümlerin %50'sinde (``EPSILON_ORANI``) iner; kalan yarıda ajan düşük
    keşifle ince ayar yapar.

    Ayar notu: ``alfa = 0.2``, ``gama = 0.95``, 10000 bölüm ve 1440 durumlu
    ``saat`` modu küçük bir taramayla seçildi (design.md, Tasarım revizyonu). Eski
    ``dilim`` modu + ``gama = 0.5`` ajanı gece saatlerinde başlangıç şarjını boşaltıp
    sonra bekliyordu; 12 saatlik şarj -> puant ufku için ``gama = 0.95`` ve günün
    saatini ayırt eden durum gerekli çıktı.
    """

    alfa: float = 0.2
    gama: float = 0.95
    epsilon_baslangic: float = 1.0
    epsilon_min: float = 0.05
    epsilon_carpan: float = _epsilon_carpani(1.0, 0.05, 10000, EPSILON_ORANI)
    bolum_sayisi: int = 10000
    tohumlar: tuple = (0, 1, 2, 3, 4)
    # v2: öğrenme oranı deneyim arttıkça düşer: alfa_etkin = max(alfa_min, alfa / (1 + N(s,a) * alfa_azalma)).
    # alfa_azalma = 0 ise alfa sabittir (eski davranış). Gürültülü ödüllerde Q tablosunun "titremesini" keser.
    alfa_azalma: float = 0.0
    # v2: açgözlü seçimde hiç denenmemiş eylemleri dışla; hiç denenmemiş durumda BEKLE
    guvenli_acgozlu: bool = False
    alfa_min: float = 0.01

    def dogrula(self) -> None:
        """Öğrenme oranı, indirim, epsilon takvimi, bölüm sayısı ve Tohum'ları denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        _aralik("ogrenme.alfa_azalma", self.alfa_azalma, 0.0, math.inf)
        _aralik("ogrenme.alfa_min", self.alfa_min, 0.0, 1.0, alt_dahil=False)
        _aralik("ogrenme.alfa", self.alfa, 0.0, 1.0, alt_dahil=False)
        _aralik("ogrenme.gama", self.gama, 0.0, 1.0)
        _aralik("ogrenme.epsilon_baslangic", self.epsilon_baslangic, 0.0, 1.0)
        _aralik("ogrenme.epsilon_min", self.epsilon_min, 0.0, 1.0)
        if self.epsilon_min > self.epsilon_baslangic:
            raise _hata("ogrenme.epsilon_min", self.epsilon_min,
                        f"epsilon_baslangic ({self.epsilon_baslangic}) değerinden büyük olmayan")
        _aralik("ogrenme.epsilon_carpan", self.epsilon_carpan, 0.0, 1.0, alt_dahil=False)
        if not _tam_sayi_mi(self.bolum_sayisi) or not 1 <= self.bolum_sayisi <= 1_000_000:
            raise _hata("ogrenme.bolum_sayisi", self.bolum_sayisi, "1..1.000.000 arası tam sayı")
        t = self.tohumlar
        if (not isinstance(t, (tuple, list)) or len(t) < 5
                or not all(_tam_sayi_mi(x) for x in t) or len(set(t)) != len(t)):
            raise _hata("ogrenme.tohumlar", t, "birbirinden farklı en az 5 tam sayı")


@dataclass(frozen=True)
class TemelPolitikaCfg:
    """Kural tabanlı politika eşikleri (Gereksinim 8.6), TL/kWh."""

    ucuz_fiyat_esigi: float = 1.8
    pahali_fiyat_esigi: float = 3.5

    def dogrula(self) -> None:
        """Eşiklerin sonlu olduğunu ve ucuz < pahalı ilişkisini denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        _aralik("temel_politika.ucuz_fiyat_esigi", self.ucuz_fiyat_esigi, 0.0, math.inf)
        _aralik("temel_politika.pahali_fiyat_esigi", self.pahali_fiyat_esigi, 0.0, math.inf)
        if not self.ucuz_fiyat_esigi < self.pahali_fiyat_esigi:
            raise _hata("temel_politika.ucuz_fiyat_esigi", self.ucuz_fiyat_esigi,
                        f"pahali_fiyat_esigi ({self.pahali_fiyat_esigi}) değerinden küçük")


@dataclass(frozen=True)
class EsnekYukCfg:
    """Esnek yük uzantısı parametreleri (Gereksinim 11, isteğe bağlı)."""

    etkin: bool = False
    ertelenebilir_oran: float = 0.2
    azami_erteleme_saat: int = 6
    gecikme_cezasi: float = 0.05

    def dogrula(self) -> None:
        """Uzantı etkinse oran (0,1), süre 1..24 ve ceza >= 0 koşullarını denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır. Kapalıyken denetim yapılmaz.
        """
        if not isinstance(self.etkin, bool):
            raise _hata("esnek_yuk.etkin", self.etkin, "bool")
        if not self.etkin:
            return
        _aralik("esnek_yuk.ertelenebilir_oran", self.ertelenebilir_oran, 0.0, 1.0,
                alt_dahil=False, ust_dahil=False)
        if (not _tam_sayi_mi(self.azami_erteleme_saat)
                or not 1 <= self.azami_erteleme_saat <= 24):
            raise _hata("esnek_yuk.azami_erteleme_saat", self.azami_erteleme_saat,
                        "1..24 arası tam sayı")
        _aralik("esnek_yuk.gecikme_cezasi", self.gecikme_cezasi, 0.0, math.inf)


# Hafta içi saatlik beklenen araç varışı (Poisson ortalaması). Sabah yoğun, 18'den sonra yok:
# böylece her aracın en az 7 saatlik penceresi kalır ve hedef enerji her zaman yetişebilir.
_EV_VARIS_HAFTA_ICI = (
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.5, 0.7, 0.7, 0.4, 0.3, 0.2, 0.15, 0.15, 0.1, 0.1, 0.05, 0.05,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
)


@dataclass(frozen=True)
class EVCfg:
    """EV şarj istasyonu parametreleri (v3, PLAN §3.2).

    Her nokta ``seviyeler`` (nokta gücünün oranı) arasından birini seçer. Araçlar aynı gün
    içinde ayrılır (en geç saat 24), bu yüzden araç durumu günler arası taşınmaz.

    ``ceza_tl_kwh`` (VARSAYIM, belgelenmiş): araç hedef doluluğa ulaşmadan ayrılırsa eksik
    enerji yolda hızlı DC şarjla (~8-10 TL/kWh, bu dünyadaki en pahalı tarifenin ~2,5 katı)
    tamamlanır; müşteri memnuniyetsizliği payı da buna dahil. Duyarlılık deneyinde
    düşük/orta/yüksek (5/10/20) denenecek.
    """

    etkin: bool = False
    nokta_sayisi: int = 4
    nokta_guc_kw: float = 11.0
    seviyeler: tuple = (0.0, 0.5, 1.0)
    sarj_verimi: float = 0.95
    arac_kapasite_kwh: float = 60.0
    varis_ortalama_hafta_ici: tuple = _EV_VARIS_HAFTA_ICI
    hafta_sonu_carpan: float = 0.3
    varis_soc_aralik: tuple = (0.15, 0.50)
    hedef_soc_aralik: tuple = (0.80, 0.95)
    kalis_saat_aralik: tuple = (4, 9)     # en az / en çok kalış (tam sayı saat, uçlar dahil)
    ceza_tl_kwh: float = 10.0

    def dogrula(self) -> None:
        """Nokta sayısı, güç, seviye listesi, oranlar ve aralıkları denetler."""
        if not isinstance(self.etkin, bool):
            raise _hata("ev.etkin", self.etkin, "bool")
        if not _tam_sayi_mi(self.nokta_sayisi) or not 1 <= self.nokta_sayisi <= 16:
            raise _hata("ev.nokta_sayisi", self.nokta_sayisi, "1..16 arası tam sayı")
        _aralik("ev.nokta_guc_kw", self.nokta_guc_kw, 0.0, math.inf, alt_dahil=False)
        s = self.seviyeler
        if (not isinstance(s, (tuple, list)) or len(s) < 2 or not all(_sayi_mi(v) for v in s)
                or float(s[0]) != 0.0 or float(s[-1]) != 1.0
                or any(not a < b for a, b in zip(s, s[1:]))):
            raise _hata("ev.seviyeler", s, "0.0 ile başlayıp 1.0 ile biten, artan en az 2 sayı")
        _aralik("ev.sarj_verimi", self.sarj_verimi, 0.0, 1.0, alt_dahil=False)
        _aralik("ev.arac_kapasite_kwh", self.arac_kapasite_kwh, 0.0, math.inf, alt_dahil=False)
        _profil("ev.varis_ortalama_hafta_ici", self.varis_ortalama_hafta_ici)
        _aralik("ev.hafta_sonu_carpan", self.hafta_sonu_carpan, 0.0, 1.0)
        for ad in ("varis_soc_aralik", "hedef_soc_aralik"):
            a = getattr(self, ad)
            if (not isinstance(a, (tuple, list)) or len(a) != 2 or not all(_sayi_mi(v) for v in a)
                    or not 0.0 <= a[0] <= a[1] <= 1.0):
                raise _hata(f"ev.{ad}", a, "0 <= alt <= üst <= 1")
        if max(self.varis_soc_aralik) >= min(self.hedef_soc_aralik):
            raise _hata("ev.hedef_soc_aralik", self.hedef_soc_aralik,
                        "varış SoC aralığının üstünde olmalı")
        k = self.kalis_saat_aralik
        if (not isinstance(k, (tuple, list)) or len(k) != 2 or not all(_tam_sayi_mi(v) for v in k)
                or not 1 <= k[0] <= k[1] <= 24):
            raise _hata("ev.kalis_saat_aralik", k, "1 <= en az <= en çok <= 24 tam sayılar")
        _aralik("ev.ceza_tl_kwh", self.ceza_tl_kwh, 0.0, math.inf)


@dataclass(frozen=True)
class MakineSpec:
    """Tek ertelenebilir makinenin günlük iş şablonu.

    ``is_saat``: günlük iş yığını (çalışma saati); ``hazir_saat``: iş bu saatte başlayabilir;
    ``teslim_saat``: iş bu saate kadar bitmeli (1..24). Çalışırken ``guc_kw`` çeker.
    """

    ad: str
    guc_kw: float
    is_saat: int
    hazir_saat: int
    teslim_saat: int


MAKINELER_VARSAYILAN = (
    MakineSpec("firin", 30.0, 5, 6, 18),
    MakineSpec("pres", 20.0, 6, 6, 22),
    MakineSpec("yikama", 15.0, 4, 8, 20),
)


@dataclass(frozen=True)
class MakineCfg:
    """Ertelenebilir makine parametreleri (v3, PLAN §3.3).

    Hafta içi her makineye her gün ``is_saat ± is_saat_oynama`` saatlik bir iş gelir. Hafta
    sonu iş olasılığı ``hafta_sonu_is_olasiligi``, gelirse ``hafta_sonu_is_carpani`` kadar
    kısadır. Bitmeyen iş ertesi güne taşınır; teslimden sonraki her saat gecikme sayılır.

    ``gecikme_ceza_tl_saat`` (VARSAYIM, belgelenmiş): bir makine-saatlik üretim kaybı ≈ 150 TL.
    Bir makine-saatinin elektriği 7,5-120 TL; fiyata göre kaydırmanın saat başına en çok
    kazancı ≈ 2,5 TL/kWh * 30 kW = 75 TL. Ceza bu kazançtan büyük, yani "geç yap, ucuza
    çalıştır" takası teslimden sonra kârlı değil. Duyarlılık deneyinde 75/150/300 denenecek.
    """

    etkin: bool = False
    makineler: tuple = MAKINELER_VARSAYILAN
    bekleme_kw: float = 0.5
    is_saat_oynama: int = 1
    hafta_sonu_is_olasiligi: float = 0.3
    hafta_sonu_is_carpani: float = 0.5
    gecikme_ceza_tl_saat: float = 150.0

    def dogrula(self) -> None:
        """Makine şablonlarını (pencere iş süresine sığıyor mu) ve katsayıları denetler."""
        if not isinstance(self.etkin, bool):
            raise _hata("makine.etkin", self.etkin, "bool")
        if not isinstance(self.makineler, (tuple, list)) or len(self.makineler) < 1:
            raise _hata("makine.makineler", self.makineler, "en az bir MakineSpec")
        _aralik("makine.bekleme_kw", self.bekleme_kw, 0.0, math.inf)
        if not _tam_sayi_mi(self.is_saat_oynama) or not 0 <= self.is_saat_oynama <= 6:
            raise _hata("makine.is_saat_oynama", self.is_saat_oynama, "0..6 arası tam sayı")
        _aralik("makine.hafta_sonu_is_olasiligi", self.hafta_sonu_is_olasiligi, 0.0, 1.0)
        _aralik("makine.hafta_sonu_is_carpani", self.hafta_sonu_is_carpani, 0.0, 1.0,
                alt_dahil=False)
        _aralik("makine.gecikme_ceza_tl_saat", self.gecikme_ceza_tl_saat, 0.0, math.inf)
        for i, m in enumerate(self.makineler):
            if not isinstance(m, MakineSpec):
                raise _hata(f"makine.makineler[{i}]", m, "MakineSpec")
            _aralik(f"makine.makineler[{i}].guc_kw", m.guc_kw, 0.0, math.inf, alt_dahil=False)
            if not _tam_sayi_mi(m.is_saat) or m.is_saat < 1:
                raise _hata(f"makine.makineler[{i}].is_saat", m.is_saat, "1 veya üzeri tam sayı")
            if (not _tam_sayi_mi(m.hazir_saat) or not _tam_sayi_mi(m.teslim_saat)
                    or not 0 <= m.hazir_saat < m.teslim_saat <= 24):
                raise _hata(f"makine.makineler[{i}]", (m.hazir_saat, m.teslim_saat),
                            "0 <= hazir_saat < teslim_saat <= 24 tam sayılar")
            if m.teslim_saat - m.hazir_saat < m.is_saat + self.is_saat_oynama:
                raise _hata(f"makine.makineler[{i}]", m.ad,
                            "teslim penceresi (teslim-hazir) en uzun işi (is_saat + oynama) kapsamalı")


@dataclass(frozen=True)
class DepoCfg:
    """Soğuk depo (v4, termal yük): dış sıcaklığa bağlı ısı kazancı, kompresörle soğutma, ısıl kütle.

    Isıl model (adım 1 saat, °C ve kWh_ısıl):
        T' = T + (UA * (T_ortam - T) - COP(T_dış) * P_el) / C,   T_ortam = max(T_dış, ortam_min_c)
    Depo bina içindedir: kışın ortam ``ortam_min_c``nin altına inmez (dış hava depoyu dondurmaz); kondenser
    dışarıdadır, verim (COP) dış sıcaklığa bağlıdır.
    UA iş saatlerinde (kapı açılıp kapanıyor) ``ua_is_kw_c``, diğer saatlerde ``ua_kw_c``. COP dış sıcaklıkla
    düşer: COP = clip(cop_ref - cop_egim * (T_dış - 10), cop_min, cop_max). Kompresör ``seviyeler`` x ``p_max_kw``
    çeker. Depo sıcaklığı [t_min, t_max] bandı dışına çıkarsa her °C-saat için ``ceza_tl_c_saat`` (ürün
    kalitesi riski; VARSAYIM) yazılır. Isıl kütle bir enerji deposudur: önceden soğutmak ucuz saate kaydırmaktır.
    Sıcaklık günler arası taşınır.
    """

    etkin: bool = False
    c_kwh_c: float = 60.0
    ua_kw_c: float = 0.7
    ua_is_kw_c: float = 1.6
    ortam_min_c: float = 10.0
    is_saati: tuple = (8, 18)            # hafta içi [başlangıç, bitiş) kapı trafiği
    p_max_kw: float = 25.0
    seviyeler: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    cop_ref: float = 4.0
    cop_egim: float = 0.07
    cop_min: float = 1.5
    cop_max: float = 4.5
    t_min: float = 1.0
    t_max: float = 5.0
    t_hedef: float = 3.0
    t_baslangic: float = 3.0
    ceza_tl_c_saat: float = 40.0

    def dogrula(self) -> None:
        """Isıl parametreleri, bandı ve seviye listesini denetler."""
        if not isinstance(self.etkin, bool):
            raise _hata("depo.etkin", self.etkin, "bool")
        for ad in ("c_kwh_c", "ua_kw_c", "ua_is_kw_c", "p_max_kw", "cop_ref", "cop_min", "cop_max"):
            _aralik(f"depo.{ad}", getattr(self, ad), 0.0, math.inf, alt_dahil=False)
        _aralik("depo.cop_egim", self.cop_egim, 0.0, math.inf)
        _aralik("depo.ceza_tl_c_saat", self.ceza_tl_c_saat, 0.0, math.inf)
        if not self.cop_min <= self.cop_max:
            raise _hata("depo.cop_min", self.cop_min, "cop_max değerinden büyük olmayan")
        if not self.t_min < self.t_hedef < self.t_max:
            raise _hata("depo.t_hedef", self.t_hedef, "t_min < t_hedef < t_max")
        a, b = self.is_saati
        if not (_tam_sayi_mi(a) and _tam_sayi_mi(b) and 0 <= a < b <= 24):
            raise _hata("depo.is_saati", self.is_saati, "0 <= başlangıç < bitiş <= 24 tam sayılar")
        s = self.seviyeler
        if (not isinstance(s, (tuple, list)) or len(s) < 2 or float(s[0]) != 0.0 or float(s[-1]) != 1.0
                or any(not x < y for x, y in zip(s, s[1:]))):
            raise _hata("depo.seviyeler", s, "0.0 ile başlayıp 1.0 ile biten, artan en az 2 sayı")


@dataclass(frozen=True)
class DPIzgara:
    """Dinamik programlama ızgarası; küçük tutulur (hafif makine için).

    Alanlar: SoC düzey sayısı, günlük tepe düzey sayısı, güç (eylem) düzey sayısı.
    """

    soc_seviye: int = 50
    tepe_seviye: int = 15
    eylem_seviye: int = 21

    def dogrula(self) -> None:
        """Her ızgara boyutunun en az 2 olan tam sayı olduğunu denetler.

        Dönüş: yok; ihlalde ``YapilandirmaHatasi`` fırlatır.
        """
        for ad in ("soc_seviye", "tepe_seviye", "eylem_seviye"):
            v = getattr(self, ad)
            if not _tam_sayi_mi(v) or v < 2:
                raise _hata(f"dp_izgara.{ad}", v, "2 veya üzeri tam sayı")


@dataclass(frozen=True)
class Yapilandirma:
    """Tüm yapılandırma bölümlerini tek çatı altında toplayan değişmez kap."""

    tarife: TarifeCfg = field(default_factory=TarifeCfg)
    batarya: BataryaCfg = field(default_factory=BataryaCfg)
    ortam: OrtamCfg = field(default_factory=OrtamCfg)
    ayriklastirma: AyriklastirmaCfg = field(default_factory=AyriklastirmaCfg)
    ogrenme: OgrenmeCfg = field(default_factory=OgrenmeCfg)
    temel_politika: TemelPolitikaCfg = field(default_factory=TemelPolitikaCfg)
    esnek_yuk: EsnekYukCfg = field(default_factory=EsnekYukCfg)
    dp_izgara: DPIzgara = field(default_factory=DPIzgara)
    dp_etkin: bool = True
    ev: EVCfg = field(default_factory=EVCfg)
    makine: MakineCfg = field(default_factory=MakineCfg)
    depo: DepoCfg = field(default_factory=DepoCfg)

    def dogrula(self) -> "Yapilandirma":
        """Tüm bölümleri sırayla doğrular.

        Dönüş: geçerliyse kendisi (zincirleme kullanım için); ihlalde ihlal edilen
        parametreyi belirten ``YapilandirmaHatasi`` fırlatır.
        """
        for ad in ("tarife", "batarya", "ortam", "ayriklastirma", "ogrenme",
                   "temel_politika", "esnek_yuk", "dp_izgara", "ev", "makine", "depo"):
            bolum = getattr(self, ad)
            if not hasattr(bolum, "dogrula"):
                raise _hata(ad, bolum, "geçerli yapılandırma bölümü")
            bolum.dogrula()
        if not isinstance(self.dp_etkin, bool):
            raise _hata("dp_etkin", self.dp_etkin, "bool")
        return self


def varsayilan_yapilandirma() -> Yapilandirma:
    """Doğrulanmış varsayılan yapılandırmayı üretir.

    Dönüş: ``Yapilandirma`` (hafif Q tablosu: 1440 durum x 5 eylem).
    """
    return Yapilandirma().dogrula()


def isyeri_yapilandirma(ev: dict | None = None, makine: dict | None = None,
                        **ortam_degisiklik) -> Yapilandirma:
    """v3 iş yeri dünyası: gerçekçi fiyat, SoC devri, EV istasyonu ve makineler açık.

    Fiyat: günlük çarpan σ=0,3, saatlik gürültü 0,08, sıçrama olasılığı 0,2 (v2 "gerçekçi dünya").
    Kalkan ve göreli ödül bayrakları DÜNYANIN değil politikanın parçasıdır; varsayılan kapalıdır
    ve ``tepe_kalkani=True`` gibi anahtar sözcüklerle açılır. ``ev`` / ``makine`` sözlükleri
    ilgili bölümün alanlarını değiştirir (örn. ``ev={"ceza_tl_kwh": 20.0}``).
    """
    from dataclasses import replace

    c = Yapilandirma()
    varsayilan = dict(fiyat_gun_std=0.3, fiyat_saat_std=0.08, fiyat_sicrama_olasiligi=0.2,
                      soc_devret=True)
    ortam = replace(c.ortam, **{**varsayilan, **ortam_degisiklik})
    return replace(
        c, ortam=ortam,
        ev=replace(c.ev, **{"etkin": True, **(ev or {})}),
        makine=replace(c.makine, **{"etkin": True, **(makine or {})}),
    ).dogrula()
