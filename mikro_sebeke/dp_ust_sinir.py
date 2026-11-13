"""DP üst sınır: mükemmel öngörülü, geriye doğru dinamik programlama ile günlük maliyet alt sınırı.

Bu modül, bir günün fiyat, tüketim ve GES değerlerini önceden bilen bir yöneticinin
ulaşabileceği en düşük günlük maliyeti (``DP_Ust_Sinir``) hesaplar. Ajanlar ve temel
politikalar bu değerden daha iyi olamaz; bu yüzden ``dp <= politika + tol`` denetimi
(Gereksinim 8.5) hesaplamanın doğruluğu için bir sağlama görevi görür.

Tasarım (Karar 4, "iyimser yuvarlama"):

* Durum: ``(saat, SoC ızgarası, günlük tepe ızgarası)``. Eylem: ajanın 5 seviyesini
  KESİNLİKLE içeren daha ince bir güç ızgarası. Eylem etkisi ``Batarya.uygula()`` ile
  hesaplanır; simülatörle aynı fizik kodu kullanılır.
* Tepe için yuvarlama YUKARI yapılır. Bu geçerli bir alt sınırdır: aynı eylem dizisi için
  maliyet, başlangıç tepesi büyüdükçe azalmaz-artmaz (``max(0, çekiş - tepe)`` tepede
  azalan). Yani tepeyi yukarı yuvarlamak maliyeti ancak düşürebilir (iyimser).
* SoC için, iki ızgara noktası arasına düşen sonraki SoC'de değer-gelecek en DÜŞÜK olan
  komşu seçilir (iyimser). Günün başlangıç SoC'si ızgaraya ayrıca eklenir, böylece ilk
  durum tam (yuvarlamasız) değerlendirilir.
* Günün başlangıç tepesi ızgaranın ilk noktasıdır (tam).

Başlangıç tepesi ve karşılaştırma (Gereksinim 8.5):
Aynı eylem dizisi için günlük maliyet başlangıç tepesinde azalmayandır (artan tepe =>
daha az demant artışı). Dolayısıyla ``DP(P_dp) <= politika(P_pol)`` ancak ``P_dp >= P_pol``
ise garantilidir. ``baslangic_tepeleri_birlestir`` bu yüzden her gün için tüm
politikaların başlangıç tepelerinin ENBÜYÜĞÜNÜ verir; bununla hesaplanan DP, tüm
politikaların maliyetlerine karşı geçerli bir alt sınırdır (biraz gevşek olabilir).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import DPIzgara, UstSinirIhlali
from .simulator import EYLEM_SEVIYELERI

DP_HESAPLANMADI = "DP hesaplanmadı"

# Izgara karşılaştırmalarında kayan nokta gürültüsü toleransı.
_TOL = 1e-12


def _eylem_izgarasi(p_max_kw: float, eylem_seviye: int) -> np.ndarray:
    """Ajanın 5 seviyesini (±1, ±0.5, 0 × P_max) kesin olarak içeren güç ızgarası (kW).

    ``linspace(-P_max, P_max, eylem_seviye)`` alınır; 5 ajan seviyesi ızgarada yoksa
    (ör. çift sayıda seviye) ızgaraya eklenir, varsa tam değerine ayarlanır.
    Dönüş: artan sıralı 1B dizi (+ deşarj, - şarj).
    """
    izgara = np.linspace(-p_max_kw, p_max_kw, int(eylem_seviye))
    for seviye in EYLEM_SEVIYELERI:
        hedef = seviye * p_max_kw
        i = int(np.argmin(np.abs(izgara - hedef)))
        if abs(izgara[i] - hedef) <= 1e-9 * max(p_max_kw, 1.0):
            izgara[i] = hedef
        else:
            izgara = np.append(izgara, hedef)
    return np.unique(izgara)


def dp_gunluk_maliyet(
    gun,
    baslangic_tepe_kw: float,
    batarya,
    tarife,
    izgara: DPIzgara,
    soc_baslangic: float | None = None,
    en_iyi_baslangic: bool = False,
) -> float:
    """Bir günün mükemmel öngörülü (DP) alt sınır maliyetini hesaplar (TL).

    ``en_iyi_baslangic=True`` (v2): başlangıç SoC'si de en iyi seçilir; batarya günden güne
    devam ettiğinde (ya da ``gun`` aslında tüm bir ayı birleştiriyorsa) bu, her başlangıç
    doluluğu için geçerli bir alt sınır verir.

    Parametreler:
        gun: ``GunVerisi`` (tuketim_kw, ges_kw, gercek_fiyat; 24'er değer).
        baslangic_tepe_kw: Günün başındaki aylık tepe (simülatördeki ``aylik_tepe_kw``).
        batarya: ``Batarya``; fizik ``uygula()`` ile hesaplanır.
        tarife: ``Tarife``; satış fiyatı ve birim demant fiyatı buradan alınır.
        izgara: ``DPIzgara`` (SoC, tepe ve eylem düzey sayıları).
        soc_baslangic: Günün başlangıç SoC'si; ``None`` ise ``batarya.cfg.soc_baslangic``.

    Dönüş: günlük toplam maliyet = fatura + artımlı demant + yıpranma (TL), yani
    simülatörün bir bölümdeki ``bolum_ozeti()["toplam"]`` değeriyle aynı tanım.
    """
    bc = batarya.cfg
    p_max = float(bc.p_max_kw)
    soc0 = float(bc.soc_baslangic if soc_baslangic is None else soc_baslangic)
    birim_demant = float(tarife.ay_sonu_demant_bedeli(1.0))  # TL/kW
    satis_fiyati = float(tarife.satis_fiyati())

    tuk = np.asarray(gun.tuketim_kw, dtype=float)
    ges = np.asarray(gun.ges_kw, dtype=float)
    fiyat = np.asarray(gun.gercek_fiyat, dtype=float)
    saat_sayisi = len(tuk)

    # --- Izgaralar ---
    soc_g = np.unique(np.append(
        np.linspace(bc.soc_min, bc.soc_max, int(izgara.soc_seviye)), soc0))
    n_soc = len(soc_g)
    eylemler = _eylem_izgarasi(p_max, izgara.eylem_seviye)
    n_eylem = len(eylemler)

    tepe0 = float(baslangic_tepe_kw)
    # En yüksek olası çekiş: tüketim + tam şarj (GES çekişi yalnızca azaltır).
    tepe_ust = max(float(np.max(tuk)) + p_max, tepe0 + 1.0)
    tepe_g = np.linspace(tepe0, tepe_ust, int(izgara.tepe_seviye))
    n_tepe = len(tepe_g)
    adim_tepe = (tepe_ust - tepe0) / (n_tepe - 1)

    # --- Batarya geçişleri (saatten bağımsız): Batarya.uygula ile ---
    yeni_soc = np.empty((n_soc, n_eylem))
    sarj = np.empty((n_soc, n_eylem))
    desarj = np.empty((n_soc, n_eylem))
    yip = np.empty((n_soc, n_eylem))
    for i, s in enumerate(soc_g):
        for a, kw in enumerate(eylemler):
            r = batarya.uygula(float(s), float(kw))
            yeni_soc[i, a] = r.yeni_soc
            sarj[i, a] = r.sarj_bus_kw
            desarj[i, a] = r.desarj_bus_kw
            yip[i, a] = r.yipranma_tl

    # --- İyimser SoC yuvarlaması için komşu indeksleri (saatten bağımsız) ---
    alt = np.clip(np.searchsorted(soc_g, yeni_soc, side="right") - 1, 0, n_soc - 2)
    ust = alt + 1
    tam_alt = np.abs(yeni_soc - soc_g[alt]) <= _TOL   # tam ızgara noktasında
    tam_ust = np.abs(yeni_soc - soc_g[ust]) <= _TOL
    alt3 = alt[:, :, None]
    ust3 = ust[:, :, None]

    tepe3 = tepe_g[None, None, :]
    V = np.zeros((n_soc, n_tepe))  # V_24 = 0 (terminal)

    for t in range(saat_sayisi - 1, -1, -1):
        net = tuk[t] + sarj - ges[t] - desarj
        cekis = np.maximum(net, 0.0)
        satis = np.maximum(-net, 0.0)
        taban = cekis * fiyat[t] - satis * satis_fiyati + yip          # (S, A)

        cekis3 = cekis[:, :, None]
        # Izgara tepesi gerçek tepeden >= olduğu için artış gerçekten <= (iyimser).
        demant = np.maximum(cekis3 - tepe3, 0.0) * birim_demant         # (S, A, P)
        yeni_tepe = np.maximum(cekis3, tepe3)
        k = np.ceil((yeni_tepe - tepe0) / adim_tepe - 1e-9).astype(int)
        k = np.clip(k, 0, n_tepe - 1)                                   # YUKARI yuvarla

        v_alt = V[alt3, k]
        v_ust = V[ust3, k]
        v_sonraki = np.where(tam_alt[:, :, None], v_alt,
                             np.where(tam_ust[:, :, None], v_ust,
                                      np.minimum(v_alt, v_ust)))        # iyimser SoC
        Q = taban[:, :, None] + demant + v_sonraki
        V = Q.min(axis=1)

    if en_iyi_baslangic:
        return float(V[:, 0].min())
    i0 = int(np.argmin(np.abs(soc_g - soc0)))  # soc0 ızgarada tam olarak vardır
    return float(V[i0, 0])


def baslangic_tepeleri_birlestir(politika_tepeleri: dict) -> list:
    """Her gün için tüm politikaların başlangıç tepelerinin enbüyüğünü döndürür.

    Gerekçe: maliyet başlangıç tepesinde azalmayandır (modül açıklamasına bakın).
    ``DP(P_dp) <= politika(P_pol)`` için ``P_dp >= P_pol`` yeterlidir.

    Parametre: ``{politika_adi: [gün başına başlangıç tepesi]}``.
    Dönüş: gün başına bir tepe değeri (kW) listesi.
    """
    listeler = list(politika_tepeleri.values())
    if not listeler:
        raise ValueError("en az bir politikanın başlangıç tepeleri gerekli")
    n = len(listeler[0])
    if any(len(x) != n for x in listeler):
        raise ValueError("politikaların gün sayıları eşit olmalı")
    return [max(float(x[g]) for x in listeler) for g in range(n)]


def dp_ay_maliyetleri(
    gunler: list,
    tepe_baslangiclari: list,
    batarya,
    tarife,
    izgara: DPIzgara,
    soc_baslangic: float | None = None,
) -> list:
    """Her gün için ``dp_gunluk_maliyet`` hesaplar; gün başına bir değerlik liste döndürür.

    ``tepe_baslangiclari[g]``: g. günün DP için başlangıç tepesi (kW). Uzunluklar eşit
    olmalıdır, aksi halde ``ValueError``. Günler bağımsız çözülür (tepe taşıma
    ``baslangic_tepeleri_birlestir`` ile politikalardan alınır).
    """
    if len(gunler) != len(tepe_baslangiclari):
        raise ValueError("gunler ve tepe_baslangiclari uzunlukları eşit olmalı")
    return [
        dp_gunluk_maliyet(g, p, batarya, tarife, izgara, soc_baslangic)
        for g, p in zip(gunler, tepe_baslangiclari)
    ]


def dp_hesapla_veya_atla(dp_etkin: bool, *args, **kwargs):
    """DP açıksa ``dp_ay_maliyetleri(*args, **kwargs)`` sonucunu, kapalıysa atlamayı döndürür.

    Dönüş: ``(dp_maliyetleri | None, not)``. DP kapalıysa ``(None, "DP hesaplanmadı")``
    döner ve hiçbir hesaplama yapılmaz (Gereksinim 8.7); açıksa not boş metindir.
    """
    if not dp_etkin:
        return None, DP_HESAPLANMADI
    return dp_ay_maliyetleri(*args, **kwargs), ""


@dataclass(frozen=True)
class DogrulamaSonucu:
    """Üst sınır doğrulamasının sonucu.

    Alanlar: ``atlandi`` (DP kapalı), ``not_`` (örn. "DP hesaplanmadı"),
    ``kontrol_sayisi`` (yapılan gün × politika karşılaştırması).
    """

    atlandi: bool
    not_: str
    kontrol_sayisi: int


def dogrula_ust_sinir(dp_maliyetleri, politika_maliyetleri: dict, tol: float = 1e-6):
    """Her gün ve politika için ``dp <= politika + tol`` olduğunu denetler (Gereksinim 8.5).

    Parametreler:
        dp_maliyetleri: Gün başına DP maliyeti; ``None`` ise doğrulama atlanır (8.7).
        politika_maliyetleri: ``{politika_adi: [gün başına maliyet]}``.
        tol: Tolerans (TL), varsayılan 1e-6.

    Dönüş: ``DogrulamaSonucu``. Başarıda ``atlandi=False``.
    İhlalde ``UstSinirIhlali`` fırlatılır (Gereksinim 8.8). Mesaj politika adını ve
    gün indeksini içerir. Hesaplanan maliyetler silinmez: istisna nesnesi
    ``.politika``, ``.gun``, ``.dp_maliyetleri`` ve ``.politika_maliyetleri``
    alanlarını taşır; çağıran kendi sözlüklerini de olduğu gibi korur (girdiler
    değiştirilmez).
    """
    if dp_maliyetleri is None:
        return DogrulamaSonucu(atlandi=True, not_=DP_HESAPLANMADI, kontrol_sayisi=0)

    n = len(dp_maliyetleri)
    kontrol = 0
    for ad, maliyetler in politika_maliyetleri.items():
        if len(maliyetler) != n:
            raise ValueError(
                f"'{ad}' politikasının gün sayısı ({len(maliyetler)}) DP gün sayısından ({n}) farklı")
        for gun in range(n):
            kontrol += 1
            dp = float(dp_maliyetleri[gun])
            pol = float(maliyetler[gun])
            if not (math.isfinite(dp) and math.isfinite(pol)) or dp > pol + tol:
                hata = UstSinirIhlali(
                    f"DP üst sınırı ihlali: politika='{ad}', gün={gun}, "
                    f"dp={dp:.6f} TL > politika={pol:.6f} TL + tol={tol}")
                hata.politika = ad
                hata.gun = gun
                hata.dp_maliyetleri = dp_maliyetleri
                hata.politika_maliyetleri = politika_maliyetleri
                raise hata
    return DogrulamaSonucu(atlandi=False, not_="", kontrol_sayisi=kontrol)
