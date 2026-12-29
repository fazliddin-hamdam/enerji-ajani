"""Sentetik gün üretimi: GES, tüketim, gürültü ve fiyat tahmin hatası.

Her gün, temel tohumdan türetilen bağımsız bir üreteçle oluşturulur. Bu yüzden
``uret(i)`` aynı tohum için çağrı sırasından bağımsız olarak hep aynı günü verir
ve ``seri`` ile ``uret`` birbiriyle tutarlıdır (Gereksinim 5, 8.4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import OrtamCfg
from .esnek_yuk import Arac, Is, arac_uret, is_uret
from .tarife import Tarife

# Değerlendirme protokolü (PLAN §6, eğitimden ÖNCE sabitlenir): eğitim, doğrulama (kural/eşik
# ayarı) ve test akışları ayrı tohumlardır; SeedSequence ile birbirinden bağımsızdır.
AKIS_TOHUMLARI = {
    "egitim": 1000,
    "dogrulama": 2000,
    "test": (3000, 3001, 3002, 3003),
}


@dataclass(frozen=True)
class GunVerisi:
    """Bir günün 24 saatlik tüm dizileri.

    Alanlar:
        tuketim_kw: (24,) gürültülü tüketim, >= 0.
        ges_kw: (24,) gürültülü GES üretimi, >= 0.
        gercek_fiyat: (24,) maliyet hesabında kullanılan fiyat (TL/kWh).
        gozlenen_fiyat: (24,) ajanın gördüğü fiyat: gerçek + tahmin hatası, >= 0.
        bulutlu: Gün bulutlu mu.
        hafta_sonu: Gün hafta sonu mu.
        gun_indeksi: Serideki mutlak gün numarası.
        ay_gunu: Ay içindeki gün, 0 .. ay_uzunlugu-1.
        araclar: (v3) Günün EV varışları (``Arac``); EV kapalıysa boş.
        isler: (v3) Makine başına günün işi (``Is`` ya da ``None``); makine kapalıysa boş.
    """

    tuketim_kw: np.ndarray
    ges_kw: np.ndarray
    gercek_fiyat: np.ndarray
    gozlenen_fiyat: np.ndarray
    bulutlu: bool
    hafta_sonu: bool
    gun_indeksi: int
    ay_gunu: int
    araclar: tuple = ()
    isler: tuple = ()
    gunoncesi_fiyat: object = None     # (v3) (24,) gürültülü gün-öncesi fiyat tahmini
    gunoncesi_varis: object = None     # (v3) (24,) gürültülü saatlik araç varışı adedi tahmini
    dis_sicaklik: object = None        # (v4) (24,) dış hava sıcaklığı (°C); soğuk depo için
    ay_anahtari: object = None         # (v4) gerçek takvimde (yıl, ay); aylık tepe gruplaması için
    tuketim_tahmini: object = None     # (v4) (24,) MPC için bina yükü tahmini (aynı türden önceki gün)
    tarih: object = None               # (v4) gerçek takvim günü (datetime.date)


def bagimsiz_akislar(tohum: int, adet: int) -> list[np.random.Generator]:
    """Tek bir tohumdan ``adet`` kadar birbirinden bağımsız üreteç türetir.

    Örn. ortam verisi, ajan keşfi ve değerlendirme günleri için ayrı akışlar:
    ``veri_rng, kesif_rng, degerlendirme_rng = bagimsiz_akislar(tohum, 3)``.
    Ajanın keşfi değişse bile günler değişmez (Tasarım Kararı 2).
    """
    cocuklar = np.random.SeedSequence(tohum).spawn(adet)
    return [np.random.default_rng(c) for c in cocuklar]


class GunUretici:
    """Sentetik gün verisi üreticisi."""

    def __init__(self, ortam_cfg: OrtamCfg, tarife: Tarife, rng: np.random.Generator,
                 ev_cfg=None, makine_cfg=None):
        """Yapılandırmayı doğrular ve ``rng``'den tek seferlik temel entropi çeker.

        Parametreler: ortam_cfg (``OrtamCfg``), tarife (``Tarife``), rng (temel
        üreteç). Günler bu entropiden ve gün indeksinden türetilir; böylece
        üretim sırası sonucu etkilemez. ``ev_cfg`` / ``makine_cfg`` (v3) verilir ve ``etkin``
        ise günlere EV varışları / makine işleri eklenir; bunlar ayrı rastgele akışlardan
        geldiği için tüketim, GES ve fiyat dizileri aynı tohumla birebir aynı kalır.
        """
        ortam_cfg.dogrula()
        self._ev_cfg = ev_cfg if ev_cfg is not None and ev_cfg.etkin else None
        self._makine_cfg = makine_cfg if makine_cfg is not None and makine_cfg.etkin else None
        if ev_cfg is not None:
            ev_cfg.dogrula()
        if makine_cfg is not None:
            makine_cfg.dogrula()
        self._cfg = ortam_cfg
        self._tarife = tarife
        self._entropi = int(rng.integers(0, 2**63 - 1))
        self._fiyat = np.array([tarife.alis_fiyati(s) for s in range(24)], dtype=float)
        self._ges = np.asarray(ortam_cfg.ges_gunesli, dtype=float)
        self._hafta_ici = np.asarray(ortam_cfg.tuketim_hafta_ici, dtype=float)
        self._hafta_sonu = np.asarray(ortam_cfg.tuketim_hafta_sonu, dtype=float)

    def _gun_rng(self, gun_indeksi: int) -> np.random.Generator:
        """Verilen gün için temel entropi + gün indeksinden bağımsız üreteç türetir."""
        ss = np.random.SeedSequence(self._entropi, spawn_key=(int(gun_indeksi),))
        return np.random.default_rng(ss)

    @staticmethod
    def _gurultu(rng: np.random.Generator, nominal: np.ndarray, oran: float) -> np.ndarray:
        """nominal + N(0, oran*nominal) üretir ve 0'ın altını keser."""
        return np.maximum(0.0, nominal + rng.normal(0.0, oran * nominal))

    def _gercek_fiyat(self, gun_indeksi: int) -> np.ndarray:
        """Günün gerçek fiyat dizisi (24,).

        v1 (eski dünya): her gün aynı tarife. v2: tarife, günlük çarpan (ucuz/pahalı gün),
        saatlik oynama ve ara sıra ani pahalılaşma ile bozulur; böylece "ucuzsa doldur,
        pahalıysa kullan" için sabit eşik artık her gün doğru olmaz. Rastgelelik ayrı bir
        akıştan gelir; v1 günleri (tüketim, GES, bulut) bu yüzden hiç değişmez.
        """
        c = self._cfg
        taban = self._fiyat.copy()
        if c.fiyat_gun_std == 0.0 and c.fiyat_saat_std == 0.0 and c.fiyat_sicrama_olasiligi == 0.0:
            return taban
        ss = np.random.SeedSequence(self._entropi, spawn_key=(int(gun_indeksi), 7))
        r = np.random.default_rng(ss)
        carpan = np.exp(r.normal(0.0, c.fiyat_gun_std) - 0.5 * c.fiyat_gun_std ** 2)
        f = taban * carpan * np.exp(r.normal(0.0, c.fiyat_saat_std, 24))
        if r.random() < c.fiyat_sicrama_olasiligi:
            bas = int(r.integers(6, 22))
            sure = int(r.integers(2, 4))
            f[bas:bas + sure] *= c.fiyat_sicrama_carpani
        return np.clip(f, c.fiyat_alt_sinir, c.fiyat_ust_sinir)

    def uret(self, gun_indeksi: int) -> GunVerisi:
        """Bir gün üretir.

        Adımlar: hafta günü (5-6 hafta sonu) -> bulutluluk -> GES nominal ->
        tüketim nominal -> gürültü -> gerçek fiyat -> gözlenen fiyat
        (gerçek + N(0, std), >= 0). Hata yalnızca gözlenen fiyata girer.
        """
        if isinstance(gun_indeksi, bool) or int(gun_indeksi) != gun_indeksi or gun_indeksi < 0:
            raise ValueError(f"gun_indeksi negatif olmayan tam sayı olmalı, gelen: {gun_indeksi!r}")
        gun_indeksi = int(gun_indeksi)
        c = self._cfg
        rng = self._gun_rng(gun_indeksi)

        hafta_gunu = (c.baslangic_hafta_gunu + gun_indeksi) % 7
        hafta_sonu = hafta_gunu in (5, 6)
        bulutlu = bool(rng.random() < c.bulutlu_olasiligi)

        ges_nominal = self._ges * (c.bulutlu_azalma_orani if bulutlu else 1.0)
        tuk_nominal = self._hafta_sonu if hafta_sonu else self._hafta_ici

        ges = self._gurultu(rng, ges_nominal, c.gurultu_orani)
        tuketim = self._gurultu(rng, tuk_nominal, c.gurultu_orani)

        gercek = self._gercek_fiyat(gun_indeksi)
        gozlenen = np.maximum(0.0, gercek + rng.normal(0.0, c.fiyat_tahmin_hatasi_std, 24))

        # v3: EV ve makine verisi, v1/v2 akışına dokunmayan ayrı akışlardan (spawn_key son elemanı).
        araclar: tuple = ()
        isler: tuple = ()
        if self._ev_cfg is not None:
            r_ev = np.random.default_rng(np.random.SeedSequence(self._entropi, spawn_key=(gun_indeksi, 11)))
            araclar = arac_uret(r_ev, self._ev_cfg, hafta_sonu)
        if self._makine_cfg is not None:
            r_mk = np.random.default_rng(np.random.SeedSequence(self._entropi, spawn_key=(gun_indeksi, 13)))
            isler = is_uret(r_mk, self._makine_cfg, hafta_sonu)

        # v3 bilgi kademeleri: ayrı akış (gun, 17); mevcut günlerin hiçbir dizisini etkilemez.
        r_t = np.random.default_rng(np.random.SeedSequence(self._entropi, spawn_key=(gun_indeksi, 17)))
        gunoncesi_fiyat = np.maximum(0.1, gercek * np.exp(r_t.normal(0.0, c.gunoncesi_fiyat_std, 24)))
        sayim = np.zeros(24)
        for a in araclar:
            sayim[a.varis_saat] += 1.0
        gunoncesi_varis = np.maximum(0.0, sayim + r_t.normal(0.0, c.varis_tahmin_std, 24))

        return GunVerisi(
            tuketim_kw=tuketim,
            ges_kw=ges,
            gercek_fiyat=gercek,
            gozlenen_fiyat=gozlenen,
            bulutlu=bulutlu,
            hafta_sonu=hafta_sonu,
            gun_indeksi=gun_indeksi,
            ay_gunu=gun_indeksi % c.ay_uzunlugu_gun,
            araclar=araclar,
            isler=isler,
            gunoncesi_fiyat=gunoncesi_fiyat,
            gunoncesi_varis=gunoncesi_varis,
        )

    def seri(self, ilk_gun: int, adet: int) -> list[GunVerisi]:
        """``ilk_gun`` ile başlayan ardışık ``adet`` günü üretir (``uret`` ile tutarlı)."""
        return [self.uret(ilk_gun + i) for i in range(adet)]


def isyeri_uretici(cfg, tohum: int) -> GunUretici:
    """``cfg`` (``Yapilandirma``) için EV ve makine verisi dahil bir ``GunUretici`` kurar.

    ``tohum`` bir akış tohumudur (bkz. ``AKIS_TOHUMLARI``); aynı tohum aynı günleri verir.
    """
    cfg.dogrula()
    return GunUretici(cfg.ortam, Tarife(cfg.tarife), bagimsiz_akislar(tohum, 3)[0],
                      ev_cfg=cfg.ev, makine_cfg=cfg.makine)


def isyeri_gunleri(cfg, tohum: int, adet: int, ilk_gun: int = 0) -> list[GunVerisi]:
    """``isyeri_uretici`` ile ``ilk_gun`` .. ``ilk_gun+adet-1`` günlerini üretir."""
    return isyeri_uretici(cfg, tohum).seri(ilk_gun, adet)
