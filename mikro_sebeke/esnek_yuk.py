"""Esnek yükler: EV şarj istasyonu ve ertelenebilir makineler (v3).

Bu modül ortamdan bağımsız, saf veri ve hesap içerir:

* ``Arac`` / ``Is``: bir günün dış (eylemden bağımsız) EV varışları ve makine işleri.
* ``arac_uret`` / ``is_uret``: bu verilerin rastgele üretimi (``veri_uretici`` çağırır).
* ``kontrolsuz_ev_profili`` / ``kontrolsuz_makine_profili``: hiçbir şey yönetilmeseydi
  şebekeden çekilecek güç. Yalnızca günün verisine bağlıdır, eylemden bağımsızdır; bu yüzden
  göreli ödülde sabit referans olarak çıkarılabilir (politikayı değiştirmez).
* ``ev_zorunlu_seviye``: teslim kalkanı için "bu saatte en az hangi seviye şart?" hesabı.

Birimler: adım 1 saat, 1 kW = 1 kWh/adım.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import EVCfg, MakineCfg

_TOL = 1e-9


@dataclass(frozen=True)
class Arac:
    """Bir EV'nin şarj oturumu.

    Alanlar:
        varis_saat: Geldiği saat (0..23). Bu saatin içinde şarj edilebilir.
        ayrilis_saat: Ayrıldığı saat (varis+1 .. 24). Son şarj saati ayrilis_saat-1'dir.
        varis_soc, hedef_soc: Araç bataryası doluluk oranları.
        enerji_kwh: Araca girmesi gereken enerji (hedef - varış) * kapasite.
        nokta: Atandığı şarj noktası; -1 = boş nokta yoktu, araç reddedildi (hizmet dışı).
    """

    varis_saat: int
    ayrilis_saat: int
    varis_soc: float
    hedef_soc: float
    enerji_kwh: float
    nokta: int


@dataclass(frozen=True)
class Is:
    """Bir makinenin günlük iş yığını: ``saat`` saat çalışma, [hazir_saat, teslim_saat) penceresi."""

    saat: int
    hazir_saat: int
    teslim_saat: int


def arac_uret(rng: np.random.Generator, cfg: EVCfg, hafta_sonu: bool) -> tuple[Arac, ...]:
    """Bir günün araç varışlarını üretir ve şarj noktalarına atar.

    Varışlar saatlik Poisson'dur (hafta sonu ``hafta_sonu_carpan`` ile seyrelir). Her araç için
    kalış süresi, tam güçle şarj süresi + 1 saatten kısa olamaz; gün sonuna (24) sığmıyorsa
    hedef, ulaşılabilir enerjiye indirilir. Böylece her araç için hedef fiziksel olarak
    ulaşılabilir: eksik enerji yalnızca kötü yönetimden doğar, şanssızlıktan değil.
    Boş nokta kalmadıysa araç reddedilir (``nokta=-1``). Atama eylemden bağımsızdır, çünkü kalış
    süresi şarj hızına bağlı değildir. Rastgele sayı tüketimi reddedilen araçta da aynıdır.
    """
    lam = np.asarray(cfg.varis_ortalama_hafta_ici, dtype=float)
    if hafta_sonu:
        lam = lam * cfg.hafta_sonu_carpan
    adetler = rng.poisson(lam)
    guc_giris = cfg.nokta_guc_kw * cfg.sarj_verimi          # saatte araca giren azami enerji
    serbest = [0] * cfg.nokta_sayisi                        # nokta -> boşalacağı saat
    kmin, kmax = cfg.kalis_saat_aralik
    araclar: list[Arac] = []
    for saat in range(24):
        for _ in range(int(adetler[saat])):
            v_soc = float(rng.uniform(*cfg.varis_soc_aralik))
            h_soc = float(rng.uniform(*cfg.hedef_soc_aralik))
            kalis = int(rng.integers(kmin, kmax + 1))
            enerji = (h_soc - v_soc) * cfg.arac_kapasite_kwh
            tam_guc_saat = math.ceil(enerji / guc_giris - _TOL)
            kalis = max(kalis, tam_guc_saat + 1)
            ayrilis = min(saat + kalis, 24)
            enerji = min(enerji, (ayrilis - saat) * guc_giris)
            h_soc = v_soc + enerji / cfg.arac_kapasite_kwh
            nokta = -1
            for i, s in enumerate(serbest):
                if s <= saat:
                    nokta = i
                    serbest[i] = ayrilis
                    break
            araclar.append(Arac(saat, ayrilis, v_soc, h_soc, enerji, nokta))
    return tuple(araclar)


def is_uret(rng: np.random.Generator, cfg: MakineCfg, hafta_sonu: bool) -> tuple[Is | None, ...]:
    """Bir günün makine işlerini üretir (makine başına bir ``Is`` ya da ``None``).

    Hafta içi iş süresi ``is_saat ± oynama``; hafta sonu ``hafta_sonu_is_olasiligi`` ile iş gelir
    ve süre ``hafta_sonu_is_carpani`` ile kısalır. Süre en az 1 saattir. Pencere (config
    doğrulaması) en uzun işi kapsar. Rastgele sayı tüketimi iş olsa da olmasa da aynıdır.
    """
    isler: list[Is | None] = []
    for spec in cfg.makineler:
        u = float(rng.random())
        j = int(rng.integers(-cfg.is_saat_oynama, cfg.is_saat_oynama + 1))
        if hafta_sonu:
            if u >= cfg.hafta_sonu_is_olasiligi:
                isler.append(None)
                continue
            saat = max(1, int(round(spec.is_saat * cfg.hafta_sonu_is_carpani)))
        else:
            saat = max(1, spec.is_saat + j)
        isler.append(Is(saat, spec.hazir_saat, spec.teslim_saat))
    return tuple(isler)


def kontrolsuz_ev_profili(araclar, cfg: EVCfg) -> np.ndarray:
    """Araçlar gelir gelmez tam güçle, hedefe kadar şarj edilseydi saatlik şebeke çekişi (24,) kW."""
    profil = np.zeros(24)
    for a in araclar:
        if a.nokta < 0:
            continue
        kalan = a.enerji_kwh
        for t in range(a.varis_saat, a.ayrilis_saat):
            cek = min(cfg.nokta_guc_kw, kalan / cfg.sarj_verimi)
            if cek <= _TOL:
                break
            profil[t] += cek
            kalan -= cek * cfg.sarj_verimi
    return profil


def kontrolsuz_makine_profili(isler, cfg: MakineCfg) -> np.ndarray:
    """Her iş hazır olur olmaz kesintisiz çalışsaydı makinelerin toplam çekişi (24,) kW.

    Çalışmayan saatlerde her makine ``bekleme_kw`` çeker.
    """
    profil = np.zeros(24)
    for spec, is_ in zip(cfg.makineler, isler):
        profil += cfg.bekleme_kw
        if is_ is None:
            continue
        bitis = min(is_.hazir_saat + is_.saat, 24)
        profil[is_.hazir_saat:bitis] += spec.guc_kw - cfg.bekleme_kw
    return profil


def ev_zorunlu_seviye(kalan_kwh: float, kalan_saat: int, cfg: EVCfg) -> int:
    """Bu saatte hedefe yetişmek için ŞART olan en düşük seviye indeksi.

    ``kalan_saat`` bu saat dahil ayrılışa kalan saattir (>= 1). Sonraki saatler tam güçle
    çalışsa bile yetmeyecek enerji bu saatte verilmek zorundadır. Gerekli güç tam güçten
    büyükse (zaten geç kalınmış) tam güç döner.
    """
    gerek_kwh = kalan_kwh - (kalan_saat - 1) * cfg.nokta_guc_kw * cfg.sarj_verimi
    if gerek_kwh <= _TOL:
        return 0
    for i, oran in enumerate(cfg.seviyeler):
        if oran * cfg.nokta_guc_kw * cfg.sarj_verimi >= gerek_kwh - _TOL:
            return i
    return len(cfg.seviyeler) - 1
