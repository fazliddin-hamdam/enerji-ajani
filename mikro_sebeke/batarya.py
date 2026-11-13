"""Batarya modeli: SoC sınırları, verim kayıpları, güç kısıtı ve yıpranma maliyeti.

``Batarya`` durumsuzdur (stateless): SoC'yi simülatör tutar, bu sınıf yalnızca
"şu SoC'de şu gücü istersem ne olur?" sorusunu cevaplar. Böylece ``uygula()``
yan etkisizdir ve başarısız bir adımda durum kendiliğinden korunur.

Adım süresi 1 saattir, bu yüzden kW değeri sayısal olarak kWh'a eşittir.
İşaret kuralı: deşarj pozitif (+), şarj negatif (-).
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import BataryaCfg

# Kısıtlama karşılaştırmasında kayan nokta gürültüsünü yok saymak için tolerans (kW).
_KISIT_TOLERANSI = 1e-9


@dataclass(frozen=True)
class BataryaSonucu:
    """Bir saatlik batarya işleminin sonucu.

    Alanlar:
        yeni_soc: Adım sonundaki SoC, her zaman [SoC_min, SoC_max] içinde.
        sarj_bus_kw: Baradan (şebeke/GES tarafından) çekilen güç, >= 0.
        desarj_bus_kw: Fabrikaya verilen güç, >= 0.
        depo_degisimi_kwh: Depolanan enerjideki net değişim (şarjda +, deşarjda -).
        desarj_derinligi: Depodan çıkan enerjinin kullanılabilir kapasiteye oranı, [0, 1].
        yipranma_tl: Bu adımın yıpranma maliyeti (yalnızca deşarjda > 0).
        kisitlandi: Uygulanan güç istenenden farklıysa True.
        istenen_kw: İşaretli istenen güç (+ deşarj, - şarj).
        uygulanan_kw: İşaretli gerçekten uygulanan güç.
    """

    yeni_soc: float
    sarj_bus_kw: float
    desarj_bus_kw: float
    depo_degisimi_kwh: float
    desarj_derinligi: float
    yipranma_tl: float
    kisitlandi: bool
    istenen_kw: float
    uygulanan_kw: float


class Batarya:
    """Verimli, güç ve SoC sınırlı, derinliğe bağlı yıpranmalı batarya modeli."""

    def __init__(self, cfg: BataryaCfg):
        """Parametreleri doğrular ve saklar.

        Parametre: cfg: ``BataryaCfg``. Geçersizse ``YapilandirmaHatasi`` fırlatılır
        ve hiçbir nesne üretilmez (doğrulama, alan atamalarından önce yapılır).
        """
        cfg.dogrula()
        self._cfg = cfg
        # Kullanılabilir (SoC_min ile SoC_max arası) enerji, kWh.
        self._kullanilabilir_kwh = cfg.kapasite_kwh * (cfg.soc_max - cfg.soc_min)

    @property
    def cfg(self) -> BataryaCfg:
        """Kullanılan batarya yapılandırması."""
        return self._cfg

    def yipranma_maliyeti(self, derinlik: float) -> float:
        """Deşarj derinliğine göre yıpranma maliyetini (TL) döndürür.

        Formül: ``k * C * (SoC_max - SoC_min) * derinlik ** üs``, üs > 1.
        Derinlik 0 iken maliyet 0'dır; derinlik arttıkça kesin artar ve
        doğrusal değildir (iki katı derinlik, iki katından fazla maliyet).
        Derinlik [0, 1] aralığına kırpılır.
        """
        d = min(max(float(derinlik), 0.0), 1.0)
        return (
            self._cfg.yipranma_katsayisi_tl
            * self._kullanilabilir_kwh
            * d ** self._cfg.yipranma_ussu
        )

    def uygula(self, soc: float, istenen_kw: float) -> BataryaSonucu:
        """Verilen SoC'de istenen gücü (1 saat) kısıtları gözeterek uygular.

        Parametreler:
            soc: Mevcut SoC (kesir). Kayan nokta kayması için sınırlara kırpılır.
            istenen_kw: + deşarj, - şarj.
        Dönüş: ``BataryaSonucu``. Girdi nesneleri değiştirilmez.
        """
        c = self._cfg
        kap = c.kapasite_kwh
        # Kayan nokta kayması olsa bile SoC geçerli aralıkta kabul edilir.
        soc = min(max(float(soc), c.soc_min), c.soc_max)
        istenen = float(istenen_kw)

        sarj_bus = 0.0
        desarj_bus = 0.0
        depo_degisimi = 0.0  # kWh, + depoya giren
        cikan_depo = 0.0     # kWh, depodan çıkan (derinlik için)

        if istenen < 0.0:
            # --- ŞARJ: güç sınırı ve "depo dolu" sınırının en sıkısı geçerli ---
            sinir_bos_alan = (c.soc_max - soc) * kap / c.verim_sarj
            p = min(-istenen, c.p_max_kw, sinir_bos_alan)
            p = max(p, 0.0)
            sarj_bus = p                       # baradan çekilen
            depo_degisimi = p * c.verim_sarj   # depoya giren (kayıplı)
            uygulanan = 0.0 - p                # "0.0 -" : -0.0 oluşmasın
        elif istenen > 0.0:
            # --- DEŞARJ: güç sınırı ve "depoda yeterli enerji" sınırının en sıkısı ---
            sinir_dolu = (soc - c.soc_min) * kap * c.verim_desarj
            p = min(istenen, c.p_max_kw, sinir_dolu)
            p = max(p, 0.0)
            desarj_bus = p                     # fabrikaya verilen
            cikan_depo = p / c.verim_desarj    # depodan çıkan (kayıplı)
            depo_degisimi = 0.0 - cikan_depo
            uygulanan = p
        else:
            uygulanan = 0.0

        # Yeni SoC: sınırlara kırp (kayan nokta kayması koruması).
        yeni_soc = soc + depo_degisimi / kap
        yeni_soc = min(max(yeni_soc, c.soc_min), c.soc_max)

        # Derinlik [0, 1] içinde tutulur; yıpranma yalnızca deşarja bağlıdır.
        derinlik = min(max(cikan_depo / self._kullanilabilir_kwh, 0.0), 1.0)
        yipranma = self.yipranma_maliyeti(derinlik)

        kisitlandi = abs(uygulanan - istenen) > _KISIT_TOLERANSI

        return BataryaSonucu(
            yeni_soc=yeni_soc,
            sarj_bus_kw=sarj_bus,
            desarj_bus_kw=desarj_bus,
            depo_degisimi_kwh=depo_degisimi,
            desarj_derinligi=derinlik,
            yipranma_tl=yipranma,
            kisitlandi=kisitlandi,
            istenen_kw=istenen,
            uygulanan_kw=uygulanan,
        )
