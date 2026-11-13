"""Tarife: çok zamanlı alış fiyatı, sabit satış fiyatı ve aylık demant bedeli.

Bu modül yalnızca fiyat hesabı yapar; durum tutmaz. Demant (tepe güç) bedeli
artımlı (teleskopik) olarak hesaplanır, ayrıntısı ``demant_artim_cezasi``
içinde açıklanmıştır.
"""

from __future__ import annotations

from .config import TarifeCfg


class Tarife:
    """Saatlik alış fiyatı, satış fiyatı, fatura ve demant bedeli hesaplayıcısı."""

    def __init__(self, cfg: TarifeCfg):
        """Yapılandırmayı doğrular ve saklar.

        Parametreler: cfg, ``TarifeCfg``. Kurallar: puant > gün > gece, satış
        fiyatı en düşük alış fiyatından küçük, her saat tek dilimde.
        İhlalde ``YapilandirmaHatasi`` fırlatılır.
        """
        cfg.dogrula()
        self._cfg = cfg

    def _saat_kontrol(self, saat: int) -> int:
        """Saatin 0-23 aralığında bir tam sayı olduğunu denetler ve döndürür."""
        if isinstance(saat, bool) or int(saat) != saat or not 0 <= saat <= 23:
            raise ValueError(f"saat 0-23 aralığında tam sayı olmalı, gelen: {saat!r}")
        return int(saat)

    def dilim(self, saat: int) -> str:
        """Verilen saatin dilim adını döndürür: "gece", "gun" veya "puant"."""
        return self._cfg.dilim_of_saat[self._saat_kontrol(saat)]

    def alis_fiyati(self, saat: int) -> float:
        """Verilen saatteki şebekeden alış fiyatını (TL/kWh) döndürür."""
        return float(self._cfg.fiyat[self.dilim(saat)])

    def satis_fiyati(self) -> float:
        """Şebekeye satış fiyatını (TL/kWh) döndürür; tüm saatlerde sabittir."""
        return float(self._cfg.satis_fiyati)

    def fatura(self, cekis_kwh: float, satis_kwh: float, saat: int) -> float:
        """Net saatlik faturayı (TL) döndürür.

        fatura = çekiş * alış fiyatı - satış * satış fiyatı.
        Satış geliri çekiş maliyetini aşarsa sonuç negatif olabilir (kazanç).
        """
        return cekis_kwh * self.alis_fiyati(saat) - satis_kwh * self.satis_fiyati()

    def demant_artim_cezasi(
        self, eski_tepe_kw: float, yeni_cekis_kw: float
    ) -> tuple[float, float]:
        """Artımlı demant cezasını hesaplar; (yeni_tepe_kw, ceza_tl) döndürür.

        ceza = max(0, yeni_cekis - eski_tepe) * birim_demant_fiyati

        Neden artımlı? Demant bedeli ay sonunda ayın en yüksek çekiş gücüne
        (tepe) göre ödenir: tepe * birim_fiyat. Ajanın her adımda bir ödül
        sinyali alması gerekir, bedeli ay sonuna saklamak öğrenmeyi zorlaştırır.
        Çözüm: bedeli, tepenin yalnızca YÜKSELDİĞİ kadarlık kısmı için o anda
        kesmektir. Tepe sırasıyla t1 < t2 < ... < tn olarak yükselirse cezalar
        (t1-0)*c + (t2-t1)*c + ... + (tn-t(n-1))*c toplamı teleskopik olarak
        tn*c yani tepe * birim_fiyat olur. Tepeyi aşmayan çekişlerde ceza 0
        olduğundan aynı tepe iki kez ödenmez (çifte ücretlendirme yok).
        Böylece aylık toplam ceza, ay sonu bedeliyle birebir aynıdır.
        """
        yeni_tepe = max(eski_tepe_kw, yeni_cekis_kw)
        ceza = max(0.0, yeni_cekis_kw - eski_tepe_kw) * self._cfg.birim_demant_fiyati
        return yeni_tepe, ceza

    def ay_sonu_demant_bedeli(self, tepe_kw: float) -> float:
        """Ayın tepe gücüne göre toplam demant bedelini (TL) döndürür.

        bedel = tepe * birim_demant_fiyati. Ay boyunca ödenen artımlı
        cezaların toplamına eşittir (teleskopik toplam).
        """
        return tepe_kw * self._cfg.birim_demant_fiyati
