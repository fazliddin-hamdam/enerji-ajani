"""Soğuk depo (v4): termal yük fiziği ve alt düzey termostat kontrolcüsü.

Model ``DepoCfg`` belgesindedir. Bu modül saf hesaptır (durum tutmaz):

* ``cop`` / ``ua``: dış sıcaklığa ve saate göre verim ve ısı geçirgenliği.
* ``adim``: bir saatlik ısıl güncelleme.
* ``kontrolcu``: "hedef sıcaklığı tut" termostatı. Bir saat sonra ``hedef``e inmek için gereken soğutmayı
  hesaplar ve en yakın kompresör seviyesini seçer. Mekanik kural da ajan da bu kontrolcüyü kullanır;
  fark, hedefin nasıl seçildiğidir (kural: hep ``t_hedef``; ajan: ön soğut / normal / gevşek).
"""

from __future__ import annotations

from .config import DepoCfg

# Ajanın ve akıllı kuralın seçebileceği hedef sıcaklıklar (°C): ön soğut, normal, gevşek.
DEPO_MODLARI = (1.8, 3.0, 4.4)
DEPO_ADLARI = ("ön soğut", "normal", "gevşek")
DEPO_NORMAL = 1


def is_saati_mi(saat: int, hafta_sonu: bool, cfg: DepoCfg) -> bool:
    a, b = cfg.is_saati
    return (not hafta_sonu) and a <= saat < b


def cop(t_dis: float, cfg: DepoCfg) -> float:
    return min(cfg.cop_max, max(cfg.cop_min, cfg.cop_ref - cfg.cop_egim * (t_dis - 10.0)))


def ua(saat: int, hafta_sonu: bool, cfg: DepoCfg) -> float:
    return cfg.ua_is_kw_c if is_saati_mi(saat, hafta_sonu, cfg) else cfg.ua_kw_c


def ortam(t_dis: float, cfg: DepoCfg) -> float:
    """Deponun çevresindeki sıcaklık: depo bina içinde, kışın ``ortam_min_c``nin altına inmez."""
    return max(t_dis, cfg.ortam_min_c)


T_FIZIKSEL_MIN = -5.0   # kompresör evaporatör sıcaklığının altına soğutamaz


def adim(t: float, t_dis: float, p_el: float, saat: int, hafta_sonu: bool, cfg: DepoCfg) -> float:
    """Bir saat sonraki depo sıcaklığı (°C); fiziksel olarak -5 °C'nin altına inemez."""
    t1 = t + (ua(saat, hafta_sonu, cfg) * (ortam(t_dis, cfg) - t) - cop(t_dis, cfg) * p_el) / cfg.c_kwh_c
    return max(t1, T_FIZIKSEL_MIN)


def ihlal(t: float, cfg: DepoCfg) -> float:
    """Bant dışı sapma (°C, >= 0)."""
    return max(0.0, t - cfg.t_max, cfg.t_min - t)


def kontrolcu(t: float, t_dis: float, hedef: float, saat: int, hafta_sonu: bool, cfg: DepoCfg) -> int:
    """Bir saat sonra ``hedef``e inmek için gereken gücü en yakın seviyeye yuvarlar (seviye indeksi)."""
    gerek_isil = ua(saat, hafta_sonu, cfg) * (ortam(t_dis, cfg) - t) + cfg.c_kwh_c * (t - hedef)
    p = max(0.0, gerek_isil) / cop(t_dis, cfg)
    oran = min(1.0, p / cfg.p_max_kw)
    return min(range(len(cfg.seviyeler)), key=lambda i: abs(cfg.seviyeler[i] - oran))


def kontrolsuz_profil(t0: float, t_dis, hafta_sonu: bool, cfg: DepoCfg) -> list[float]:
    """Gün boyu normal termostatla çalışsaydı kompresör çekişi (24,) kW. Göreli ödül referansı için."""
    t, p = t0, []
    for h in range(24):
        i = kontrolcu(t, t_dis[h], cfg.t_hedef, h, hafta_sonu, cfg)
        kw = cfg.seviyeler[i] * cfg.p_max_kw
        p.append(kw)
        t = adim(t, t_dis[h], kw, h, hafta_sonu, cfg)
    return p
