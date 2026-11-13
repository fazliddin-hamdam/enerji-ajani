"""Faktörlü blok ajanı (Aşama 5): iki tablo ajanı, ortak ödül, 4 saatlik bloklar.

Aşama 3-4'te blok ajanı yalnızca yük ayarını (EDF eşiği x güç tavanı) seçiyordu; batarya sabit bir fiyat eşiği
kuralıyla yönetiliyordu. Oysa saat bazlı basit bir batarya programı (gece şarj, akşam deşarj) o kuralı geçiyordu.
Burada batarya kararı da öğrenilir:

    YÜK AJANI     (648 durum x 12 ayar): EDF eşiği x güç tavanı seçer
    BATARYA AJANI (108 durum x 5 mod)  : bekle / yarım şarj / tam şarj / yarım deşarj / tam deşarj seçer

İki ajan her 4 saatte bir (günde 6 karar) kendi tablosundan ε-açgözlü eylem seçer; ikisi de bloğun 4 saatlik TOPLAM
ödülüyle (SMDP) güncellenir. Faktörlü eylem: 12 x 5 = 60 birleşik eylem yerine 12 + 5 hücre sütunu, tablo seyrek
kalmaz. Hâlâ tablo tabanlı Q-Learning/SARSA; derin öğrenme yok.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from .ajanlar import QLearningAjani, SarsaAjani
from .batarya import Batarya
from .blok_ajan import AYARLAR, CAPA_AYAR, SABIT, BlokAyriklastirici
from .config import _epsilon_carpani
from .hiyerarsik import egitim_cfg
from .isyeri_simulator import BATARYA_BEKLE, IsyeriGozlem, IsyeriOrtami
from .rakipler import EDFPolitikasi, Politika
from .tarife import Tarife
from .veri_uretici import AKIS_TOHUMLARI, isyeri_uretici

BLOK2 = 4
BAT_MODLARI = (BATARYA_BEKLE, 1, 0, 3, 4)       # bekle, yarım şarj, tam şarj, yarım deşarj, tam deşarj
BAT_ADLARI = ("bekle", "yarım şarj", "tam şarj", "yarım deşarj", "tam deşarj")
BAT_VARSAYILAN = 0                                # görülmemiş durumda: bekle


class Blok2Ayriklastirici(BlokAyriklastirici):
    """Yük ajanı durumu = 4 saatlik blok x fiyat(3) x SoC(3) x tepe payı(2) x bekleyen enerji(3) x hafta sonu(2) = 648;
    batarya ajanı durumu = blok(6) x fiyat(3) x SoC(3) x tepe payı(2) = 108."""

    def __init__(self, cfg):
        super().__init__(cfg, 0)
        self.durum_sayisi = 6 * 3 * 3 * 2 * 3 * 2
        self.bat_durum_sayisi = 6 * 3 * 3 * 2

    def _ozellikler(self, g):
        oran = g.gozlenen_fiyat / self._fiyat0[g.saat]
        f = 0 if oran < 0.85 else (1 if oran < 1.15 else 2)
        sc = 0 if g.soc < 0.3 else (1 if g.soc < 0.65 else 2)
        tepe = 0 if g.aylik_tepe_kw - (g.tuketim_kw - g.ges_kw) < 40.0 else 1
        return f, sc, tepe

    def durum_indeksi(self, g: IsyeriGozlem) -> int:
        f, sc, tepe = self._ozellikler(g)
        enerji = sum(e.kalan_kwh for e in g.ev if e is not None)
        enerji += sum(m.kalan_saat * self._mak_guc[i] for i, m in enumerate(g.makine) if m.hazir)
        en = 0 if enerji < 40.0 else (1 if enerji < 120.0 else 2)
        hs = 1 if abs(g.tuketim_kw - self._hs[g.saat]) < abs(g.tuketim_kw - self._hi[g.saat]) else 0
        idx = g.saat // BLOK2
        for k, b in ((f, 3), (sc, 3), (tepe, 2), (en, 3), (hs, 2)):
            idx = idx * b + k
        return idx

    def bat_indeksi(self, g: IsyeriGozlem) -> int:
        f, sc, tepe = self._ozellikler(g)
        idx = g.saat // BLOK2
        for k, b in ((f, 3), (sc, 3), (tepe, 2)):
            idx = idx * b + k
        return idx


class Blok2AjanPolitikasi(Politika):
    """Eğitilmiş iki Q tablosunu uygular: her 4 saatte bir greedy yük ayarı + batarya modu seçer, alt düzey EDF çalışır.

    Güvenli açgözlü: yalnızca N >= ``min_ziyaret`` olan eylemler arasından seçer; yoksa yük için ``CAPA_AYAR``,
    batarya için ``bekle``.
    """

    def __init__(self, cfg, Qf, Nf, Qb, Nb, ad="Faktörlü blok ajanı", min_ziyaret=5):
        self.ad = ad
        self._ayr = Blok2Ayriklastirici(cfg)
        self._edf = EDFPolitikasi(cfg, **SABIT, **AYARLAR[CAPA_AYAR])
        self._f = self._en_iyi(Qf, Nf, min_ziyaret, CAPA_AYAR)
        self._b = self._en_iyi(Qb, Nb, min_ziyaret, BAT_VARSAYILAN)
        self._bat = BATARYA_BEKLE

    @staticmethod
    def _en_iyi(Q, N, mz, varsayilan):
        en = np.full(Q.shape[0], varsayilan, dtype=np.int64)
        gor = (N >= mz).any(axis=1)
        en[gor] = np.where(N >= mz, Q, -np.inf)[gor].argmax(axis=1)
        return en

    def eylem(self, g):
        if g.saat % BLOK2 == 0:
            self._edf.p.update(AYARLAR[int(self._f[self._ayr.durum_indeksi(g)])])
            self._bat = BAT_MODLARI[int(self._b[self._ayr.bat_indeksi(g)])]
        return self._edf.eylem(g)._replace(batarya=self._bat)


def blok2_egit(tur: str, tohum: int, gun: int, alfa=0.3, alfa_azalma=0.02, alfa_min=0.01, gama=0.9,
               yip_carpan=2.0, bilgi=0, cfg_bayraklar=None, ev=None, makine=None):
    """Tek tohumla faktörlü blok ajanı eğitir. Dönüş: (Qf, Nf, Qb, Nb, süre_sn). Eğitim verisi akışı 1000+tohum."""
    cfg = egitim_cfg({**(cfg_bayraklar or {}), "bilgi_seviyesi": bilgi}, yip_carpan=yip_carpan, ev=ev, makine=makine)
    og = dataclasses.replace(cfg.ogrenme, alfa=alfa, alfa_azalma=alfa_azalma, alfa_min=alfa_min, gama=gama,
                             bolum_sayisi=gun, epsilon_carpan=_epsilon_carpani(1.0, 0.05, gun, 0.5))
    ayr = Blok2Ayriklastirici(cfg)
    sinif = {"q_learning": QLearningAjani, "sarsa": SarsaAjani}[tur]
    af = sinif(ayr.durum_sayisi, len(AYARLAR), og, np.random.default_rng(30_000 + tohum))
    ab = sinif(ayr.bat_durum_sayisi, len(BAT_MODLARI), og, np.random.default_rng(40_000 + tohum))
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya),
                       isyeri_uretici(cfg, AKIS_TOHUMLARI["egitim"] + tohum))
    edf = EDFPolitikasi(cfg, **SABIT, **AYARLAR[CAPA_AYAR])
    t0 = time.perf_counter()
    onceki = None
    bat = BATARYA_BEKLE
    for _ in range(gun):
        g = env.reset(None)
        for saat in range(24):
            if saat % BLOK2 == 0:
                sf, sb = ayr.durum_indeksi(g), ayr.bat_indeksi(g)
                a_f, a_b = af.eylem_sec(sf), ab.eylem_sec(sb)
                if onceki is not None:
                    af.guncelle(onceki[0], onceki[1], onceki[4], sf, False, a_f)
                    ab.guncelle(onceki[2], onceki[3], onceki[4], sb, False, a_b)
                onceki = [sf, a_f, sb, a_b, 0.0]
                edf.p.update(AYARLAR[a_f])
                bat = BAT_MODLARI[a_b]
            g, r, _ = env.step(edf.eylem(g)._replace(batarya=bat))
            onceki[4] += r
        af.epsilon_azalt()
        ab.epsilon_azalt()
    return af.Q, af.N, ab.Q, ab.N, time.perf_counter() - t0
