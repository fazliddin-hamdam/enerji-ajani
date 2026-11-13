"""Blok ajanı (Aşama 3, hiyerarşik tablo ajanı): 6 saatte bir "kural ayarı" seçer, alt düzeyde EDF çalışır.

Neden? Saat başı "bütçe + batarya" eylemi (hiyerarsik.py) şu yüzden öğrenemedi: eylemler arası maliyet farkı
1-5 TL iken Q değerleri ~600 TL; erteleme kararının bedeli saatler sonra ödendiği için kredi atama uzun ve
gürültülü. Çözüm = kredi atama ufkunu kısaltmak:

    üst düzey (ajan, her 6 saatte bir): 12 hazır EDF ayarından birini seçer  (eşik 4 x güç tavanı 3)
    alt düzey (deterministik):          seçilen ayarla ``EDFPolitikasi`` (+ ortamdaki iki kalkan) çalışır
    ödül:                                bloğun 6 saatlik toplam ödülü (ertelemenin bedeli blok içinde kalır)

Ajan kuralın sabit tuttuğu eşikleri günün rejimine (fiyat düzeyi, SoC, bekleyen iş, tepe payı) göre değiştirir.
Hâlâ tablo tabanlı Q-Learning/SARSA'dır; derin öğrenme yok. Karar sayısı 4/gün (SMDP güncellemesi).
"""

from __future__ import annotations

import dataclasses
import itertools
import time

import numpy as np

from .ajanlar import QLearningAjani, SarsaAjani
from .batarya import Batarya
from .config import _epsilon_carpani
from .hiyerarsik import egitim_cfg
from .isyeri_simulator import IsyeriGozlem, IsyeriOrtami
from .rakipler import EDFBilgiPolitikasi, EDFPolitikasi, Politika
from .tarife import Tarife
from .veri_uretici import AKIS_TOHUMLARI, isyeri_uretici

BLOK_SAAT = 6
ESIKLER = (2.4, 3.0, 3.6, 4.2)
TAVANLAR = (140.0, 170.0, 200.0)
AYARLAR = tuple(dict(esik=e, tavan_kw=t) for e, t in itertools.product(ESIKLER, TAVANLAR))   # 12
SABIT = dict(marj=3.0, ucuz=2.0, pahali=3.5)   # EDF'nin geri kalanı (Aşama 2 ayarına yakın)
CAPA_AYAR = AYARLAR.index(dict(esik=3.6, tavan_kw=170.0))   # Aşama 2'de ayarlı EDF'ye en yakın hazır ayar
# Bilgi seviyesi >= 1: ajan "ne kadar seçici olunacak" (fiyat yüzdeliği q) ve güç tavanını seçer.
Q_DEGERLERI = (0.2, 0.35, 0.5, 0.7)
AYARLAR_B = tuple(dict(q=q, tavan_kw=t) for q, t in itertools.product(Q_DEGERLERI, TAVANLAR))   # 12
SABIT_B = dict(marj=3.0, ucuz_q=0.25, pahali_q=0.75)
CAPA_B = AYARLAR_B.index(dict(q=0.35, tavan_kw=170.0))


def ayar_kumesi(bilgi: int):
    """(ayarlar, çapa indeksi) — bilgi_seviyesi 0: mutlak eşik; >= 1: gün-öncesi fiyat yüzdeliği."""
    return (AYARLAR, CAPA_AYAR) if bilgi == 0 else (AYARLAR_B, CAPA_B)


def taban_politika(cfg, bilgi: int):
    """Alt düzey EDF: bilgi 0'da mutlak eşikli, >= 1'de yüzdelikli sürüm (çapa ayarıyla başlar)."""
    if bilgi == 0:
        return EDFPolitikasi(cfg, **SABIT, **AYARLAR[CAPA_AYAR])
    return EDFBilgiPolitikasi(cfg, **SABIT_B, **AYARLAR_B[CAPA_B])


def ayar_uygula(pol, bilgi: int, ayar: dict) -> None:
    if bilgi == 0:
        pol.p.update(ayar)
    else:
        pol.q["q"] = ayar["q"]
        pol.p["tavan_kw"] = ayar["tavan_kw"]


class BlokAyriklastirici:
    """Blok başı durum: blok(4) x fiyat(3) x SoC(3) x tepe payı(2) x bekleyen enerji(3) x hafta sonu(2) = 432.

    ``bilgi >= 1``: fiyat kovası = şimdiki fiyatın önümüzdeki 24 saatlik tahmin içindeki yüzdeliği (alt/orta/üst
    üçte bir); ``bilgi == 2``: önümüzdeki 6 saatte beklenen araç varışı (az / orta / çok) eklenir -> 1296 durum.
    """

    def __init__(self, cfg, bilgi: int = 0):
        self._bilgi = bilgi
        self._fiyat0 = np.array([Tarife(cfg.tarife).alis_fiyati(h) for h in range(24)])
        self._hi = np.asarray(cfg.ortam.tuketim_hafta_ici, float)
        self._hs = np.asarray(cfg.ortam.tuketim_hafta_sonu, float)
        self._mak_guc = tuple(m.guc_kw for m in cfg.makine.makineler)
        self.durum_sayisi = 4 * 3 * 3 * 2 * 3 * 2 * (3 if bilgi == 2 else 1)

    def durum_indeksi(self, g: IsyeriGozlem) -> int:
        if self._bilgi >= 1 and g.fiyat_tahmini is not None:
            yuzdelik = float(np.mean(np.asarray(g.fiyat_tahmini) <= g.gozlenen_fiyat))
            f = 0 if yuzdelik < 0.34 else (1 if yuzdelik < 0.67 else 2)
        else:
            oran = g.gozlenen_fiyat / self._fiyat0[g.saat]
            f = 0 if oran < 0.85 else (1 if oran < 1.15 else 2)
        sc = 0 if g.soc < 0.3 else (1 if g.soc < 0.65 else 2)
        tepe = 0 if g.aylik_tepe_kw - (g.tuketim_kw - g.ges_kw) < 40.0 else 1
        enerji = sum(e.kalan_kwh for e in g.ev if e is not None)
        enerji += sum(m.kalan_saat * self._mak_guc[i] for i, m in enumerate(g.makine) if m.hazir)
        en = 0 if enerji < 40.0 else (1 if enerji < 120.0 else 2)
        hs = 1 if abs(g.tuketim_kw - self._hs[g.saat]) < abs(g.tuketim_kw - self._hi[g.saat]) else 0
        idx = g.saat // BLOK_SAAT
        ek = [(f, 3), (sc, 3), (tepe, 2), (en, 3), (hs, 2)]
        if self._bilgi == 2 and g.varis_tahmini is not None:
            v = sum(g.varis_tahmini[:BLOK_SAAT])
            ek.append((0 if v < 1.0 else (1 if v < 3.0 else 2), 3))
        elif self._bilgi == 2:
            ek.append((1, 3))
        for k, b in ek:
            idx = idx * b + k
        return idx


class BlokAjanPolitikasi(Politika):
    """Eğitilmiş blok Q tablosunu uygular: her 6 saatte bir greedy ayar seçer, EDF çalıştırır.

    Güvenli açgözlü: yalnızca yeterince denenmiş (N >= ``min_ziyaret``) ayarlar arasından seçer; hiçbiri
    yoksa ``CAPA_AYAR``.
    """

    def __init__(self, cfg, Q, N, ad="Blok ajanı", min_ziyaret=5, marj_tl=0.0, bilgi=0):
        self.ad = ad
        self._cfg = cfg
        self._bilgi = bilgi
        self._ayarlar, capa = ayar_kumesi(bilgi)
        self._ayr = BlokAyriklastirici(cfg, bilgi)
        maske = np.where(N >= min_ziyaret, Q, -np.inf)
        gorulen = (N >= min_ziyaret).any(axis=1)
        self._en_iyi = np.full(Q.shape[0], capa, dtype=np.int64)
        self._en_iyi[gorulen] = maske[gorulen].argmax(axis=1)
        if marj_tl > 0.0:
            # Temkinli açgözlü: çapa ayardan yalnızca Q farkı ``marj_tl`` TL'yi aşarsa (ve çapa denenmişse) sap.
            sag = np.arange(Q.shape[0])
            fark = Q[sag, self._en_iyi] - Q[:, capa]
            kal = (self._en_iyi != capa) & ((fark < marj_tl) | (N[:, capa] < min_ziyaret))
            self._en_iyi[kal] = capa
        self._edf = taban_politika(cfg, bilgi)

    def eylem(self, g):
        if g.saat % BLOK_SAAT == 0:
            ayar_uygula(self._edf, self._bilgi, self._ayarlar[int(self._en_iyi[self._ayr.durum_indeksi(g)])])
        return self._edf.eylem(g)


def blok_egit(tur: str, tohum: int, gun: int, alfa=0.3, alfa_azalma=0.02, alfa_min=0.01, gama=0.9,
              yip_carpan=2.0, bilgi=0, cfg_bayraklar=None, ev=None, makine=None):
    """Tek tohumla blok ajanı eğitir. Dönüş: (Q, N, süre_sn). Eğitim verisi akışı 1000+tohum."""
    cfg = egitim_cfg({**(cfg_bayraklar or {}), "bilgi_seviyesi": bilgi}, yip_carpan=yip_carpan, ev=ev, makine=makine)
    ayarlar, _ = ayar_kumesi(bilgi)
    og = dataclasses.replace(cfg.ogrenme, alfa=alfa, alfa_azalma=alfa_azalma, alfa_min=alfa_min, gama=gama,
                             bolum_sayisi=gun, epsilon_carpan=_epsilon_carpani(1.0, 0.05, gun, 0.5))
    ayr = BlokAyriklastirici(cfg, bilgi)
    sinif = {"q_learning": QLearningAjani, "sarsa": SarsaAjani}[tur]
    ajan = sinif(ayr.durum_sayisi, len(ayarlar), og, np.random.default_rng(20_000 + tohum))
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), isyeri_uretici(cfg, AKIS_TOHUMLARI["egitim"] + tohum))
    edf = taban_politika(cfg, bilgi)
    t0 = time.perf_counter()
    onceki = None            # (durum, eylem, toplanan ödül)
    toplam = 0.0
    for _ in range(gun):
        g = env.reset(None)
        for saat in range(24):
            if saat % BLOK_SAAT == 0:
                s = ayr.durum_indeksi(g)
                a = ajan.eylem_sec(s)
                if onceki is not None:
                    ajan.guncelle(onceki[0], onceki[1], onceki[2], s, False, a)
                onceki = [s, a, 0.0]
                ayar_uygula(edf, bilgi, ayarlar[a])
            g, r, _ = env.step(edf.eylem(g))
            onceki[2] += r
        ajan.epsilon_azalt()
    return ajan.Q, ajan.N, time.perf_counter() - t0
