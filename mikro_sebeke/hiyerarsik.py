"""A planı (Aşama 3): "güç bütçesi + öncelik modu" eylemi, EDF dağıtıcı, durum soyutlaması ve tablo ajanı.

Ajanın eylemi tek bir tamsayıdır (0..23):

    eylem = bütçe(4) x batarya(3) x mod(2)           ->  4 * 3 * 2 = 24

    bütçe : esnek yüklere (EV + makine) bekleme gücünün ÜSTÜNDE ayrılacak toplam güç (kW)
            {kapalı 0, düşük 25, orta 50, yüksek 90}
    batarya: {şarj, bekle, deşarj}  (yarım güç: yıpranma dışbükey, Aşama 2 kuralları da yarımı seçti)
    mod   : 0 = "acil işi öne al"  (teslim payı en az olan yük bütçeyi önce alır, EDF)
            1 = "ucuz saate kaydır" (payı en çok olan önce alır: uzak işleri bu ucuz saate çeker)

"Hangi araç / hangi makine" kararını deterministik DAĞITICI verir; ajan yalnızca "ne kadar" ve "nasıl"
der. Kalkanlar (teslim + tepe) ortamda çalışır; ajan aynı kalkan ayarıyla kurala/MPC'ye karşı ölçülür.

Durum (6*5*5*4*3*3*3 = 16200): saat dilimi, fiyat, SoC, tepe payı, acil EV sayısı, acil makine sayısı,
kalan esnek enerji.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np

from .ajanlar import DiferansiyelQAjani, QLearningAjani, SarsaAjani
from .batarya import Batarya
from .config import _epsilon_carpani
from .egitim import egit
from .isyeri_simulator import BATARYA_BEKLE, IsyeriEylemi, IsyeriGozlem, IsyeriOrtami
from .rakipler import Politika
from .tarife import Tarife
from .veri_uretici import AKIS_TOHUMLARI, isyeri_uretici

BUTCE_KW = (0.0, 25.0, 50.0, 90.0)
BATARYA_ESLEME = (1, BATARYA_BEKLE, 3)      # şarj (yarım), bekle, deşarj (yarım)
MOD_SAYISI = 2
EYLEM_SAYISI = len(BUTCE_KW) * len(BATARYA_ESLEME) * MOD_SAYISI
VARSAYILAN_EYLEM = 2 * 6 + 1 * 2            # bütçe orta, batarya bekle, mod 0
EYLEM_ADLARI = tuple(
    f"bütçe {int(b)} kW | {bt} | {'acil öne al' if m == 0 else 'ucuza kaydır'}"
    for b in BUTCE_KW for bt in ("şarj", "bekle", "deşarj") for m in (0, 1)
)


def eylem_coz(a: int) -> tuple[int, int, int]:
    """Eylem indeksini (bütçe_indeksi, batarya_indeksi, mod) üçlüsüne çevirir."""
    return a // 6, (a % 6) // 2, a % 2


def dagit(g: IsyeriGozlem, a: int, cfg) -> IsyeriEylemi:
    """Bütçe + mod eylemini cihaz bazlı ``IsyeriEylemi``ne çevirir (deterministik EDF dağıtıcı).

    Adaylar (dolu şarj noktaları, hazır makineler) teslim payına göre sıralanır (mod 0: az pay
    önce, mod 1: çok pay önce). Kalan bütçe sığıyorsa EV'ye tam güç, yarısı sığıyorsa yarım güç;
    makineye sığıyorsa (çalışma gücü - bekleme) çalışma verilir. Zorunlu (sıfır paylı) yükleri
    ortamdaki teslim kalkanı zaten açar.
    """
    bi, bt, mod = eylem_coz(a)
    kalan = BUTCE_KW[bi]
    ev_cfg, mk = cfg.ev, cfg.makine
    giris = ev_cfg.nokta_guc_kw * ev_cfg.sarj_verimi
    tam = len(ev_cfg.seviyeler) - 1
    yarim = tam // 2
    adaylar = []
    for i, e in enumerate(g.ev):
        if e is not None:
            adaylar.append((e.kalan_saat - e.kalan_kwh / giris, 0, i))
    for i, m in enumerate(g.makine):
        if m.hazir:
            adaylar.append((m.teslime_saat - m.kalan_saat, 1, i))
    adaylar.sort(reverse=bool(mod))
    ev = [0] * len(g.ev)
    mak = [0] * len(g.makine)
    for _, tip, i in adaylar:
        if tip == 0:
            if kalan >= ev_cfg.nokta_guc_kw:
                ev[i] = tam
                kalan -= ev_cfg.nokta_guc_kw
            elif kalan >= ev_cfg.nokta_guc_kw * ev_cfg.seviyeler[yarim]:
                ev[i] = yarim
                kalan -= ev_cfg.nokta_guc_kw * ev_cfg.seviyeler[yarim]
        else:
            kw = mk.makineler[i].guc_kw - mk.bekleme_kw
            if kalan >= kw:
                mak[i] = 1
                kalan -= kw
    return IsyeriEylemi(tuple(ev), tuple(mak), BATARYA_ESLEME[bt])


# Durum profilleri: kova kenarları ve saat blokları. "tam" 16200 durum, "orta" 1620, "kucuk" 108.
# (Aşama 3 bulgusu: "tam" tablo, ziyaret başına çok az veriyle gürültüye boğulur; bkz. docs/Asama3_Notlar.md.)
_SAAT_BLOK = {
    "tam": tuple(h // 4 for h in range(24)),                                       # 6 blok
    "orta": tuple(0 if h < 6 else 1 if h < 12 else 2 if h < 17 else 3 if h < 21 else 4 for h in range(24)),
    "kucuk": tuple(0 if (h < 6 or h >= 22) else 2 if 17 <= h < 21 else 1 for h in range(24)),   # tarife dilimleri
}
_SAAT_BLOK["kucuk_e"] = _SAAT_BLOK["kucuk"]
_PROFIL = {
    #         fiyat kenarları           soc kenarları    tepe payı kenarları  enerji kenarları  acil
    "tam":   dict(fiyat=(1.9, 2.6, 3.4, 4.3), soc=(0.26, 0.42, 0.58, 0.74), tepe=(0.0, 25.0, 60.0), enerji=(40.0, 120.0), acil="ayri"),
    "orta":  dict(fiyat=(2.2, 3.0, 3.8), soc=(0.35, 0.65), tepe=(0.0, 40.0), enerji=(40.0, 120.0), acil="toplam"),
    "kucuk": dict(fiyat=(2.4, 3.4), soc=(0.35, 0.65), tepe=(0.0,), enerji=(), acil="var"),
    # küçük + bekleyen esnek enerji kovası (erteleme bedelini görünür kılar): 3*3*3*2*2*3 = 324 durum
    "kucuk_e": dict(fiyat=(2.4, 3.4), soc=(0.35, 0.65), tepe=(0.0,), enerji=(40.0, 120.0), acil="var"),
}


class IsyeriAyriklastirici:
    """İş yeri gözlemini tek bir durum indeksine çevirir (profil: "tam" | "orta" | "kucuk")."""

    ACIL_PAY = 1.0     # payı <= 1 saat olan yük "acil"

    def __init__(self, cfg, profil: str = "tam"):
        self._cfg = cfg
        self._p = _PROFIL[profil]
        self._saat = _SAAT_BLOK[profil]
        self._giris = cfg.ev.nokta_guc_kw * cfg.ev.sarj_verimi
        self._mak_guc = tuple(m.guc_kw for m in cfg.makine.makineler)
        p = self._p
        acil = {"ayri": (3, 3), "toplam": (3,), "var": (2,)}[p["acil"]]
        self.boyutlar = ((max(self._saat) + 1, len(p["fiyat"]) + 1, len(p["soc"]) + 1, len(p["tepe"]) + 1)
                         + acil + ((len(p["enerji"]) + 1,) if p["enerji"] else ()))
        n = 1
        for b in self.boyutlar:
            n *= b
        self.durum_sayisi = n

    @staticmethod
    def _kova(x, kenarlar) -> int:
        k = 0
        for e in kenarlar:
            if x >= e:
                k += 1
        return k

    def kovalar(self, g: IsyeriGozlem) -> tuple:
        p = self._p
        acil_ev, enerji = 0, 0.0
        for e in g.ev:
            if e is not None:
                enerji += e.kalan_kwh
                if e.kalan_saat - e.kalan_kwh / self._giris <= self.ACIL_PAY:
                    acil_ev += 1
        acil_mk = 0
        for i, m in enumerate(g.makine):
            if m.hazir:
                enerji += m.kalan_saat * self._mak_guc[i]
                if m.teslime_saat - m.kalan_saat <= self.ACIL_PAY:
                    acil_mk += 1
        tepe_payi = g.aylik_tepe_kw - (g.tuketim_kw - g.ges_kw)
        k = [self._saat[g.saat], self._kova(g.gozlenen_fiyat, p["fiyat"]), self._kova(g.soc, p["soc"]),
             self._kova(tepe_payi, p["tepe"])]
        if p["acil"] == "ayri":
            k += [min(acil_ev, 2), min(acil_mk, 2)]
        elif p["acil"] == "toplam":
            k += [min(acil_ev + acil_mk, 2)]
        else:
            k += [1 if acil_ev + acil_mk > 0 else 0]
        if p["enerji"]:
            k.append(self._kova(enerji, p["enerji"]))
        return tuple(k)

    def durum_indeksi(self, g: IsyeriGozlem) -> int:
        idx = 0
        for k, b in zip(self.kovalar(g), self.boyutlar):
            idx = idx * b + k
        return idx


def modsuz_esleme(a12: int) -> int:
    """Modsuz 12 eylemi (bütçe x batarya) 24'lü eylem uzayına (mod 0) çevirir."""
    return (a12 // 3) * 6 + (a12 % 3) * 2


class HiyerarsikOrtam:
    """``IsyeriOrtami`` sarmalayıcısı: tamsayı eylemi (0..23) alır, dağıtıcı üzerinden fiziksel eyleme çevirir.

    ``egitim.egit`` bu nesneyle olduğu gibi çalışır (reset(None) / step(int)).
    """

    def __init__(self, cfg, gun_kaynagi, modsuz: bool = False):
        self.cfg = cfg
        self._modsuz = modsuz
        self.env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gun_kaynagi)
        self._son = None

    def reset(self, gun_indeksi=None):
        self._son = self.env.reset(gun_indeksi)
        return self._son

    def step(self, a: int):
        self._son, r, b = self.env.step(dagit(self._son, modsuz_esleme(a) if self._modsuz else int(a), self.cfg))
        return self._son, r, b

    def bolum_ozeti(self):
        return self.env.bolum_ozeti()


class AjanPolitikasi(Politika):
    """Eğitilmiş Q tablosunu saf açgözlü politikaya çevirir (``rakipler.degerlendir`` ile ölçülür).

    Güvenli açgözlü: yalnızca eğitimde denenmiş (N>0) eylemler arasından seçer; durum hiç
    görülmediyse ``VARSAYILAN_EYLEM`` (orta bütçe, batarya bekle, acil öne al).
    """

    def __init__(self, cfg, Q: np.ndarray, N: np.ndarray, ad: str = "Ajan", profil: str = "tam",
                 modsuz: bool = False):
        self.ad = ad
        self._cfg = cfg
        self._ayr = IsyeriAyriklastirici(cfg, profil)
        self._modsuz = modsuz
        varsayilan = 2 * 3 + 1 if modsuz else VARSAYILAN_EYLEM     # bütçe orta, batarya bekle
        self._en_iyi = np.full(Q.shape[0], varsayilan, dtype=np.int64)
        gorulen = N.sum(axis=1) > 0
        maske = np.where(N > 0, Q, -np.inf)
        self._en_iyi[gorulen] = maske[gorulen].argmax(axis=1)

    def eylem(self, g):
        a = int(self._en_iyi[self._ayr.durum_indeksi(g)])
        return dagit(g, modsuz_esleme(a) if self._modsuz else a, self._cfg)


def egitim_cfg(cfg_bayraklar=None, yip_carpan: float = 2.0, ev=None, makine=None):
    """Eğitim dünyası: kalkanlar açık, göreli ödül açık, yıpranma eğitimde ×``yip_carpan``."""
    from .config import isyeri_yapilandirma
    ortam = dict(tepe_kalkani=True, teslim_kalkani=True, odul_goreli=True, yipranma_egitim_carpan=yip_carpan)
    ortam.update(cfg_bayraklar or {})          # örn. {"teslim_kalkani": False}: hizmet cezaları gerçekten yazılsın
    return isyeri_yapilandirma(ev=ev, makine=makine, **ortam)


def tek_egitim(tur: str, tohum: int, bolum: int, alfa=0.2, alfa_azalma=0.05, alfa_min=0.01, gama=0.95,
               yip_carpan=2.0, cfg_bayraklar=None, ilerleme=False, profil="tam", modsuz=False):
    """Tek tohumla eğitim. Dönüş: (Q, N, egri, süre_sn). Eğitim verisi akışı 1000+tohum (test/doğrulamadan ayrı)."""
    cfg = egitim_cfg(cfg_bayraklar, yip_carpan)
    og = dataclasses.replace(cfg.ogrenme, alfa=alfa, alfa_azalma=alfa_azalma, alfa_min=alfa_min, gama=gama,
                             bolum_sayisi=bolum, epsilon_carpan=_epsilon_carpani(1.0, 0.05, bolum, 0.5))
    ayr = IsyeriAyriklastirici(cfg, profil)
    n_eylem = 12 if modsuz else EYLEM_SAYISI
    sinif = {"q_learning": QLearningAjani, "sarsa": SarsaAjani, "diferansiyel": DiferansiyelQAjani}[tur]
    ajan = sinif(ayr.durum_sayisi, n_eylem, og, np.random.default_rng(10_000 + tohum))
    ortam = HiyerarsikOrtam(cfg, isyeri_uretici(cfg, AKIS_TOHUMLARI["egitim"] + tohum), modsuz)
    t0 = time.perf_counter()
    s = egit(ortam, ayr, ajan, bolum, tohum=tohum, ajan_adi=tur, ilerleme=ilerleme, devam=True)
    return ajan.Q, ajan.N, s.egri, time.perf_counter() - t0
