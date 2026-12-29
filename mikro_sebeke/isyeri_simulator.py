"""İş yeri simülatörü (v3): sabit yük + EV istasyonu + ertelenebilir makineler + GES + batarya.

Fiziksel (alt düzey) ortamdır: eylem ``IsyeriEylemi(ev, makine, batarya)`` her cihazın ne yapacağını
tek tek söyler. Hiyerarşik ajanın "güç bütçesi + öncelik modu" eylemi ve dağıtıcı (EDF) bunun
ÜSTÜNE (Aşama 3) kurulur; rakipler (kontrolsüz, eşik, EDF, MPC) bu arayüzü doğrudan kullanır.

Saat başı akış: eylem -> (isteğe bağlı) kalkan -> cihaz fiziği -> güç dengesi -> maliyet.

    maliyet = fatura + tepe_artim_cezasi + batarya_yipranma
            + ev_ceza_tl_kwh * (hedefe ulasamayan kWh)
            + gecikme_ceza_tl_saat * (geciken makine-saati)

Kalkanlar (``cfg.ortam``; kural da ajan da aynı kalkandan geçmelidir, PLAN §4):
    teslim_kalkani: sıfır payı kalan EV'yi gerekli seviyeye çıkarır, sıfır payı kalan işi çalıştırır.
    tepe_kalkani:   aylık tepeyi yeni rekora çıkaracak çekişi önce batarya şarjını, sonra "payı en
                    çok olan" kritik olmayan esnek yükleri kısarak engeller. Zorunlu yükler ve sabit
                    yük kısılmaz, yani tepe yine de aşılabilir (zorunlu yük > tepe ise).

Göreli ödül (``odul_goreli``): ödül, "hiçbir şey yönetilmeseydi" saatlik faturasını (sabit yük +
kontrolsüz EV + kontrolsüz makine - GES, bataryasız) çıkarır. Bu referans yalnızca günün verisine
bağlı olduğundan eylemden bağımsızdır; en iyi politika değişmez, ödül sıfır civarına iner.

İşaret kuralı (``Batarya`` ile aynı): batarya NEGATİF = şarj, POZİTİF = deşarj. Adım 1 saattir.
"""

from __future__ import annotations

import math
from numbers import Integral
from typing import NamedTuple

from .batarya import Batarya
from .config import (
    BolumBittiHatasi,
    GecersizEylemHatasi,
    GecersizGunHatasi,
    MaliyetHatasi,
)
from .esnek_yuk import (
    ev_zorunlu_seviye,
    kontrolsuz_ev_profili,
    kontrolsuz_makine_profili,
)
from .soguk_depo import adim as depo_adim, ihlal as depo_ihlal, kontrolcu as depo_kontrolcu
from .soguk_depo import kontrolsuz_profil as depo_kontrolsuz_profil
from .tarife import Tarife

# Batarya eylem seviyeleri (eski simulator.py ile aynı): 0 tam şarj .. 4 tam deşarj.
BATARYA_SEVIYELERI = (-1.0, -0.5, 0.0, 0.5, 1.0)
BATARYA_EYLEM_SAYISI = len(BATARYA_SEVIYELERI)
BATARYA_BEKLE = 2

_GUN_SAATI = 24
_TOL = 1e-9
_ISI_YOK = 99   # işi olmayan makinenin "teslime kalan saat" gözlemi


class IsyeriEylemi(NamedTuple):
    """Bir saatlik eylem.

    ev: nokta başına seviye indeksi (``cfg.ev.seviyeler``); boş noktaya verilen değer yok sayılır.
    makine: makine başına 0/1 (çalıştır); hazır işi olmayan makineye verilen değer yok sayılır.
    batarya: 0..4 (``BATARYA_SEVIYELERI``).
    depo: (v4) kompresör seviye indeksi (``cfg.depo.seviyeler``); -1 = depo kendi normal termostatıyla çalışır.
    """

    ev: tuple
    makine: tuple
    batarya: int
    depo: int = -1


class EvGozlem(NamedTuple):
    """Dolu bir şarj noktası: araca girmesi gereken kWh ve ayrılışa kalan saat (bu saat dahil)."""

    kalan_kwh: float
    kalan_saat: int


class MakineGozlem(NamedTuple):
    """Bir makinenin durumu.

    hazir: çalıştırılabilir (hazır, bitmemiş) iş var mı. kalan_saat: hazır işlerin toplam kalan
    çalışma saati. teslime_saat: en yakın teslimli hazır işin teslimine kalan saat (<=0: gecikmiş;
    iş yoksa 99).
    """

    hazir: bool
    kalan_saat: int
    teslime_saat: int


class IsyeriGozlem(NamedTuple):
    """Ajanın/politikanın bir saatte gördüğü sürekli durum (ayrıklaştırma ajan tarafında yapılır)."""

    soc: float
    tuketim_kw: float
    ges_kw: float
    gozlenen_fiyat: float
    saat: int
    aylik_tepe_kw: float
    ev: tuple          # nokta başına EvGozlem ya da None (boş)
    makine: tuple      # makine başına MakineGozlem
    fiyat_tahmini: tuple | None = None   # bilgi_seviyesi >= 1: önümüzdeki 24 saatin gün-öncesi fiyat tahmini (şimdiki saatten başlar)
    varis_tahmini: tuple | None = None   # bilgi_seviyesi >= 2: önümüzdeki 24 saatin araç varışı adedi tahmini
    depo_sicaklik: float | None = None   # (v4) soğuk depo sıcaklığı (°C); depo kapalıysa None
    dis_sicaklik: float | None = None    # (v4) şimdiki dış sıcaklık (°C)
    hafta_sonu: bool | None = None       # (v4) takvimden bilinen hafta sonu bilgisi
    ay_gunu: int | None = None           # (v4) ay içindeki gün (0..): aylık tepe ay başında sıfırlanır


def _eylem_coz(eylem, n_ev: int, n_ev_seviye: int, n_mak: int, n_depo: int = 0):
    """Eylemi (ev, makine, batarya[, depo]) listelerine çevirir ve doğrular; hatada ``GecersizEylemHatasi``."""
    try:
        if len(eylem) == 4:
            ev, mak, bat, dep = eylem
        else:
            ev, mak, bat = eylem
            dep = -1
    except (TypeError, ValueError):
        raise GecersizEylemHatasi(f"eylem IsyeriEylemi(ev, makine, batarya) olmalı, gelen: {eylem!r}")
    if isinstance(dep, bool) or not isinstance(dep, Integral) or not -1 <= dep < max(n_depo, 1):
        raise GecersizEylemHatasi(f"depo eylemi -1..{max(n_depo, 1) - 1} tam sayı olmalı: {dep!r}")
    if (isinstance(bat, bool) or not isinstance(bat, Integral)
            or not 0 <= bat < BATARYA_EYLEM_SAYISI):
        raise GecersizEylemHatasi(f"batarya eylemi 0..{BATARYA_EYLEM_SAYISI - 1} tam sayı olmalı: {bat!r}")
    try:
        ev, mak = list(ev), list(mak)
    except TypeError:
        raise GecersizEylemHatasi("ev ve makine eylemleri dizi olmalı")
    if len(ev) != n_ev or len(mak) != n_mak:
        raise GecersizEylemHatasi(
            f"ev uzunluğu {n_ev}, makine uzunluğu {n_mak} olmalı; gelen {len(ev)}, {len(mak)}")
    for s in ev:
        if isinstance(s, bool) or not isinstance(s, Integral) or not 0 <= s < n_ev_seviye:
            raise GecersizEylemHatasi(f"ev seviyesi 0..{n_ev_seviye - 1} tam sayı olmalı: {s!r}")
    for c in mak:
        if not isinstance(c, (bool, Integral)) or c not in (0, 1):
            raise GecersizEylemHatasi(f"makine eylemi 0/1 olmalı: {c!r}")
    return [int(s) for s in ev], [bool(c) for c in mak], int(bat), int(dep)


class IsyeriOrtami:
    """Bir günlük (24 adım) iş yeri ortamı; SoC, aylık tepe ve makine iş kuyruğu günler arası devam eder.

    Parametreler:
        cfg: ``Yapilandirma`` (``ev`` / ``makine`` kapalıysa o bileşen yok sayılır).
        tarife, batarya: ``Tarife`` ve ``Batarya``.
        gun_kaynagi: ``uret(i) -> GunVerisi`` metodu olan nesne ya da ``list[GunVerisi]``
            (liste sonunda ``reset(None)`` başa döner).
    """

    def __init__(self, cfg, tarife: Tarife, batarya: Batarya, gun_kaynagi):
        self._cfg = cfg
        self._tarife = tarife
        self._batarya = batarya
        self._liste = isinstance(gun_kaynagi, (list, tuple))
        if self._liste:
            if len(gun_kaynagi) == 0:
                raise GecersizGunHatasi("gun_kaynagi boş olamaz")
            self._gunler = list(gun_kaynagi)
        else:
            if not hasattr(gun_kaynagi, "uret"):
                raise GecersizGunHatasi("gun_kaynagi list[GunVerisi] ya da uret(i) metodu olan nesne olmalı")
            self._uretici = gun_kaynagi

        ev, mk = cfg.ev, cfg.makine
        self._n_ev = ev.nokta_sayisi if ev.etkin else 0
        self._ev_oran = tuple(float(o) for o in ev.seviyeler)
        self._ev_guc = float(ev.nokta_guc_kw)
        self._ev_verim = float(ev.sarj_verimi)
        self._ev_ceza = float(ev.ceza_tl_kwh)
        self._mak = tuple(mk.makineler) if mk.etkin else ()
        self._n_mak = len(self._mak)
        self._mak_guc = tuple(float(m.guc_kw) for m in self._mak)
        self._bekleme = float(mk.bekleme_kw)
        self._gec_ceza = float(mk.gecikme_ceza_tl_saat)
        self._dcfg = cfg.depo
        self._depo = bool(cfg.depo.etkin)
        self._n_depo = len(cfg.depo.seviyeler) if self._depo else 0
        self._t_depo = float(cfg.depo.t_baslangic)
        self._tdis = [15.0] * _GUN_SAATI
        self._hs = False
        self._gunoncesi_saat = int(cfg.ortam.gunoncesi_saat)

        self._p_max = float(cfg.batarya.p_max_kw)
        self._soc_baslangic = float(cfg.batarya.soc_baslangic)
        self._ay_uzunlugu = int(cfg.ortam.ay_uzunlugu_gun)
        self._satis_fiyati = float(tarife.satis_fiyati())
        self._tepe_kalkani = bool(cfg.ortam.tepe_kalkani)
        self._teslim_kalkani = bool(cfg.ortam.teslim_kalkani)
        self._odul_goreli = bool(cfg.ortam.odul_goreli)
        self._yip_carpan = float(cfg.ortam.yipranma_egitim_carpan)
        self._tepe_bas = float(cfg.ortam.tepe_baslangic_kw)
        self._bilgi = int(cfg.ortam.bilgi_seviyesi)
        self._onbellek: dict = {}
        self._tf = self._tv = None
        self._dem_carpan = float(cfg.ortam.demant_egitim_carpan)

        self._sonraki_gun = 0
        self._gun = None
        self._tuk = self._ges = self._gfiyat = self._ofiyat = ()
        self._soc = self._soc_baslangic
        self._saat = 0
        self._adim = 0
        self._tepe = 0.0
        self._bitti = True
        self._isler = [[] for _ in range(self._n_mak)]   # makine -> [[kalan, hazir, teslim], ...] teslime göre sıralı
        self._araclar = ()
        self._ev_var = [[-1] * self._n_ev for _ in range(_GUN_SAATI + 1)]
        self._ev_kalan: list[float] = []
        self._ayrilan: list[list[int]] = [[] for _ in range(_GUN_SAATI)]
        self._fatura_ref = [0.0] * _GUN_SAATI
        self._sifirla_toplamlar()
        self.son_bilgi: dict = {}

    # ------------------------------------------------------------------
    # Salt okunur özellikler
    # ------------------------------------------------------------------
    @property
    def soc(self) -> float:
        return self._soc

    @property
    def saat(self) -> int:
        return self._saat

    @property
    def adim(self) -> int:
        return self._adim

    @property
    def aylik_tepe_kw(self) -> float:
        return self._tepe

    @property
    def bitti(self) -> bool:
        return self._bitti

    @property
    def gun(self):
        return self._gun

    @property
    def nokta_sayisi(self) -> int:
        """Etkin şarj noktası sayısı (EV kapalıysa 0)."""
        return self._n_ev

    @property
    def makine_sayisi(self) -> int:
        """Etkin makine sayısı (makine kapalıysa 0)."""
        return self._n_mak

    @property
    def gecikmis_is_var(self) -> bool:
        """Herhangi bir makinede teslimi geçmiş bitmemiş iş var mı."""
        return any(j[0] > 0 and j[2] <= self._saat for isl in self._isler for j in isl)

    # ------------------------------------------------------------------
    def _sifirla_toplamlar(self) -> None:
        self._t_fatura = self._t_demant = self._t_yipranma = 0.0
        self._t_ev_ceza = self._t_gec_ceza = 0.0
        self._t_depo_ceza = 0.0
        self._t_fatura_ref = 0.0
        self._ist = {
            "ev_gelen": 0, "ev_reddedilen": 0, "ev_hizmet": 0, "ev_hedefe_ulasan": 0,
            "ev_eksik_kwh": 0.0, "ev_istenen_kwh": 0.0, "ev_verilen_kwh": 0.0,
            "makine_gecikme_saat": 0, "is_gelen": 0, "is_tamamlanan": 0,
            "makine_calisma_saat": 0,
            "depo_kwh": 0.0, "depo_ihlal_saat": 0, "depo_ihlal_c_saat": 0.0,
        }

    def _gun_al(self, indeks: int):
        if self._liste:
            if not 0 <= indeks < len(self._gunler):
                raise GecersizGunHatasi(
                    f"gun_indeksi {indeks} liste aralığı dışında (0..{len(self._gunler) - 1})")
            return self._gunler[indeks]
        g = self._onbellek.get(indeks)
        if g is None:
            g = self._uretici.uret(indeks)
            self._onbellek = {k: v for k, v in self._onbellek.items() if k >= indeks - 1}
            self._onbellek[indeks] = g
        return g

    # ---- makine yardımcıları -------------------------------------------------
    def _hazir_isler(self, m: int, saat: int):
        """Makinenin hazır (hazir <= saat) ve bitmemiş işleri, teslime göre sıralı."""
        return [j for j in self._isler[m] if j[0] > 0 and j[1] <= saat]

    def _mak_zorunlu(self, m: int, saat: int) -> bool:
        """Sıfır payı kalmış mı: teslime kadar kalan saat <= o teslime kadarki toplam iş."""
        kum = 0
        for j in self._hazir_isler(m, saat):
            kum += j[0]
            if j[2] - saat <= kum:
                return True
        return False

    def _mak_gozlem(self, m: int, saat: int) -> MakineGozlem:
        h = self._hazir_isler(m, saat)
        if not h:
            return MakineGozlem(False, 0, _ISI_YOK)
        return MakineGozlem(True, sum(j[0] for j in h), h[0][2] - saat)

    # ---- EV yardımcıları ----------------------------------------------------
    def _ev_cek(self, v: int, seviye: int) -> float:
        """Araç v seviye ile şarj edilirse şebekeden çekilen güç (kW); hedefi aşmaz."""
        kalan = self._ev_kalan[v]
        if kalan <= _TOL:
            return 0.0
        return min(self._ev_oran[seviye] * self._ev_guc, kalan / self._ev_verim)

    def _esnek_kw(self, saat, seviyeler, calis, var_mak) -> float:
        """Verilen seviye/çalışma kararlarıyla toplam esnek yük (EV + makine) çekişi."""
        kw = 0.0
        for p, v in enumerate(self._ev_var[saat]):
            if v >= 0:
                kw += self._ev_cek(v, seviyeler[p])
        for m in range(self._n_mak):
            kw += self._mak_guc[m] if (calis[m] and var_mak[m]) else self._bekleme
        return kw

    # ------------------------------------------------------------------
    def _gozlem(self, saat: int) -> IsyeriGozlem:
        s = saat if saat < _GUN_SAATI else _GUN_SAATI - 1
        ev = []
        for v in self._ev_var[saat]:
            ev.append(None if v < 0 else EvGozlem(self._ev_kalan[v], self._araclar[v].ayrilis_saat - saat))
        mk = tuple(self._mak_gozlem(m, saat) for m in range(self._n_mak))
        ft = fv = None
        if self._tf is not None:
            ft = self._tf[s:s + 24]
            if self._gunoncesi_saat and s < self._gunoncesi_saat:
                # Yarının fiyatı henüz yayımlanmadı: yarının saatleri bugünün aynı saatiyle doldurulur.
                ft = ft[:24 - s] + self._tf[:s]
            ft = tuple(ft)
        if self._tv is not None:
            fv = tuple(self._tv[s:s + 24])
        return IsyeriGozlem(self._soc, self._tuk[s], self._ges[s], self._ofiyat[s], s,
                            self._tepe, tuple(ev), mk, ft, fv,
                            self._t_depo if self._depo else None, self._tdis[s], self._hs,
                            self._gun.ay_gunu if self._gun is not None else None)

    def reset(self, gun_indeksi: int | None = None) -> IsyeriGozlem:
        """Yeni bir gün başlatır, saat 0 gözlemini döndürür.

        ``None``: sonraki gün. Tam sayı: o güne atla. Gün bir öncekinin ardılıysa (ve
        ``soc_devret`` açıksa) batarya SoC'si ve bitmemiş makine işleri devam eder; değilse
        başlangıca döner. Ay başında aylık tepe sıfırlanır.
        """
        if gun_indeksi is None:
            indeks = self._sonraki_gun
            if self._liste:
                indeks %= len(self._gunler)
        else:
            if isinstance(gun_indeksi, bool) or not isinstance(gun_indeksi, Integral):
                raise GecersizGunHatasi(f"gun_indeksi tam sayı olmalı, gelen: {gun_indeksi!r}")
            indeks = int(gun_indeksi)
        gun = self._gun_al(indeks)
        self._sonraki_gun = indeks + 1

        onceki = self._gun
        devam = (bool(self._cfg.ortam.soc_devret) and onceki is not None
                 and gun.gun_indeksi == onceki.gun_indeksi + 1)

        self._gun = gun
        self._tuk = gun.tuketim_kw.tolist()
        self._ges = gun.ges_kw.tolist()
        self._gfiyat = gun.gercek_fiyat.tolist()
        self._ofiyat = gun.gozlenen_fiyat.tolist()
        if not devam:
            self._soc = self._soc_baslangic
            self._t_depo = float(self._dcfg.t_baslangic)
        self._hs = bool(gun.hafta_sonu)
        self._tdis = (list(map(float, gun.dis_sicaklik)) if gun.dis_sicaklik is not None
                      else [15.0] * _GUN_SAATI)
        self._saat = 0
        self._adim = 0
        if gun.ay_gunu == 0:
            self._tepe = self._tepe_bas
        self._bitti = False
        self._sifirla_toplamlar()
        self.son_bilgi = {}

        # Bilgi kademeleri: bugünün ve yarının gün-öncesi tahminleri (48 saat); gözlem 24 saatlik dilim verir.
        self._tf = self._tv = None
        if self._bilgi >= 1:
            try:
                yarin = self._gun_al(indeks + 1)
            except GecersizGunHatasi:
                yarin = gun
            self._tf = list(gun.gunoncesi_fiyat) + list(yarin.gunoncesi_fiyat)
            if self._bilgi >= 2:
                self._tv = list(gun.gunoncesi_varis) + list(yarin.gunoncesi_varis)

        # Makine kuyruğu: devamda dünkü bitmemiş işler 24 saat geri kaydırılır (teslim <= 0: gecikmiş).
        for m in range(self._n_mak):
            kalanlar = ([[j[0], j[1] - _GUN_SAATI, j[2] - _GUN_SAATI] for j in self._isler[m] if j[0] > 0]
                        if devam else [])
            if len(gun.isler) == self._n_mak and gun.isler[m] is not None:
                is_ = gun.isler[m]
                kalanlar.append([is_.saat, is_.hazir_saat, is_.teslim_saat])
                self._ist["is_gelen"] += 1
            kalanlar.sort(key=lambda j: j[2])
            self._isler[m] = kalanlar

        # EV programı: hangi saatte hangi noktada hangi araç; eylemden bağımsız.
        self._araclar = tuple(gun.araclar) if self._n_ev else ()
        self._ev_var = [[-1] * self._n_ev for _ in range(_GUN_SAATI + 1)]
        self._ev_kalan = [a.enerji_kwh for a in self._araclar]
        self._ayrilan = [[] for _ in range(_GUN_SAATI)]
        for v, a in enumerate(self._araclar):
            self._ist["ev_gelen"] += 1
            if a.nokta < 0:
                self._ist["ev_reddedilen"] += 1
                continue
            for t in range(a.varis_saat, a.ayrilis_saat):
                self._ev_var[t][a.nokta] = v
            self._ayrilan[a.ayrilis_saat - 1].append(v)
            self._ist["ev_istenen_kwh"] += a.enerji_kwh

        # Göreli ödül referansı: hiçbir şey yönetilmeseydi (bataryasız, kontrolsüz esnek yük) saatlik fatura.
        ev_ref = (kontrolsuz_ev_profili(gun.araclar, self._cfg.ev) if self._n_ev else [0.0] * _GUN_SAATI)
        mk_ref = (kontrolsuz_makine_profili(gun.isler, self._cfg.makine) if self._n_mak else [0.0] * _GUN_SAATI)
        dp_ref = (depo_kontrolsuz_profil(self._dcfg.t_hedef, self._tdis, self._hs, self._dcfg)
                  if self._depo else [0.0] * _GUN_SAATI)
        for t in range(_GUN_SAATI):
            net = self._tuk[t] + float(ev_ref[t]) + float(mk_ref[t]) + dp_ref[t] - self._ges[t]
            self._fatura_ref[t] = (net * self._gfiyat[t] if net > 0.0 else net * self._satis_fiyati)
        return self._gozlem(0)

    # ------------------------------------------------------------------
    def _kalkan(self, saat: int, seviyeler: list, calis: list, var_mak: list, bat_istenen: float):
        """Kalkanları uygular. Dönüş: (seviyeler, calis, bat_istenen, zorunlu_net_kw)."""
        seviyeler, calis = list(seviyeler), list(calis)
        taban_sev = [0] * self._n_ev
        taban_cal = [False] * self._n_mak
        if self._teslim_kalkani:
            for p, v in enumerate(self._ev_var[saat]):
                if v >= 0:
                    taban_sev[p] = ev_zorunlu_seviye(
                        self._ev_kalan[v], self._araclar[v].ayrilis_saat - saat, self._cfg.ev)
            for m in range(self._n_mak):
                taban_cal[m] = var_mak[m] and self._mak_zorunlu(m, saat)
            seviyeler = [max(s, t) for s, t in zip(seviyeler, taban_sev)]
            calis = [c or t for c, t in zip(calis, taban_cal)]

        tuk, ges = self._tuk[saat], self._ges[saat]
        zorunlu_net = tuk - ges + self._esnek_kw(saat, taban_sev, taban_cal, var_mak)
        if not self._tepe_kalkani:
            return seviyeler, calis, bat_istenen, zorunlu_net

        desarj = self._batarya.uygula(self._soc, bat_istenen).desarj_bus_kw if bat_istenen > 0.0 else 0.0
        limit = max(self._tepe, zorunlu_net - desarj)
        net = tuk - ges - desarj + self._esnek_kw(saat, seviyeler, calis, var_mak)
        if net > limit + _TOL:
            # Kritik olmayan esnek yükleri, teslim payı en çok olandan başlayarak kıs.
            adaylar = []
            for p, v in enumerate(self._ev_var[saat]):
                if v >= 0 and seviyeler[p] > taban_sev[p]:
                    a = self._araclar[v]
                    pay = (a.ayrilis_saat - saat) - self._ev_kalan[v] / (self._ev_guc * self._ev_verim)
                    adaylar.append((-pay, 0, p))
            for m in range(self._n_mak):
                if calis[m] and var_mak[m] and not taban_cal[m]:
                    h = self._hazir_isler(m, saat)
                    pay = (h[0][2] - saat) - sum(j[0] for j in h)
                    adaylar.append((-pay, 1, m))
            adaylar.sort()
            for _, tip, i in adaylar:
                if net <= limit + _TOL:
                    break
                if tip == 0:
                    while seviyeler[i] > taban_sev[i] and net > limit + _TOL:
                        seviyeler[i] -= 1
                        net = tuk - ges - desarj + self._esnek_kw(saat, seviyeler, calis, var_mak)
                else:
                    calis[i] = False
                    net = tuk - ges - desarj + self._esnek_kw(saat, seviyeler, calis, var_mak)
        if bat_istenen < 0.0:
            izin = limit - net
            if -bat_istenen > izin:
                bat_istenen = 0.0 - (izin if izin > 0.0 else 0.0)
        return seviyeler, calis, bat_istenen, zorunlu_net

    def step(self, eylem) -> tuple[IsyeriGozlem, float, bool]:
        """Bir saatlik eylemi uygular; (yeni_gozlem, odul, bitti) döndürür.

        Hata durumlarında istisna fırlatılır ve ortam durumu DEĞİŞMEZ (önce her şey hesaplanır,
        geçerliyse durum tek seferde yazılır).
        """
        if self._bitti:
            raise BolumBittiHatasi("Bölüm bitti; step() için önce reset() çağırın")
        ev_s, mak_c, bat, dep = _eylem_coz(eylem, self._n_ev, len(self._ev_oran), self._n_mak, self._n_depo)

        saat = self._saat
        tuketim, ges, gercek_fiyat = self._tuk[saat], self._ges[saat], self._gfiyat[saat]
        hazir = [self._hazir_isler(m, saat) for m in range(self._n_mak)]
        var_mak = [bool(h) for h in hazir]

        # 1) Kalkan
        istenen = BATARYA_SEVIYELERI[bat] * self._p_max
        ev_s, mak_c, istenen, zorunlu_net = self._kalkan(saat, ev_s, mak_c, var_mak, istenen)

        # 2) Esnek yük fiziği
        ev_kw = 0.0
        verilen: dict[int, float] = {}
        for p, v in enumerate(self._ev_var[saat]):
            if v >= 0:
                cek = self._ev_cek(v, ev_s[p])
                ev_kw += cek
                verilen[v] = cek * self._ev_verim
        mk_kw = 0.0
        calisan = []
        for m in range(self._n_mak):
            c = mak_c[m] and var_mak[m]
            calisan.append(c)
            mk_kw += self._mak_guc[m] if c else self._bekleme

        # 2b) Soğuk depo fiziği
        depo_kw = 0.0
        t_depo_yeni = self._t_depo
        depo_ceza = 0.0
        sapma = 0.0
        if self._depo:
            d = self._dcfg
            if dep < 0:
                dep = depo_kontrolcu(self._t_depo, self._tdis[saat], d.t_hedef, saat, self._hs, d)
            depo_kw = d.seviyeler[dep] * d.p_max_kw
            t_depo_yeni = depo_adim(self._t_depo, self._tdis[saat], depo_kw, saat, self._hs, d)
            sapma = depo_ihlal(t_depo_yeni, d)
            depo_ceza = d.ceza_tl_c_saat * sapma

        # 3) Batarya ve güç dengesi
        b = self._batarya.uygula(self._soc, istenen)
        net = tuketim + ev_kw + mk_kw + depo_kw + b.sarj_bus_kw - ges - b.desarj_bus_kw
        cekis = net if net > 0.0 else 0.0
        satis = -net if net < 0.0 else 0.0

        # 4) Maliyet bileşenleri (GERÇEK fiyatla)
        fatura = cekis * gercek_fiyat - satis * self._satis_fiyati
        yeni_tepe, demant = self._tarife.demant_artim_cezasi(self._tepe, cekis)
        yipranma = b.yipranma_tl

        ev_ceza = 0.0
        eksikler = []
        for v in self._ayrilan[saat]:
            eksik = self._ev_kalan[v] - verilen.get(v, 0.0)
            eksik = eksik if eksik > 1e-6 else 0.0
            eksikler.append((v, eksik))
            ev_ceza += self._ev_ceza * eksik
        gec_say = sum(1 for m in range(self._n_mak)
                      if any(j[0] > 0 and j[2] <= saat for j in self._isler[m]))
        gec_ceza = self._gec_ceza * gec_say

        toplam = fatura + demant + yipranma + ev_ceza + gec_ceza + depo_ceza
        odul = -(toplam + (self._dem_carpan - 1.0) * demant)
        if self._odul_goreli:
            odul = -((fatura - self._fatura_ref[saat]) + self._dem_carpan * demant
                     + self._yip_carpan * yipranma + ev_ceza + gec_ceza + depo_ceza)

        if not all(math.isfinite(x) for x in (fatura, demant, yipranma, ev_ceza, gec_ceza, odul, b.yeni_soc)):
            raise MaliyetHatasi(f"Sonlu olmayan maliyet: fatura={fatura}, demant={demant}, "
                                f"yipranma={yipranma}, ev_ceza={ev_ceza}, gecikme={gec_ceza}")

        # 5) Atomik güncelleme
        for v, e in verilen.items():
            self._ev_kalan[v] -= e
        for v, eksik in eksikler:
            self._ist["ev_hizmet"] += 1
            self._ist["ev_eksik_kwh"] += eksik
            if eksik <= 0.0:
                self._ist["ev_hedefe_ulasan"] += 1
        self._ist["ev_verilen_kwh"] += sum(verilen.values())
        self._ist["makine_gecikme_saat"] += gec_say
        for m in range(self._n_mak):
            if calisan[m]:
                is_ = hazir[m][0]          # EDF: teslimi en yakın hazır iş
                is_[0] -= 1
                self._ist["makine_calisma_saat"] += 1
                if is_[0] <= 0:
                    self._ist["is_tamamlanan"] += 1
        self._soc = b.yeni_soc
        self._t_depo = t_depo_yeni
        self._ist["depo_kwh"] += depo_kw
        if sapma > 0.0:
            self._ist["depo_ihlal_saat"] += 1
            self._ist["depo_ihlal_c_saat"] += sapma
        self._t_depo_ceza += depo_ceza
        self._tepe = yeni_tepe
        self._adim += 1
        self._saat = saat + 1
        self._t_fatura += fatura
        self._t_demant += demant
        self._t_yipranma += yipranma
        self._t_ev_ceza += ev_ceza
        self._t_gec_ceza += gec_ceza
        self._t_fatura_ref += self._fatura_ref[saat]
        bitti = self._adim >= _GUN_SAATI
        self._bitti = bitti

        self.son_bilgi = {
            "cekis_kw": cekis, "satis_kw": satis, "tuketim_kw": tuketim, "ges_kw": ges,
            "ev_kw": ev_kw, "makine_kw": mk_kw, "depo_kw": depo_kw, "depo_sicaklik": t_depo_yeni,
            "depo_ceza_tl": depo_ceza,
            "batarya_kw": b.uygulanan_kw, "istenen_kw": b.istenen_kw, "kisitlandi": b.kisitlandi,
            "fatura_tl": fatura, "demant_tl": demant, "yipranma_tl": yipranma,
            "ev_ceza_tl": ev_ceza, "gecikme_ceza_tl": gec_ceza,
            "gercek_fiyat": gercek_fiyat, "tepe_kw": yeni_tepe, "soc": b.yeni_soc,
            "zorunlu_net_kw": zorunlu_net, "ev_seviye": tuple(ev_s), "makine_calisan": tuple(calisan),
        }
        if bitti:
            if self._gun.ay_gunu == self._ay_uzunlugu - 1:
                self.son_bilgi["ay_sonu_demant_bedeli"] = self._tarife.ay_sonu_demant_bedeli(yeni_tepe)
            return self._gozlem(_GUN_SAATI), odul, True
        return self._gozlem(self._saat), odul, False

    def bolum_ozeti(self) -> dict:
        """Gün toplamları: maliyet bileşenleri (TL) ve hizmet kalitesi metrikleri."""
        i = self._ist
        hizmet = i["ev_hizmet"]
        return {
            "fatura": self._t_fatura,
            "demant": self._t_demant,
            "yipranma": self._t_yipranma,
            "ev_ceza": self._t_ev_ceza,
            "gecikme_ceza": self._t_gec_ceza,
            "depo_ceza": self._t_depo_ceza,
            "toplam": (self._t_fatura + self._t_demant + self._t_yipranma
                       + self._t_ev_ceza + self._t_gec_ceza + self._t_depo_ceza),
            "fatura_referans": self._t_fatura_ref,
            "ev_gelen": i["ev_gelen"], "ev_reddedilen": i["ev_reddedilen"],
            "ev_hizmet": hizmet, "ev_hedefe_ulasan": i["ev_hedefe_ulasan"],
            "ev_hedef_orani": (i["ev_hedefe_ulasan"] / hizmet) if hizmet else 1.0,
            "ev_eksik_kwh": i["ev_eksik_kwh"], "ev_istenen_kwh": i["ev_istenen_kwh"],
            "ev_verilen_kwh": i["ev_verilen_kwh"],
            "makine_gecikme_saat": i["makine_gecikme_saat"],
            "is_gelen": i["is_gelen"], "is_tamamlanan": i["is_tamamlanan"],
            "makine_calisma_saat": i["makine_calisma_saat"],
            "depo_kwh": i["depo_kwh"], "depo_ihlal_saat": i["depo_ihlal_saat"],
            "depo_ihlal_c_saat": i["depo_ihlal_c_saat"],
        }
