"""Aşama 2 rakipleri: kontrolsüz, eşik kuralı, EDF zamanlayıcı, MPC (MILP) ve mükemmel bilgili alt sınır.

Politika arayüzü: ``sifirla()`` (gün başında) ve ``eylem(gozlem) -> IsyeriEylemi``. Politikalar
YALNIZCA gözlemi görür (anlık durum + kendi geçmişi). Kalkanlar (``tepe_kalkani``, ``teslim_kalkani``)
dünya yapılandırmasındaki bayraklardır; adil karşılaştırma için kural, EDF, MPC ve (Aşama 3'te) ajan
aynı kalkan ayarıyla çalıştırılır. Kontrolsüz politika kalkansız çalışır (referans).
"""

from __future__ import annotations

import itertools
from dataclasses import replace

import numpy as np

from .batarya import Batarya
from .isyeri_simulator import (
    BATARYA_BEKLE, BATARYA_SEVIYELERI, IsyeriEylemi, IsyeriGozlem, IsyeriOrtami,
)
from .planlayici import planla
from .tarife import Tarife
from .veri_uretici import isyeri_gunleri

BAT_SARJ_TAM, BAT_SARJ_YARIM, BAT_DESARJ_YARIM, BAT_DESARJ_TAM = 0, 1, 3, 4


# ---------------------------------------------------------------------------
# Ortak yardımcılar
# ---------------------------------------------------------------------------
def _en_yakin_batarya(net_kw: float, p_max: float) -> int:
    """+ deşarj / - şarj istenen gücü en yakın ayrık batarya eylemine çevirir."""
    return int(np.argmin([abs(sv * p_max - net_kw) for sv in BATARYA_SEVIYELERI]))


class Politika:
    ad = "politika"

    def sifirla(self) -> None:
        pass

    def eylem(self, g: IsyeriGozlem) -> IsyeriEylemi:
        raise NotImplementedError


class KontrolsuzPolitika(Politika):
    """Araç gelince tam güç, iş hazır olunca çalıştır, batarya beklesin (referans maliyet)."""

    ad = "Kontrolsüz"

    def __init__(self, cfg):
        self._tam = len(cfg.ev.seviyeler) - 1

    def eylem(self, g):
        return IsyeriEylemi((self._tam,) * len(g.ev), (1,) * len(g.makine), BATARYA_BEKLE)


class SaatProgramiPolitikasi(Politika):
    """Mekanik saat programı (zamanlayıcı mantığı): batarya SAATE göre, esnek yükler kendi hâlinde.

    Batarya: ``sarj_bas <= saat < sarj_bit`` aralığında şarj, ``desarj_bas <= saat < desarj_bit`` aralığında
    deşarj, diğer saatlerde bekle. Fiyata, yüke, SoC'ye, teslime bakmaz. Araçlar gelir gelmez tam güçle şarj
    olur, makineler hazır olunca çalışır (Kontrolsüz'ün esnek yük davranışı). Saat pencereleri doğrulama
    akışında ızgara aramasıyla ayarlanır; yani basit kural zayıf bırakılmaz.
    """

    ad = "Saat programı (mekanik kural)"

    def __init__(self, cfg, sarj_bas=0, sarj_bit=6, desarj_bas=17, desarj_bit=21,
                 sarj_idx=BAT_SARJ_YARIM, desarj_idx=BAT_DESARJ_YARIM):
        self.p = dict(sarj_bas=sarj_bas, sarj_bit=sarj_bit, desarj_bas=desarj_bas, desarj_bit=desarj_bit,
                      sarj_idx=sarj_idx, desarj_idx=desarj_idx)
        self._tam = len(cfg.ev.seviyeler) - 1

    def eylem(self, g):
        p, h = self.p, g.saat
        if p["sarj_bas"] <= h < p["sarj_bit"]:
            bat = p["sarj_idx"]
        elif p["desarj_bas"] <= h < p["desarj_bit"]:
            bat = p["desarj_idx"]
        else:
            bat = BATARYA_BEKLE
        return IsyeriEylemi((self._tam,) * len(g.ev), (1,) * len(g.makine), bat)


def _batarya_kurali(g: IsyeriGozlem, ucuz, pahali, sarj_idx, desarj_idx, tepe_orani=0.95) -> int:
    """Eşikli batarya: ucuzda şarj, pahalıda deşarj, tepeye yaklaşan net yükte deşarj."""
    net = g.tuketim_kw - g.ges_kw
    if g.aylik_tepe_kw > 0.0 and net >= tepe_orani * g.aylik_tepe_kw and g.soc > 0.15:
        return BAT_DESARJ_TAM
    if g.gozlenen_fiyat <= ucuz and g.soc < 0.88:
        return sarj_idx
    if g.gozlenen_fiyat >= pahali and g.soc > 0.12:
        return desarj_idx
    return BATARYA_BEKLE


class EsikPolitikasi(Politika):
    """Basit eşik kuralı: ucuzda esnek yükleri çalıştır, pahalıda kıs, bataryayı fiyata göre yönet.

    EV: fiyat <= ucuz -> tam güç, >= pahali -> kapalı, arada yarım güç. Makine: fiyat < pahali ise
    çalıştır. Teslim güvenliği için dünya yapılandırmasındaki ``teslim_kalkani`` kullanılır.
    """

    ad = "Eşik kuralı"

    def __init__(self, cfg, ucuz=2.2, pahali=3.5, sarj_idx=BAT_SARJ_YARIM, desarj_idx=BAT_DESARJ_YARIM):
        self.p = dict(ucuz=ucuz, pahali=pahali, sarj_idx=sarj_idx, desarj_idx=desarj_idx)
        self._tam = len(cfg.ev.seviyeler) - 1
        self._orta = self._tam // 2

    def eylem(self, g):
        f = g.gozlenen_fiyat
        sev = self._tam if f <= self.p["ucuz"] else (0 if f >= self.p["pahali"] else self._orta)
        ev = tuple(0 if e is None else sev for e in g.ev)
        mak = tuple(1 if f < self.p["pahali"] else 0 for _ in g.makine)
        return IsyeriEylemi(ev, mak, _batarya_kurali(g, **self.p))


class EDFPolitikasi(Politika):
    """Öncelikli zamanlayıcı: son teslime en yakın (payı en az) yük önce, bir güç bütçesi altında.

    Her saat adaylar (dolu şarj noktaları, hazır makineler) teslim payına göre sıralanır. Ucuzsa
    (fiyat <= ``esik``) ya da payı ``marj`` saatten azsa yük çalıştırılır; toplam net çekiş
    ``tavan_kw`` değerini aşmayacak şekilde eklenir. Batarya aynı eşikli kuraldır.
    """

    ad = "EDF zamanlayıcı"

    def __init__(self, cfg, esik=2.6, marj=2.0, tavan_kw=150.0, ucuz=2.2, pahali=3.5,
                 sarj_idx=BAT_SARJ_YARIM, desarj_idx=BAT_DESARJ_YARIM):
        self.p = dict(esik=esik, marj=marj, tavan_kw=tavan_kw, ucuz=ucuz, pahali=pahali,
                      sarj_idx=sarj_idx, desarj_idx=desarj_idx)
        self._cfg = cfg
        self._tam = len(cfg.ev.seviyeler) - 1
        self._ev_giris = cfg.ev.nokta_guc_kw * cfg.ev.sarj_verimi

    def eylem(self, g):
        c, p = self._cfg, self.p
        adaylar = []
        for i, e in enumerate(g.ev):
            if e is not None:
                adaylar.append((e.kalan_saat - e.kalan_kwh / self._ev_giris, 0, i, c.ev.nokta_guc_kw))
        for i, m in enumerate(g.makine):
            if m.hazir:
                adaylar.append((m.teslime_saat - m.kalan_saat, 1, i,
                                c.makine.makineler[i].guc_kw - c.makine.bekleme_kw))
        adaylar.sort()
        net = g.tuketim_kw - g.ges_kw + c.makine.bekleme_kw * len(g.makine)
        ev = [0] * len(g.ev)
        mak = [0] * len(g.makine)
        ucuz_mu = g.gozlenen_fiyat <= p["esik"]
        for pay, tip, i, kw in adaylar:
            if (ucuz_mu or pay <= p["marj"]) and (net + kw <= p["tavan_kw"] or pay <= 0.0):
                net += kw
                if tip == 0:
                    ev[i] = self._tam
                else:
                    mak[i] = 1
        return IsyeriEylemi(tuple(ev), tuple(mak),
                            _batarya_kurali(g, p["ucuz"], p["pahali"], p["sarj_idx"], p["desarj_idx"]))


class EDFSaatBataryaPolitikasi(EDFPolitikasi):
    """EDF'nin yük zamanlaması + SAAT programlı batarya: elle yazılabilecek en güçlü kural.

    Esnek yükler (EV, makine) EDF ile (eşik/marj/tavan), batarya ise ``SaatProgramiPolitikasi``'ndaki gibi
    saat pencereleriyle yönetilir. Tüm parametreler doğrulama akışında birlikte ayarlanır.
    """

    ad = "EDF + saat bataryası (kural)"

    def __init__(self, cfg, esik=3.4, marj=4.0, tavan_kw=175.0, sarj_bas=2, sarj_bit=5, desarj_bas=16,
                 desarj_bit=22, sarj_idx=BAT_SARJ_TAM, desarj_idx=BAT_DESARJ_YARIM):
        super().__init__(cfg, esik=esik, marj=marj, tavan_kw=tavan_kw)
        self.b = dict(sarj_bas=sarj_bas, sarj_bit=sarj_bit, desarj_bas=desarj_bas, desarj_bit=desarj_bit,
                      sarj_idx=sarj_idx, desarj_idx=desarj_idx)

    def eylem(self, g):
        e = super().eylem(g)
        b, h = self.b, g.saat
        if b["sarj_bas"] <= h < b["sarj_bit"]:
            bat = b["sarj_idx"]
        elif b["desarj_bas"] <= h < b["desarj_bit"]:
            bat = b["desarj_idx"]
        else:
            bat = BATARYA_BEKLE
        return e._replace(batarya=bat)


class EDFBilgiPolitikasi(EDFPolitikasi):
    """EDF'nin gün-öncesi fiyat bilgisi kullanan sürümü (bilgi_seviyesi >= 1).

    Mutlak TL eşikleri yerine, önümüzdeki 24 saatin fiyat tahmininin YÜZDELİKLERİ kullanılır:
    "şimdiki fiyat, sonraki 24 saatin en ucuz yüzde ``q``'sunda mı?" Batarya da aynı şekilde
    (``ucuz_q`` altında şarj, ``pahali_q`` üstünde deşarj). Gelecek araç varışını kullanmaz
    (bilgi_seviyesi 2'de de aynı davranır): elle yazılan kuralın bunu kullanmanın doğal bir yolu yoktur.
    """

    ad = "EDF + gün-öncesi (kural)"

    def __init__(self, cfg, q=0.4, marj=3.0, tavan_kw=175.0, ucuz_q=0.25, pahali_q=0.75,
                 sarj_idx=BAT_SARJ_YARIM, desarj_idx=BAT_DESARJ_YARIM):
        super().__init__(cfg, esik=0.0, marj=marj, tavan_kw=tavan_kw, ucuz=0.0, pahali=0.0,
                         sarj_idx=sarj_idx, desarj_idx=desarj_idx)
        self.q = dict(q=q, ucuz_q=ucuz_q, pahali_q=pahali_q)

    def eylem(self, g):
        if g.fiyat_tahmini is None:
            raise ValueError("EDFBilgiPolitikasi için bilgi_seviyesi >= 1 gerekir")
        qs = np.quantile(g.fiyat_tahmini, (self.q["q"], self.q["ucuz_q"], self.q["pahali_q"]))
        self.p["esik"], self.p["ucuz"], self.p["pahali"] = float(qs[0]), float(qs[1]), float(qs[2])
        return super().eylem(g)


class MPCPolitikasi(Politika):
    """Tahmin + optimizasyon: her saat 24 saatlik MILP planı kurar, ilk saatin kararını uygular.

    Bilgi düzeyi (a): yalnızca anlık gözlem + bugünkü geçmiş. Tahminler: sabit yük = hafta içi/sonu
    nominal profili (hangisi olduğu mevcut tüketimden anlaşılır); GES = nominal güneşli profil,
    şimdiki orana ölçekli; fiyat = tarife * (bugün şimdiye kadar gözlenen ortalama oran);
    yarın için oran 1. Gelecek EV varışları BİLİNMEZ (yalnız şu an bağlı araçlar planlanır); makine
    işleri nominal şablondan beklenir.
    """

    ad = "MPC (MILP)"

    def __init__(self, cfg, ufuk=24, terminal_deger=2.0, zaman_siniri=5.0):
        self._cfg = cfg
        self._tarife = Tarife(cfg.tarife)
        self._ufuk = ufuk
        self._terminal = terminal_deger
        self._zs = zaman_siniri
        o = cfg.ortam
        self._hi = np.asarray(o.tuketim_hafta_ici, float)
        self._hs = np.asarray(o.tuketim_hafta_sonu, float)
        self._ges = np.asarray(o.ges_gunesli, float)
        self._fiyat0 = np.array([self._tarife.alis_fiyati(h) for h in range(24)])
        self._oranlar: list[float] = []
        self._tam = len(cfg.ev.seviyeler) - 1
        self.cozum_hatalari = 0

    def sifirla(self):
        self._oranlar = []

    def eylem(self, g):
        c = self._cfg
        H, saat = self._ufuk, g.saat
        if saat == 0:
            self._oranlar = []
        self._oranlar.append(float(np.clip(g.gozlenen_fiyat / self._fiyat0[saat], 0.5, 2.0)))
        carpan = float(np.mean(self._oranlar))
        profil = self._hi if abs(g.tuketim_kw - self._hi[saat]) <= abs(g.tuketim_kw - self._hs[saat]) else self._hs
        ges_olcek = (g.ges_kw / self._ges[saat]) if self._ges[saat] > 20.0 else 0.85
        ges_olcek = float(np.clip(ges_olcek, 0.3, 1.2))
        hod = [(saat + k) % 24 for k in range(H)]
        net_taban = np.array([profil[h] - self._ges[h] * ges_olcek for h in hod])
        net_taban[0] = g.tuketim_kw - g.ges_kw
        fiyat = np.array([self._fiyat0[h] * (carpan if (saat + k) < 24 else 1.0) for k, h in enumerate(hod)])
        fiyat[0] = g.gozlenen_fiyat
        if g.fiyat_tahmini is not None:                   # bilgi_seviyesi >= 1: gün-öncesi fiyat
            fiyat[1:] = np.asarray(g.fiyat_tahmini[1:H], float)

        araclar = [dict(varis=0, ayrilis=e.kalan_saat, kalan=e.kalan_kwh) for e in g.ev if e is not None]
        if g.varis_tahmini is not None:                   # bilgi_seviyesi 2: beklenen araçlar (sanal)
            ort_enerji = 0.5 * (sum(c.ev.hedef_soc_aralik) - sum(c.ev.varis_soc_aralik)) * c.ev.arac_kapasite_kwh
            ort_kalis = 0.5 * sum(c.ev.kalis_saat_aralik)
            for k in range(1, H):
                for _ in range(int(round(g.varis_tahmini[k]))):
                    araclar.append(dict(varis=k, ayrilis=min(H, int(k + ort_kalis)), kalan=ort_enerji))
        idx_ev = [i for i, e in enumerate(g.ev) if e is not None]
        isler = []
        for i, m in enumerate(g.makine):
            spec = c.makine.makineler[i]
            if m.hazir:
                isler.append(dict(makine=i, hazir=0, teslim=m.teslime_saat, kalan=m.kalan_saat))
            for gun_ofset in (0, 24):                     # beklenen (henüz hazır olmayan) nominal işler
                hz = spec.hazir_saat + gun_ofset - saat
                if hz > 0 and hz < H:
                    isler.append(dict(makine=i, hazir=hz, teslim=spec.teslim_saat + gun_ofset - saat,
                                      kalan=spec.is_saat))
        r = planla(H=H, net_taban=net_taban, fiyat=fiyat, satis_fiyati=self._tarife.satis_fiyati(),
                   tepe0=g.aylik_tepe_kw, soc0=g.soc, bat=c.batarya,
                   birim_demant=c.tarife.birim_demant_fiyati, araclar=araclar, isler=isler,
                   makine_guc=[m.guc_kw for m in c.makine.makineler], bekleme_kw=c.makine.bekleme_kw,
                   ev_cfg=c.ev, ev_ceza=c.ev.ceza_tl_kwh, gecikme_ceza=c.makine.gecikme_ceza_tl_saat,
                   terminal_deger=self._terminal, gecikmeye_izin=True, tam_sayi=True,
                   zaman_siniri=self._zs)
        if r["durum"] not in (0,) or "ev_guc" not in r:
            self.cozum_hatalari += 1
            return IsyeriEylemi((self._tam,) * len(g.ev), (1,) * len(g.makine), BATARYA_BEKLE)
        seviyeler = c.ev.seviyeler
        ev = [0] * len(g.ev)
        for pv, i in zip(r["ev_guc"], idx_ev):
            oran = pv.get(0, 0.0) / c.ev.nokta_guc_kw
            ev[i] = int(np.argmin([abs(oran - s) for s in seviyeler]))
        mak = [0] * len(g.makine)
        for i, mx in enumerate(r["makine"]):
            mak[i] = 1 if mx.get(0, 0.0) >= 0.5 else 0
        bat = _en_yakin_batarya(r["desarj"][0] - r["sarj"][0], c.batarya.p_max_kw)
        return IsyeriEylemi(tuple(ev), tuple(mak), bat)


# ---------------------------------------------------------------------------
# Değerlendirme
# ---------------------------------------------------------------------------
_TOPLANACAK = ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza",
               "ev_hizmet", "ev_hedefe_ulasan", "ev_reddedilen", "ev_eksik_kwh",
               "makine_gecikme_saat", "is_gelen", "is_tamamlanan")


def degerlendir(politika: Politika, cfg, gunler) -> dict:
    """Politikayı ``gunler`` (ardışık, 0'dan başlayan) üzerinde oynar; günlük ortalama sonuçları döndürür.

    ``cfg`` politikanın çalışacağı dünya ayarıdır (kalkan bayrakları dahil). Dönüş: dict
    (TL/gün bileşenleri, hizmet kalitesi metrikleri, ``tepe_kw`` = ay başına tepe ortalaması).
    """
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gunler)
    top = {k: 0.0 for k in _TOPLANACAK}
    gunluk = []
    tepeler = {}
    for d in range(len(gunler)):
        gz = env.reset(d)
        politika.sifirla()
        while True:
            gz, _, bitti = env.step(politika.eylem(gz))
            if bitti:
                break
        oz = env.bolum_ozeti()
        gunluk.append(oz["toplam"])
        for k in _TOPLANACAK:
            top[k] += oz[k]
        tepeler[gunler[d].gun_indeksi // cfg.ortam.ay_uzunlugu_gun] = env.aylik_tepe_kw
    n = len(gunler)
    sonuc = {k: (v / n if k in ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza") else v)
             for k, v in top.items()}
    sonuc["ev_hedef_orani"] = top["ev_hedefe_ulasan"] / top["ev_hizmet"] if top["ev_hizmet"] else 1.0
    sonuc["is_zamaninda_orani"] = (1.0 - top["makine_gecikme_saat"] / max(1.0, n * len(cfg.makine.makineler) * 24)
                                   if False else None)
    sonuc["tepe_kw"] = float(np.mean(list(tepeler.values())))
    sonuc["gunluk_toplam"] = gunluk
    return sonuc


def esik_ayarla(cfg, dogrulama_gunleri, izgara=None):
    """Eşik kuralının parametrelerini DOĞRULAMA akışında ızgara aramasıyla ayarlar. Dönüş: (en iyi, tablo)."""
    izgara = izgara or dict(ucuz=(1.8, 2.2, 2.6, 3.0), pahali=(3.0, 3.5, 4.0, 4.5),
                            sarj_idx=(BAT_SARJ_TAM, BAT_SARJ_YARIM), desarj_idx=(BAT_DESARJ_YARIM, BAT_DESARJ_TAM))
    return _izgara_ara(lambda **p: EsikPolitikasi(cfg, **p), cfg, dogrulama_gunleri, izgara)


def saat_programi_ayarla(cfg, dogrulama_gunleri, izgara=None):
    """Saat programının şarj/deşarj saat pencerelerini DOĞRULAMA akışında ızgara aramasıyla ayarlar."""
    izgara = izgara or dict(sarj_bas=(0, 1, 2, 22), sarj_bit=(5, 6, 7), desarj_bas=(16, 17, 18),
                            desarj_bit=(20, 21, 22), sarj_idx=(BAT_SARJ_TAM, BAT_SARJ_YARIM),
                            desarj_idx=(BAT_DESARJ_YARIM, BAT_DESARJ_TAM))
    return _izgara_ara(lambda **p: SaatProgramiPolitikasi(cfg, **p), cfg, dogrulama_gunleri, izgara)


def edf_ayarla(cfg, dogrulama_gunleri, izgara=None):
    """EDF zamanlayıcının parametrelerini DOĞRULAMA akışında ızgara aramasıyla ayarlar."""
    izgara = izgara or dict(esik=(2.2, 2.8, 3.4), marj=(1.0, 2.0, 4.0), tavan_kw=(130.0, 150.0, 175.0, 200.0),
                            ucuz=(2.0, 2.6), pahali=(3.5, 4.0))
    return _izgara_ara(lambda **p: EDFPolitikasi(cfg, **p), cfg, dogrulama_gunleri, izgara)


def _izgara_ara(fabrika, cfg, gunler, izgara):
    adlar = list(izgara)
    en_iyi, tablo = None, []
    for degerler in itertools.product(*(izgara[a] for a in adlar)):
        p = dict(zip(adlar, degerler))
        if "ucuz" in p and "pahali" in p and p["ucuz"] >= p["pahali"]:
            continue
        s = degerlendir(fabrika(**p), cfg, gunler)
        tablo.append({**p, "toplam": s["toplam"], "ev_hedef_orani": s["ev_hedef_orani"]})
        if en_iyi is None or s["toplam"] < en_iyi[1]:
            en_iyi = (p, s["toplam"])
    return en_iyi[0], tablo


# ---------------------------------------------------------------------------
# Üst sınır: mükemmel bilgili (günün tamamını bilen) LP gevşetmesi, ay ay
# ---------------------------------------------------------------------------
def ust_sinir(cfg, gunler, zaman_siniri=120.0) -> dict:
    """Mükemmel bilgili alt maliyet sınırı (TL/gün).

    Her ay (``ay_uzunlugu_gun`` gün) tek LP: gerçek fiyat, yük, GES, araç ve iş verisi bilinir; makine
    çalışması gevşetilmiştir (kesirli), yıpranma teğetlerle alttan yaklaşılmıştır. Bu yüzden hiçbir
    gerçek politika bu değerin altına inemez (hedef değil, tavan). Aylar SoC ile zincirlenir; tepe
    her ay sıfırlanır. Reddedilen araçlar dünyadan bağımsız olduğu için dışarıdadır.
    """
    L = cfg.ortam.ay_uzunlugu_gun
    tarife = Tarife(cfg.tarife)
    soc = cfg.batarya.soc_baslangic
    toplam, gun_say, tepeler = 0.0, 0, []
    for bas in range(0, len(gunler), L):
        ay = gunler[bas:bas + L]
        H = 24 * len(ay)
        net = np.concatenate([g.tuketim_kw - g.ges_kw for g in ay])
        fiyat = np.concatenate([g.gercek_fiyat for g in ay])
        araclar, isler = [], []
        for i, g in enumerate(ay):
            for a in g.araclar:
                if a.nokta >= 0:
                    araclar.append(dict(varis=24 * i + a.varis_saat, ayrilis=24 * i + a.ayrilis_saat,
                                        kalan=a.enerji_kwh))
            for mi, j in enumerate(g.isler):
                if j is not None:
                    isler.append(dict(makine=mi, hazir=24 * i + j.hazir_saat, teslim=24 * i + j.teslim_saat,
                                      kalan=j.saat))
        r = planla(H=H, net_taban=net, fiyat=fiyat, satis_fiyati=tarife.satis_fiyati(), tepe0=0.0, soc0=soc,
                   bat=cfg.batarya, birim_demant=cfg.tarife.birim_demant_fiyati, araclar=araclar, isler=isler,
                   makine_guc=[m.guc_kw for m in cfg.makine.makineler], bekleme_kw=cfg.makine.bekleme_kw,
                   ev_cfg=cfg.ev, ev_ceza=cfg.ev.ceza_tl_kwh, gecikme_ceza=cfg.makine.gecikme_ceza_tl_saat,
                   terminal_deger=0.0, gecikmeye_izin=False, tam_sayi=False, zaman_siniri=zaman_siniri)
        if r["durum"] != 0:
            raise RuntimeError(f"Üst sınır LP çözülemedi (durum={r['durum']})")
        toplam += r["hedef"]
        gun_say += len(ay)
        tepeler.append(r["tepe"])
        soc = r["soc"][-1]
    return {"toplam": toplam / gun_say, "tepe_kw": float(np.mean(tepeler))}
