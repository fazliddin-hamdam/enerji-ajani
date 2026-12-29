"""Gerçek veri dünyası (v4) rakipleri, değerlendirme ve üst sınır.

* ``AkilliKuralPolitikasi``: elle yazılmış referans kural (v4.0 sürümü; sonradan güçlendirilmedi). Yükler EDF ile
  (teslimi en yakın önce, gün öncesi fiyatın yüzdeliğine göre, güç tavanı altında); batarya bina yükü zirveye
  yaklaşınca deşarj + gün öncesi fiyat yüzdeliği; soğuk depo ucuz saatte ön soğutma, pahalı saatte gevşeme. Tüm parametreler doğrulama yılında (2022) ızgara aramasıyla
  ayarlanır.
* ``MPCGercekPolitikasi``: her saat 24 saatlik MILP. Bildikleri: bugünün gün öncesi fiyatı (yarınınki 14:00'ten
  sonra; öncesinde bugünün aynı saati), GES ve dış sıcaklık (hava tahmini; cömertçe gerçek değer verilir), bina
  yükü tahmini (aynı türden önceki günün ölçümü), şu an bağlı araçlar ve makinelerin bilinen iş şablonu.
  Gelecekte gelecek araçları bilmez.
* ``degerlendir``: gerçek takvim aylarına göre tepe; soğuk depo ölçütleri dahil.
* ``ust_sinir``: her takvim ayı için tek LP; yarını bilen ideal plan (hedef değil, tavan).
"""

from __future__ import annotations

import itertools

import numpy as np

from .batarya import Batarya
from .isyeri_simulator import BATARYA_BEKLE, IsyeriEylemi, IsyeriOrtami
from .planlayici import planla
from .rakipler import (BAT_DESARJ_TAM, BAT_DESARJ_YARIM, BAT_SARJ_TAM, BAT_SARJ_YARIM, EDFBilgiPolitikasi,
                       Politika, _en_yakin_batarya)
from .soguk_depo import DEPO_MODLARI, DEPO_NORMAL, cop, kontrolcu, ortam, ua
from .tarife import Tarife


def depo_eylemi(g, mod: int, cfg) -> int:
    """Seçilen depo modunun (ön soğut / normal / gevşek) hedef sıcaklığını tutan kompresör seviyesi."""
    return kontrolcu(g.depo_sicaklik, g.dis_sicaklik, DEPO_MODLARI[mod], g.saat, bool(g.hafta_sonu), cfg.depo)


def cekis_tahmini(g, e, cfg) -> float:
    """Bu saatin eylemiyle (bataryasız) şebeke çekişi tahmini: bina - GES + araçlar + makineler + depo (kW)."""
    ev = 0.0
    for s, x in zip(e.ev, g.ev):
        if x is not None:
            ev += min(cfg.ev.seviyeler[s] * cfg.ev.nokta_guc_kw, x.kalan_kwh / cfg.ev.sarj_verimi)
    mk = sum(cfg.makine.makineler[i].guc_kw if (c and g.makine[i].hazir) else cfg.makine.bekleme_kw
             for i, c in enumerate(e.makine))
    dp = cfg.depo.seviyeler[e.depo] * cfg.depo.p_max_kw if len(e) > 3 and e.depo >= 0 else 0.0
    return g.tuketim_kw - g.ges_kw + ev + mk + dp


def zirve_bataryasi(g, cekis_kw, esik_orani, cfg, sarj_izni=False) -> int:
    """Zirve kesen batarya (saat saat): çekiş, aylık tepenin ``esik_orani`` katını aşıyorsa aşan kadar deşarj
    (en yakın üst kademe); aşmıyorsa ve ``sarj_izni`` varsa, yeni tepe yaratmayacaksa yarım güçle şarj."""
    p = cfg.batarya.p_max_kw
    esik = esik_orani * g.aylik_tepe_kw
    if g.aylik_tepe_kw > 0.0 and cekis_kw > esik and g.soc > cfg.batarya.soc_min + 0.03:
        return BAT_DESARJ_YARIM if cekis_kw - esik <= 0.5 * p else BAT_DESARJ_TAM
    if sarj_izni and g.soc < 0.88 and cekis_kw + 0.5 * p <= max(esik, 0.0):
        return BAT_SARJ_YARIM
    return BATARYA_BEKLE


class AkilliKuralPolitikasi(EDFBilgiPolitikasi):
    """EDF yük zamanlaması + zirve kesen ve fiyat yüzdeliğine bakan batarya + ön soğutan depo (elle yazılmış)."""

    ad = "Akıllı kural"

    def __init__(self, cfg, q=0.35, marj=4.0, tavan_kw=210.0, ucuz_q=0.15, pahali_q=1.01, tepe_orani=0.92,
                 rezerv_soc=0.5, depo_ucuz_q=0.25, depo_pahali_q=0.75, sarj_idx=BAT_SARJ_YARIM,
                 desarj_idx=BAT_DESARJ_YARIM):
        super().__init__(cfg, q=q, marj=marj, tavan_kw=tavan_kw, ucuz_q=ucuz_q, pahali_q=min(pahali_q, 1.0),
                         sarj_idx=sarj_idx, desarj_idx=desarj_idx)
        self.k = dict(pahali_q=pahali_q, tepe_orani=tepe_orani, rezerv_soc=rezerv_soc,
                      depo_ucuz_q=depo_ucuz_q, depo_pahali_q=depo_pahali_q)
        self._cfg4 = cfg

    def eylem(self, g):
        e = super().eylem(g)                            # yükler (EDF) + eşikler self.p'ye yazılır
        k, f = self.k, g.gozlenen_fiyat
        net = g.tuketim_kw - g.ges_kw                   # yalnız bina - GES (esnek yükler hesaba katılmaz)
        if g.aylik_tepe_kw > 0.0 and net >= k["tepe_orani"] * g.aylik_tepe_kw and g.soc > 0.15:
            bat = BAT_DESARJ_TAM                        # zirve kesme önce gelir
        elif f <= self.p["ucuz"] and g.soc < 0.88:
            bat = self.p["sarj_idx"]
        elif g.soc < k["rezerv_soc"] and f <= float(np.median(g.fiyat_tahmini)):
            bat = BAT_SARJ_YARIM                        # zirve kesmek için rezervi ortalamanın altındaki saatte doldur
        elif k["pahali_q"] <= 1.0 and f >= self.p["pahali"] and g.soc > max(0.12, k["rezerv_soc"]):
            bat = self.p["desarj_idx"]
        else:
            bat = BATARYA_BEKLE
        mod = DEPO_NORMAL
        if g.depo_sicaklik is not None and k["depo_ucuz_q"] is not None:
            qu, qp = np.quantile(g.fiyat_tahmini, (k["depo_ucuz_q"], k["depo_pahali_q"]))
            mod = 0 if f <= qu else (2 if f >= qp else DEPO_NORMAL)
        dep = depo_eylemi(g, mod, self._cfg4) if g.depo_sicaklik is not None else -1
        return IsyeriEylemi(e.ev, e.makine, bat, dep)


class MPCGercekPolitikasi(Politika):
    """24 saatlik MILP (receding horizon), gerçek veri dünyası için. ``gun_basla(bugun, yarin)`` ile beslenir."""

    ad = "MPC (optimizasyon)"

    def __init__(self, cfg, ufuk=24, terminal_deger=2.0, depo_terminal=60.0, zaman_siniri=5.0):
        self._cfg = cfg
        self._tarife = Tarife(cfg.tarife)
        self._H, self._terminal, self._dterm, self._zs = ufuk, terminal_deger, depo_terminal, zaman_siniri
        self._tam = len(cfg.ev.seviyeler) - 1
        self._bugun = self._yarin = None
        self.cozum_hatalari = 0

    def gun_basla(self, bugun, yarin):
        self._bugun, self._yarin = bugun, yarin

    def eylem(self, g):
        c, H, saat = self._cfg, self._H, g.saat
        b, y = self._bugun, self._yarin
        iki = lambda a, z: np.concatenate([np.asarray(a, float), np.asarray(z, float)])[saat:saat + H]
        bina = iki(b.tuketim_tahmini, y.tuketim_tahmini)
        ges = iki(b.ges_kw, y.ges_kw)
        tdis = iki(b.dis_sicaklik, y.dis_sicaklik)
        net_taban = bina - ges
        net_taban[0] = g.tuketim_kw - g.ges_kw
        fiyat = np.asarray(g.fiyat_tahmini[:H], float)
        araclar = [dict(varis=0, ayrilis=e.kalan_saat, kalan=e.kalan_kwh) for e in g.ev if e is not None]
        idx_ev = [i for i, e in enumerate(g.ev) if e is not None]
        isler = []
        for i, m in enumerate(g.makine):
            spec = c.makine.makineler[i]
            if m.hazir:
                isler.append(dict(makine=i, hazir=0, teslim=m.teslime_saat, kalan=m.kalan_saat))
            for ofs in (0, 24):
                hz = spec.hazir_saat + ofs - saat
                if 0 < hz < H:
                    isler.append(dict(makine=i, hazir=hz, teslim=spec.teslim_saat + ofs - saat, kalan=spec.is_saat))
        depo = None
        if g.depo_sicaklik is not None:
            d = c.depo
            hs = [bool(b.hafta_sonu)] * (24 - saat) + [bool(y.hafta_sonu)] * saat
            hod = [(saat + k) % 24 for k in range(H)]
            depo = dict(cfg=d, t0=g.depo_sicaklik, terminal=self._dterm,
                        ua=[ua(h, s, d) for h, s in zip(hod, hs)], ortam=[ortam(t, d) for t in tdis],
                        cop=[cop(t, d) for t in tdis])
        r = planla(H=H, net_taban=net_taban, fiyat=fiyat, satis_fiyati=self._tarife.satis_fiyati(),
                   tepe0=g.aylik_tepe_kw, soc0=g.soc, bat=c.batarya, birim_demant=c.tarife.birim_demant_fiyati,
                   araclar=araclar, isler=isler, makine_guc=[m.guc_kw for m in c.makine.makineler],
                   bekleme_kw=c.makine.bekleme_kw, ev_cfg=c.ev, ev_ceza=c.ev.ceza_tl_kwh,
                   gecikme_ceza=c.makine.gecikme_ceza_tl_saat, terminal_deger=self._terminal,
                   gecikmeye_izin=True, tam_sayi=True, zaman_siniri=self._zs, depo=depo)
        if r["durum"] != 0 or "ev_guc" not in r:
            self.cozum_hatalari += 1
            return IsyeriEylemi((self._tam,) * len(g.ev), (1,) * len(g.makine), BATARYA_BEKLE, -1)
        ev = [0] * len(g.ev)
        giris = c.ev.nokta_guc_kw * c.ev.sarj_verimi
        for pv, i in zip(r["ev_guc"], idx_ev):
            # Planın kesirli gücü en yakın kademeye yuvarlanır; araç sıkışıksa (kalan süre, tam güçle gereken
            # süreye 1 saatten az pay bırakıyorsa) YUKARI yuvarlanır ki yarım kalmasın.
            oran = pv.get(0, 0.0) / c.ev.nokta_guc_kw
            e = g.ev[i]
            if e.kalan_saat - e.kalan_kwh / giris <= 1.0:
                ev[i] = next((j for j, s in enumerate(c.ev.seviyeler) if s >= oran - 1e-6), self._tam)
            else:
                ev[i] = int(np.argmin([abs(oran - s) for s in c.ev.seviyeler]))
        mak = [1 if mx.get(0, 0.0) >= 0.5 else 0 for mx in r["makine"]]
        bat = _en_yakin_batarya(r["desarj"][0] - r["sarj"][0], c.batarya.p_max_kw)
        dep = -1
        if depo is not None:
            oran = r["depo_kw"][0] / c.depo.p_max_kw
            dep = int(np.argmin([abs(oran - s) for s in c.depo.seviyeler]))
        return IsyeriEylemi(tuple(ev), tuple(mak), bat, dep)


_TOPLA = ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "depo_ceza", "fatura_referans",
          "ev_hizmet", "ev_hedefe_ulasan", "ev_reddedilen", "ev_gelen", "ev_eksik_kwh", "ev_istenen_kwh",
          "makine_gecikme_saat", "is_gelen", "is_tamamlanan", "depo_kwh", "depo_ihlal_saat", "depo_ihlal_c_saat")
_ORT = ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza", "depo_ceza", "fatura_referans",
        "ev_eksik_kwh", "makine_gecikme_saat", "depo_kwh", "depo_ihlal_saat")


def degerlendir(politika, cfg, gunler, saatlik: bool = False) -> dict:
    """Politikayı ardışık ``gunler`` üzerinde oynar. Dönüş: günlük ortalamalar, hizmet ölçütleri, aylık tepe
    ortalaması (``tepe_kw``), günlük toplamlar; ``saatlik`` ise saat saat son_bilgi kayıtları."""
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gunler)
    top = {k: 0.0 for k in _TOPLA}
    gunluk, kayit, tepe = [], [], {}
    for d, gun in enumerate(gunler):
        gz = env.reset(d)
        politika.sifirla()
        if hasattr(politika, "gun_basla"):
            politika.gun_basla(gun, gunler[d + 1] if d + 1 < len(gunler) else gun)
        for _ in range(24):
            gz, _, _ = env.step(politika.eylem(gz))
            if saatlik:
                kayit.append(dict(env.son_bilgi))
        oz = env.bolum_ozeti()
        gunluk.append(oz["toplam"])
        for k in _TOPLA:
            top[k] += oz[k]
        tepe[gun.ay_anahtari] = env.aylik_tepe_kw
    n = len(gunler)
    s = {k: (v / n if k in _ORT else v) for k, v in top.items()}
    s["ev_hedef_orani"] = top["ev_hedefe_ulasan"] / top["ev_hizmet"] if top["ev_hizmet"] else 1.0
    s["tepe_kw"] = float(np.mean(list(tepe.values())))
    s["gunluk_toplam"] = gunluk
    if saatlik:
        s["saatlik"] = kayit
    return s


def izgara(iz: dict) -> list[dict]:
    ad = list(iz)
    return [dict(zip(ad, d)) for d in itertools.product(*(iz[k] for k in ad))]


IZ_SAAT = dict(sarj_bas=(0, 1, 2, 10), sarj_bit=(5, 6, 14), desarj_bas=(16, 17, 18), desarj_bit=(20, 22),
               sarj_idx=(BAT_SARJ_TAM, BAT_SARJ_YARIM), desarj_idx=(BAT_DESARJ_YARIM, BAT_DESARJ_TAM))
IZ_AKILLI = dict(q=(0.2, 0.35, 0.5), marj=(2.0, 4.0, 6.0), tavan_kw=(180.0, 210.0, 240.0), ucuz_q=(0.1, 0.25),
                 pahali_q=(0.85, 1.01), tepe_orani=(0.85, 0.95), rezerv_soc=(0.3, 0.6),
                 depo_ucuz_q=(None, 0.25))


def saat_izgarasi() -> list[dict]:
    """Saat programı ızgarası + "batarya kullanma" seçeneği (gerçek fiyat farkı yıpranmayı karşılamayabilir)."""
    out = [p for p in izgara(IZ_SAAT) if p["sarj_bas"] < p["sarj_bit"]]
    return out + [dict(sarj_bas=0, sarj_bit=0, desarj_bas=0, desarj_bit=0, sarj_idx=BAT_SARJ_YARIM,
                       desarj_idx=BAT_DESARJ_YARIM)]


def ust_sinir(cfg, gunler, zaman_siniri=300.0) -> dict:
    """Mükemmel bilgili alt maliyet sınırı (TL/gün): her takvim ayı tek LP; SoC ve depo sıcaklığı zincirlenir."""
    tarife = Tarife(cfg.tarife)
    d = cfg.depo
    soc, t_depo = cfg.batarya.soc_baslangic, d.t_baslangic
    toplam, tepeler = 0.0, []
    aylar: dict = {}
    for gun in gunler:
        aylar.setdefault(gun.ay_anahtari, []).append(gun)
    for ay in aylar.values():
        H = 24 * len(ay)
        net = np.concatenate([gg.tuketim_kw - gg.ges_kw for gg in ay])
        fiyat = np.concatenate([gg.gercek_fiyat for gg in ay])
        tdis = np.concatenate([gg.dis_sicaklik for gg in ay])
        araclar, isler, uas = [], [], []
        for i, gg in enumerate(ay):
            for a in gg.araclar:
                if a.nokta >= 0:
                    araclar.append(dict(varis=24 * i + a.varis_saat, ayrilis=24 * i + a.ayrilis_saat, kalan=a.enerji_kwh))
            for mi, j in enumerate(gg.isler):
                if j is not None:
                    isler.append(dict(makine=mi, hazir=24 * i + j.hazir_saat, teslim=24 * i + j.teslim_saat, kalan=j.saat))
            uas += [ua(h, bool(gg.hafta_sonu), d) for h in range(24)]
        depo = (dict(cfg=d, t0=t_depo, terminal=0.0, ua=uas, ortam=[ortam(t, d) for t in tdis],
                     cop=[cop(t, d) for t in tdis]) if d.etkin else None)
        r = planla(H=H, net_taban=net, fiyat=fiyat, satis_fiyati=tarife.satis_fiyati(), tepe0=0.0, soc0=soc,
                   bat=cfg.batarya, birim_demant=cfg.tarife.birim_demant_fiyati, araclar=araclar, isler=isler,
                   makine_guc=[m.guc_kw for m in cfg.makine.makineler], bekleme_kw=cfg.makine.bekleme_kw,
                   ev_cfg=cfg.ev, ev_ceza=cfg.ev.ceza_tl_kwh, gecikme_ceza=cfg.makine.gecikme_ceza_tl_saat,
                   terminal_deger=0.0, gecikmeye_izin=False, tam_sayi=False, zaman_siniri=zaman_siniri, depo=depo)
        if r["durum"] != 0:
            raise RuntimeError(f"Üst sınır LP çözülemedi (durum={r['durum']})")
        toplam += r["hedef"]
        tepeler.append(r["tepe"])
        soc = r["soc"][-1]
        if depo is not None:
            t_depo = r["depo_t"][-1]
    return {"toplam": toplam / len(gunler), "tepe_kw": float(np.mean(tepeler))}
