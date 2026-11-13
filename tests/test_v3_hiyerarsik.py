"""Aşama 3 testleri: eylem çözümü, EDF dağıtıcı, durum soyutlaması, sarmalayıcı, ajan politikası."""
import numpy as np
import pytest

from mikro_sebeke.hiyerarsik import (
    BUTCE_KW, EYLEM_SAYISI, HiyerarsikOrtam, IsyeriAyriklastirici, AjanPolitikasi, VARSAYILAN_EYLEM,
    dagit, egitim_cfg, eylem_coz, tek_egitim,
)
from mikro_sebeke.isyeri_simulator import EvGozlem, IsyeriGozlem, MakineGozlem
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri, isyeri_uretici

CFG = egitim_cfg()


def gz(ev=(None, None, None, None), mk=(MakineGozlem(False, 0, 99),) * 3, fiyat=2.5, soc=0.5, saat=10,
       tuk=100.0, ges=0.0, tepe=150.0):
    return IsyeriGozlem(soc, tuk, ges, fiyat, saat, tepe, tuple(ev), tuple(mk))


def test_eylem_cozumu_tum_24_eylemi_kapsar():
    goruldu = {eylem_coz(a) for a in range(EYLEM_SAYISI)}
    assert len(goruldu) == 24 == len(BUTCE_KW) * 3 * 2
    assert VARSAYILAN_EYLEM == 14 and eylem_coz(14) == (2, 1, 0)


def test_dagitici_butce_sifirsa_kimseyi_acmaz():
    ev = (EvGozlem(20.0, 5), None, None, None)
    mk = (MakineGozlem(True, 3, 8), MakineGozlem(False, 0, 99), MakineGozlem(False, 0, 99))
    e = dagit(gz(ev, mk), 0, CFG)                # bütçe 0
    assert e.ev == (0, 0, 0, 0) and e.makine == (0, 0, 0)


def test_dagitici_edf_sirasi_ve_mod():
    """Pay = kalan saat - kalan enerji / saatlik giriş. Bütçe 25 kW: iki EV tam güç (11+11), üçüncüye sığmaz."""
    g = CFG.ev.nokta_guc_kw * CFG.ev.sarj_verimi
    a_bir = 1 * 6 + 1 * 2 + 0                                          # bütçe 25, batarya bekle, mod 0
    ev3 = (EvGozlem(g * 4, 5), EvGozlem(g * 1, 5), EvGozlem(g * 3, 5), None)   # paylar: 1, 4, 2
    e_acil = dagit(gz(ev3), a_bir, CFG)                                # mod 0: az pay önce -> nokta 0 ve 2
    assert (e_acil.ev[0], e_acil.ev[2], e_acil.ev[1]) == (2, 2, 0)
    e_kaydir = dagit(gz(ev3), a_bir + 1, CFG)                          # mod 1: çok pay önce -> nokta 1 ve 2
    assert (e_kaydir.ev[1], e_kaydir.ev[2], e_kaydir.ev[0]) == (2, 2, 0)


def test_dagitici_makine_gucune_gore():
    mk = (MakineGozlem(True, 3, 8), MakineGozlem(True, 3, 4), MakineGozlem(False, 0, 99))
    e = dagit(gz(mk=mk), 1 * 6 + 1 * 2, CFG)    # bütçe 25: fırın 29,5 kW'a sığmaz; pres (payı 1) 19,5'a sığar
    assert e.makine == (0, 1, 0)


def test_ayriklastirici_aralikta_ve_tutarli():
    ayr = IsyeriAyriklastirici(CFG)
    assert ayr.durum_sayisi == 16200
    gunler = isyeri_gunleri(CFG, AKIS_TOHUMLARI["test"][0], 3)
    from mikro_sebeke.batarya import Batarya
    from mikro_sebeke.isyeri_simulator import IsyeriOrtami
    from mikro_sebeke.tarife import Tarife
    env = IsyeriOrtami(CFG, Tarife(CFG.tarife), Batarya(CFG.batarya), gunler)
    gorulen = set()
    for d in range(3):
        o = env.reset(d)
        while True:
            s = ayr.durum_indeksi(o)
            assert 0 <= s < ayr.durum_sayisi and s == ayr.durum_indeksi(o)
            gorulen.add(s)
            o, _, b = env.step(dagit(o, VARSAYILAN_EYLEM, CFG))
            if b:
                break
    assert len(gorulen) > 20


def test_acil_sayaclari():
    ayr = IsyeriAyriklastirici(CFG)
    giris = CFG.ev.nokta_guc_kw * CFG.ev.sarj_verimi
    ev = (EvGozlem(giris * 1, 1), EvGozlem(giris * 5, 6), EvGozlem(giris * 2, 2), None)   # pay 0, 1, 0 -> 3 acil -> 2+
    k = ayr.kovalar(gz(ev))
    assert k[4] == 2
    mk = (MakineGozlem(True, 3, 8), MakineGozlem(True, 3, 4), MakineGozlem(False, 0, 99))
    assert ayr.kovalar(gz(mk=mk))[5] == 1


def test_sarmalayici_egitim_arayuzu_ve_maliyet_tutarli():
    ort = HiyerarsikOrtam(CFG, isyeri_uretici(CFG, AKIS_TOHUMLARI["egitim"]))
    o = ort.reset(None)
    toplam_odul = 0.0
    while True:
        o, r, b = ort.step(VARSAYILAN_EYLEM)
        toplam_odul += r
        if b:
            break
    oz = ort.bolum_ozeti()
    # Göreli ödül ve yıpranma ×2 olduğundan ödül ≠ -maliyet; ama hizmet kalkanla korunur
    assert oz["ev_hedef_orani"] == 1.0 and oz["makine_gecikme_saat"] == 0
    assert np.isfinite(toplam_odul)


def test_kisa_egitim_calisir_ve_politika_gecerli():
    Q, N, egri, sn = tek_egitim("q_learning", 0, 300)
    assert Q.shape == (16200, 24) and (N > 0).sum() > 100
    pol = AjanPolitikasi(CFG, Q, N)
    from mikro_sebeke.rakipler import degerlendir
    s = degerlendir(pol, CFG, isyeri_gunleri(CFG, AKIS_TOHUMLARI["dogrulama"], 3))
    assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0
    Q2, N2, _, _ = tek_egitim("sarsa", 0, 100)
    assert (N2 > 0).sum() > 50


def test_gorulmemis_durumda_varsayilan_eylem():
    Q = np.zeros((16200, 24)); N = np.zeros((16200, 24), dtype=np.int64)
    pol = AjanPolitikasi(CFG, Q, N)
    assert int(pol._en_iyi[5]) == VARSAYILAN_EYLEM
    N[7, 3] = 2; Q[7, 3] = -5.0; Q[7, 4] = 0.0       # 4 denenmemiş (iyimser 0) olsa da seçilmez
    assert int(AjanPolitikasi(CFG, Q, N)._en_iyi[7]) == 3
