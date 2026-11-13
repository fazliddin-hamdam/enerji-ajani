"""Aşama 5 testleri: saat programı, EDF + saat bataryası, faktörlü blok ajanı."""
import numpy as np

from mikro_sebeke.blok_ajan2 import (
    BAT_MODLARI, Blok2AjanPolitikasi, Blok2Ayriklastirici, blok2_egit,
)
from mikro_sebeke.hiyerarsik import egitim_cfg
from mikro_sebeke.isyeri_simulator import EvGozlem, IsyeriGozlem, MakineGozlem
from mikro_sebeke.rakipler import EDFSaatBataryaPolitikasi, SaatProgramiPolitikasi, degerlendir
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

CFG = egitim_cfg()


def gz(saat, ev=(None,) * 4, mk=(MakineGozlem(False, 0, 99),) * 3, soc=0.5, fiyat=2.5):
    return IsyeriGozlem(soc, 100.0, 0.0, fiyat, saat, 150.0, tuple(ev), tuple(mk))


def test_saat_programi_pencereleri():
    pol = SaatProgramiPolitikasi(CFG, sarj_bas=2, sarj_bit=5, desarj_bas=16, desarj_bit=22, sarj_idx=0, desarj_idx=3)
    bat = {h: pol.eylem(gz(h)).batarya for h in range(24)}
    assert [h for h, b in bat.items() if b == 0] == [2, 3, 4]
    assert [h for h, b in bat.items() if b == 3] == [16, 17, 18, 19, 20, 21]
    assert all(b == 2 for h, b in bat.items() if h not in (2, 3, 4, 16, 17, 18, 19, 20, 21))
    ev = (EvGozlem(20.0, 5), None, None, None)
    e = pol.eylem(gz(10, ev=ev))
    assert e.ev == (2, 2, 2, 2) and e.makine == (1, 1, 1)      # esnek yükler kontrolsüz


def test_edf_saat_bataryasi_batarya_saatle_yukleri_edf_ile():
    pol = EDFSaatBataryaPolitikasi(CFG, sarj_bas=2, sarj_bit=5, desarj_bas=16, desarj_bit=22, sarj_idx=0, desarj_idx=3)
    assert pol.eylem(gz(3)).batarya == 0 and pol.eylem(gz(18)).batarya == 3 and pol.eylem(gz(10)).batarya == 2
    # yükler EDF mantığıyla: pahalı ve payı bol -> kapalı
    ev = (EvGozlem(10.0, 8), None, None, None)
    assert pol.eylem(gz(10, ev=ev, fiyat=5.0)).ev[0] == 0


def test_politikalar_hizmeti_korur():
    g = isyeri_gunleri(CFG, AKIS_TOHUMLARI["dogrulama"], 4)
    for pol in (SaatProgramiPolitikasi(CFG), EDFSaatBataryaPolitikasi(CFG)):
        s = degerlendir(pol, CFG, g)
        assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0, pol.ad


def test_faktorlu_ayriklastirici_boyutlari_ve_aralik():
    from mikro_sebeke.batarya import Batarya
    from mikro_sebeke.isyeri_simulator import IsyeriEylemi, IsyeriOrtami
    from mikro_sebeke.tarife import Tarife
    ayr = Blok2Ayriklastirici(CFG)
    assert ayr.durum_sayisi == 648 and ayr.bat_durum_sayisi == 108
    env = IsyeriOrtami(CFG, Tarife(CFG.tarife), Batarya(CFG.batarya), isyeri_gunleri(CFG, AKIS_TOHUMLARI["test"][0], 2))
    gor_f, gor_b = set(), set()
    for d in range(2):
        g = env.reset(d)
        while True:
            f, b = ayr.durum_indeksi(g), ayr.bat_indeksi(g)
            assert 0 <= f < 648 and 0 <= b < 108
            gor_f.add(f); gor_b.add(b)
            g, _, bitti = env.step(IsyeriEylemi((2,) * 4, (1,) * 3, 2))
            if bitti:
                break
    assert len(gor_f) > 5 and len(gor_b) > 5


def test_faktorlu_egitim_ve_politika():
    Qf, Nf, Qb, Nb, _ = blok2_egit("q_learning", 0, 300)
    assert Qf.shape == (648, 12) and Qb.shape == (108, 5)
    assert (Nf > 0).sum() > 30 and (Nb > 0).sum() > 15
    g = isyeri_gunleri(CFG, AKIS_TOHUMLARI["dogrulama"], 3)
    s = degerlendir(Blok2AjanPolitikasi(CFG, Qf, Nf, Qb, Nb), CFG, g)
    assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0
    Qf2, Nf2, Qb2, Nb2, _ = blok2_egit("sarsa", 1, 100)
    assert (Nb2 > 0).sum() > 10


def test_gorulmemis_durumda_varsayilanlar():
    Qf = np.zeros((648, 12)); Nf = np.zeros((648, 12), dtype=np.int64)
    Qb = np.zeros((108, 5)); Nb = np.zeros((108, 5), dtype=np.int64)
    pol = Blok2AjanPolitikasi(CFG, Qf, Nf, Qb, Nb)
    assert int(pol._b[7]) == 0 and BAT_MODLARI[0] == 2           # bekle
    Nb[7, 3] = 10; Qb[7, 3] = -5.0
    assert int(Blok2AjanPolitikasi(CFG, Qf, Nf, Qb, Nb)._b[7]) == 3
