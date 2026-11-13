"""Blok ajanı testleri (Aşama 3, hiyerarşik tablo ajanı)."""
import numpy as np

from mikro_sebeke.blok_ajan import (
    AYARLAR, BLOK_SAAT, CAPA_AYAR, BlokAjanPolitikasi, BlokAyriklastirici, blok_egit,
)
from mikro_sebeke.hiyerarsik import egitim_cfg
from mikro_sebeke.rakipler import degerlendir
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

CFG = egitim_cfg()


def test_ayarlar_ve_capa():
    assert len(AYARLAR) == 12 and AYARLAR[CAPA_AYAR] == dict(esik=3.6, tavan_kw=170.0)


def test_durum_indeksi_aralikta():
    from mikro_sebeke.batarya import Batarya
    from mikro_sebeke.isyeri_simulator import IsyeriOrtami
    from mikro_sebeke.rakipler import EDFPolitikasi
    from mikro_sebeke.tarife import Tarife
    ayr = BlokAyriklastirici(CFG)
    assert ayr.durum_sayisi == 432
    env = IsyeriOrtami(CFG, Tarife(CFG.tarife), Batarya(CFG.batarya), isyeri_gunleri(CFG, AKIS_TOHUMLARI["test"][0], 3))
    edf = EDFPolitikasi(CFG)
    gorulen = set()
    for d in range(3):
        g = env.reset(d)
        while True:
            s = ayr.durum_indeksi(g)
            assert 0 <= s < 432
            gorulen.add(s)
            g, _, b = env.step(edf.eylem(g))
            if b:
                break
    assert len(gorulen) > 5


def test_kisa_egitim_ve_politika_hizmeti_korur():
    Q, N, _ = blok_egit("q_learning", 0, 200)
    assert Q.shape == (432, 12) and (N > 0).sum() > 50
    s = degerlendir(BlokAjanPolitikasi(CFG, Q, N), CFG, isyeri_gunleri(CFG, AKIS_TOHUMLARI["dogrulama"], 3))
    assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0


def test_temkinli_acgozlu_capaya_doner():
    Q = np.zeros((432, 12)); N = np.zeros((432, 12), dtype=np.int64)
    N[:, :] = 100
    Q[3, 0] = 10.0; Q[3, CAPA_AYAR] = 5.0          # fark 5 TL
    assert BlokAjanPolitikasi(CFG, Q, N, marj_tl=0.0)._en_iyi[3] == 0
    assert BlokAjanPolitikasi(CFG, Q, N, marj_tl=40.0)._en_iyi[3] == CAPA_AYAR
    assert BlokAjanPolitikasi(CFG, Q, N * 0, marj_tl=0.0)._en_iyi[3] == CAPA_AYAR   # hiç denenmemiş -> çapa
