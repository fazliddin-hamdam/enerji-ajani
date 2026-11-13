"""Aşama 2 testleri: planlayıcı, rakip politikalar, alt sınır."""
import numpy as np
import pytest

from mikro_sebeke.config import BataryaCfg, EVCfg, isyeri_yapilandirma
from mikro_sebeke.planlayici import planla
from mikro_sebeke.rakipler import (
    EDFPolitikasi, EsikPolitikasi, KontrolsuzPolitika, MPCPolitikasi, degerlendir, ust_sinir,
)
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

T = AKIS_TOHUMLARI["test"][1]
CFG = isyeri_yapilandirma(tepe_kalkani=True, teslim_kalkani=True)
BATSIZ = BataryaCfg(p_max_kw=1e-6)   # batarya fiilen devre dışı: arbitraj testi bozmasın


def test_planla_ev_ucuz_saatte_sarj_eder_ve_enerjiyi_tamamlar():
    H = 6
    fiyat = np.array([4.0, 4.0, 1.5, 4.0, 4.0, 4.0])
    r = planla(H=H, net_taban=np.zeros(H), fiyat=fiyat, satis_fiyati=1.0, tepe0=0.0, soc0=0.5,
               bat=BATSIZ, birim_demant=0.0,
               araclar=[dict(varis=0, ayrilis=6, kalan=10.0)], ev_cfg=EVCfg(etkin=True))
    assert r["durum"] == 0
    p = r["ev_guc"][0]
    assert sum(p.values()) * EVCfg().sarj_verimi == pytest.approx(10.0, abs=1e-6)
    assert p[2] == pytest.approx(10.0 / EVCfg().sarj_verimi)   # tüm enerji tek ucuz saatte
    assert p.get(0, 0.0) == pytest.approx(0.0, abs=1e-6)


def test_planla_makine_penceresi_ve_tek_is():
    H = 8
    r = planla(H=H, net_taban=np.zeros(H), fiyat=np.array([3, 3, 3, 1.5, 1.5, 3, 3, 3.0]), satis_fiyati=1.0,
               tepe0=0.0, soc0=0.5, bat=BATSIZ, birim_demant=0.0,
               isler=[dict(makine=0, hazir=1, teslim=7, kalan=2)], makine_guc=[20.0], bekleme_kw=0.0,
               gecikmeye_izin=False, tam_sayi=True)
    x = r["makine"][0]
    assert sorted(k for k, v in x.items() if v > 0.5) == [3, 4]


def test_politikalar_gecerli_eylem_verir_ve_hizmeti_korur():
    g = isyeri_gunleri(CFG, T, 6)
    for pol in (KontrolsuzPolitika(CFG), EsikPolitikasi(CFG), EDFPolitikasi(CFG)):
        s = degerlendir(pol, CFG, g)
        assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0, pol.ad


def test_esik_pahali_saatte_kapatir_ucuzda_acar():
    pol = EsikPolitikasi(CFG, ucuz=2.0, pahali=3.5)
    from mikro_sebeke.isyeri_simulator import EvGozlem, IsyeriGozlem, MakineGozlem
    ev = (EvGozlem(20.0, 5), None)
    mk = (MakineGozlem(True, 3, 8),)
    def gz(f):
        return IsyeriGozlem(0.5, 100.0, 0.0, f, 10, 0.0, ev, mk)
    assert pol.eylem(gz(1.5)).ev[0] == 2 and pol.eylem(gz(1.5)).makine == (1,)
    assert pol.eylem(gz(4.5)).ev[0] == 0 and pol.eylem(gz(4.5)).makine == (0,)
    assert pol.eylem(gz(1.5)).ev[1] == 0                      # boş nokta


def test_mpc_bir_gun_sorunsuz_calisir():
    g = isyeri_gunleri(CFG, T, 2)
    mpc = MPCPolitikasi(CFG, zaman_siniri=3.0)
    s = degerlendir(mpc, CFG, g)
    assert mpc.cozum_hatalari == 0
    assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0


def test_ust_sinir_hicbir_politikadan_yuksek_degil():
    g = isyeri_gunleri(CFG, T, 30)
    ub = ust_sinir(CFG, g)["toplam"]
    for pol in (KontrolsuzPolitika(CFG), EsikPolitikasi(CFG), EDFPolitikasi(CFG)):
        assert ub <= degerlendir(pol, CFG, g)["toplam"] + 1e-6, pol.ad
