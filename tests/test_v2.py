"""v2 özellikleri için testler: SoC devri, tepe kalkanı, göreli ödül, değişken fiyat, aylık DP, α azalması."""
import dataclasses

import numpy as np
import pytest

from mikro_sebeke.ajanlar import QLearningAjani
from mikro_sebeke.batarya import Batarya
from mikro_sebeke.config import Yapilandirma
from mikro_sebeke.degerlendirme import degerlendir
from mikro_sebeke.dp_aylik import dp_gunluk_ortalama
from mikro_sebeke.egitim import degerlendirme_gunleri
from mikro_sebeke.simulator import BEKLE_EYLEMI, MikroSebekeOrtami
from mikro_sebeke.config import DPIzgara
from mikro_sebeke.tarife import Tarife
from mikro_sebeke.temel_politikalar import BataryasizPolitika, KuralTabanliPolitika

GERCEKCI = dict(fiyat_gun_std=0.3, fiyat_saat_std=0.08, fiyat_sicrama_olasiligi=0.2)


def cfg_v2(**ort):
    c = Yapilandirma()
    return dataclasses.replace(c, ortam=dataclasses.replace(c.ortam, **ort)).dogrula()


def ortam(cfg, adet=3):
    gunler = degerlendirme_gunleri(cfg, 0, adet)
    return MikroSebekeOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), list(gunler)), gunler


def test_v1_varsayilani_degismedi():
    """Yeni ayarlar kapalıyken fiyat düz tarifedir ve gün başında SoC sıfırlanır."""
    c = Yapilandirma()
    assert not c.ortam.soc_devret and not c.ortam.tepe_kalkani and not c.ortam.odul_goreli
    gun = degerlendirme_gunleri(c, 0, 1)[0]
    tarife = Tarife(c.tarife)
    assert np.allclose(gun.gercek_fiyat, [tarife.alis_fiyati(h) for h in range(24)])


def test_degisken_fiyat_gunden_gune_farkli_ve_tekrarlanabilir():
    c = cfg_v2(**GERCEKCI)
    a = degerlendirme_gunleri(c, 0, 3)
    b = degerlendirme_gunleri(c, 0, 3)
    assert np.allclose(a[0].gercek_fiyat, b[0].gercek_fiyat)           # aynı tohum -> aynı veri
    assert not np.allclose(a[0].gercek_fiyat, a[1].gercek_fiyat)       # günler farklı
    assert all(np.all(g.gercek_fiyat >= c.ortam.fiyat_alt_sinir) and np.all(g.gercek_fiyat <= c.ortam.fiyat_ust_sinir) for g in a)


def test_soc_devri():
    c = cfg_v2(soc_devret=True)
    o, _ = ortam(c)
    o.reset(0)
    for _ in range(24):
        o.step(1)  # şarj
    son = o.son_bilgi["soc"]
    g = o.reset(1)
    assert g.soc == pytest.approx(son)


def test_soc_devri_kapaliyken_sifirlanir():
    c = cfg_v2(soc_devret=False)
    o, _ = ortam(c)
    o.reset(0)
    for _ in range(24):
        o.step(1)
    assert o.reset(1).soc == pytest.approx(c.batarya.soc_baslangic)


def test_goreli_odul_bekleyince_fatura_farki_sifir():
    """Bekleyince bataryanın faturaya katkısı yoktur; geriye yalnızca (eylemden bağımsız) demant kalır."""
    c = cfg_v2(odul_goreli=True, **GERCEKCI)
    o, _ = ortam(c)
    o.reset(0)
    toplam = 0.0
    for _ in range(24):
        _, r, _ = o.step(BEKLE_EYLEMI)
        toplam += r
    assert toplam == pytest.approx(-o.bolum_ozeti()["demant"], abs=1e-6)
    assert o.bolum_ozeti()["yipranma"] == 0.0


def test_tepe_kalkani_tepeyi_yukseltmez():
    """Kalkan açıkken en agresif şarj politikası bile bataryasızdan yüksek tepe yaratmaz."""
    c = cfg_v2(tepe_kalkani=True, **GERCEKCI)
    gunler = degerlendirme_gunleri(c, 0, 30)
    t, b = Tarife(c.tarife), Batarya(c.batarya)

    class HepSarj:
        ad = "hep sarj"
        def eylem(self, g):
            return 0

    s = degerlendir(HepSarj(), c, t, b, gunler)
    s0 = degerlendir(BataryasizPolitika(), c, t, b, gunler)
    assert s.aylik_tepe_kw <= s0.aylik_tepe_kw + 1e-6


def test_aylik_dp_alt_sinirdir():
    c = cfg_v2(soc_devret=True, **GERCEKCI)
    gunler = degerlendirme_gunleri(c, 0, 30)
    t, b = Tarife(c.tarife), Batarya(c.batarya)
    dp = dp_gunluk_ortalama(gunler, b, t, izgara=DPIzgara(soc_seviye=30, tepe_seviye=60, eylem_seviye=11))
    for pol in (BataryasizPolitika(), KuralTabanliPolitika(c.temel_politika)):
        m = float(np.mean(degerlendir(pol, c, t, b, gunler).gunluk_toplam))
        assert dp <= m + 1e-6


def test_alfa_azalmasi():
    c = Yapilandirma()
    og = dataclasses.replace(c.ogrenme, alfa=0.5, alfa_azalma=1.0, alfa_min=0.05)
    a = QLearningAjani(2, 2, og, np.random.default_rng(0))
    a.guncelle(0, 0, -1.0, 1, True)              # N=0 -> alfa 0.5
    assert a.Q[0, 0] == pytest.approx(-0.5)
    a.guncelle(0, 0, -1.0, 1, True)              # N=1 -> alfa 0.25
    assert a.Q[0, 0] == pytest.approx(-0.5 + 0.25 * (-1.0 + 0.5))
