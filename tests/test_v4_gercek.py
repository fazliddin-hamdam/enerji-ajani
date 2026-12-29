"""v4: gerçek veri yükleyici, soğuk depo, gün öncesi fiyat erişimi, planlayıcı ve ajanlar."""
import numpy as np
import pytest

from mikro_sebeke.ajan_v4 import (OZELLIK_SAYISI, TABLO_BOYUT, BlokYurutucu, DQNAyar, DQNPolitikasi, TabloPolitikasi,
                                  dqn_egit, ozellik, tablo_durumlari, tablo_egit)
from mikro_sebeke.batarya import Batarya
from mikro_sebeke.gercek_veri import DONEMLER, gercek_cfg, gunler
from mikro_sebeke.isyeri_simulator import IsyeriEylemi, IsyeriOrtami
from mikro_sebeke.rakipler import KontrolsuzPolitika
from mikro_sebeke.rakipler_v4 import AkilliKuralPolitikasi, MPCGercekPolitikasi, degerlendir, ust_sinir
from mikro_sebeke.soguk_depo import adim, cop, ihlal, kontrolcu
from mikro_sebeke.tarife import Tarife


@pytest.fixture(scope="module")
def cfg():
    return gercek_cfg()


@pytest.fixture(scope="module")
def dogrulama(cfg):
    return gunler(cfg, "dogrulama")


def test_donemler_ayrik_ve_ardisik(cfg):
    bitisler = []
    for ad in ("egitim", "dogrulama", "test_2023", "test_2024", "test_2025", "test_2026"):
        g = gunler(cfg, ad)
        idx = [x.gun_indeksi for x in g]
        assert idx == list(range(idx[0], idx[0] + len(g)))          # ardışık: SoC ve depo devri çalışır
        assert str(g[0].tarih) == DONEMLER[ad][0] and str(g[-1].tarih) == DONEMLER[ad][1]
        bitisler.append((idx[0], idx[-1]))
    for (a0, a1), (b0, _) in zip(bitisler, bitisler[1:]):
        assert b0 == a1 + 1                                          # çakışma yok, boşluk yok


def test_gun_verisi_makul(dogrulama):
    g = dogrulama
    assert len(g) == 365
    for x in g[:40]:
        assert x.tuketim_kw.shape == x.ges_kw.shape == x.gercek_fiyat.shape == (24,)
        assert (x.gercek_fiyat >= 1.2 - 1e-9).all() and (x.ges_kw >= 0).all()
        assert x.ay_gunu == x.tarih.day - 1 and x.ay_anahtari == (x.tarih.year, x.tarih.month)
        assert len(x.isler) == 3
        if x.hafta_sonu:
            assert x.araclar == ()                                   # ofis otoparkı hafta sonu kapalı
    assert max(x.ges_kw.max() for x in g) < 100.0                     # 100 kWp
    for x in g:
        for a in x.araclar:
            assert 0 <= a.varis_saat < a.ayrilis_saat <= 24
            assert a.enerji_kwh <= (a.ayrilis_saat - a.varis_saat) * 11.0 * 0.95 + 1e-6


def test_depo_fizigi(cfg):
    d = cfg.depo
    assert cop(35.0, d) < cop(10.0, d)
    assert adim(3.0, 30.0, 0.0, 12, False, d) > 3.0                  # yazın soğutmasız ısınır
    assert adim(3.0, 30.0, d.p_max_kw, 12, False, d) < 3.0           # tam güçle soğur
    assert adim(3.0, -5.0, 0.0, 3, False, d) >= 3.0                  # kışın depo donmaz (bina içi)
    assert ihlal(3.0, d) == 0.0 and ihlal(6.0, d) == pytest.approx(1.0)
    assert kontrolcu(4.5, 30.0, 1.8, 12, False, d) == len(d.seviyeler) - 1
    assert kontrolcu(1.0, 15.0, 4.4, 3, True, d) == 0


def test_gunoncesi_fiyat_yarin_14ten_sonra(cfg, dogrulama):
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), dogrulama)
    g = env.reset(0)
    bugun, yarin = dogrulama[0].gercek_fiyat, dogrulama[1].gercek_fiyat
    pol = KontrolsuzPolitika(cfg)
    for _ in range(10):
        g, _, _ = env.step(pol.eylem(g))
    # saat 10: yarının 00-09 saatleri henüz bilinmez -> bugünün aynı saatleri
    assert np.allclose(g.fiyat_tahmini[:14], bugun[10:]) and np.allclose(g.fiyat_tahmini[14:], bugun[:10])
    for _ in range(5):
        g, _, _ = env.step(pol.eylem(g))
    assert np.allclose(g.fiyat_tahmini[9:], yarin[:15])              # saat 15: yarın yayımlandı


def test_depo_eylemi_ve_maliyet(cfg, dogrulama):
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), dogrulama[180:182])
    g = env.reset(0)
    for _ in range(24):
        g, _, _ = env.step(IsyeriEylemi((0,) * 8, (1, 1, 1), 2, 0))  # depo kapalı: temmuzda ısınır
    oz = env.bolum_ozeti()
    assert g.depo_sicaklik > cfg.depo.t_max and oz["depo_ceza"] > 0.0 and oz["depo_kwh"] == 0.0
    assert oz["toplam"] == pytest.approx(oz["fatura"] + oz["demant"] + oz["yipranma"] + oz["ev_ceza"]
                                         + oz["gecikme_ceza"] + oz["depo_ceza"])


def test_kurallar_ve_mpc_calisir(cfg, dogrulama):
    g = dogrulama[181:184]
    ref = degerlendir(KontrolsuzPolitika(cfg), cfg, g)
    for pol in (AkilliKuralPolitikasi(cfg), MPCGercekPolitikasi(cfg)):
        s = degerlendir(pol, cfg, g)
        assert np.isfinite(s["toplam"]) and s["ev_hedef_orani"] >= 0.8
    u = ust_sinir(cfg, g)
    assert u["toplam"] <= ref["toplam"]


def test_ozellik_ve_tablo_durumu(cfg, dogrulama):
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), dogrulama)
    g = env.reset(0)
    y = BlokYurutucu(cfg)
    for _ in range(24):
        x = ozellik(g, cfg)
        assert x.shape == (OZELLIK_SAYISI,) and np.isfinite(x).all() and np.abs(x).max() < 20
        s = tablo_durumlari(g, cfg)
        assert all(0 <= si < n for si, n in zip(s, TABLO_BOYUT))
        g, _, _ = env.step(y.eylem(g))


def test_ajanlar_kisa_egitim(cfg, dogrulama):
    tab, _ = tablo_egit(cfg, "q_learning", 0, 30)
    assert [q.shape for q, _ in tab] == [(648, 12), (108, 6), (324, 3)]
    assert np.isfinite(degerlendir(TabloPolitikasi(cfg, tab), cfg, dogrulama[:5])["toplam"])
    pytest.importorskip("torch")
    r = dqn_egit(cfg, 0, DQNAyar(gun=20, isinma=50, dogrulama_her=20, parti=32), kayit=lambda *_: None)
    assert r["karar_sayisi"] == 120 and len(r["egri"]) == 1
    assert np.isfinite(degerlendir(DQNPolitikasi(cfg, r["durum_sozlugu"]), cfg, dogrulama[:5])["toplam"])


def test_cihaz_dqn_gozlem_ve_kisa_egitim(cfg, dogrulama):
    pytest.importorskip("torch")
    from mikro_sebeke.ajan_v5 import EV_BOY, G_BOY, N_EV, OBS_BOY, CihazDQNAyar, CihazDQNPolitikasi, egit, gozlem
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), dogrulama)
    g = env.reset(3)
    for _ in range(24):
        x = gozlem(g, cfg)
        assert x.shape == (OBS_BOY,) and np.isfinite(x).all()
        dolu = [e is not None for e in g.ev]
        assert list(x[G_BOY:G_BOY + N_EV * EV_BOY:EV_BOY] > 0.5) == dolu   # araç başlarının maskesi
        g, _, _ = env.step(KontrolsuzPolitika(cfg).eylem(g))
    r = egit(cfg, 0, CihazDQNAyar(gun=12, isinma=60, dogrulama_her=12, parti=32), kayit=lambda *_: None)
    assert r["karar_sayisi"] == 12 * 24 and len(r["egri"]) == 1
    s = degerlendir(CihazDQNPolitikasi(cfg, r["durum_sozlugu"]), cfg, dogrulama[:4])
    assert np.isfinite(s["toplam"])
