"""Aşama 4 testleri: bilgi kademeleri (gün-öncesi fiyat, varış tahmini), bilgi kullanan politikalar."""
import numpy as np
import pytest

from mikro_sebeke.batarya import Batarya
from mikro_sebeke.blok_ajan import AYARLAR_B, BlokAjanPolitikasi, BlokAyriklastirici, blok_egit
from mikro_sebeke.config import YapilandirmaHatasi
from mikro_sebeke.hiyerarsik import egitim_cfg
from mikro_sebeke.isyeri_simulator import IsyeriEylemi, IsyeriOrtami
from mikro_sebeke.rakipler import EDFBilgiPolitikasi, MPCPolitikasi, degerlendir
from mikro_sebeke.tarife import Tarife
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

T = AKIS_TOHUMLARI["test"][2]


def ortam(bilgi, adet=3):
    cfg = egitim_cfg({"bilgi_seviyesi": bilgi})
    g = isyeri_gunleri(cfg, T, adet)
    return cfg, g, IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), g)


def test_bilgi_seviyeleri_gozlemde():
    for bilgi, fiyat, varis in ((0, False, False), (1, True, False), (2, True, True)):
        _, _, env = ortam(bilgi)
        o = env.reset(0)
        assert (o.fiyat_tahmini is not None) == fiyat and (o.varis_tahmini is not None) == varis
        if fiyat:
            assert len(o.fiyat_tahmini) == 24
        if varis:
            assert len(o.varis_tahmini) == 24


def test_gun_oncesi_tahmin_gercege_yakin_ve_kayar():
    cfg, g, env = ortam(1)
    o = env.reset(0)
    assert np.allclose(o.fiyat_tahmini, g[0].gunoncesi_fiyat)                  # saat 0: bugünün 24 saati
    for _ in range(5):
        o, _, _ = env.step(IsyeriEylemi((0,) * 4, (0,) * 3, 2))
    beklenen = list(g[0].gunoncesi_fiyat[5:]) + list(g[1].gunoncesi_fiyat[:5])    # saat 5: bugünün kalanı + yarının başı
    assert np.allclose(o.fiyat_tahmini, beklenen)
    hata = np.log(g[0].gunoncesi_fiyat / g[0].gercek_fiyat)
    assert abs(hata.mean()) < 0.1 and 0.03 < hata.std() < 0.25


def _varis_korelasyonu(std):
    cfg = egitim_cfg({"bilgi_seviyesi": 2, "varis_tahmin_std": std})
    gun = isyeri_gunleri(cfg, T, 80)
    gercek = np.concatenate([np.bincount([a.varis_saat for a in d.araclar], minlength=24) for d in gun])
    tahmin = np.concatenate([d.gunoncesi_varis for d in gun])
    return np.corrcoef(gercek, tahmin)[0, 1]


def test_varis_tahmini_kalitesi_std_ile_degisir():
    zayif, iyi = _varis_korelasyonu(0.7), _varis_korelasyonu(0.3)      # varsayılan (ilk tur) zayıf, 0,3 iyi
    assert 0.5 < zayif < 0.75 and iyi > 0.85 and iyi > zayif


def test_yeni_alanlar_eski_dizileri_degistirmez():
    a = isyeri_gunleri(egitim_cfg({"bilgi_seviyesi": 0}), T, 3)
    b = isyeri_gunleri(egitim_cfg({"bilgi_seviyesi": 2}), T, 3)
    for x, y in zip(a, b):
        assert np.array_equal(x.gercek_fiyat, y.gercek_fiyat) and x.araclar == y.araclar and x.isler == y.isler


def test_bilgi_seviyesi_dogrulama():
    with pytest.raises(YapilandirmaHatasi):
        egitim_cfg({"bilgi_seviyesi": 3})


def test_edf_bilgi_politikasi():
    cfg, g, _ = ortam(1)
    s = degerlendir(EDFBilgiPolitikasi(cfg), cfg, g)
    assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0
    cfg0, g0, _ = ortam(0)
    with pytest.raises(ValueError):
        degerlendir(EDFBilgiPolitikasi(cfg0), cfg0, g0[:1])


def test_mpc_tahminli_calisir():
    for bilgi in (1, 2):
        cfg, g, _ = ortam(bilgi, adet=2)
        mpc = MPCPolitikasi(cfg, zaman_siniri=3.0)
        s = degerlendir(mpc, cfg, g)
        assert mpc.cozum_hatalari == 0 and s["ev_hedef_orani"] == 1.0


def test_blok_ajan_bilgi_durum_sayilari_ve_egitim():
    assert BlokAyriklastirici(egitim_cfg(), 0).durum_sayisi == 432
    assert BlokAyriklastirici(egitim_cfg(), 1).durum_sayisi == 432
    assert BlokAyriklastirici(egitim_cfg(), 2).durum_sayisi == 1296
    for bilgi in (1, 2):
        Q, N, _ = blok_egit("q_learning", 0, 200, bilgi=bilgi)
        assert Q.shape[1] == len(AYARLAR_B) and (N > 0).sum() > 30
        cfg, g, _ = ortam(bilgi, adet=2)
        s = degerlendir(BlokAjanPolitikasi(cfg, Q, N, bilgi=bilgi), cfg, g)
        assert s["ev_hedef_orani"] == 1.0 and s["makine_gecikme_saat"] == 0
