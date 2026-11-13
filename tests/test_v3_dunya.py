"""v3 iş yeri dünyası testleri (Aşama 1): veri üretici, esnek yük modelleri, simülatör, kalkanlar."""
import dataclasses

import numpy as np
import pytest

from mikro_sebeke.batarya import Batarya
from mikro_sebeke.config import (
    GecersizEylemHatasi, BolumBittiHatasi, MakineCfg, MakineSpec, Yapilandirma,
    YapilandirmaHatasi, isyeri_yapilandirma,
)
from mikro_sebeke.esnek_yuk import ev_zorunlu_seviye, kontrolsuz_ev_profili, kontrolsuz_makine_profili
from mikro_sebeke.isyeri_simulator import (
    BATARYA_BEKLE, IsyeriEylemi, IsyeriOrtami,
)
from mikro_sebeke.simulator import MikroSebekeOrtami
from mikro_sebeke.tarife import Tarife
from mikro_sebeke.veri_uretici import (
    AKIS_TOHUMLARI, GunUretici, GunVerisi, bagimsiz_akislar, isyeri_gunleri, isyeri_uretici,
)

TOHUM = AKIS_TOHUMLARI["test"][0]


def kur(cfg, adet=10, tohum=TOHUM):
    gunler = isyeri_gunleri(cfg, tohum, adet)
    return IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gunler), gunler


def kontrolsuz(env):
    """Araç gelince tam güç, iş hazır olunca çalıştır, batarya bekler."""
    tam = len(env._ev_oran) - 1
    return IsyeriEylemi((tam,) * env.nokta_sayisi, (1,) * env.makine_sayisi, BATARYA_BEKLE)


def hic(env):
    return IsyeriEylemi((0,) * env.nokta_sayisi, (0,) * env.makine_sayisi, BATARYA_BEKLE)


def gun_oyna(env, politika, gun=None):
    env.reset(gun)
    toplam_odul = 0.0
    while True:
        _, r, bitti = env.step(politika(env))
        toplam_odul += r
        if bitti:
            return env.bolum_ozeti(), toplam_odul


# ---------------------------------------------------------------------------
# Yapılandırma
# ---------------------------------------------------------------------------
def test_varsayilan_dunya_kapali():
    c = Yapilandirma()
    assert not c.ev.etkin and not c.makine.etkin and not c.ortam.teslim_kalkani


def test_isyeri_yapilandirma_acik_ve_dogru():
    c = isyeri_yapilandirma()
    assert c.ev.etkin and c.makine.etkin and c.ortam.soc_devret
    assert c.ev.nokta_sayisi == 4 and len(c.makine.makineler) == 3
    assert c.ev.ceza_tl_kwh == 10.0 and c.makine.gecikme_ceza_tl_saat == 150.0
    assert isyeri_yapilandirma(ev={"ceza_tl_kwh": 20.0}).ev.ceza_tl_kwh == 20.0


def test_makine_penceresi_ise_sigmiyorsa_reddedilir():
    kotu = MakineCfg(makineler=(MakineSpec("x", 10.0, 6, 10, 15),))   # pencere 5 < 6+1
    with pytest.raises(YapilandirmaHatasi):
        dataclasses.replace(Yapilandirma(), makine=kotu).dogrula()


# ---------------------------------------------------------------------------
# Veri üretici
# ---------------------------------------------------------------------------
def test_v2_gunleri_ev_makine_acik_olsa_da_ayni():
    """EV/makine verisi ayrı akıştan gelir: fiyat, tüketim, GES aynı tohumla birebir aynı kalır."""
    acik = isyeri_yapilandirma()
    kapali = dataclasses.replace(acik, ev=dataclasses.replace(acik.ev, etkin=False),
                                 makine=dataclasses.replace(acik.makine, etkin=False))
    a = isyeri_gunleri(acik, TOHUM, 5)
    k = isyeri_gunleri(kapali, TOHUM, 5)
    for x, y in zip(a, k):
        assert np.array_equal(x.tuketim_kw, y.tuketim_kw) and np.array_equal(x.ges_kw, y.ges_kw)
        assert np.array_equal(x.gercek_fiyat, y.gercek_fiyat)
        assert y.araclar == () and y.isler == ()


def test_tekrarlanabilir_ve_uretim_sirasindan_bagimsiz():
    c = isyeri_yapilandirma()
    u1, u2 = isyeri_uretici(c, TOHUM), isyeri_uretici(c, TOHUM)
    u1.uret(7)
    assert u1.uret(3).araclar == u2.uret(3).araclar
    assert u1.uret(3).isler == u2.uret(3).isler


def test_akis_tohumlari_birbirinden_bagimsiz():
    c = isyeri_yapilandirma()
    egitim = isyeri_gunleri(c, AKIS_TOHUMLARI["egitim"], 20)
    dogrulama = isyeri_gunleri(c, AKIS_TOHUMLARI["dogrulama"], 20)
    test = isyeri_gunleri(c, AKIS_TOHUMLARI["test"][0], 20)
    ozet = [tuple(round(float(g.tuketim_kw.sum()), 3) for g in akis) for akis in (egitim, dogrulama, test)]
    assert len(set(ozet)) == 3
    assert len(set(AKIS_TOHUMLARI["test"])) == 4 and AKIS_TOHUMLARI["egitim"] not in AKIS_TOHUMLARI["test"]


def test_araclar_fiziksel_olarak_gecerli():
    c = isyeri_yapilandirma()
    guc_giris = c.ev.nokta_guc_kw * c.ev.sarj_verimi
    gunler = isyeri_gunleri(c, TOHUM, 60)
    adet = 0
    for g in gunler:
        doluluk = {}
        for a in g.araclar:
            adet += 1
            assert 0 <= a.varis_saat < a.ayrilis_saat <= 24
            assert a.varis_soc < a.hedef_soc <= 1.0
            assert a.enerji_kwh <= (a.ayrilis_saat - a.varis_saat) * guc_giris + 1e-9   # hedef ulaşılabilir
            assert a.enerji_kwh == pytest.approx((a.hedef_soc - a.varis_soc) * c.ev.arac_kapasite_kwh)
            if a.nokta >= 0:
                for t in range(a.varis_saat, a.ayrilis_saat):
                    assert (a.nokta, t) not in doluluk          # bir noktada aynı anda iki araç yok
                    doluluk[(a.nokta, t)] = True
        for a in g.araclar:
            if a.nokta < 0:   # reddedildiyse o saatte tüm noktalar doluydu
                assert all((p, a.varis_saat) in doluluk for p in range(c.ev.nokta_sayisi))
    assert adet > 100


def test_hafta_ici_hafta_sonundan_yogun():
    c = isyeri_yapilandirma()
    gunler = isyeri_gunleri(c, TOHUM, 140)
    hi = [len(g.araclar) for g in gunler if not g.hafta_sonu]
    hs = [len(g.araclar) for g in gunler if g.hafta_sonu]
    assert np.mean(hi) > 2.0 * np.mean(hs)
    assert 2.5 < np.mean(hi) < 4.5          # profilin beklentisi 3,4


def test_makine_isleri_pencereye_sigar():
    c = isyeri_yapilandirma()
    for g in isyeri_gunleri(c, TOHUM, 60):
        assert len(g.isler) == len(c.makine.makineler)
        for spec, is_ in zip(c.makine.makineler, g.isler):
            if is_ is None:
                assert g.hafta_sonu
                continue
            assert 1 <= is_.saat <= is_.teslim_saat - is_.hazir_saat
            assert (is_.hazir_saat, is_.teslim_saat) == (spec.hazir_saat, spec.teslim_saat)


def test_kontrolsuz_profiller_enerjiyi_korur():
    c = isyeri_yapilandirma()
    for g in isyeri_gunleri(c, TOHUM, 20):
        ev = kontrolsuz_ev_profili(g.araclar, c.ev)
        verilen = ev.sum() * c.ev.sarj_verimi
        istenen = sum(a.enerji_kwh for a in g.araclar if a.nokta >= 0)
        assert verilen == pytest.approx(istenen, abs=1e-6)
        mk = kontrolsuz_makine_profili(g.isler, c.makine)
        beklenen = sum(c.makine.bekleme_kw * 24 +
                       (0 if i is None else (s.guc_kw - c.makine.bekleme_kw) * i.saat)
                       for s, i in zip(c.makine.makineler, g.isler))
        assert mk.sum() == pytest.approx(beklenen)


def test_ev_zorunlu_seviye():
    c = isyeri_yapilandirma().ev
    g = c.nokta_guc_kw * c.sarj_verimi          # 10,45 kWh/saat
    assert ev_zorunlu_seviye(20.0, 3, c) == 0                  # yetişir (2 saat * 10,45 >= 20 - bu saat 0)
    assert ev_zorunlu_seviye(2 * g, 2, c) == len(c.seviyeler) - 1   # ikinci saat tam güç yetmez -> tam
    assert ev_zorunlu_seviye(g * 1.5, 2, c) == 1               # bu saat yarım güç (>= 0,5g) yeter
    assert ev_zorunlu_seviye(5 * g, 1, c) == len(c.seviyeler) - 1   # zaten geç: tam güç
    assert ev_zorunlu_seviye(0.0, 1, c) == 0


# ---------------------------------------------------------------------------
# Simülatör: temel fizik ve maliyet
# ---------------------------------------------------------------------------
def test_kontrolsuz_politika_referansla_ve_hizmetle_tutarli():
    """Kontrolsüz politika = göreli ödülün referansı: fatura farkı 0; hizmet %100; gecikme 0."""
    c = isyeri_yapilandirma()
    env, _ = kur(c, adet=10)
    for g in range(10):
        oz, _ = gun_oyna(env, kontrolsuz, g)
        assert oz["fatura"] == pytest.approx(oz["fatura_referans"], abs=1e-6)
        assert oz["ev_hedef_orani"] == 1.0 and oz["ev_eksik_kwh"] == 0.0
        assert oz["ev_ceza"] == 0.0 and oz["gecikme_ceza"] == 0.0
        assert oz["makine_gecikme_saat"] == 0 and oz["is_tamamlanan"] == oz["is_gelen"]
        assert oz["ev_verilen_kwh"] == pytest.approx(oz["ev_istenen_kwh"], abs=1e-6)


def test_hicbir_sey_yapma_hileli_cozum_pahali():
    """Her şeyi kapatmak ceza yüzünden kontrolsüzden PAHALI olmalı (PLAN §3 hile engeli)."""
    c = isyeri_yapilandirma()
    env, _ = kur(c, adet=6)
    kont = hic_ = 0.0
    for g in range(6):
        kont += gun_oyna(env, kontrolsuz, g)[0]["toplam"]
    env, _ = kur(c, adet=6)
    ev_ceza = gec = 0.0
    for g in range(6):
        oz, _ = gun_oyna(env, hic, g)
        hic_ += oz["toplam"]
        ev_ceza += oz["ev_ceza"]
        gec += oz["makine_gecikme_saat"]
    assert ev_ceza > 0 and gec > 0
    assert hic_ > kont


def test_arac_asiri_sarj_olmaz_ve_enerji_korunur():
    c = isyeri_yapilandirma()
    env, _ = kur(c, adet=1)
    env.reset(0)
    tam = len(c.ev.seviyeler) - 1
    while True:
        _, _, bitti = env.step(IsyeriEylemi((tam,) * 4, (0,) * 3, BATARYA_BEKLE))
        assert all(k >= -1e-9 for k in env._ev_kalan)       # hedefin üstüne şarj yok
        if bitti:
            break
    oz = env.bolum_ozeti()
    assert oz["ev_verilen_kwh"] <= oz["ev_istenen_kwh"] + 1e-6


def test_gecikme_sayilir_ve_is_ertesi_gune_tasinir():
    """Makine hiç çalışmazsa teslimden sonraki saatler ceza yazar; iş ertesi gün kuyruğunda durur."""
    c = isyeri_yapilandirma(ev={"etkin": False})
    env, gunler = kur(c, adet=2)
    env.reset(0)
    is0 = gunler[0].isler[0]
    for _ in range(24):
        env.step(hic(env))
    oz0 = env.bolum_ozeti()
    # En az makine 0 için teslimden (18) sonra 6 saat gecikme (18..23); tüm makineler dahil >= 6
    assert oz0["makine_gecikme_saat"] >= 24 - is0.teslim_saat
    assert oz0["gecikme_ceza"] == pytest.approx(oz0["makine_gecikme_saat"] * c.makine.gecikme_ceza_tl_saat)
    o = env.reset(1)                               # ertesi gün: dünkü iş + bugünkü iş
    assert o.makine[0].kalan_saat == is0.saat      # saat 0: bugünkü iş henüz hazır değil, yalnızca dünkü görünür
    assert o.makine[0].teslime_saat <= 0           # dünkü iş gecikmiş
    assert len(env._isler[0]) == 2                 # bugünkü iş de kuyrukta (hazır olunca görünür)


def test_makine_edf_teslimi_yakin_olan_once_biter():
    c = isyeri_yapilandirma(ev={"etkin": False})
    env, gunler = kur(c, adet=2)
    env.reset(0)
    for _ in range(24):
        env.step(hic(env))
    env.reset(1)
    kuyruk = env._isler[0]
    assert len(kuyruk) == 2 and kuyruk[0][2] < kuyruk[1][2]      # dünkü iş (teslimi -6) önde
    onceki = (kuyruk[0][0], kuyruk[1][0])
    env.step(IsyeriEylemi((), (1, 0, 0), BATARYA_BEKLE))         # saat 0: bugünkü iş henüz hazır değil
    assert (kuyruk[0][0], kuyruk[1][0]) == (onceki[0] - 1, onceki[1])


def test_hazir_olmayan_makineye_calis_demek_isler_degil():
    c = isyeri_yapilandirma(ev={"etkin": False})
    env, _ = kur(c, adet=1)
    env.reset(0)                                    # saat 0: hiçbir iş hazır değil (en erken 6)
    env.step(IsyeriEylemi((), (1, 1, 1), BATARYA_BEKLE))
    assert env.son_bilgi["makine_calisan"] == (False, False, False)
    assert env.son_bilgi["makine_kw"] == pytest.approx(3 * c.makine.bekleme_kw)


def test_eylem_dogrulama_durumu_bozmaz():
    c = isyeri_yapilandirma()
    env, _ = kur(c, adet=1)
    env.reset(0)
    for kotu in (IsyeriEylemi((0, 0), (0, 0, 0), 2),            # ev uzunluğu yanlış
                 IsyeriEylemi((0,) * 4, (0, 0, 2), 2),          # makine 0/1 değil
                 IsyeriEylemi((0, 0, 0, 3), (0, 0, 0), 2),      # seviye aralık dışı
                 IsyeriEylemi((0,) * 4, (0,) * 3, 5),           # batarya aralık dışı
                 IsyeriEylemi((0,) * 4, (0,) * 3, 1.0),
                 "x"):
        with pytest.raises(GecersizEylemHatasi):
            env.step(kotu)
    assert env.saat == 0 and env.adim == 0
    for _ in range(24):
        env.step(hic(env))
    with pytest.raises(BolumBittiHatasi):
        env.step(hic(env))


def test_soc_ve_is_devri():
    c = isyeri_yapilandirma()
    env, _ = kur(c, adet=3)
    env.reset(0)
    for _ in range(24):
        env.step(IsyeriEylemi((0,) * 4, (0,) * 3, 0))               # batarya şarj
    son = env.son_bilgi["soc"]
    assert env.reset(1).soc == pytest.approx(son)
    assert env.reset(2).soc != pytest.approx(c.batarya.soc_baslangic) or son == pytest.approx(c.batarya.soc_baslangic)
    kapali = isyeri_yapilandirma(soc_devret=False)
    env2, _ = kur(kapali, adet=2)
    env2.reset(0)
    for _ in range(24):
        env2.step(IsyeriEylemi((0,) * 4, (0,) * 3, 0))
    assert env2.reset(1).soc == pytest.approx(kapali.batarya.soc_baslangic)


def test_goreli_odul_kimligi():
    """Yıpranma çarpanı 1 iken: toplam ödül = -(toplam maliyet - referans fatura)."""
    c = isyeri_yapilandirma(odul_goreli=True)
    env, _ = kur(c, adet=4)
    rastgele = np.random.default_rng(0)

    def pol(e):
        return IsyeriEylemi(tuple(int(x) for x in rastgele.integers(0, 3, e.nokta_sayisi)),
                            tuple(int(x) for x in rastgele.integers(0, 2, e.makine_sayisi)),
                            int(rastgele.integers(0, 5)))

    for g in range(4):
        oz, odul = gun_oyna(env, pol, g)
        assert odul == pytest.approx(-(oz["toplam"] - oz["fatura_referans"]), abs=1e-6)


def test_eski_simulatorle_ayni_batarya_maliyeti_ev_makine_kapaliyken():
    """EV/makine kapalıyken v3 ortamı, eski MikroSebekeOrtami ile aynı fatura/demant/yıpranma verir."""
    c = isyeri_yapilandirma(ev={"etkin": False}, makine={"etkin": False}, tepe_kalkani=True)
    gunler = isyeri_gunleri(c, TOHUM, 5)
    yeni = IsyeriOrtami(c, Tarife(c.tarife), Batarya(c.batarya), gunler)
    eski = MikroSebekeOrtami(c, Tarife(c.tarife), Batarya(c.batarya), gunler)
    rng = np.random.default_rng(1)
    for g in range(5):
        yeni.reset(g)
        eski.reset(g)
        for _ in range(24):
            a = int(rng.integers(0, 5))
            yeni.step(IsyeriEylemi((), (), a))
            eski.step(a)
        y, e = yeni.bolum_ozeti(), eski.bolum_ozeti()
        for k in ("fatura", "demant", "yipranma"):
            assert y[k] == pytest.approx(e[k], abs=1e-9)
        assert yeni.soc == pytest.approx(eski.soc)


# ---------------------------------------------------------------------------
# Kalkanlar
# ---------------------------------------------------------------------------
def test_teslim_kalkani_her_seyi_kapatsa_bile_hizmeti_korur():
    """Kalkan açıkken 'hepsi kapalı' politikası EV hedefini ve işleri zamanında bitirir (hepsi ulaşılabilir)."""
    c = isyeri_yapilandirma(teslim_kalkani=True)
    env, _ = kur(c, adet=10)
    for g in range(10):
        oz, _ = gun_oyna(env, hic, g)
        assert oz["ev_hedef_orani"] == 1.0 and oz["ev_eksik_kwh"] < 1e-6
        assert oz["makine_gecikme_saat"] == 0 and oz["gecikme_ceza"] == 0.0
        assert oz["is_tamamlanan"] == oz["is_gelen"]


def test_teslim_kalkani_kapaliyken_ayni_politika_ceza_yer():
    c = isyeri_yapilandirma(teslim_kalkani=False)
    env, _ = kur(c, adet=3)
    ceza = 0.0
    for g in range(3):
        oz, _ = gun_oyna(env, hic, g)
        ceza += oz["ev_ceza"] + oz["gecikme_ceza"]
    assert ceza > 0


def test_tepe_kalkani_yeni_rekor_yaratmaz():
    """Kalkan açıkken çekiş, (eski tepe, zorunlu yüklerin yarattığı net) değerinin üstüne çıkmaz."""
    c = isyeri_yapilandirma(tepe_kalkani=True, teslim_kalkani=True)
    env, _ = kur(c, adet=30)
    tam_sarj = lambda e: IsyeriEylemi((2,) * 4, (1,) * 3, 0)      # her şey açık + batarya tam şarj
    for g in range(30):
        env.reset(g)
        while True:
            onceki_tepe = env.aylik_tepe_kw
            _, _, bitti = env.step(tam_sarj(env))
            sb = env.son_bilgi
            assert sb["cekis_kw"] <= max(onceki_tepe, sb["zorunlu_net_kw"]) + 1e-6
            if bitti:
                break


def test_tepe_kalkani_tepeyi_dusurur_ve_hizmeti_bozmaz():
    c_acik = isyeri_yapilandirma(tepe_kalkani=True, teslim_kalkani=True)
    c_kapali = isyeri_yapilandirma(teslim_kalkani=True)
    pol = lambda e: IsyeriEylemi((2,) * 4, (1,) * 3, BATARYA_BEKLE)       # saf kontrolsüz
    sonuc = {}
    for ad, c in (("acik", c_acik), ("kapali", c_kapali)):
        env, _ = kur(c, adet=30)
        tepe = 0.0
        hedef = []
        for g in range(30):
            oz, _ = gun_oyna(env, pol, g)
            hedef.append(oz["ev_hedef_orani"])
            tepe = max(tepe, env.aylik_tepe_kw)
        sonuc[ad] = (tepe, min(hedef))
    assert sonuc["acik"][0] < sonuc["kapali"][0] - 1.0     # tepe gerçekten düştü
    assert sonuc["acik"][1] == 1.0                          # hizmet kalitesi korundu (teslim kalkanıyla)


def test_kalkanlar_kapaliyken_eylem_aynen_uygulanir():
    c = isyeri_yapilandirma()
    env, _ = kur(c, adet=1)
    env.reset(0)
    for _ in range(9):
        env.step(hic(env))
    env.step(IsyeriEylemi((1, 2, 0, 1), (1, 1, 1), 0))
    sb = env.son_bilgi
    assert sb["ev_seviye"] == (1, 2, 0, 1)
    assert sb["istenen_kw"] == pytest.approx(-c.batarya.p_max_kw)
