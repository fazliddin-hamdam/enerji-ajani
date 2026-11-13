"""Sunum için gerçek simülasyondan "bir saatlik ödül/ceza hesabı" örneği üretir (uydurma sayı yok).

Aynı günü, aynı saate kadar aynı biçimde oynar; o saatte iki seçenekten birini uygular, sonra gün sonuna kadar
ikisinde de kontrolsüz davranır (kalkanlar açık). Çıktı: o saatin maliyet bileşenleri, ödül ve gün sonu toplamı.
Çalıştırma: python -m mikro_sebeke.ornek_saat [gun] [saat]
"""
from __future__ import annotations

import json
import sys

from .batarya import Batarya
from .hiyerarsik import egitim_cfg
from .isyeri_simulator import BATARYA_BEKLE, IsyeriEylemi, IsyeriOrtami
from .tarife import Tarife
from .veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri


def _tam(env, cfg):
    return IsyeriEylemi((len(cfg.ev.seviyeler) - 1,) * env.nokta_sayisi, (1,) * env.makine_sayisi, BATARYA_BEKLE)


def _bekle(env):
    return IsyeriEylemi((0,) * env.nokta_sayisi, (0,) * env.makine_sayisi, BATARYA_BEKLE)


def ornek(gun_no=2, saat=10, akis=None):
    akis = akis or AKIS_TOHUMLARI["test"][0]
    cfg = egitim_cfg({"bilgi_seviyesi": 1})
    gunler = isyeri_gunleri(cfg, akis, gun_no + 1)
    sonuc = {}
    for ad, secim in (("hepsini şimdi çalıştır", _tam), ("ertele (hepsini kapat)", None)):
        env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gunler)
        for d in range(gun_no):                       # önceki günler: SoC/tepe/iş kuyruğu aynı olsun
            env.reset(d)
            while True:
                _, _, b = env.step(_tam(env, cfg))
                if b:
                    break
        g = env.reset(gun_no)
        for t in range(saat):
            g, _, _ = env.step(_tam(env, cfg))
        durum = {"saat": g.saat, "fiyat_gozlenen": round(g.gozlenen_fiyat, 2), "soc": round(g.soc, 2),
                 "aylik_tepe_kw": round(g.aylik_tepe_kw, 1),
                 "ev": [None if e is None else {"kalan_kwh": round(e.kalan_kwh, 1), "kalan_saat": e.kalan_saat} for e in g.ev],
                 "makine": [{"hazir": m.hazir, "kalan_saat": m.kalan_saat, "teslime_saat": m.teslime_saat} for m in g.makine],
                 "yarin_fiyat_min_max": [round(min(g.fiyat_tahmini), 2), round(max(g.fiyat_tahmini), 2)]}
        eylem = secim(env, cfg) if secim else _bekle(env)
        g2, odul, bitti = env.step(eylem)
        sb = dict(env.son_bilgi)
        saat_ozet = {k: round(float(sb[k]), 2) for k in ("cekis_kw", "ev_kw", "makine_kw", "fatura_tl", "demant_tl", "yipranma_tl", "ev_ceza_tl", "gecikme_ceza_tl")}
        saat_ozet["ev_seviye"] = list(sb["ev_seviye"]); saat_ozet["makine_calisan"] = list(sb["makine_calisan"])
        ref = env._fatura_ref[saat]
        saat_ozet["fatura_referans_tl"] = round(float(ref), 2)
        saat_ozet["odul"] = round(float(odul), 2)
        while not bitti:
            g2, _, bitti = env.step(_tam(env, cfg))
        oz = env.bolum_ozeti()
        sonuc[ad] = {"saat_ozet": saat_ozet, "gun_sonu": {k: round(float(oz[k]), 1) for k in ("toplam", "fatura", "demant", "yipranma", "ev_ceza", "gecikme_ceza")}}
        sonuc["durum"] = durum
    return sonuc


if __name__ == "__main__":
    gun = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    saat = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    print(json.dumps(ornek(gun, saat), ensure_ascii=False, indent=1))
