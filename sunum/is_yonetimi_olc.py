"""Ajan ile mekanik kuralın işleri (araç şarjı, makineler) saat saat nasıl çalıştırdığını ölçer (filtresiz dünya, Aşama 7).

Ajan = q_tablolari_filtresiz_q_learning.npz'deki 5 ajanın topluluğu; kural = asama7_ayar.json'daki saat programı.
Çalıştırma: python sunum/is_yonetimi_olc.py
"""
import json, pathlib, sys
from collections import Counter
import numpy as np
KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from mikro_sebeke.batarya import Batarya
from mikro_sebeke.blok_ajan import AYARLAR
from mikro_sebeke.blok_ajan2 import Blok2AjanPolitikasi
from mikro_sebeke.hiyerarsik import egitim_cfg
from mikro_sebeke.isyeri_simulator import IsyeriOrtami
from mikro_sebeke.rakipler import KontrolsuzPolitika, SaatProgramiPolitikasi
from mikro_sebeke.tarife import Tarife
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri

cfg = egitim_cfg({"teslim_kalkani": False, "tepe_kalkani": False})
z = np.load(KOK / "cikti_v3" / "q_tablolari_filtresiz_q_learning.npz")
tab = [np.mean([z[f"Qf_{t}"] for t in range(5)], 0), np.sum([z[f"Nf_{t}"] for t in range(5)], 0),
       np.mean([z[f"Qb_{t}"] for t in range(5)], 0), np.sum([z[f"Nb_{t}"] for t in range(5)], 0)]
ayar = json.load(open(KOK / "cikti_v3" / "asama7_ayar.json"))


def oyna(pol_fn):
    k = {a: np.zeros(24) for a in ("ev", "mak", "cekis", "bat")}
    secim, n = Counter(), 0
    for akis in AKIS_TOHUMLARI["test"]:
        gunler = isyeri_gunleri(cfg, akis, 90)
        pol = pol_fn()
        env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gunler)
        for d in range(len(gunler)):
            g = env.reset(d); pol.sifirla(); n += 1
            for h in range(24):
                e = pol.eylem(g)
                if isinstance(pol, Blok2AjanPolitikasi) and h % 4 == 0:
                    secim[(h, pol._edf.p["esik"], pol._edf.p["tavan_kw"])] += 1
                g, _, _ = env.step(e)
                b = env.son_bilgi
                k["ev"][h] += b["ev_kw"]; k["mak"][h] += b["makine_kw"]; k["cekis"][h] += b["cekis_kw"]; k["bat"][h] += b["batarya_kw"]
    return {a: v / n for a, v in k.items()}, secim, n


sonuc = {}
for ad, fn in (("Yönetim yok", lambda: KontrolsuzPolitika(cfg)), ("Saat kuralı", lambda: SaatProgramiPolitikasi(cfg, **ayar)),
               ("Ajan", lambda: Blok2AjanPolitikasi(cfg, *tab))):
    sonuc[ad] = oyna(fn)
puant = [h for h in range(24) if cfg.tarife.dilim_of_saat[h] == "puant"]
print("puant saatleri:", puant)
print(f"{'saat':>4} | " + " | ".join(f"{ad:^29}" for ad in sonuc))
print(f"{'':>4} | " + " | ".join(f"{'araç':>6} {'makine':>6} {'şebeke':>7} {'bat':>6}" for _ in sonuc))
for h in range(24):
    print(f"{h:>4} | " + " | ".join(f"{r[0]['ev'][h]:6.1f} {r[0]['mak'][h]:6.1f} {r[0]['cekis'][h]:7.1f} {r[0]['bat'][h]:6.1f}" for r in sonuc.values()))
for ad, (k, _, n) in sonuc.items():
    is_ = k["ev"] + k["mak"]
    print(f"{ad}: günlük araç {k['ev'].sum():.0f} kWh, makine {k['mak'].sum():.0f} kWh; "
          f"işlerin puantta (pahalı) çalışan payı %{100 * is_[puant].sum() / is_.sum():.1f}; "
          f"ortalama günün en yüksek saatlik şebeke çekişi {k['cekis'].max():.1f} kW (saat {k['cekis'].argmax()})")
_, secim, n = sonuc["Ajan"]
print("\nAjanın yük kararları (blok başlangıcı -> en sık seçilen eşik/tavan, payı):")
for h in range(0, 24, 4):
    c = Counter({(e, t): v for (hh, e, t), v in secim.items() if hh == h})
    top = c.most_common(2)
    tot = sum(c.values())
    print(f"  {h:02d}-{h + 4:02d}: " + ", ".join(f"eşik {e} TL / tavan {t:.0f} kW (%{100 * v / tot:.0f})" for (e, t), v in top))

kayit = {"aciklama": "Filtresiz dünya, 4 test akışı x 90 gün ortalaması; saat başına ortalama kW. Üreten: python sunum/is_yonetimi_olc.py",
         "puant_saatleri": puant, "ges_nominal_kw": list(cfg.ortam.ges_gunesli)}
for ad, (k, _, n) in sonuc.items():
    is_ = k["ev"] + k["mak"]
    kayit[ad] = {"arac_kw": k["ev"].round(2).tolist(), "makine_kw": k["mak"].round(2).tolist(),
                 "sebeke_kw": k["cekis"].round(2).tolist(), "batarya_kw": k["bat"].round(2).tolist(),
                 "puantta_is_payi": round(float(is_[puant].sum() / is_.sum()), 4),
                 "gunluk_arac_kwh": round(float(k["ev"].sum()), 1), "gunluk_makine_kwh": round(float(k["mak"].sum()), 1)}
json.dump(kayit, open(KOK / "cikti_v3" / "is_yonetimi_saatlik.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("kaydedildi: cikti_v3/is_yonetimi_saatlik.json")
