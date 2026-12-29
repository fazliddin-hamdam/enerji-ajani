"""Sunumdaki karar süresi (ajan vs MPC) ve Q tablosu kapsamını ölçer. Çalıştırma: python sunum/karar_suresi_olc.py"""
import time, numpy as np, sys
import pathlib
KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from mikro_sebeke.blok_ajan2 import Blok2AjanPolitikasi
from mikro_sebeke.hiyerarsik import egitim_cfg
from mikro_sebeke.rakipler import MPCPolitikasi, KontrolsuzPolitika
from mikro_sebeke.veri_uretici import AKIS_TOHUMLARI, isyeri_gunleri, isyeri_uretici
from mikro_sebeke.isyeri_simulator import IsyeriOrtami
from mikro_sebeke.tarife import Tarife
from mikro_sebeke.batarya import Batarya
B = {"teslim_kalkani": False, "tepe_kalkani": False}
cfg = egitim_cfg(B)
z = np.load(KOK / "cikti_v3" / "q_tablolari_filtresiz_q_learning.npz")
Qf = np.mean([z[f"Qf_{t}"] for t in range(5)], 0); Nf = np.sum([z[f"Nf_{t}"] for t in range(5)], 0)
Qb = np.mean([z[f"Qb_{t}"] for t in range(5)], 0); Nb = np.sum([z[f"Nb_{t}"] for t in range(5)], 0)
print("yuk tablosu denenen durum orani (tek ajan ort.):", np.mean([(z[f'Nf_{t}'].sum(1)>0).mean() for t in range(5)]),
      "hucre:", np.mean([(z[f'Nf_{t}']>0).mean() for t in range(5)]))
print("batarya tablosu denenen durum orani:", np.mean([(z[f'Nb_{t}'].sum(1)>0).mean() for t in range(5)]),
      "hucre:", np.mean([(z[f'Nb_{t}']>0).mean() for t in range(5)]))
def zamanla(pol, gun):
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), isyeri_uretici(cfg, AKIS_TOHUMLARI["test"][0]))
    ts = []
    for d in range(gun):
        g = env.reset(None)
        for h in range(24):
            t0 = time.perf_counter(); e = pol.eylem(g); ts.append(time.perf_counter() - t0)
            g, _, _ = env.step(e)
    return np.mean(ts) * 1000, np.median(ts) * 1000
print("ajan ms/karar (ort, medyan):", zamanla(Blok2AjanPolitikasi(cfg, Qf, Nf, Qb, Nb), 30))
print("MPC  ms/karar (ort, medyan):", zamanla(MPCPolitikasi(cfg, terminal_deger=3.0), 3))
