"""Gerçek veri dünyası (v4) ajanları: tablo tabanlı (Q-Learning / SARSA) ve derin (dallanan DQN).

Her iki ajan da AYNI kararları verir, yalnızca karar fonksiyonu farklıdır. Her 4 saatte bir (günde 6 karar):

    yük ayarı  (12): EDF'nin ne kadar seçici olacağı (gün öncesi fiyatın yüzdeliği q) x güç tavanı
    batarya    (6) : bekle / güvenli şarj / zirve kes / zirve kes + güvenli şarj / sıkı zirve kes / yarım deşarj
    soğuk depo (3) : ön soğut / normal / gevşek  (termostatın hedef sıcaklığı)

Alt düzeyde deterministik parçalar SAAT SAAT çalışır: teslimi en yakın işi önce çalıştıran EDF zamanlayıcı, depo
termostatı ve seçilen batarya modu (ör. "zirve kes": çekiş aylık tepeye yaklaşınca aşan kadar deşarj). Böylece blok
başında verilen karar, blok içindeki saatlik zirvelere tepki verebilir (v4.1; v4.0'da batarya kararı 4 saat sabitti). Ödül, bloğun 4 saatlik toplam ödülüdür (göreli ödül; ölçüm her zaman gerçek maliyetle).

* Tablo ajanı: durum kovalara bölünür (yük 648, batarya 108, depo 324 durum); üç ayrı tablo.
* Dallanan DQN (Tavakoli vd. 2018, "Action Branching Architectures"): 46 sürekli özellik (yarının 24 saatlik
  fiyat eğrisi dahil) -> ortak gövde (2 x 256 nöron) -> her karar için ayrı çıkış başı. Double DQN hedefi, deneyim
  havuzu, yumuşak hedef ağı. En iyi model DOĞRULAMA yılına (2022) bakılarak seçilir; test yıllarına hiç bakılmaz.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import time

import numpy as np

from .ajanlar import QLearningAjani, SarsaAjani
from .batarya import Batarya
from .config import _epsilon_carpani
from .gercek_veri import gunler as gercek_gunler
from .isyeri_simulator import BATARYA_BEKLE, IsyeriEylemi, IsyeriOrtami
from .rakipler import EDFBilgiPolitikasi, Politika
from .rakipler_v4 import cekis_tahmini, degerlendir, depo_eylemi, zirve_bataryasi
from .soguk_depo import DEPO_MODLARI, DEPO_NORMAL
from .tarife import Tarife

BLOK = 4
Q_DEG = (0.2, 0.35, 0.5, 0.7)
TAVAN = (180.0, 210.0, 240.0)
YUK_AYARLARI = tuple(dict(q=q, tavan_kw=t) for q, t in itertools.product(Q_DEG, TAVAN))       # 12
YUK_CAPA = YUK_AYARLARI.index(dict(q=0.35, tavan_kw=210.0))
BAT_ADLARI = ("bekle", "güvenli şarj", "zirve kes", "zirve kes + güvenli şarj", "sıkı zirve kes", "yarım deşarj")
BAT_MODLARI = BAT_ADLARI
DALLAR = (len(YUK_AYARLARI), len(BAT_MODLARI), len(DEPO_MODLARI))
VARSAYILAN = (YUK_CAPA, 0, DEPO_NORMAL)
EDF_SABIT = dict(marj=3.0, ucuz_q=0.25, pahali_q=0.75)


# ---------------------------------------------------------------------------
# Alt düzey yürütücü (iki ajan da kullanır)
# ---------------------------------------------------------------------------
class BlokYurutucu:
    """Seçilen (yük ayarı, batarya modu, depo modu) ile bir saatlik fiziksel eylemi üretir."""

    def __init__(self, cfg):
        self._cfg = cfg
        self._edf = EDFBilgiPolitikasi(cfg, **EDF_SABIT, **YUK_AYARLARI[YUK_CAPA])
        self.karar = VARSAYILAN

    def uygula(self, karar):
        self.karar = tuple(int(k) for k in karar)
        ay = YUK_AYARLARI[self.karar[0]]
        self._edf.q["q"] = ay["q"]
        self._edf.p["tavan_kw"] = ay["tavan_kw"]

    def eylem(self, g):
        c = self._cfg
        e = self._edf.eylem(g)
        dep = depo_eylemi(g, self.karar[2], c) if g.depo_sicaklik is not None else -1
        e = IsyeriEylemi(e.ev, e.makine, BATARYA_BEKLE, dep)
        mod = self.karar[1]
        if mod == 5:
            bat = 3                                           # yarım deşarj (koşulsuz)
        elif mod == 0:
            bat = BATARYA_BEKLE
        else:
            cekis = cekis_tahmini(g, e, c)
            if mod == 1:                                      # güvenli şarj: yeni tepe yaratmadan yarım güç
                bat = (1 if g.soc < 0.88 and cekis + 0.5 * c.batarya.p_max_kw <= g.aylik_tepe_kw
                       else BATARYA_BEKLE)
            else:
                bat = zirve_bataryasi(g, cekis, 0.85 if mod == 4 else 0.95, c, sarj_izni=(mod == 3))
        return e._replace(batarya=bat)


# ---------------------------------------------------------------------------
# Gözlemden özellikler
# ---------------------------------------------------------------------------
OZELLIK_SAYISI = 46


def ozellik(g, cfg) -> np.ndarray:
    """46 sürekli özellik (kabaca [-1, 1] ölçeğinde). Yalnızca gözlemde olan bilgi kullanılır."""
    x = np.zeros(OZELLIK_SAYISI, dtype=np.float32)
    x[g.saat // BLOK] = 1.0                                        # 0-5 blok
    x[6] = 1.0 if g.hafta_sonu else 0.0
    x[7] = (g.ay_gunu or 0) / 30.0
    x[8] = g.soc
    x[9] = ((g.depo_sicaklik if g.depo_sicaklik is not None else 3.0) - 3.0) / 2.0
    x[10] = (g.dis_sicaklik or 15.0) / 30.0
    net = g.tuketim_kw - g.ges_kw
    x[11] = g.aylik_tepe_kw / 250.0
    x[12] = net / 250.0
    x[13] = (g.aylik_tepe_kw - net) / 100.0
    giris = cfg.ev.nokta_guc_kw * cfg.ev.sarj_verimi
    evs = [e for e in g.ev if e is not None]
    x[14] = len(evs) / 8.0
    x[15] = sum(e.kalan_kwh for e in evs) / 150.0
    x[16] = min((e.kalan_saat - e.kalan_kwh / giris for e in evs), default=10.0) / 10.0
    mk = [m for m in g.makine if m.hazir]
    x[17] = sum(m.kalan_saat for m in mk) / 15.0
    x[18] = min((m.teslime_saat - m.kalan_saat for m in mk), default=12.0) / 12.0
    f = np.asarray(g.fiyat_tahmini, dtype=np.float32)
    ort = float(f.mean())
    x[19:43] = f / ort - 1.0
    x[43] = ort / 3.2 - 1.0
    x[44] = g.ges_kw / 80.0
    x[45] = g.tuketim_kw / 170.0
    return x


# ---------------------------------------------------------------------------
# Tablo ajanı
# ---------------------------------------------------------------------------
def _kova(v, sinirlar):
    return int(np.searchsorted(sinirlar, v, side="right"))


def tablo_durumlari(g, cfg) -> tuple[int, int, int]:
    f = np.asarray(g.fiyat_tahmini, float)
    fk = _kova(f[:BLOK].mean() / f.mean(), (0.92, 1.08))
    sc = _kova(g.soc, (0.3, 0.65))
    tp = 0 if g.aylik_tepe_kw - (g.tuketim_kw - g.ges_kw) < 40.0 else 1
    en = sum(e.kalan_kwh for e in g.ev if e is not None)
    en += sum(m.kalan_saat * cfg.makine.makineler[i].guc_kw for i, m in enumerate(g.makine) if m.hazir)
    ek = _kova(en, (80.0, 200.0))
    hs = 1 if g.hafta_sonu else 0
    td = _kova(g.depo_sicaklik if g.depo_sicaklik is not None else 3.0, (2.4, 3.6))
    tx = _kova(g.dis_sicaklik or 15.0, (12.0, 24.0))
    b = g.saat // BLOK

    def idx(*parca):
        i = 0
        for k, n in parca:
            i = i * n + k
        return i
    return (idx((b, 6), (fk, 3), (sc, 3), (tp, 2), (ek, 3), (hs, 2)),
            idx((b, 6), (fk, 3), (sc, 3), (tp, 2)),
            idx((b, 6), (fk, 3), (td, 3), (tx, 3), (tp, 2)))


TABLO_BOYUT = (6 * 3 * 3 * 2 * 3 * 2, 6 * 3 * 3 * 2, 6 * 3 * 3 * 3 * 2)    # 648, 108, 324


class TabloPolitikasi(Politika):
    """Eğitilmiş üç tabloyu uygular. Güvenli açgözlü: yalnızca en az ``min_ziyaret`` kez denenmiş kararlar."""

    def __init__(self, cfg, tablolar, ad="Ajan (tablo)", min_ziyaret=5):
        self.ad = ad
        self._cfg = cfg
        self._y = BlokYurutucu(cfg)
        self._en = []
        for (Q, N), vars_ in zip(tablolar, VARSAYILAN):
            en = np.full(Q.shape[0], vars_, dtype=np.int64)
            gor = (N >= min_ziyaret).any(axis=1)
            en[gor] = np.where(N >= min_ziyaret, Q, -np.inf)[gor].argmax(axis=1)
            self._en.append(en)

    def eylem(self, g):
        if g.saat % BLOK == 0:
            s = tablo_durumlari(g, self._cfg)
            self._y.uygula([int(e[si]) for e, si in zip(self._en, s)])
        return self._y.eylem(g)


def tablo_egit(cfg, tur: str, tohum: int, gun: int, alfa=0.3, alfa_azalma=0.02, alfa_min=0.01, gama=0.9):
    """Üç tablolu ajanı eğitim yıllarında (2016-2021, döngüyle) eğitir. Dönüş: ([(Q, N) x 3], süre_sn)."""
    og = dataclasses.replace(cfg.ogrenme, alfa=alfa, alfa_azalma=alfa_azalma, alfa_min=alfa_min, gama=gama,
                             bolum_sayisi=gun, epsilon_carpan=_epsilon_carpani(1.0, 0.05, gun, 0.5))
    sinif = {"q_learning": QLearningAjani, "sarsa": SarsaAjani}[tur]
    ajanlar = [sinif(n, k, og, np.random.default_rng(50_000 + 10 * tohum + i))
               for i, (n, k) in enumerate(zip(TABLO_BOYUT, DALLAR))]
    gl = gercek_gunler(cfg, "egitim")
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gl)
    env._sonraki_gun = int(np.random.default_rng(tohum).integers(len(gl)))   # her tohum farklı günden başlar
    y = BlokYurutucu(cfg)
    t0 = time.perf_counter()
    onceki = None
    for _ in range(gun):
        g = env.reset(None)
        for saat in range(24):
            if saat % BLOK == 0:
                s = tablo_durumlari(g, cfg)
                a = [aj.eylem_sec(si) for aj, si in zip(ajanlar, s)]
                if onceki is not None:
                    for aj, so, ao, si, ai in zip(ajanlar, onceki[0], onceki[1], s, a):
                        aj.guncelle(so, ao, onceki[2], si, False, ai)
                onceki = [s, a, 0.0]
                y.uygula(a)
            g, r, _ = env.step(y.eylem(g))
            onceki[2] += r
        for aj in ajanlar:
            aj.epsilon_azalt()
    return [(aj.Q, aj.N) for aj in ajanlar], time.perf_counter() - t0


def topluluk(tablo_listesi):
    """Birden çok tohumun tabloları: Q ortalaması, ziyaret sayılarının toplamı."""
    return [(np.mean([t[i][0] for t in tablo_listesi], 0), np.sum([t[i][1] for t in tablo_listesi], 0))
            for i in range(3)]


# ---------------------------------------------------------------------------
# Dallanan DQN
# ---------------------------------------------------------------------------
def _ag(torch, gizli=256):
    nn = torch.nn

    class DallananQ(nn.Module):
        def __init__(self):
            super().__init__()
            self.govde = nn.Sequential(nn.Linear(OZELLIK_SAYISI, gizli), nn.ReLU(), nn.Linear(gizli, gizli), nn.ReLU())
            self.baslar = nn.ModuleList([nn.Linear(gizli, n) for n in DALLAR])

        def forward(self, x):
            h = self.govde(x)
            return [b(h) for b in self.baslar]
    return DallananQ()


class DQNPolitikasi(Politika):
    """Eğitilmiş DQN ağını uygular: her 4 saatte bir her başın en büyük Q'lu kararı."""

    def __init__(self, cfg, durum_sozlugu, ad="Ajan (derin, DQN)"):
        import torch
        self.ad = ad
        self._cfg = cfg
        self._torch = torch
        self._net = _ag(torch)
        self._net.load_state_dict(durum_sozlugu)
        self._net.eval()
        self._y = BlokYurutucu(cfg)

    def eylem(self, g):
        if g.saat % BLOK == 0:
            with self._torch.no_grad():
                q = self._net(self._torch.from_numpy(ozellik(g, self._cfg))[None])
            self._y.uygula([int(qi.argmax()) for qi in q])
        return self._y.eylem(g)


@dataclasses.dataclass
class DQNAyar:
    gun: int = 30000              # eğitim günü (2016-2021 = 2192 gün; ~14 tur)
    gama: float = 0.9             # 4 saatlik blok başına
    lr: float = 3e-4
    parti: int = 128
    havuz: int = 200_000
    isinma: int = 2000            # öğrenmeden önce toplanan karar sayısı
    tau: float = 0.005            # yumuşak hedef ağı güncellemesi
    eps_son: float = 0.05
    eps_oran: float = 0.5         # ε, kararların ilk %50'sinde 1'den eps_son'a doğrusal iner
    odul_olcek: float = 100.0
    dogrulama_her: int = 2500     # kaç günde bir doğrulama yılında ölçülür


def dqn_egit(cfg, tohum: int, ayar: DQNAyar | None = None, kayit=print):
    """Dallanan DQN'i eğitim yıllarında eğitir; doğrulama yılında en iyi olan ağı döndürür.

    Dönüş: dict(durum_sozlugu, egri=[(gün, doğrulama TL/gün)], en_iyi_gun, sure_sn, karar_sayisi).
    """
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(tohum)
    a = ayar or DQNAyar()
    rng = np.random.default_rng(60_000 + tohum)
    net = _ag(torch)
    hedef = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    n_karar = a.gun * (24 // BLOK)
    S = np.zeros((a.havuz, OZELLIK_SAYISI), np.float32)
    S2 = np.zeros_like(S)
    A = np.zeros((a.havuz, 3), np.int64)
    R = np.zeros(a.havuz, np.float32)
    dolu = yaz = 0

    gl = gercek_gunler(cfg, "egitim")
    gd = gercek_gunler(cfg, "dogrulama")
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gl)
    env._sonraki_gun = int(rng.integers(len(gl)))
    y = BlokYurutucu(cfg)
    egri, en_iyi, en_iyi_gun = [], None, 0
    t0 = time.perf_counter()
    k = 0
    onceki = None

    def ogren():
        i = rng.integers(dolu, size=a.parti)
        s, s2 = torch.from_numpy(S[i]), torch.from_numpy(S2[i])
        act, r = torch.from_numpy(A[i]), torch.from_numpy(R[i])
        with torch.no_grad():
            q2o = net(s2)
            q2h = hedef(s2)
            ileri = torch.stack([qh.gather(1, qo.argmax(1, keepdim=True)).squeeze(1)
                                 for qo, qh in zip(q2o, q2h)]).mean(0)
            y_ = r + a.gama * ileri
        q = net(s)
        kayip = sum(torch.nn.functional.smooth_l1_loss(qd.gather(1, act[:, d:d + 1]).squeeze(1), y_)
                    for d, qd in enumerate(q))
        opt.zero_grad()
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            for p, ph in zip(net.parameters(), hedef.parameters()):
                ph.mul_(1.0 - a.tau).add_(a.tau * p)

    for gun in range(1, a.gun + 1):
        g = env.reset(None)
        sarma = env.gun.gun_indeksi == gl[0].gun_indeksi       # liste başa döndü: geçişi havuza yazma
        if sarma:
            onceki = None
        for saat in range(24):
            if saat % BLOK == 0:
                x = ozellik(g, cfg)
                if onceki is not None:
                    S[yaz], A[yaz], R[yaz], S2[yaz] = onceki[0], onceki[1], onceki[2] / a.odul_olcek, x
                    yaz = (yaz + 1) % a.havuz
                    dolu = min(dolu + 1, a.havuz)
                    if dolu >= a.isinma:
                        ogren()
                eps = max(a.eps_son, 1.0 - (1.0 - a.eps_son) * k / (a.eps_oran * n_karar))
                if rng.random() < eps:
                    karar = [int(rng.integers(n)) for n in DALLAR]
                else:
                    with torch.no_grad():
                        karar = [int(qi.argmax()) for qi in net(torch.from_numpy(x)[None])]
                onceki = [x, karar, 0.0]
                y.uygula(karar)
                k += 1
            g, r, _ = env.step(y.eylem(g))
            onceki[2] += r
        if gun % a.dogrulama_her == 0 or gun == a.gun:
            net.eval()
            v = degerlendir(DQNPolitikasi(cfg, net.state_dict()), cfg, gd)["toplam"]
            net.train()
            egri.append((gun, v))
            kayit(f"[dqn tohum {tohum}] gün {gun}: doğrulama {v:.1f} TL/gün, ε={eps:.2f}, "
                  f"{time.perf_counter() - t0:.0f} sn")
            if en_iyi is None or v < en_iyi[0]:
                en_iyi = (v, copy.deepcopy(net.state_dict()))
                en_iyi_gun = gun
    return dict(durum_sozlugu=en_iyi[1], egri=egri, en_iyi_gun=en_iyi_gun,
                sure_sn=time.perf_counter() - t0, karar_sayisi=k)
