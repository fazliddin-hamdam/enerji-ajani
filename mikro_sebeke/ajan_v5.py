"""v5 derin ajan: işleri KENDİSİ yöneten, saatlik ve cihaz başına karar veren dallanan DQN.

v4 ajanları her 4 saatte bir yalnızca elle yazılmış zamanlayıcının (EDF) ayarını seçiyordu; hangi aracın ve makinenin
ne zaman çalışacağına zamanlayıcı karar veriyordu. Bu ajanda zamanlayıcı YOK. Her saat, her cihaz için doğrudan:

    8 şarj noktası : her biri için: yetişmek için gereken en az güç / +1 kademe / +2 kademe / tam güç
                     -> 8 baş, ağırlıkları ortak ("en az gereken" = kalan enerji / kalan süre; aritmetik)
    3 makine       : her biri için şimdi çalış / pay bitince çalış -> 3 baş, ağırlıkları ortak (+ makine kimliği)
    batarya        : bekle / güvenli şarj / zirve kes / zirve kes + güvenli şarj / yarım deşarj (saat saat)
    soğuk depo     : termostat hedefi 1,6 / 2,3 / 3,0 / 3,7 / 4,4 °C

Ne zaman fazladan şarj edileceğine, hangi makinenin öne alınacağına ve zirveden nasıl kaçınılacağına ajan karar verir;
seçenekler yalnızca yetişebilir kararlarla sınırlıdır.

Ağ (Tavakoli vd. 2018, dallanan DQN; cihaz başlarında ağırlık paylaşımı):
    ortak gövde : 53 genel özellik -> 256 -> 256
    araç başı   : [gövde, o noktanın 7 özelliği]  -> 128 -> 4      (8 noktada aynı ağ)
    makine başı : [gövde, o makinenin 7 özelliği + kimlik] -> 128 -> 2   (3 makinede aynı ağ)
    batarya, depo başları: gövde -> 5

Öğrenme: Double DQN, dueling başlar (Q_d = V + A_d - ort(A_d)). Her baş KENDİ ödülüyle ayrı bir TD hedefine öğrenir
(fark ödülleri, Wolpert ve Tumer 2002): bir cihazın ödülü, "bu saatte ben çalışmasaydım" fatura ve zirve cezasının ne
kadar değişeceği + kendi cezası (aracı yarım kalırsa, işi gecikirse, depo bant dışına çıkarsa, batarya yıpranması).
Ortak tek ödülde 13 kararın etkisi birbirine karışıyordu; böylece her cihaz kendi katkısını görür. Araç ve makine
cezaları ayrıca potansiyel tabanlı şekillendirmeyle (Ng vd. 1999) kaçınılmaz hale geldiği saatte gösterilir.
Araç ve makine başları için hedef, o aracın ayrılana / işin bitene kadar gerçekte yaşanan fark ödüllerinin toplamıdır
(Monte Carlo getirisi, indirimsiz); batarya ve depo başları Double DQN ile (γ = 0,99) öğrenir.
Fark ödüllerinin toplamı, gerçek maliyetin kontrol edilebilir kısmıdır; ölçüm her zaman gerçek maliyetle yapılır.
Öğretmenle başlama (isteğe bağlı): eğitimin başında davranışın bir kısmı elle yazılmış kuraldan gelir (olasılık 1 -> 0);
ajan önce öğretmenin kararlarının gerçek sonuçlarını öğrenir, sonra bu değerlere göre en iyisini seçer (politika
iyileştirme). DQfD marj kaybı (Hester vd. 2018) ajanın öğretmenden ancak değer farkı açıkça büyükse sapmasını sağlar. Öğretmen sonra tamamen devreden çıkar. Batarya ve depoda depolanan enerjinin değeri potansiyel olarak
eklenir (en iyi politikayı değiştirmez). Hiçbir güvenlik filtresi yok. Boş şarj noktası ve hazır işi olmayan makinenin başı kayba katılmaz. En iyi ağ doğrulama
yılında (2022) seçilir.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import time
from collections import deque

import numpy as np

from .batarya import Batarya
from .esnek_yuk import ev_zorunlu_seviye
from .gercek_veri import gunler as gercek_gunler
from .isyeri_simulator import BATARYA_SEVIYELERI, IsyeriEylemi, IsyeriOrtami
from .rakipler import Politika
from .rakipler_v4 import cekis_tahmini, degerlendir, zirve_bataryasi
from .tarife import Tarife

N_EV, N_MAK = 8, 3
EV_SEV, BAT_SEV, DEPO_SEV = 4, len(BATARYA_SEVIYELERI), 5
EV_EK = (0, 1, 2, 4)                      # araç seçenekleri: en az gereken kademe + 0 / 1 / 2 / tam
DEPO_HEDEF = (1.6, 2.3, 3.0, 3.7, 4.4)    # depo seçenekleri: termostat hedefi (°C)
G_BOY, EV_BOY, MAK_BOY = 53, 7, 7
OBS_BOY = G_BOY + N_EV * EV_BOY + N_MAK * MAK_BOY          # 130


def gozlem(g, cfg) -> np.ndarray:
    """Gözlemi tek vektöre çevirir: [genel 53 | 8 x araç 7 | 3 x makine 7].

    Araç ve makine özelliklerinin son ikisi, şimdiki fiyatın o cihazın kalan penceresindeki (araç: ayrılışa kadar,
    makine: teslime kadar) yeri: daha ucuz saatlerin oranı ve pencere ortalamasına oran.
    """
    x = np.zeros(OBS_BOY, dtype=np.float32)
    h = g.saat
    x[0], x[1] = math.sin(2 * math.pi * h / 24), math.cos(2 * math.pi * h / 24)
    x[2 + h // 4] = 1.0                                             # 2-7 blok
    x[8] = 1.0 if g.hafta_sonu else 0.0
    x[9] = (g.ay_gunu or 0) / 30.0
    x[10] = g.soc
    x[11] = ((g.depo_sicaklik if g.depo_sicaklik is not None else 3.0) - 3.0) / 2.0
    x[12] = (g.dis_sicaklik or 15.0) / 30.0
    net = g.tuketim_kw - g.ges_kw
    x[13] = g.aylik_tepe_kw / 250.0
    x[14] = net / 250.0
    x[15] = (g.aylik_tepe_kw - net) / 100.0
    x[16] = g.ges_kw / 80.0
    x[17] = g.tuketim_kw / 170.0
    f = np.asarray(g.fiyat_tahmini, dtype=np.float32)
    ort = float(f.mean())
    x[18:42] = f / ort - 1.0
    x[42] = ort / 3.2 - 1.0
    x[43] = g.gozlenen_fiyat / 3.2 - 1.0
    giris = cfg.ev.nokta_guc_kw * cfg.ev.sarj_verimi
    zor = 0.0
    o = G_BOY
    for i, e in enumerate(g.ev):
        if e is None:
            continue
        z = ev_zorunlu_seviye(e.kalan_kwh, e.kalan_saat, cfg.ev)
        zor += cfg.ev.seviyeler[z] * cfg.ev.nokta_guc_kw
        b = o + i * EV_BOY
        x[b] = 1.0
        x[b + 1] = e.kalan_kwh / 60.0
        x[b + 2] = e.kalan_saat / 14.0
        x[b + 3] = (e.kalan_saat - e.kalan_kwh / giris) / 10.0      # pay (saat)
        x[b + 4] = z / (len(cfg.ev.seviyeler) - 1)                   # bu saatte gereken en düşük kademe
        w = f[:max(1, min(24, e.kalan_saat))]
        x[b + 5] = float(np.mean(w < f[0]))                            # 0 = penceredeki en ucuz saat
        x[b + 6] = float(f[0] / w.mean()) - 1.0
    evs = [e for e in g.ev if e is not None]
    x[44] = len(evs) / 8.0
    x[45] = sum(e.kalan_kwh for e in evs) / 150.0
    x[46] = zor / 88.0
    o = G_BOY + N_EV * EV_BOY
    hazir = 0
    for j, m in enumerate(g.makine):
        if not m.hazir:
            continue
        hazir += 1
        b = o + j * MAK_BOY
        x[b] = 1.0
        x[b + 1] = m.kalan_saat / 8.0
        x[b + 2] = min(m.teslime_saat, 24) / 18.0
        x[b + 3] = (m.teslime_saat - m.kalan_saat) / 12.0
        x[b + 4] = cfg.makine.makineler[j].guc_kw / 30.0
        w = f[:max(1, min(24, m.teslime_saat))]
        x[b + 5] = float(np.mean(w < f[0]))
        x[b + 6] = float(f[0] / w.mean()) - 1.0
    x[47] = hazir / 3.0
    x[48] = sum(m.kalan_saat for m in g.makine if m.hazir) / 15.0
    x[49] = 1.0 if any(m.hazir and m.teslime_saat - m.kalan_saat <= 0 for m in g.makine) else 0.0
    x[50] = min(f[:4].mean(), 10.0) / ort - 1.0                     # önümüzdeki 4 saat
    x[51] = float(np.argmin(f)) / 23.0                              # en ucuz saate uzaklık
    x[52] = float(np.argmax(f)) / 23.0
    return x


def potansiyel(g, cfg) -> float:
    """Φ(s) = -(kaçınılmaz eksik şarj x araç cezası + kaçınılmaz gecikme saati x gecikme cezası), TL."""
    giris = cfg.ev.nokta_guc_kw * cfg.ev.sarj_verimi
    ev = sum(max(0.0, e.kalan_kwh - e.kalan_saat * giris) for e in g.ev if e is not None)
    mk = sum(max(0, m.kalan_saat - max(m.teslime_saat, 0)) for m in g.makine if m.hazir)
    return -(cfg.ev.ceza_tl_kwh * ev + cfg.makine.gecikme_ceza_tl_saat * mk)


def _ag(torch, gizli=256, bas=128):
    nn = torch.nn

    class CihazQ(nn.Module):
        def __init__(self):
            super().__init__()
            self.govde = nn.Sequential(nn.Linear(G_BOY, gizli), nn.ReLU(), nn.Linear(gizli, gizli), nn.ReLU())
            self.ev = nn.Sequential(nn.Linear(gizli + EV_BOY, bas), nn.ReLU(), nn.Linear(bas, EV_SEV))
            self.mak = nn.Sequential(nn.Linear(gizli + MAK_BOY + N_MAK, bas), nn.ReLU(), nn.Linear(bas, 2))
            self.bat = nn.Linear(gizli, BAT_SEV)
            self.depo = nn.Linear(gizli, DEPO_SEV)
            self.v = nn.Linear(gizli, 1)
            self.register_buffer("kimlik", torch.eye(N_MAK))

        def forward(self, x):
            """x: (B, 108) -> (ev (B,8,5), mak (B,3,2), bat (B,5), depo (B,5))."""
            B = x.shape[0]
            h = self.govde(x[:, :G_BOY])
            evf = x[:, G_BOY:G_BOY + N_EV * EV_BOY].reshape(B, N_EV, EV_BOY)
            mkf = x[:, G_BOY + N_EV * EV_BOY:].reshape(B, N_MAK, MAK_BOY)
            ev = self.ev(torch.cat([h[:, None].expand(B, N_EV, h.shape[1]), evf], 2))
            kim = self.kimlik[None].expand(B, N_MAK, N_MAK)
            mak = self.mak(torch.cat([h[:, None].expand(B, N_MAK, h.shape[1]), mkf, kim], 2))
            v = self.v(h)                                            # (B, 1) ortak durum değeri (dueling)
            duel = lambda a_: a_ - a_.mean(-1, keepdim=True)
            bat, dep = self.bat(h), self.depo(h)
            return (v[:, :, None] + duel(ev), v[:, :, None] + duel(mak), v + duel(bat), v + duel(dep))
    return CihazQ()


def fiziksel_eylem(g, ev_a, mak_a, bat_a, dep_a, cfg) -> IsyeriEylemi:
    """Ajanın seçeneklerini cihaz komutlarına çevirir (yalnız aritmetik, optimizasyon yok).

    Araç: en az gereken kademe (kalan enerji / kalan süre) + seçilen ek kademe. Makine: 1 = şimdi çalış,
    0 = pay bitince çalış (teslime kalan saat <= kalan iş). Depo: seçilen hedef sıcaklığı tutan termostat.
    """
    from .soguk_depo import kontrolcu
    tam = len(cfg.ev.seviyeler) - 1
    ev = []
    for e, a_ in zip(g.ev, ev_a):
        if e is None:
            ev.append(0)
        else:
            z = ev_zorunlu_seviye(e.kalan_kwh, e.kalan_saat, cfg.ev)
            ev.append(min(tam, z + EV_EK[int(a_)]))
    mak = [1 if (int(a_) == 1 or (m.hazir and m.teslime_saat - m.kalan_saat <= 0)) else 0
           for m, a_ in zip(g.makine, mak_a)]
    dep = (kontrolcu(g.depo_sicaklik, g.dis_sicaklik, DEPO_HEDEF[int(dep_a)], g.saat, bool(g.hafta_sonu), cfg.depo)
           if g.depo_sicaklik is not None else -1)
    e = IsyeriEylemi(tuple(ev), tuple(mak), 2, dep)
    b = int(bat_a)
    if b == 4:
        bat = 3                                                       # yarım deşarj
    elif b == 0 or g.aylik_tepe_kw <= 0.0:
        bat = 2                                                       # bekle
    else:
        cekis = cekis_tahmini(g, e, cfg)                              # bu saatin araç/makine/depo kararlarıyla
        if b == 1:                                                    # güvenli şarj: yeni tepe yaratmadan yarım güç
            bat = 1 if g.soc < 0.88 and cekis + 0.5 * cfg.batarya.p_max_kw <= g.aylik_tepe_kw else 2
        else:                                                         # zirve kes (%95), 3: + güvenli şarj
            bat = zirve_bataryasi(g, cekis, 0.95, cfg, sarj_izni=(b == 3))
    return e._replace(batarya=bat)


def _eylem(q) -> tuple:
    ev, mak, bat, dep = q
    return ev.argmax(-1), mak.argmax(-1), bat.argmax(-1), dep.argmax(-1)


class CihazDQNPolitikasi(Politika):
    """Eğitilmiş ağı uygular: her saat her cihaz için en büyük Q'lu kararı seçer."""

    def __init__(self, cfg, durum_sozlugu, ad="Ajan (derin, işleri kendisi yönetiyor)"):
        import torch
        self.ad = ad
        self._cfg = cfg
        self._torch = torch
        self._net = _ag(torch)
        self._net.load_state_dict(durum_sozlugu)
        self._net.eval()

    def eylem(self, g):
        with self._torch.no_grad():
            ev, mak, bat, dep = _eylem(self._net(self._torch.from_numpy(gozlem(g, self._cfg))[None]))
        return fiziksel_eylem(g, ev[0], mak[0], bat[0], dep[0], self._cfg)


@dataclasses.dataclass
class CihazDQNAyar:
    gun: int = 10000              # eğitim günü (2016-2021 = 2192 gün; ~4,6 tur) = 240.000 saatlik karar
    gama_is: float = 1.0          # araç ve makine başları: her araç/iş sonlu bir bölüm; indirim erteleme yanlılığı yaratır
    gama: float = 0.99            # batarya ve depo başları (sürekli), saat başına
    n_adim: int = 1               # batarya ve depo için n adımlı getiri (24 denendi, doğrulamada yardım etmedi)
    lr: float = 2e-4
    parti: int = 128
    havuz: int = 300_000
    isinma: int = 5000
    ogrenme_her: int = 2          # kaç kararda bir gradyan adımı
    tau: float = 0.005
    eps_son: float = 0.03
    eps_oran: float = 0.3
    ogretmen_oran: float = 0.4    # öğretmenle başlama: eğitimin ilk %40'ında öğretmenin kararını izleme olasılığı 1 -> 0
    eps_ogretmen: float = 0.10    # öğretmen varken ajanın kendi kararlarındaki keşif (sonra eps_son'a iner)
    marj: float = 0.8             # DQfD marj kaybı: öğretmenden ancak Q farkı bu marjı aşınca sapılır (ölçekli ödül)
    marj_agirlik: float = 1.0
    odul_olcek: float = 10.0
    dogrulama_her: int = 1000


DEPOLAMA_DEGERI_TL_KWH = 3.2        # ortalama fiyat (veri: 31 günlük ortalamaya göre ölçeklenmiş PTF)


def ogretmen_secenekleri(g, e, cfg):
    """Öğretmenin (elle yazılmış kural) fiziksel eylemini ajanın seçeneklerine çevirir."""
    tam = len(cfg.ev.seviyeler) - 1
    ev = []
    for x, lv in zip(g.ev, e.ev):
        if x is None:
            ev.append(0)
            continue
        z = ev_zorunlu_seviye(x.kalan_kwh, x.kalan_saat, cfg.ev)
        ev.append(min(range(EV_SEV), key=lambda a_: abs(min(tam, z + EV_EK[a_]) - int(lv))))
    mak = [1 if (c and m.hazir and m.teslime_saat - m.kalan_saat > 0) else 0 for c, m in zip(e.makine, g.makine)]
    b = int(e.batarya)
    bat = 3 if b in (0, 1) else 2                                     # şarj -> zirve kes + güvenli şarj; diğer -> zirve kes
    dep = 2
    if g.depo_sicaklik is not None and e.depo >= 0:
        from .soguk_depo import kontrolcu
        hedefler = [kontrolcu(g.depo_sicaklik, g.dis_sicaklik, h, g.saat, bool(g.hafta_sonu), cfg.depo) for h in DEPO_HEDEF]
        dep = min(range(DEPO_SEV), key=lambda i: (abs(hedefler[i] - e.depo), abs(i - 2)))
    return np.array(ev), np.array(mak), bat, dep


def _saat_maliyeti(net, fiyat, satis, tepe, birim_demant):
    """Bir saatlik şebeke maliyeti (fatura + artımlı zirve cezası); ``net`` = çekiş - satış (kW)."""
    cek = net if net > 0.0 else 0.0
    return cek * fiyat - (-net if net < 0.0 else 0.0) * satis + birim_demant * max(0.0, cek - tepe)


def cihaz_odulleri(g0, karar, g1, bilgi, cfg, gam=1.0):
    """Fark ödülleri (Wolpert ve Tumer): her cihaz için "bu saatte ben çalışmasaydım" maliyet farkı + kendi cezası.

    Dönüş: (r_ev (8,), r_mak (3,), r_bat, r_depo, son_ev (8,), son_mak (3,)). ``son_*``: o başın bölümü bitti mi
    (araç ayrıldı / iş kalmadı). Araç ve makine için potansiyel tabanlı şekillendirme de eklenir.
    """
    ev_k, mak_k, _, _ = karar
    c, giris = cfg, cfg.ev.nokta_guc_kw * cfg.ev.sarj_verimi
    gm = cfg.ortam.yipranma_egitim_carpan
    fiyat, satis, tepe = bilgi["gercek_fiyat"], 1.0 * c.tarife.satis_fiyati, g0.aylik_tepe_kw
    bd = c.tarife.birim_demant_fiyati
    net = bilgi["cekis_kw"] - bilgi["satis_kw"]
    C = _saat_maliyeti(net, fiyat, satis, tepe, bd)
    fark = lambda kw: -(C - _saat_maliyeti(net - kw, fiyat, satis, tepe, bd))
    r_ev, son_ev = np.zeros(N_EV, np.float32), np.ones(N_EV, np.float32)
    for i, e in enumerate(g0.ev):
        if e is None:
            continue
        p = 0.0 if e.kalan_kwh <= 1e-9 else min(c.ev.seviyeler[int(ev_k[i])] * c.ev.nokta_guc_kw, e.kalan_kwh / c.ev.sarj_verimi)
        kalan = e.kalan_kwh - p * c.ev.sarj_verimi
        phi0 = -c.ev.ceza_tl_kwh * max(0.0, e.kalan_kwh - e.kalan_saat * giris)
        r = fark(p)
        if e.kalan_saat <= 1:                                   # araç bu saatin sonunda ayrılıyor
            r += -c.ev.ceza_tl_kwh * max(0.0, kalan) - phi0
        else:
            son_ev[i] = 0.0
            r += gam * (-c.ev.ceza_tl_kwh * max(0.0, kalan - (e.kalan_saat - 1) * giris)) - phi0
        r_ev[i] = r
    r_mak, son_mak = np.zeros(N_MAK, np.float32), np.ones(N_MAK, np.float32)
    for j, m in enumerate(g0.makine):
        if not m.hazir:
            continue
        guc = c.makine.makineler[j].guc_kw - c.makine.bekleme_kw
        r = fark(guc if mak_k[j] else 0.0)
        if m.teslime_saat <= 0:
            r -= c.makine.gecikme_ceza_tl_saat                  # bu saat gecikmiş sayılır
        phi0 = -c.makine.gecikme_ceza_tl_saat * max(0, m.kalan_saat - max(m.teslime_saat, 0))
        m1 = g1.makine[j]
        if m1.hazir:
            son_mak[j] = 0.0
            r += gam * (-c.makine.gecikme_ceza_tl_saat * max(0, m1.kalan_saat - max(m1.teslime_saat, 0))) - phi0
        else:
            r += -phi0
        r_mak[j] = r
    sabit = bilgi["tuketim_kw"] + bilgi["ev_kw"] + bilgi["makine_kw"] + bilgi["depo_kw"] - bilgi["ges_kw"]
    r_bat = fark(net - sabit) - gm * bilgi["yipranma_tl"]
    r_dep = fark(bilgi["depo_kw"]) - bilgi["depo_ceza_tl"]
    # Depolanan enerjinin değeri (potansiyel tabanlı şekillendirme; en iyi politikayı değiştirmez): bataryadaki her kWh
    # ve depodaki her "biriktirilmiş soğuk" ortalama fiyat kadar değerlidir. Şarjın bedeli hemen, faydası günler sonra
    # geldiği için bu terim faydayı o saatte görünür kılar.
    gb = 0.99
    v = DEPOLAMA_DEGERI_TL_KWH
    E0, E1 = g0.soc * c.batarya.kapasite_kwh, g1.soc * c.batarya.kapasite_kwh
    r_bat += gb * v * E1 - v * E0
    if g0.depo_sicaklik is not None:
        vd = v * c.depo.c_kwh_c / c.depo.cop_ref                     # TL / °C (soğuk birikimi, elektrik karşılığı)
        r_dep += gb * vd * (c.depo.t_hedef - g1.depo_sicaklik) - vd * (c.depo.t_hedef - g0.depo_sicaklik)
    return r_ev, r_mak, float(r_bat), float(r_dep), son_ev, son_mak


def egit(cfg, tohum: int, ayar: CihazDQNAyar | None = None, kayit=print, ogretmen=None):
    """Ajanı eğitim yıllarında eğitir; doğrulama yılında en iyi ağı döndürür.

    Araç ve makine başları: her araç / iş sonlu bir bölümdür; hedef, o aracın ayrılana (işin bitene) kadar GERÇEKTE
    yaşadığı fark ödüllerinin toplamıdır (Monte Carlo getirisi, γ = 1). Ağın kendi tahminine dayanmadığı için
    iyimserlik ve kararsızlık yoktur. Batarya ve depo başları (sürekli): Double DQN, γ = 0,99.
    """
    import torch
    torch.manual_seed(tohum)
    a = ayar or CihazDQNAyar()
    rng = np.random.default_rng(70_000 + tohum)
    net = _ag(torch)
    hedef = copy.deepcopy(net)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    n_karar = a.gun * 24
    N = a.havuz
    S = np.zeros((N, OBS_BOY), np.float32)
    S2 = np.zeros_like(S)
    AE, AM = np.zeros((N, N_EV), np.int64), np.zeros((N, N_MAK), np.int64)
    AB, AD = np.zeros(N, np.int64), np.zeros(N, np.int64)
    RE, RM = np.zeros((N, N_EV), np.float32), np.zeros((N, N_MAK), np.float32)
    RB, RD = np.zeros(N, np.float32), np.zeros(N, np.float32)
    GB, GD = np.zeros(N, np.float32), np.zeros(N, np.float32)       # batarya / depo n adımlı getiri
    IB = np.zeros(N, np.int64)                                       # n adım sonraki satır
    VB = np.zeros(N, np.float32)                                     # n adımlı getirisi hazır mı
    OG = np.zeros(N, np.float32)                                     # bu satırın kararı öğretmenden mi geldi
    VE, VM = np.zeros((N, N_EV), np.float32), np.zeros((N, N_MAK), np.float32)   # getirisi hesaplandı mı
    son_satirlar: deque = deque()
    gn = a.gama ** a.n_adim
    gk = a.gama ** np.arange(a.n_adim)
    dolu = yaz = 0
    ev_bek = [[] for _ in range(N_EV)]
    mk_bek = [[] for _ in range(N_MAK)]

    def kapat(R_, V_, bek, d):
        G = 0.0
        for row in reversed(bek[d]):
            G += R_[row, d]
            R_[row, d] = G
            V_[row, d] = 1.0
        bek[d] = []

    gl = gercek_gunler(cfg, "egitim")
    gd = gercek_gunler(cfg, "dogrulama")
    env = IsyeriOrtami(cfg, Tarife(cfg.tarife), Batarya(cfg.batarya), gl)
    env._sonraki_gun = int(rng.integers(len(gl)))
    egri, en_iyi, en_iyi_gun = [], None, 0
    t0 = time.perf_counter()
    k = 0
    T = torch.from_numpy

    def ogren():
        i = rng.integers(dolu, size=a.parti)
        s, s2 = T(S[i]), T(S2[i])
        with torch.no_grad():
            qo, qh = net(s2), hedef(s2)
            sn = T(S[IB[i]])
            qo, qh = net(sn), hedef(sn)
            ileri = [qh_d.gather(-1, qo_d.argmax(-1, keepdim=True)).squeeze(-1) for qo_d, qh_d in zip(qo[2:], qh[2:])]
            y_bt = T(GB[i]) + gn * ileri[0]
            y_dp = T(GD[i]) + gn * ileri[1]
            vb = T(VB[i])
        ev, mak, bat, dep = net(s)
        q_ev = ev.gather(-1, T(AE[i])[..., None]).squeeze(-1)
        q_mk = mak.gather(-1, T(AM[i])[..., None]).squeeze(-1)
        q_bt = bat.gather(-1, T(AB[i])[:, None]).squeeze(-1)
        q_dp = dep.gather(-1, T(AD[i])[:, None]).squeeze(-1)
        m_ev = s[:, G_BOY:G_BOY + N_EV * EV_BOY:EV_BOY] * T(VE[i])
        m_mk = s[:, G_BOY + N_EV * EV_BOY::MAK_BOY] * T(VM[i])
        hub = torch.nn.functional.smooth_l1_loss
        og = T(OG[i])
        if og.sum() > 0:
            # DQfD marj kaybı (Hester vd. 2018): öğretmenin seçtiği kararın değeri, diğerlerinden en az ``marj`` büyük olsun.
            def marj_kaybi(q, a_e, maske):
                l_ = torch.full_like(q, a.marj)
                l_.scatter_(-1, a_e[..., None], 0.0)
                kay = (q + l_).max(-1).values - q.gather(-1, a_e[..., None]).squeeze(-1)
                return (kay * maske).sum() / maske.sum().clamp(min=1.0)
            m_og = og[:, None]
            k_m = (marj_kaybi(ev, T(AE[i]), s[:, G_BOY:G_BOY + N_EV * EV_BOY:EV_BOY] * m_og)
                   + marj_kaybi(mak, T(AM[i]), s[:, G_BOY + N_EV * EV_BOY::MAK_BOY] * m_og)
                   + marj_kaybi(bat, T(AB[i]), og) + marj_kaybi(dep, T(AD[i]), og))
        else:
            k_m = 0.0
        kayip = ((hub(q_bt, y_bt, reduction="none") * vb).sum() / vb.sum().clamp(min=1.0)
                 + (hub(q_dp, y_dp, reduction="none") * vb).sum() / vb.sum().clamp(min=1.0)
                 + (hub(q_ev, T(RE[i]), reduction="none") * m_ev).sum() / m_ev.sum().clamp(min=1.0)
                 + (hub(q_mk, T(RM[i]), reduction="none") * m_mk).sum() / m_mk.sum().clamp(min=1.0))
        kayip = kayip + a.marj_agirlik * k_m
        opt.zero_grad()
        kayip.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        opt.step()
        with torch.no_grad():
            for p, ph in zip(net.parameters(), hedef.parameters()):
                ph.mul_(1.0 - a.tau).add_(a.tau * p)

    eps = 1.0
    for gun in range(1, a.gun + 1):
        g = env.reset(None)
        if env.gun.gun_indeksi == gl[0].gun_indeksi:    # liste başa döndü: yarım kalan işleri kapat
            for j in range(N_MAK):
                kapat(RM, VM, mk_bek, j)
            son_satirlar.clear()
        for _ in range(24):
            x = gozlem(g, cfg)
            if ogretmen is None:
                eps = max(a.eps_son, 1.0 - (1.0 - a.eps_son) * k / (a.eps_oran * n_karar))
                beta = 0.0
            else:
                ilerleme = k / (a.ogretmen_oran * n_karar)
                beta = max(0.0, 1.0 - ilerleme)
                eps = max(a.eps_son, a.eps_ogretmen * (1.0 - ilerleme))
            ogretmenden = beta > 0.0 and rng.random() < beta
            if ogretmenden:
                ev, mak, bat, dep = ogretmen_secenekleri(g, ogretmen.eylem(g), cfg)
            else:
                with torch.no_grad():
                    ev, mak, bat, dep = (v[0].numpy() for v in _eylem(net(T(x)[None])))
                ev, mak = ev.copy(), mak.copy()
                r_ev = rng.random(N_EV) < eps
                ev[r_ev] = rng.integers(EV_SEV, size=int(r_ev.sum()))
                r_mk = rng.random(N_MAK) < eps
                mak[r_mk] = rng.integers(2, size=int(r_mk.sum()))
                bat = int(rng.integers(BAT_SEV)) if rng.random() < eps else int(bat)
                dep = int(rng.integers(DEPO_SEV)) if rng.random() < eps else int(dep)
            fz = fiziksel_eylem(g, ev, mak, bat, dep, cfg)
            g1, _, _ = env.step(fz)
            re_, rm_, rb_, rd_, te_, tm_ = cihaz_odulleri(g, fz, g1, env.son_bilgi, cfg, 1.0)
            S[yaz], S2[yaz] = x, gozlem(g1, cfg)
            AE[yaz], AM[yaz], AB[yaz], AD[yaz] = ev, mak, bat, dep
            RE[yaz], RM[yaz] = re_ / a.odul_olcek, rm_ / a.odul_olcek
            RB[yaz], RD[yaz] = rb_ / a.odul_olcek, rd_ / a.odul_olcek
            VE[yaz], VM[yaz], VB[yaz] = 0.0, 0.0, 0.0
            OG[yaz] = 1.0 if ogretmenden else 0.0
            son_satirlar.append(yaz)
            if len(son_satirlar) > a.n_adim:                            # n adım önceki satırın getirisi artık belli
                r0 = son_satirlar.popleft()
                sira = list(son_satirlar)[:a.n_adim]
                GB[r0] = RB[r0] + float(np.dot(gk[1:], RB[sira[:-1]])) if a.n_adim > 1 else RB[r0]
                GD[r0] = RD[r0] + float(np.dot(gk[1:], RD[sira[:-1]])) if a.n_adim > 1 else RD[r0]
                IB[r0], VB[r0] = sira[-1], 1.0
            for i, e in enumerate(g.ev):
                if e is not None:
                    ev_bek[i].append(yaz)
                    if te_[i] > 0.5:
                        kapat(RE, VE, ev_bek, i)
            for j, m in enumerate(g.makine):
                if m.hazir:
                    mk_bek[j].append(yaz)
                    if tm_[j] > 0.5:
                        kapat(RM, VM, mk_bek, j)
            yaz = (yaz + 1) % N
            dolu = min(dolu + 1, N)
            if dolu >= a.isinma and k % a.ogrenme_her == 0:
                ogren()
            g = g1
            k += 1
        if gun % a.dogrulama_her == 0 or gun == a.gun:
            net.eval()
            v = degerlendir(CihazDQNPolitikasi(cfg, net.state_dict()), cfg, gd)
            net.train()
            egri.append((gun, v["toplam"], v["ev_hedef_orani"], v["makine_gecikme_saat"]))
            kayit(f"[cihaz-dqn tohum {tohum}] gün {gun}: doğrulama {v['toplam']:.1f} TL/gün (fatura {v['fatura']:.0f}, "
                  f"zirve {v['demant']:.0f}, yıpr {v['yipranma']:.0f}, araç {v['ev_ceza']:.0f}, gecikme "
                  f"{v['gecikme_ceza']:.0f}, depo {v['depo_ceza']:.0f}), araç hedefi {v['ev_hedef_orani']:.3f}, "
                  f"ε={eps:.2f}, {time.perf_counter() - t0:.0f} sn")
            if en_iyi is None or v["toplam"] < en_iyi[0]:
                en_iyi = (v["toplam"], copy.deepcopy(net.state_dict()))
                en_iyi_gun = gun
    return dict(durum_sozlugu=en_iyi[1], egri=egri, en_iyi_gun=en_iyi_gun,
                sure_sn=time.perf_counter() - t0, karar_sayisi=k)
