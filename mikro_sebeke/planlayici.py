"""Optimizasyon planlayıcı (MILP/LP): MPC rakibi ve mükemmel bilgili alt maliyet sınırı için ortak model.

Bir ufuk (H saat) için şunu minimize eder:

    sum_k fiyat_k*cekis_k - satis*satis_k + yipranma_k      (fatura + batarya)
    + birim_demant * (tepe - tepe0)                          (artımlı tepe cezası)
    + ev_ceza * eksik_kwh + gecikme_ceza * gecikme_proxy     (hizmet cezaları)
    - terminal_deger * son_SoC * kapasite                    (ufuk sonu batarya değeri)

Kısıtlar: güç dengesi, batarya SoC dinamiği (verimli), EV enerji ihtiyacı (araç penceresinde, nokta
gücüyle sınırlı), makine işleri (aynı anda tek iş, ikili çalışma), tepe >= her saatlik çekiş.

Yıpranma dışbükey (derinlik^1.5) olduğundan teğet doğrularla ALTTAN yaklaşılır (epigraf). Bu yüzden
``tam_sayi=False`` (makineler gevşetilmiş) çözüm gerçekten bir ALT maliyet sınırıdır.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix


class _Model:
    def __init__(self):
        self.lb, self.ub, self.c, self.integ = [], [], [], []
        self.r, self.k, self.v = [], [], []
        self.rlb, self.rub = [], []

    def var(self, lb=0.0, ub=np.inf, maliyet=0.0, tam=0) -> int:
        self.lb.append(lb); self.ub.append(ub); self.c.append(maliyet); self.integ.append(tam)
        return len(self.lb) - 1

    def satir(self, terimler, lo=-np.inf, hi=np.inf):
        i = len(self.rlb)
        for j, a in terimler:
            self.r.append(i); self.k.append(j); self.v.append(a)
        self.rlb.append(lo); self.rub.append(hi)

    def coz(self, zaman_siniri=10.0):
        n, m = len(self.lb), len(self.rlb)
        A = coo_matrix((self.v, (self.r, self.k)), shape=(m, n)).tocsr()
        return milp(c=np.array(self.c), integrality=np.array(self.integ),
                    bounds=Bounds(np.array(self.lb), np.array(self.ub)),
                    constraints=LinearConstraint(A, np.array(self.rlb), np.array(self.rub)),
                    options={"time_limit": zaman_siniri, "mip_rel_gap": 1e-3, "presolve": True})


def planla(*, H, net_taban, fiyat, satis_fiyati, tepe0, soc0, bat, birim_demant,
           araclar=(), isler=(), makine_guc=(), bekleme_kw=0.0, ev_cfg=None,
           ev_ceza=10.0, gecikme_ceza=150.0, terminal_deger=0.0,
           gecikmeye_izin=True, tam_sayi=True, zaman_siniri=10.0):
    """Planı kurar ve çözer.

    Parametreler:
        H: ufuk (saat). net_taban: (H,) sabit yük - GES (kW). fiyat: (H,) alış fiyatı.
        tepe0, soc0: başlangıç aylık tepe ve SoC. bat: ``BataryaCfg``.
        araclar: dict(varis, ayrilis, kalan) listesi; saatler ufuğa göre (0..H), pencere [varis, ayrilis).
        isler: dict(makine, hazir, teslim, kalan) listesi; saatler ufuğa göre (negatif olabilir).
        makine_guc: makine başına çalışma gücü (kW). bekleme_kw: boştaki çekiş (sabit, net_taban'a eklenir).
        gecikmeye_izin: True ise iş teslimden sonra da çalışabilir (gecikme cezasıyla); False ise
            iş yalnızca [hazir, teslim) penceresinde çalışır.
    Dönüş: dict(durum, hedef, ev_guc[arac][k], makine[makine][k], sarj[k], desarj[k], tepe) ya da
        çözülemezse ``durum != 0``.
    """
    m = _Model()
    cap, eta = bat.kapasite_kwh, bat.verim_sarj
    kull = cap * (bat.soc_max - bat.soc_min)
    g = [m.var(0, np.inf, fiyat[k]) for k in range(H)]
    s = [m.var(0, np.inf, -satis_fiyati) for k in range(H)]
    c = [m.var(0, bat.p_max_kw, 0.0) for k in range(H)]
    d = [m.var(0, bat.p_max_kw, 0.0) for k in range(H)]
    w = [m.var(0, np.inf, 1.0) for k in range(H)]
    soc = [m.var(bat.soc_min, bat.soc_max, 0.0) for k in range(H)]
    soc[-1] = m.var(bat.soc_min, bat.soc_max, -terminal_deger * cap)
    tepe = m.var(tepe0, np.inf, birim_demant)

    # Yıpranma teğetleri: depo çıkışı = d / verim_desarj, derinlik = çıkış / kullanılabilir.
    def f(dk):
        return bat.yipranma_katsayisi_tl * kull * min(max(dk / bat.verim_desarj / kull, 0.0), 1.0) ** bat.yipranma_ussu
    teget = []
    for d0 in np.linspace(0.0, bat.p_max_kw, 6)[:-1]:
        h = 1e-3
        egim = (f(d0 + h) - f(d0)) / h
        teget.append((egim, f(d0) - egim * d0))
    teget.append(((f(bat.p_max_kw) - f(bat.p_max_kw - 1e-3)) / 1e-3, f(bat.p_max_kw) - bat.p_max_kw *
                  (f(bat.p_max_kw) - f(bat.p_max_kw - 1e-3)) / 1e-3))

    ev_terim = [[] for _ in range(H)]
    mak_terim = [[] for _ in range(H)]
    ev_p = []
    for a in araclar:
        pv = {}
        for k in range(max(0, a["varis"]), min(H, a["ayrilis"])):
            pv[k] = m.var(0, ev_cfg.nokta_guc_kw, 0.0)
            ev_terim[k].append(pv[k])
        eksik = m.var(0, np.inf, ev_ceza)
        m.satir([(v, ev_cfg.sarj_verimi) for v in pv.values()] + [(eksik, 1.0)], a["kalan"], a["kalan"])
        ev_p.append(pv)

    mak_x = [dict() for _ in makine_guc]
    mak_k = {}
    for j in isler:
        mi, tr, hz = j["makine"], j["teslim"], j["hazir"]
        ilk = max(0, hz)
        son = H if gecikmeye_izin else min(H, tr)
        xs = {}
        for k in range(ilk, son):
            xs[k] = m.var(0, 1, 0.0, 1 if tam_sayi else 0)
            mak_terim[k].append((mi, xs[k]))
            mak_k.setdefault((mi, k), []).append(xs[k])
            mak_x[mi][k] = mak_x[mi].get(k, []) + [xs[k]]
        yok = m.var(0, np.inf, gecikme_ceza * 5)          # ufukta bitirilemeyen iş (aşırı pahalı)
        m.satir([(v, 1.0) for v in xs.values()] + [(yok, 1.0)], j["kalan"], j["kalan"])
        if gecikmeye_izin:
            # gecikme vekili: teslimden sonra, saat başında bitmemiş iş saati (>= kalan - o ana kadar yapılan)
            for k in range(max(0, tr), H):
                u = m.var(0, np.inf, gecikme_ceza)
                m.satir([(u, 1.0)] + [(xs[kk], 1.0) for kk in xs if kk < k], j["kalan"], np.inf)
    for (mi, k), vs in mak_k.items():
        if len(vs) > 1:
            m.satir([(v, 1.0) for v in vs], -np.inf, 1.0)

    for k in range(H):
        # güç dengesi: g - s - c + d - EV - makine = net_taban + bekleme
        terimler = [(g[k], 1.0), (s[k], -1.0), (c[k], -1.0), (d[k], 1.0)]
        terimler += [(v, -1.0) for v in ev_terim[k]]
        terimler += [(x, -(makine_guc[mi] - bekleme_kw)) for mi, x in mak_terim[k]]
        rhs = net_taban[k] + bekleme_kw * len(makine_guc)
        m.satir(terimler, rhs, rhs)
        # SoC dinamiği
        onceki = [] if k == 0 else [(soc[k - 1], -1.0)]
        sabit = soc0 if k == 0 else 0.0
        m.satir([(soc[k], 1.0)] + onceki + [(c[k], -eta / cap), (d[k], 1.0 / (bat.verim_desarj * cap))], sabit, sabit)
        for egim, kesim in teget:
            m.satir([(w[k], 1.0), (d[k], -egim)], kesim, np.inf)
        m.satir([(tepe, 1.0), (g[k], -1.0)], 0.0, np.inf)

    r = m.coz(zaman_siniri)
    if r.x is None:
        return {"durum": r.status}
    x = r.x
    return {
        "durum": r.status, "hedef": float(r.fun) - birim_demant * tepe0,
        "ev_guc": [{k: float(x[v]) for k, v in pv.items()} for pv in ev_p],
        "makine": [{k: float(sum(x[v] for v in vs)) for k, vs in mx.items()} for mx in mak_x],
        "sarj": [float(x[v]) for v in c], "desarj": [float(x[v]) for v in d],
        "tepe": float(x[tepe]), "soc": [float(x[v]) for v in soc],
    }
