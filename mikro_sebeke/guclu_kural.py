"""Güçlü kural politikası: "ucuzsa doldur, pahalıysa kullan" + tepe tıraşlama, eşikleri ayarlı.

Neden var? Ajanın gerçekten bir şey öğrenip öğrenmediğini anlamak için ona adil bir rakip
gerekir. Eski kural (``KuralTabanliPolitika``) eşiklerini tarifeyi bilen biri elle seçmişti ve
aylık tepeyi hiç düşünmüyordu. Bu sınıf, bir mühendisin basit bir denetleyiciye (röle / eşik
mantığı) koyabileceği her şeyi içerir:

  1. Net yük (tüketim - GES) ``tepe_esigi``ni aşıyorsa bataryayı boşalt (tepe tıraşlama).
  2. Fiyat ``ucuz`` eşiğinin altındaysa doldur, ama aylık tepeyi aşacak kadar hızlı değil.
  3. Fiyat ``pahali`` eşiğinin üstündeyse boşalt (yarım ya da tam güç).
  4. Aksi halde bekle.

Dört sayı (``ucuz``, ``pahali``, ``tepe_esigi``, ``pahali_eylem``) eğitim günlerinden ayrı bir
doğrulama kümesinde ızgara aramasıyla ayarlanır (``ayarla``). Rakip ajan kadar "eğitilmiş"
olsun diye: ikisi de aynı bilgiyi görür (anlık fiyat, saat, yük, GES, batarya, aylık tepe).
"""

from __future__ import annotations

import itertools

import numpy as np

from .degerlendirme import degerlendir
from .simulator import BEKLE_EYLEMI, Gozlem

_TAM_SARJ, _YARIM_SARJ = 0, 1
_YARIM_DESARJ, _TAM_DESARJ = 3, 4


class GucluKuralPolitika:
    """Ayarlanabilir eşikli kural + tepe tıraşlama (bkz. modül açıklaması)."""

    def __init__(self, ucuz: float, pahali: float, tepe_esigi: float,
                 pahali_eylem: int = _TAM_DESARJ, p_max_kw: float = 50.0,
                 ad: str = "Kural (ayarlı + tepe)") -> None:
        self.ucuz = float(ucuz)
        self.pahali = float(pahali)
        self.tepe_esigi = float(tepe_esigi)
        self.pahali_eylem = int(pahali_eylem)
        self.p_max = float(p_max_kw)
        self.ad = ad

    def parametreler(self) -> dict:
        return {"ucuz": self.ucuz, "pahali": self.pahali,
                "tepe_esigi": self.tepe_esigi, "pahali_eylem": self.pahali_eylem}

    def eylem(self, g: Gozlem) -> int:
        net = g.tuketim_kw - g.ges_kw
        limit = max(g.aylik_tepe_kw, self.tepe_esigi)
        # 1) Tepe tıraşlama: net yük eşiği aşıyorsa kadar boşalt.
        if net > self.tepe_esigi:
            return _YARIM_DESARJ if net - self.tepe_esigi <= 0.5 * self.p_max else _TAM_DESARJ
        # 2) Ucuz saat: yeni tepe yaratmayacak en büyük şarj.
        if g.gozlenen_fiyat <= self.ucuz:
            if net + self.p_max <= limit:
                return _TAM_SARJ
            if net + 0.5 * self.p_max <= limit:
                return _YARIM_SARJ
            return BEKLE_EYLEMI
        # 3) Pahalı saat: boşalt.
        if g.gozlenen_fiyat >= self.pahali:
            return self.pahali_eylem
        return BEKLE_EYLEMI


def ayarla(cfg, tarife, batarya, dogrulama_gunleri: list,
           ucuz_adaylari=(1.3, 1.6, 1.9, 2.2, 2.5, 2.8),
           pahali_adaylari=(2.6, 3.0, 3.4, 3.8, 4.2, 4.8, 5.5),
           tepe_adaylari=(60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 1e9),
           eylem_adaylari=(_YARIM_DESARJ, _TAM_DESARJ)):
    """Izgara aramasıyla en düşük ortalama günlük maliyeti veren dört sayıyı bulur.

    ``dogrulama_gunleri``: ardışık günler, ``ay_gunu == 0`` ile başlamalı. ``tepe_esigi = 1e9``
    "tepe tıraşlama kapalı" demektir (aday olarak vardır; kural bunu da seçebilir).
    Dönüş: (en iyi ``GucluKuralPolitika``, en iyi ortalama maliyet TL/gün).
    """
    en_iyi, en_maliyet = None, float("inf")
    for u, p, t, e in itertools.product(ucuz_adaylari, pahali_adaylari, tepe_adaylari, eylem_adaylari):
        if u >= p:
            continue
        pol = GucluKuralPolitika(u, p, t, e, cfg.batarya.p_max_kw)
        m = float(np.mean(degerlendir(pol, cfg, tarife, batarya, dogrulama_gunleri).gunluk_toplam))
        if m < en_maliyet:
            en_iyi, en_maliyet = pol, m
    return en_iyi, en_maliyet
