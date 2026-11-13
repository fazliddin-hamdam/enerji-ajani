"""Aylık DP üst sınırı: batarya günden güne devam ederken "yarını da bilen" kusursuz plan.

Eski ``dp_gunluk_maliyet`` her günü ayrı çözer ve batarya her gün %50 başlar. Batarya
günden güne devam ettiğinde (``soc_devret``) bu artık geçerli bir sınır değildir: bugün
bataryayı yarın için saklamak mümkündür. Çözüm: ayın 30 gününü tek bir 720 saatlik "uzun
gün" gibi birleştirip aynı DP'yi çalıştırmak. Aylık tepe ayın başında sıfırdır ve ay boyunca
tek bir değerdir, yani aylık demant bedeli de doğru modellenir.

Başlangıç doluluğu en iyi seçildiği için (``en_iyi_baslangic``) sonuç, ayın hangi doluluk-
la başladığından bağımsız olarak geçerli bir alt sınırdır.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .config import DPIzgara
from .dp_ust_sinir import dp_gunluk_maliyet


def dp_aylik_maliyet(ay_gunleri: list, batarya, tarife, izgara: DPIzgara) -> float:
    """Tek bir ayın (ardışık günler) toplam DP alt sınırını döndürür (TL, ay toplamı)."""
    uzun = SimpleNamespace(
        tuketim_kw=np.concatenate([g.tuketim_kw for g in ay_gunleri]),
        ges_kw=np.concatenate([g.ges_kw for g in ay_gunleri]),
        gercek_fiyat=np.concatenate([g.gercek_fiyat for g in ay_gunleri]),
    )
    return dp_gunluk_maliyet(uzun, 0.0, batarya, tarife, izgara, en_iyi_baslangic=True)


def dp_gunluk_ortalama(gunler: list, batarya, tarife, ay_uzunlugu: int = 30,
                       izgara: DPIzgara | None = None) -> float:
    """Birden çok ayın DP alt sınırının günlük ortalamasını (TL/gün) döndürür.

    ``gunler``: ardışık günler, uzunluk ``ay_uzunlugu``un katı. Tepe ızgarası ince tutulur
    (60 düzey): kaba tepe ızgarası yukarı yuvarlandığı için sınırı gereksiz gevşetir.
    """
    izgara = izgara or DPIzgara(soc_seviye=50, tepe_seviye=60, eylem_seviye=21)
    if len(gunler) % ay_uzunlugu:
        raise ValueError("gün sayısı ay uzunluğunun katı olmalı")
    toplam = 0.0
    for i in range(0, len(gunler), ay_uzunlugu):
        toplam += dp_aylik_maliyet(gunler[i:i + ay_uzunlugu], batarya, tarife, izgara)
    return toplam / len(gunler)
