"""Veri yükleme: Gerçek veya harici CSV verilerinin okunması ve doğrulanması."""

from __future__ import annotations

import csv
import math
from typing import Optional

import numpy as np

from .config import OrtamCfg, VeriHatasi
from .veri_uretici import GunVerisi

_SUTUNLAR = ("tuketim_kw", "ges_kw", "fiyat")


def gercek_veriyi_yukle(
    yol: str,
    ortam_cfg: Optional[OrtamCfg] = None,
    rng: Optional[np.random.Generator] = None,
) -> list[GunVerisi]:
    """Gerçek veriyi CSV dosyasından okuyup günlük ``GunVerisi`` listesine çevirir.

    CSV başlığı ``tuketim_kw,ges_kw,fiyat`` sütunlarını içermelidir; satır sayısı
    pozitif ve 24'ün katı olmalıdır. Değerler sayısal, sonlu ve negatif olmayan
    olmalıdır. Gözlenen fiyat gerçek fiyattır; yalnızca ``ortam_cfg``
    ``fiyat_tahmin_hatasi_std`` > 0 ve ``rng`` verilmişse N(0, std) hatası eklenir.

    Tüm okuma yerel değişkenlerde yapılır; liste yalnızca başarıda döner, bu
    yüzden hata durumunda çağıranın önceki veri kaynağı değişmez.

    Hata durumunda ``VeriHatasi`` fırlatılır (Gereksinim 5.9, 5.10).
    """
    cfg = ortam_cfg if ortam_cfg is not None else OrtamCfg()
    try:
        with open(yol, "r", newline="", encoding="utf-8-sig") as f:
            okuyucu = csv.reader(f)
            baslik = next(okuyucu, None)
            if baslik is None:
                raise VeriHatasi(f"CSV dosyası boş: {yol}")
            baslik = [b.strip() for b in baslik]
            eksik = [s for s in _SUTUNLAR if s not in baslik]
            if eksik:
                raise VeriHatasi(f"CSV'de eksik sütun(lar): {', '.join(eksik)}")
            idx = [baslik.index(s) for s in _SUTUNLAR]
            satirlar = []
            for no, satir in enumerate(okuyucu, start=2):
                if not any(h.strip() for h in satir):
                    continue  # tamamen boş satırları atla
                satirlar.append((no, satir))
    except VeriHatasi:
        raise
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        raise VeriHatasi(f"CSV dosyası okunamadı ({yol}): {e}") from e

    n = len(satirlar)
    if n == 0 or n % 24 != 0:
        raise VeriHatasi(f"Satır sayısı pozitif ve 24'ün katı olmalı, bulunan: {n}")

    deger = np.zeros((n, 3), dtype=float)
    for i, (no, satir) in enumerate(satirlar):
        for j, ad in enumerate(_SUTUNLAR):
            if idx[j] >= len(satir):
                raise VeriHatasi(f"Satır {no}: '{ad}' değeri eksik")
            ham = satir[idx[j]].strip()
            try:
                v = float(ham)
            except ValueError:
                raise VeriHatasi(f"Satır {no}: '{ad}' sayısal değil: {ham!r}") from None
            if math.isnan(v) or math.isinf(v):
                raise VeriHatasi(f"Satır {no}: '{ad}' sonlu bir sayı olmalı: {ham!r}")
            if v < 0:
                raise VeriHatasi(f"Satır {no}: '{ad}' negatif olamaz: {v}")
            deger[i, j] = v

    std = float(cfg.fiyat_tahmin_hatasi_std)
    gunler: list[GunVerisi] = []
    for g in range(n // 24):
        blok = deger[g * 24:(g + 1) * 24]
        gercek = blok[:, 2].copy()
        if std > 0 and rng is not None:
            gozlenen = np.maximum(0.0, gercek + rng.normal(0.0, std, 24))
        else:
            gozlenen = gercek.copy()
        hafta_gunu = (cfg.baslangic_hafta_gunu + g) % 7
        gunler.append(
            GunVerisi(
                tuketim_kw=blok[:, 0].copy(),
                ges_kw=blok[:, 1].copy(),
                gercek_fiyat=gercek,
                gozlenen_fiyat=gozlenen,
                bulutlu=False,
                hafta_sonu=hafta_gunu in (5, 6),
                gun_indeksi=g,
                ay_gunu=g % cfg.ay_uzunlugu_gun,
            )
        )
    return gunler
