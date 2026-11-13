"""Temel politikalar: bataryasız ve kural tabanlı karşılaştırma stratejileri.

Her iki politika da eğitilmiş ajanlarla aynı arayüzü paylaşır: ``eylem(gozlem) -> int``.
Böylece değerlendirme kodu hepsini aynı şekilde işleyebilir.
"""

from __future__ import annotations

from .config import TemelPolitikaCfg, YapilandirmaHatasi
from .simulator import BEKLE_EYLEMI, Gozlem

_TAM_SARJ_EYLEMI = 0
_TAM_DESARJ_EYLEMI = 4


class BataryasizPolitika:
    """Bataryayı hiç kullanmayan temel politika (her saat 'bekle')."""

    ad = "Bataryasız"

    def eylem(self, gozlem: Gozlem) -> int:
        """Gözlemden bağımsız olarak her zaman bekle eylemini (2) döndürür."""
        return BEKLE_EYLEMI


class KuralTabanliPolitika:
    """Fiyat eşiklerine dayalı basit kural politikası.

    Kural, ajanla adil karşılaştırma için ajanın gördüğü aynı (gürültülü)
    gözlenen fiyatı kullanır; gerçek fiyatı görmez.
    Batarya sınırları (SoC, güç) ``Batarya`` tarafından uygulanır.
    """

    ad = "Kural tabanlı"

    def __init__(self, cfg: TemelPolitikaCfg) -> None:
        """Eşikleri doğrular; ucuz >= pahalı ise YapilandirmaHatasi fırlatır."""
        if cfg.ucuz_fiyat_esigi >= cfg.pahali_fiyat_esigi:
            raise YapilandirmaHatasi(
                "ucuz_fiyat_esigi, pahali_fiyat_esigi değerinden küçük olmalıdır "
                f"(ucuz={cfg.ucuz_fiyat_esigi}, pahalı={cfg.pahali_fiyat_esigi})."
            )
        self.ucuz = cfg.ucuz_fiyat_esigi
        self.pahali = cfg.pahali_fiyat_esigi

    def eylem(self, gozlem: Gozlem) -> int:
        """Fiyat <= ucuz eşik: tam şarj (0); >= pahalı eşik: tam deşarj (4); aksi halde bekle (2)."""
        fiyat = gozlem.gozlenen_fiyat
        if fiyat <= self.ucuz:
            return _TAM_SARJ_EYLEMI
        if fiyat >= self.pahali:
            return _TAM_DESARJ_EYLEMI
        return BEKLE_EYLEMI
