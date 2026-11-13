"""Ajanlar: Tablo tabanlı Q-öğrenme ve SARSA ajanları (epsilon-greedy keşif).

Tek satırlık fark (sunum notu):
  * Q-Learning (off-policy): hedef, bir sonraki durumdaki EN İYİ eylemi kullanır
    -> r + gama * max_a' Q(s', a'); davranış politikasından bağımsızdır.
  * SARSA (on-policy): hedef, gerçekten SEÇİLEN sonraki eylemi kullanır
    -> r + gama * Q(s', a'); keşif (epsilon) riskini de öğrenir.

Not: Ödüller negatif (maliyet) olduğundan Q = 0 başlangıcı "iyimser başlangıç"
etkisi yaratır; denenmemiş eylemler daha iyi görünür ve doğal keşif sağlar.
"""

from __future__ import annotations

import numpy as np

from .config import OgrenmeCfg, YapilandirmaHatasi


class TabloAjan:
    """Tablo tabanlı ajanların ortak tabanı (Q tablosu, ziyaret sayacı, epsilon).

    Parametreler:
        durum_sayisi: Ayrık durum sayısı (> 0).
        eylem_sayisi: Ayrık eylem sayısı (> 0).
        cfg: Öğrenme parametreleri (alfa, gama, epsilon takvimi).
        rng: Keşif ve eşitlik bozma için rastgele sayı üreteci.

    Hata: alfa (0,1] veya gama [0,1] dışındaysa ``YapilandirmaHatasi``.
    """

    def __init__(self, durum_sayisi: int, eylem_sayisi: int,
                 cfg: OgrenmeCfg, rng: np.random.Generator) -> None:
        if durum_sayisi <= 0 or eylem_sayisi <= 0:
            raise YapilandirmaHatasi(
                f"durum_sayisi ve eylem_sayisi pozitif olmalı: {durum_sayisi}, {eylem_sayisi}")
        if not (0.0 < cfg.alfa <= 1.0):
            raise YapilandirmaHatasi(f"ogrenme.alfa (0, 1] aralığında olmalı: {cfg.alfa}")
        if not (0.0 <= cfg.gama <= 1.0):
            raise YapilandirmaHatasi(f"ogrenme.gama [0, 1] aralığında olmalı: {cfg.gama}")
        self.durum_sayisi = int(durum_sayisi)
        self.eylem_sayisi = int(eylem_sayisi)
        self.alfa = float(cfg.alfa)
        self.alfa_azalma = float(cfg.alfa_azalma)   # v2: 0 ise sabit alfa
        self.alfa_min = float(cfg.alfa_min)
        self.guvenli = bool(cfg.guvenli_acgozlu)
        self.gama = float(cfg.gama)
        self.epsilon = float(cfg.epsilon_baslangic)
        self.epsilon_min = float(cfg.epsilon_min)
        self.epsilon_carpan = float(cfg.epsilon_carpan)
        self.rng = rng
        self._kesifte = True
        self.Q = np.zeros((self.durum_sayisi, self.eylem_sayisi), dtype=np.float64)
        self.N = np.zeros((self.durum_sayisi, self.eylem_sayisi), dtype=np.int64)

    def _acgozlu(self, s: int) -> int:
        """Durum ``s`` için en büyük Q'lu eylem; eşitlikte düzgün rastgele seçim."""
        satir = self.Q[s]
        if self.guvenli and not self._kesifte:
            denenmis = self.N[s] > 0
            if not denenmis.any():
                return 2  # BEKLE
            satir = np.where(denenmis, satir, -np.inf)
        en_iyi = satir.max()
        adaylar = np.flatnonzero(satir == en_iyi)
        if adaylar.size == 1:
            return int(adaylar[0])
        return int(adaylar[int(self.rng.integers(adaylar.size))])

    def eylem_sec(self, s: int, kesif: bool = True) -> int:
        """Epsilon-greedy eylem seçimi.

        ``kesif=True``: epsilon olasılıkla rastgele eylem, aksi halde açgözlü.
        ``kesif=False``: saf açgözlü (eşitlikte yine rastgele). Dönüş: eylem indeksi.
        """
        if kesif and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.eylem_sayisi))
        self._kesifte = bool(kesif)
        return self._acgozlu(s)

    def epsilon_azalt(self) -> None:
        """Bölüm sonunda epsilon = max(epsilon_min, epsilon * carpan)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_carpan)

    def greedy_politika(self) -> np.ndarray:
        """Durum başına argmax eylemi (ilk maksimum) döndürür; şekil (durum_sayisi,)."""
        return self.Q.argmax(axis=1)

    def guncelle(self, s: int, a: int, r: float, s_sonraki: int,
                 bitti: bool, a_sonraki: int | None = None) -> None:
        """Tek geçiş için Q güncellemesi; alt sınıflar uygular."""
        raise NotImplementedError

    def _uygula(self, s: int, a: int, hedef: float) -> None:
        """Q(s,a) += alfa * (hedef - Q(s,a)) ve ziyaret sayacını artırır."""
        q = self.Q
        if self.alfa_azalma > 0.0:
            alfa = max(self.alfa_min, self.alfa / (1.0 + self.N[s, a] * self.alfa_azalma))
        else:
            alfa = self.alfa
        q[s, a] += alfa * (hedef - q[s, a])
        self.N[s, a] += 1


class QLearningAjani(TabloAjan):
    """Q-Learning (off-policy): hedef = r + gama * max_a' Q(s', a')."""

    def guncelle(self, s: int, a: int, r: float, s_sonraki: int,
                 bitti: bool, a_sonraki: int | None = None) -> None:
        """Q-Learning güncellemesi. ``a_sonraki`` yok sayılır; ``bitti`` ise gelecek terimi 0."""
        hedef = r if bitti else r + self.gama * self.Q[s_sonraki].max()
        self._uygula(s, a, hedef)


class SarsaAjani(TabloAjan):
    """SARSA (on-policy): hedef = r + gama * Q(s', a'), a' davranış politikasından."""

    def guncelle(self, s: int, a: int, r: float, s_sonraki: int,
                 bitti: bool, a_sonraki: int | None = None) -> None:
        """SARSA güncellemesi. ``bitti`` değilken ``a_sonraki`` zorunlu (yoksa ``ValueError``)."""
        if bitti:
            hedef = r
        else:
            if a_sonraki is None:
                raise ValueError("SARSA için bitmemiş geçişte a_sonraki verilmelidir")
            hedef = r + self.gama * self.Q[s_sonraki, a_sonraki]
        self._uygula(s, a, hedef)


class DiferansiyelQAjani(TabloAjan):
    """Ortalama-ödüllü (differential) Q-Learning (Wan ve ark. 2021): indirimsiz, tablo tabanlı.

    Bitmeyen (continuing) görevde amaç indirimli getiri değil saat başı ortalama maliyettir.
    Hedef: ``r - rho + max_a' Q(s', a')``; ``rho`` (ortalama ödül tahmini) aynı TD hatasıyla
    güncellenir: ``rho += eta * alfa * delta``. ``gama`` kullanılmaz. Erteleme "bedava" görünmez
    çünkü gelecekteki bedel indirimlenmez. Sinir ağı yok; Q-Learning ile aynı tablo ve keşif.
    """

    ETA = 0.1

    def __init__(self, durum_sayisi, eylem_sayisi, cfg, rng):
        super().__init__(durum_sayisi, eylem_sayisi, cfg, rng)
        self.rho = 0.0

    def guncelle(self, s, a, r, s_sonraki, bitti, a_sonraki=None):
        q = self.Q
        gelecek = 0.0 if bitti else q[s_sonraki].max()
        delta = r - self.rho + gelecek - q[s, a]
        if self.alfa_azalma > 0.0:
            alfa = max(self.alfa_min, self.alfa / (1.0 + self.N[s, a] * self.alfa_azalma))
        else:
            alfa = self.alfa
        q[s, a] += alfa * delta
        self.rho += self.ETA * alfa * delta
        self.N[s, a] += 1
