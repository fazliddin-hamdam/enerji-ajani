"""Eğitim: Bölüm (episode) döngüsü, tohumların sıralı çalıştırılması ve kayıt tutma.

Her bölüm bir gündür. Eğitim günleri ardışıktır (``reset(None)``), bu yüzden aylık
tepe güç bir günden diğerine taşınır ve ay başında sıfırlanır. Tohumlar çoklu
işlemle DEĞİL, sırayla çalıştırılır (8 GB RAM'li hafif makine).

Tohum başına üç bağımsız rastgele akış kullanılır (``bagimsiz_akislar(tohum, 3)``):
    [0] eğitim günü verisi, [1] ajanın keşfi, [2] değerlendirme günleri.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .ajanlar import QLearningAjani, SarsaAjani
from .ayriklastirma import Ayriklastirici
from .batarya import Batarya
from .config import YapilandirmaHatasi
from .simulator import EYLEM_SAYISI, MikroSebekeOrtami
from .tarife import Tarife
from .veri_uretici import GunUretici, GunVerisi, bagimsiz_akislar

#: Desteklenen ajan türleri (yeni tür eklemek için buraya sınıf ekleyin).
AJAN_TURLERI = {
    "q_learning": QLearningAjani,
    "sarsa": SarsaAjani,
}


@dataclass
class EgitimSonucu:
    """Tek bir eğitim çalıştırmasının çıktısı.

    Alanlar: ajan_adi, tohum, egri (bölüm başına toplam ödül, şekil (B,)),
    Q ve N tabloları, eğitilmiş ajan nesnesi ve süre (saniye).
    """

    ajan_adi: str
    tohum: int
    egri: np.ndarray
    Q: np.ndarray
    N: np.ndarray
    ajan: object
    sure_sn: float


def ajan_olustur(tur: str, cfg, durum_sayisi: int, rng: np.random.Generator):
    """Ajan türüne göre tablo ajanı üretir.

    Parametreler: tur ("q_learning" | "sarsa"), cfg (``Yapilandirma``),
    durum_sayisi, rng (keşif akışı). Dönüş: ajan nesnesi.
    Bilinmeyen tür ``YapilandirmaHatasi`` fırlatır.
    """
    sinif = AJAN_TURLERI.get(tur)
    if sinif is None:
        raise YapilandirmaHatasi(
            f"Geçersiz parametre 'ajan_turu': değer={tur!r}, beklenen={sorted(AJAN_TURLERI)}"
        )
    return sinif(durum_sayisi, EYLEM_SAYISI, cfg.ogrenme, rng)


def egit(ortam, ayriklastirici, ajan, bolum_sayisi: int, tohum: int = -1,
         ajan_adi: str = "", ilerleme: bool = False, devam: bool = False) -> EgitimSonucu:
    """Bölüm döngüsünü çalıştırır ve öğrenme eğrisini kaydeder.

    Parametreler: ortam (``MikroSebekeOrtami``), ayriklastirici, ajan, bolum_sayisi.
    ``tohum`` ve ``ajan_adi`` yalnızca sonuç kaydı içindir.
    Her bölüm bir sonraki eğitim günüdür (``reset(None)``).

    ``devam=True`` (v2, batarya günden güne devam eder): gün sonu "dünyanın sonu" sayılmaz.
    Gün biterken bir sonraki günün ilk durumuna geçilir ve güncelleme o durumun değeriyle
    yapılır; böylece ajan bataryayı yarına saklamayı da öğrenebilir.
    Dönüş: ``EgitimSonucu`` (egri[i] = i+1. bölümün toplam ödülü).
    """
    t0 = time.perf_counter()
    egri = np.zeros(bolum_sayisi, dtype=float)
    adim = max(1, bolum_sayisi // 10)
    s = a = None
    for b in range(bolum_sayisi):
        if not devam or b == 0:
            gozlem = ortam.reset(None)
            s = ayriklastirici.durum_indeksi(gozlem)
            a = ajan.eylem_sec(s)
        toplam = 0.0
        while True:
            gozlem2, r, bitti = ortam.step(a)
            toplam += r
            if bitti and devam:
                gozlem2 = ortam.reset(None)   # yarının ilk saati; öğrenme için bitmiş sayılmaz
                ogren_bitti = False
            else:
                ogren_bitti = bitti
            s2 = ayriklastirici.durum_indeksi(gozlem2)
            # a2 güncellemeden ÖNCE seçilir; bölüm bittiyse yoktur.
            a2 = None if ogren_bitti else ajan.eylem_sec(s2)
            # >>> SARSA ve Q-Learning'in TEK farkı bu satırdadır: <<<
            # SARSA hedefte Q(s', a2) kullanır (on-policy); Q-Learning a2'yi yok sayıp
            # max_a' Q(s', a') kullanır (off-policy). Döngü ikisi için de aynıdır.
            ajan.guncelle(s, a, r, s2, ogren_bitti, a2)
            if bitti:
                if devam:
                    s, a = s2, a2
                break
            s, a = s2, a2
        ajan.epsilon_azalt()
        egri[b] = toplam
        if ilerleme and ((b + 1) % adim == 0 or b + 1 == bolum_sayisi):
            son = egri[max(0, b + 1 - adim):b + 1].mean()
            print(f"  [{ajan_adi or type(ajan).__name__} tohum={tohum}] "
                  f"bölüm {b + 1}/{bolum_sayisi} ort.ödül(son {adim})={son:.1f} "
                  f"eps={ajan.epsilon:.3f}", flush=True)
    return EgitimSonucu(
        ajan_adi=ajan_adi or type(ajan).__name__, tohum=tohum, egri=egri,
        Q=ajan.Q, N=ajan.N, ajan=ajan, sure_sn=time.perf_counter() - t0,
    )


def degerlendirme_uretici(cfg, tohum: int) -> GunUretici:
    """Değerlendirme günleri için eğitimden BAĞIMSIZ bir ``GunUretici`` kurar.

    Eğitim verisi akışı [0]'dır; burada ``bagimsiz_akislar(tohum, 3)[2]`` kullanılır.
    SeedSequence ayrı bir çocuk olduğundan bu günler eğitim günleriyle çakışmaz,
    ajanın keşfi değişse de değişmez. Dönüş: ``GunUretici``.
    """
    cfg.dogrula()
    tarife = Tarife(cfg.tarife)
    return GunUretici(cfg.ortam, tarife, bagimsiz_akislar(tohum, 3)[2])


def degerlendirme_gunleri(cfg, tohum: int, adet: int = 30) -> list[GunVerisi]:
    """Bağımsız değerlendirme akışından ``adet`` gün (indeks 0..adet-1) üretir.

    Dönüş: ``list[GunVerisi]``; ortama liste olarak verilebilir
    (``MikroSebekeOrtami(..., gun_kaynagi=liste)``).
    """
    if not isinstance(adet, int) or isinstance(adet, bool) or adet < 1:
        raise YapilandirmaHatasi(f"Geçersiz parametre 'adet': değer={adet!r}, beklenen=1 veya üzeri tam sayı")
    uretici = degerlendirme_uretici(cfg, tohum)
    return [uretici.uret(i) for i in range(adet)]


def tek_tohum_egit(tur: str, cfg, tohum: int, ilerleme: bool = False) -> EgitimSonucu:
    """Tek tohumla baştan sona bir eğitim çalıştırır.

    Önce yapılandırma doğrulanır (geçersizse ``YapilandirmaHatasi``, hiçbir şey
    oluşturulmaz). Akışlar: [0] eğitim günleri, [1] ajan keşfi, [2] değerlendirme (burada
    kullanılmaz). Dönüş: ``EgitimSonucu``.
    """
    cfg.dogrula()
    if tur not in AJAN_TURLERI:
        ajan_olustur(tur, cfg, 1, np.random.default_rng(0))  # hata fırlatır
    veri_rng, kesif_rng, _ = bagimsiz_akislar(tohum, 3)
    tarife = Tarife(cfg.tarife)
    batarya = Batarya(cfg.batarya)
    ayr = Ayriklastirici(cfg.ayriklastirma, tarife)
    uretici = GunUretici(cfg.ortam, tarife, veri_rng)
    ortam = MikroSebekeOrtami(cfg, tarife, batarya, uretici)
    ajan = ajan_olustur(tur, cfg, ayr.durum_sayisi, kesif_rng)
    return egit(ortam, ayr, ajan, cfg.ogrenme.bolum_sayisi, tohum=tohum,
                ajan_adi=tur, ilerleme=ilerleme, devam=bool(cfg.ortam.soc_devret))


def cok_tohumlu_egit(tur: str, cfg, tohumlar=None, ilerleme: bool = False) -> list[EgitimSonucu]:
    """Her tohum için sırayla eğitim yapar (çoklu işlem YOK).

    ``tohumlar`` verilmezse ``cfg.ogrenme.tohumlar`` kullanılır (en az 5, doğrulamayla
    garanti). Verilirse en az 5 farklı tam sayı olmalıdır. Dönüş: sonuç listesi.
    """
    cfg.dogrula()
    if tohumlar is None:
        tohumlar = cfg.ogrenme.tohumlar
    tohumlar = list(tohumlar)
    if (len(tohumlar) < 5 or len(set(tohumlar)) != len(tohumlar)
            or not all(isinstance(t, int) and not isinstance(t, bool) for t in tohumlar)):
        raise YapilandirmaHatasi(
            f"Geçersiz parametre 'tohumlar': değer={tohumlar!r}, "
            "beklenen=birbirinden farklı en az 5 tam sayı")
    return [tek_tohum_egit(tur, cfg, t, ilerleme=ilerleme) for t in tohumlar]


def egri_istatistikleri(sonuclar: list[EgitimSonucu]) -> tuple[np.ndarray, np.ndarray]:
    """Tohumlar arası bölüm başına ortalama ve standart sapma.

    Dönüş: (ortalama, std), her biri şekil (B,). Boş listede ``ValueError``.
    """
    if not sonuclar:
        raise ValueError("En az bir EgitimSonucu gerekli")
    m = np.stack([s.egri for s in sonuclar])
    return m.mean(axis=0), m.std(axis=0)
