"""Simülatör: Mikro şebeke ortamı (reset/step), maliyet ve tepe talep hesabı.

Ortam, bir fabrikanın bir günlük (24 saatlik) batarya yönetimini simüle eder.
Ajan her saat 5 ayrık eylemden birini seçer; ortam bataryayı çalıştırır, güç
dengesini kurar, faturayı, demant artışını ve yıpranmayı hesaplar ve
ödül = -(fatura + demant + yıpranma) döndürür.

Sürekli gözlem (``Gozlem``) verilir; ayrıklaştırma ajan tarafında yapılır.

İşaret kuralı (``Batarya`` ile aynı): NEGATİF = şarj, POZİTİF = deşarj.
Birimler: adım 1 saattir, bu yüzden 1 kW = 1 kWh/adım.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral

from .batarya import Batarya
from .config import (
    BolumBittiHatasi,
    GecersizEylemHatasi,
    GecersizGunHatasi,
    MaliyetHatasi,
)
from .tarife import Tarife

# Eylem seviyeleri (P_max'ın katı). İndeks anlamı:
#   0 = tam şarj, 1 = yarım şarj, 2 = bekle, 3 = yarım deşarj, 4 = tam deşarj.
# Negatif = şarj, pozitif = deşarj. ayriklastirma.py bu sabiti yeniden dışa aktarır.
EYLEM_SEVIYELERI = (-1.0, -0.5, 0.0, 0.5, 1.0)
EYLEM_SAYISI = len(EYLEM_SEVIYELERI)
BEKLE_EYLEMI = 2

_GUN_SAATI = 24


@dataclass(frozen=True)
class Gozlem:
    """Ajanın bir saatte gördüğü sürekli durum.

    Alanlar:
        soc: Batarya dolulık oranı (kesir).
        tuketim_kw: Bu saatteki fabrika tüketimi (kW).
        ges_kw: Bu saatteki GES üretimi (kW).
        gozlenen_fiyat: Ajanın gördüğü (hatalı olabilen) fiyat, TL/kWh.
        saat: Günün saati, 0..23.
        aylik_tepe_kw: Ay başından beri şebekeden çekilen en yüksek güç (kW).
    """

    soc: float
    tuketim_kw: float
    ges_kw: float
    gozlenen_fiyat: float
    saat: int
    aylik_tepe_kw: float


class MikroSebekeOrtami:
    """Bir günlük (24 adım) mikro şebeke batarya ortamı.

    Parametreler:
        cfg: ``Yapilandirma`` (``batarya`` ve ``ortam`` bölümleri kullanılır).
        tarife: ``Tarife`` nesnesi.
        batarya: ``Batarya`` nesnesi (durumsuz hesaplayıcı).
        gun_kaynagi: ``uret(i) -> GunVerisi`` metodu olan nesne (örn. ``GunUretici``)
            ya da ``list[GunVerisi]``. Listede ``reset(None)`` listenin sonuna
            gelince başa döner.
        esnek_yuk: İsteğe bağlı esnek yük uzantısı; ``None`` ise davranış
            değişmez (uzantı bu görevde uygulanmamıştır, yalnızca kancadır).
    """

    def __init__(self, cfg, tarife: Tarife, batarya: Batarya, gun_kaynagi, esnek_yuk=None):
        self._cfg = cfg
        self._tarife = tarife
        self._batarya = batarya
        self._esnek_yuk = esnek_yuk  # kanca: şimdilik kullanılmaz
        self._liste = isinstance(gun_kaynagi, (list, tuple))
        if self._liste:
            if len(gun_kaynagi) == 0:
                raise GecersizGunHatasi("gun_kaynagi boş olamaz")
            self._gunler = list(gun_kaynagi)
        else:
            if not hasattr(gun_kaynagi, "uret"):
                raise GecersizGunHatasi("gun_kaynagi list[GunVerisi] ya da uret(i) metodu olan nesne olmalı")
            self._uretici = gun_kaynagi

        # Hızlı erişim için sabitler (step içinde nesne zincirlerinden kaçınılır).
        self._p_max = float(cfg.batarya.p_max_kw)
        self._soc_baslangic = float(cfg.batarya.soc_baslangic)
        self._ay_uzunlugu = int(cfg.ortam.ay_uzunlugu_gun)
        self._satis_fiyati = float(tarife.satis_fiyati())

        # Bölüm durumu (yalnızca step sonunda atomik yazılır).
        self._sonraki_gun = 0          # reset(None) için sayaç
        self._gun = None
        self._tuk = self._ges = self._gfiyat = self._ofiyat = ()
        self._soc = self._soc_baslangic
        self._saat = 0
        self._adim = 0
        self._tepe = 0.0
        self._bitti = True             # reset() çağrılana kadar step yapılamaz
        self._t_fatura = self._t_demant = self._t_yipranma = 0.0
        self.son_bilgi: dict = {}
        # v2 ortam ayarları (varsayılan kapalı: eski dünya birebir korunur).
        self._kalkan = bool(cfg.ortam.tepe_kalkani)
        self._odul_goreli = bool(cfg.ortam.odul_goreli)
        self._yip_carpan = float(cfg.ortam.yipranma_egitim_carpan)

    # ------------------------------------------------------------------
    # Salt okunur özellikler (değerlendirme ve testler için)
    # ------------------------------------------------------------------
    @property
    def soc(self) -> float:
        """Mevcut batarya SoC değeri."""
        return self._soc

    @property
    def saat(self) -> int:
        """Bir sonraki adımın saati (bölüm bitince 24)."""
        return self._saat

    @property
    def adim(self) -> int:
        """Bu bölümde yapılan adım sayısı."""
        return self._adim

    @property
    def aylik_tepe_kw(self) -> float:
        """Ay başından beri şebekeden çekilen en yüksek güç (kW)."""
        return self._tepe

    @property
    def bitti(self) -> bool:
        """Bölüm bitti mi (24 adım tamamlandı ya da reset yapılmadı)."""
        return self._bitti

    @property
    def gun(self):
        """Şu anda oynanan ``GunVerisi`` (reset'ten önce None)."""
        return self._gun

    # ------------------------------------------------------------------
    def _gun_al(self, indeks: int):
        """Kaynaktan ``GunVerisi`` alır; liste dışı indeks ``GecersizGunHatasi`` verir."""
        if self._liste:
            if not 0 <= indeks < len(self._gunler):
                raise GecersizGunHatasi(
                    f"gun_indeksi {indeks} liste aralığı dışında (0..{len(self._gunler) - 1})")
            return self._gunler[indeks]
        return self._uretici.uret(indeks)

    def _gozlem(self, saat: int) -> Gozlem:
        """Verilen saat için ``Gozlem`` üretir (saat 0..23 olmalı)."""
        return Gozlem(self._soc, self._tuk[saat], self._ges[saat],
                      self._ofiyat[saat], saat, self._tepe)

    def reset(self, gun_indeksi: int | None = None) -> Gozlem:
        """Yeni bir bölüm (gün) başlatır ve saat 0 gözlemini döndürür.

        ``None``: bir sonraki güne geçilir (eğitimde ardışık günler).
        Tam sayı: değerlendirme için o güne atlanır.
        Saat=0, adım=0, SoC başlangıç değerine döner. Ayın ilk günüyse
        (``ay_gunu == 0``) aylık tepe sıfırlanır, aksi halde önceki günden taşınır.
        """
        if gun_indeksi is None:
            indeks = self._sonraki_gun
            if self._liste:
                indeks %= len(self._gunler)
        else:
            if isinstance(gun_indeksi, bool) or not isinstance(gun_indeksi, Integral):
                raise GecersizGunHatasi(f"gun_indeksi tam sayı olmalı, gelen: {gun_indeksi!r}")
            indeks = int(gun_indeksi)
        gun = self._gun_al(indeks)  # hata olursa durum değişmeden kalır
        self._sonraki_gun = indeks + 1

        # v2: soc_devret açıksa ve gün bir öncekinin ardılıysa batarya doluluğu devam eder.
        onceki = self._gun
        devam = (bool(self._cfg.ortam.soc_devret) and onceki is not None
                 and gun.gun_indeksi == onceki.gun_indeksi + 1)

        self._gun = gun
        # Numpy yerine Python listeleri: step içinde skaler erişim çok daha hızlı.
        self._tuk = gun.tuketim_kw.tolist()
        self._ges = gun.ges_kw.tolist()
        self._gfiyat = gun.gercek_fiyat.tolist()
        self._ofiyat = gun.gozlenen_fiyat.tolist()
        if not devam:
            self._soc = self._soc_baslangic
        self._saat = 0
        self._adim = 0
        if gun.ay_gunu == 0:
            self._tepe = 0.0
        self._bitti = False
        self._t_fatura = self._t_demant = self._t_yipranma = 0.0
        self.son_bilgi = {}
        return self._gozlem(0)

    def step(self, eylem: int) -> tuple[Gozlem, float, bool]:
        """Bir saatlik eylemi uygular; (yeni_gozlem, odul, bitti) döndürür.

        Hata durumlarında (bölüm bitti, geçersiz eylem, sonlu olmayan maliyet)
        istisna fırlatılır ve ortam durumu DEĞİŞMEZ: önce her şey hesaplanır,
        hepsi geçerliyse durum tek seferde yazılır (işlemsel adım).

        Bölüm bittikten sonraki dönen gözlem, saat 23 verisini tekrar eder
        (``saat=23``); terminal durumun değeri 0 alındığı için ajan bunu kullanmaz.
        """
        if self._bitti:
            raise BolumBittiHatasi("Bölüm bitti; step() için önce reset() çağırın")
        # Eylem doğrulama: bool, float, NaN, inf, aralık dışı reddedilir.
        if (isinstance(eylem, bool) or not isinstance(eylem, Integral)
                or not 0 <= eylem < EYLEM_SAYISI):
            raise GecersizEylemHatasi(
                f"eylem 0..{EYLEM_SAYISI - 1} arası tam sayı olmalı, gelen: {eylem!r}")

        saat = self._saat
        tuketim = self._tuk[saat]
        ges = self._ges[saat]
        gercek_fiyat = self._gfiyat[saat]

        # 1) Batarya: istenen güç = seviye * P_max (+ deşarj, - şarj)
        istenen = EYLEM_SEVIYELERI[eylem] * self._p_max
        bos_net = tuketim - ges        # bataryasız olsaydı şebekeden çekilecek net güç
        if self._kalkan and istenen < 0.0:
            # Tepe kalkanı (v2): şarj, aylık tepeyi yeni rekora çıkaracaksa kısılır.
            limit = self._tepe if self._tepe > bos_net else bos_net
            izin = limit - bos_net
            if -istenen > izin:
                istenen = 0.0 - (izin if izin > 0.0 else 0.0)
        b = self._batarya.uygula(self._soc, istenen)

        # 2) Güç dengesi: çekiş + GES + deşarj = tüketim + şarj + satış
        net = tuketim + b.sarj_bus_kw - ges - b.desarj_bus_kw
        cekis = net if net > 0.0 else 0.0
        satis = -net if net < 0.0 else 0.0

        # 3) Fatura (GERÇEK fiyatla; ajanın gördüğü hatalı fiyatla değil)
        fatura = cekis * gercek_fiyat - satis * self._satis_fiyati

        # 4) Artımlı demant cezası ve yeni aylık tepe
        yeni_tepe, demant = self._tarife.demant_artim_cezasi(self._tepe, cekis)

        # 5) Ödül
        yipranma = b.yipranma_tl
        odul = -(fatura + demant + yipranma)
        if self._odul_goreli:
            # v2: bataryasız fatura çıkarılır. Bu sayı eylemden bağımsızdır (yalnızca günün verisine
            # bağlı), yani en iyi politika değişmez; ama ödüller sıfır civarına iner ve öğrenme kolaylaşır.
            fatura_bos = bos_net * gercek_fiyat if bos_net > 0.0 else bos_net * self._satis_fiyati
            odul = -((fatura - fatura_bos) + demant + self._yip_carpan * yipranma)

        # 6) Doğrulama: durum henüz yazılmadı, hata olursa korunur
        if not (math.isfinite(fatura) and math.isfinite(demant)
                and math.isfinite(yipranma) and math.isfinite(odul)
                and math.isfinite(b.yeni_soc)):
            raise MaliyetHatasi(
                f"Sonlu olmayan maliyet: fatura={fatura}, demant={demant}, yipranma={yipranma}")

        # 7) Atomik güncelleme
        self._soc = b.yeni_soc
        self._tepe = yeni_tepe
        self._adim += 1
        self._saat = saat + 1
        self._t_fatura += fatura
        self._t_demant += demant
        self._t_yipranma += yipranma
        bitti = self._adim >= _GUN_SAATI
        self._bitti = bitti

        self.son_bilgi = {
            "cekis_kw": cekis, "satis_kw": satis,
            "tuketim_kw": tuketim, "ges_kw": ges,
            "batarya_kw": b.uygulanan_kw, "istenen_kw": b.istenen_kw,
            "kisitlandi": b.kisitlandi,
            "fatura_tl": fatura, "demant_tl": demant, "yipranma_tl": yipranma,
            "gercek_fiyat": gercek_fiyat, "tepe_kw": yeni_tepe, "soc": b.yeni_soc,
        }

        if bitti:
            # Ay sonu: rapor değeri (ek kesinti DEĞİL; artımlı cezaların toplamıdır).
            if self._gun.ay_gunu == self._ay_uzunlugu - 1:
                self.son_bilgi["ay_sonu_demant_bedeli"] = (
                    self._tarife.ay_sonu_demant_bedeli(yeni_tepe))
            return self._gozlem(_GUN_SAATI - 1), odul, True
        return self._gozlem(self._saat), odul, False

    def bolum_ozeti(self) -> dict:
        """Bölüm toplamları: fatura, demant, yıpranma ve toplam maliyet (TL)."""
        return {
            "fatura": self._t_fatura,
            "demant": self._t_demant,
            "yipranma": self._t_yipranma,
            "toplam": self._t_fatura + self._t_demant + self._t_yipranma,
        }
