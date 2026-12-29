"""Ana sonuçtaki ajanın (filtresiz dünya, Q-Learning, 5 ajanın topluluğu) iki Q tablosunun TAMAMINI Excel'e aktarır.

Kaynak: cikti_v3/q_tablolari_filtresiz_q_learning.npz (mikro_sebeke/q_tablo_filtresiz.py ile üretildi; Aşama 7 ile aynı
ayar ve tohumlar). Topluluk = 5 tablonun Q ortalaması, ziyaret sayılarının toplamı (deney_asama7._topluluk ile aynı).
Seçilen karar, testte kullanılan politikanın kuralıyla bulunur (Blok2AjanPolitikasi: en az 5 ziyaretli kararlar arasında
en büyük Q; hiçbiri yoksa varsayılan).

Çıktı: cikti_v3/Q_tablolari_tam.xlsx  (sayfalar: Açıklama, Batarya ajanı, Yük ajanı)
Çalıştırma: python sunum/q_tablolari_disa_aktar.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

KOK = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))
from mikro_sebeke.blok_ajan import AYARLAR, CAPA_AYAR      # noqa: E402
from mikro_sebeke.blok_ajan2 import BAT_ADLARI, BAT_VARSAYILAN, Blok2AjanPolitikasi   # noqa: E402

MIN_ZIYARET = 5
BLOK = ("00-04", "04-08", "08-12", "12-16", "16-20", "20-24")
FIYAT = ("ucuz (tarifenin %85'inden az)", "normal", "pahalı (tarifenin %115'inden çok)")
DOLULUK = ("düşük (%30 altı)", "orta (%30-65)", "yüksek (%65 üstü)")
TEPE = ("zirveye 40 kW'tan az pay", "zirveye 40 kW'tan çok pay")
ENERJI = ("40 kWh altı", "40-120 kWh", "120 kWh üstü")
GUN = ("hafta içi", "hafta sonu")
YUK_ADLARI = [f"eşik {a['esik']:.1f} TL / tavan {a['tavan_kw']:.0f} kW" for a in AYARLAR]


def _coz(idx, tabanlar):
    """durum_indeksi'nin tersi: önce saat bloğu, sonra sırasıyla tabanlar."""
    parca = []
    for b in reversed(tabanlar):
        parca.append(idx % b)
        idx //= b
    return [idx] + parca[::-1]


def _tablo(Q, N, adlar, varsayilan, durum_sutunlari, etiketler, tabanlar):
    secilen = Blok2AjanPolitikasi._en_iyi(Q, N, MIN_ZIYARET, varsayilan)
    satir = []
    for i in range(Q.shape[0]):
        kod = _coz(i, tabanlar)
        d = {"durum_no": i, "saat_blogu": BLOK[kod[0]]}
        d.update({ad: et[k] for ad, et, k in zip(durum_sutunlari, etiketler, kod[1:])})
        d.update({ad: round(float(Q[i, j]), 1) for j, ad in enumerate(adlar)})
        denendi = bool((N[i] >= MIN_ZIYARET).any())
        d["seçilen karar"] = adlar[secilen[i]] + ("" if denendi else "  (varsayılan: denenmemiş durum)")
        d["ziyaret (5 ajan toplamı)"] = int(N[i].sum())
        satir.append(d)
    return pd.DataFrame(satir), secilen


def _bicimle(ws, df, adlar, secilen):
    turuncu = PatternFill("solid", fgColor="F59E0B")
    gri = Font(color="94A3B8")
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="0B1F33")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    ilk_q = list(df.columns).index(adlar[0]) + 1
    for r in range(len(df)):
        hucre = ws.cell(row=r + 2, column=ilk_q + int(secilen[r]))
        hucre.fill = turuncu
        hucre.font = Font(bold=True)
        if df.iloc[r]["ziyaret (5 ajan toplamı)"] == 0:
            for c in ws[r + 2]:
                c.font = gri
    for j, col in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = max(10, min(34, len(str(col)) + 2))
    ws.freeze_panes = ws.cell(row=2, column=ilk_q)
    ws.auto_filter.ref = ws.dimensions


def main():
    z = np.load(KOK / "cikti_v3" / "q_tablolari_filtresiz_q_learning.npz")
    Qf = np.mean([z[f"Qf_{t}"] for t in range(5)], 0); Nf = np.sum([z[f"Nf_{t}"] for t in range(5)], 0)
    Qb = np.mean([z[f"Qb_{t}"] for t in range(5)], 0); Nb = np.sum([z[f"Nb_{t}"] for t in range(5)], 0)

    bat, bsec = _tablo(Qb, Nb, list(BAT_ADLARI), BAT_VARSAYILAN, ["fiyat", "batarya_doluluk", "zirve_payi"],
                       [FIYAT, DOLULUK, TEPE], (3, 3, 2))
    yuk, ysec = _tablo(Qf, Nf, YUK_ADLARI, CAPA_AYAR,
                       ["fiyat", "batarya_doluluk", "zirve_payi", "bekleyen_is", "gun_turu"],
                       [FIYAT, DOLULUK, TEPE, ENERJI, GUN], (3, 3, 2, 3, 2))

    # Sunumdaki batarya CSV'si ile tutarlılık kontrolü (aynı kaynak, aynı Q değerleri).
    eski = pd.read_csv(KOK / "cikti_v3" / "q_tablo_filtresiz_batarya.csv")
    assert np.allclose(eski[list(BAT_ADLARI)].to_numpy(), bat[list(BAT_ADLARI)].to_numpy(), atol=0.051)

    aciklama = pd.DataFrame({"Açıklama": [
        "Ana sonuçtaki ajan: filtresiz dünya (Aşama 7), Q-Learning, 5 ajanın topluluğu (Q ortalaması). Test: 4.759 TL/gün.",
        "Her satır bir durum, karar sütunlarındaki sayı Q değeri: o durumda o kararın beklenen toplam (indirimli) ödülü.",
        "Ödül = maliyetin eksisi, bu yüzden sayılar negatif; sıfıra en yakın olan en ucuz karar.",
        "Turuncu hücre = ajanın testte seçtiği karar (en az 5 kez denenmiş kararlar arasında en büyük Q).",
        "Gri satır = eğitimde hiç görülmemiş durum; ajan orada varsayılanı kullanır (yük: eşik 3,6 / tavan 170 kW; batarya: bekle).",
        "Yük ajanı kararı: fiyat 'eşik'in altındaysa (ya da işin teslimine 3 saatten az kaldıysa) araç/makine çalışır; "
        "toplam çekiş 'tavan'ı aşmaz. Hangi iş önce: teslimi en yakın olan.",
        "Fiyat kovası: o saatin taban tarifesine oran. Gün türü takvimden değil, tüketim profilinden tahmin edilir.",
        f"Batarya ajanı: {len(bat)} durum × 5 karar = {Qb.size} hücre. Yük ajanı: {len(yuk)} durum × 12 karar = {Qf.size} hücre.",
        f"Topluluk tablosunda görülen durum oranı: batarya %{100 * (Nb.sum(1) > 0).mean():.0f}, yük %{100 * (Nf.sum(1) > 0).mean():.0f}. "
        "(Sunumdaki %96 / ~%48 tek ajanların ortalamasıdır.)",
        "Kaynak: cikti_v3/q_tablolari_filtresiz_q_learning.npz. Üreten: python sunum/q_tablolari_disa_aktar.py",
    ]})

    cikti = KOK / "cikti_v3" / "Q_tablolari_tam.xlsx"
    with pd.ExcelWriter(cikti, engine="openpyxl") as xw:
        aciklama.to_excel(xw, sheet_name="Açıklama", index=False)
        bat.to_excel(xw, sheet_name="Batarya ajanı", index=False)
        yuk.to_excel(xw, sheet_name="Yük ajanı", index=False)
        xw.sheets["Açıklama"].column_dimensions["A"].width = 150
        xw.sheets["Açıklama"]["A1"].font = Font(bold=True)
        _bicimle(xw.sheets["Batarya ajanı"], bat, list(BAT_ADLARI), bsec)
        _bicimle(xw.sheets["Yük ajanı"], yuk, YUK_ADLARI, ysec)
    print("kaydedildi:", cikti, f"(batarya {len(bat)} satır, yük {len(yuk)} satır)")
    print(aciklama.iloc[-2, 0])


if __name__ == "__main__":
    main()
