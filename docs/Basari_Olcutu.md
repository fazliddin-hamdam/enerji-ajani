# Başarı ölçütü (Aşama 3 eğitimden ÖNCE yazıldı, sonuç görmeden değiştirilmez)

Ajan: tablo tabanlı Q-Learning (karşılaştırma için SARSA), ≥5 tohum; "tek ajan" ve "topluluk (Q ortalaması)" ayrı satır. Aynı kalkan ayarı (`tepe_kalkani`, `teslim_kalkani`), aynı 4 test akışı (3000–3003, 90 gün).

**Ana ölçüt:** topluluk ajanı, **ayarlı EDF zamanlayıcıyı** (Aşama 2'de test akışlarında en iyi elle yazılan kural: 4.659,5 TL/gün) 4 akışın **en az 3'ünde** geçer **ve** hizmeti bozmaz: EV hedefi ≥ %99, geciken makine-saati EDF'nin değerini aşmaz.

**İkincil (bilgi için):** ajan MPC'yi (4.494,4 TL/gün) geçerse ayrıca raporlanır; geçmesi beklenmez.

Ölçüt karşılanmazsa "karşılamadı" diye raporlanır, neden ve sıradaki adım yazılır. Kazanç yüzdesi hep kontrolsüze göre ve "alınabilir kazancın (üst sınır − kontrolsüz) yüzde kaçı" olarak da verilir.

**Sonuç (Aşama 5):** ölçüt harfiyen karşılandı (faktörlü ajan, Q topluluğu, ayarlı EDF'yi 4/4 akışta geçti; hizmet bozulmadı). Ancak ölçüt yazıldıktan sonra bulunan daha güçlü kural (EDF + saat bataryası) ajandan iyi çıktı ve ajan onu hiçbir akışta geçemedi; ölçüt bu yüzden değiştirilmedi, bu not eklendi. Ayrıntı: `Notlar.md`.
