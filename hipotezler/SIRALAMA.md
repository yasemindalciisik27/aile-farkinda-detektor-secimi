# Hipotez sıralaması: Tur 1 (taslak, KULLANICI ONAYI BEKLENİYOR; koşum yok)

*hipotez-tasarimcisi · 2026-10-28 · Girdi: konu.md (Q1 yükseltmesi), sonuclar/hata-analizi.md + hata_analizi/ozet.json, notlar/literatur-cipa.md, sonuclar/replikasyon.md, rakip/KURULUM.md §7/§9. Açık ya da kapanmış kart yok; leaderboard yok.*

## 0. Ortak protokol (tüm tur-1 kartları için bağlayıcı)
- **R1 sabitlemesi.**
  - R1 ≡ `R1-sira` = `secici_kos.sec_sbd`: her seed'de eğitim dosyalarında hedef metrikte dosya-ağırlıklı ortalama **sıra** (NaN → 0). Konu kartının birincil tanımı budur ve değişmez.
  - R1s ≡ `R1-skor` = dosya-ağırlıklı ortalama **skor**. AUCPR'de 240/240 seçimde CBLOF'u seçiyor, seed-kararlı (Z2).
  - Tur-1 kartlarının ebeveyni **R1-skor**, çünkü güçlü olan bu. R1-sira'ya göre her Δ, seed-5 KNN artefaktından ~+1.6 AUCPR bedava kazanç içerir.
  - Her kart iki SBD'ye karşı da Δ raporlar. "SBD'yi geçer" iddiası ancak ikisi de geçilirse kurulur.
- **Referans kolları (tur-1 baseline kuyruğu, kart değiller):** `R1-sira`, `R1-skor`, `ENS-z` (havuzun z-skor ortalaması, R3), `MetaOD`, `ELECT`, `MetaEns`. Hepsi aile-LODO-48'de, hedef aucpr ve aucroc, seed 1–5. MetaEns için bütçe kararı gerekiyor (§3).
- **Ön koşul (K1 bayrağı):** `secici_kos.py yukle()` dosya-düşürme düzeltmesi bitmeden hiçbir kart koşmaz. Bütün kollar **121 dosya / 57 birimin tamamında** ve **eşleştirilmiş seed {1..5}** ile değerlendirilir. Bir dosyada NaN olan detektör o dosyada aday kümesinden çıkarılır; dosya ve birim tutulur; kâhin aynı kümede hesaplanır. Doğrulama: düzeltilmiş `R1-sira`, hata_kirilim'in birincil-48 LODO-SBD değerlerini (73.56 / 32.89) NaN politikası farkı dışında yeniden üretmeli. Fark > 0.3 puan ise tur başlamaz, önce teşhis yapılır.
- **Havuz:** 13 detektör (COF hariç) ya da COF tam koşumu biterse 14. Bileşim tur-1 kuyruğu yazılmadan sabitlenir ve bütün kollarda aynı olur. Kartlardaki beklentiler 13'lü K3.5 sayılarından türetildi; Δ'lar göreli olduğu için 14'lü havuza taşınır, ama mutlak kâhin değişebilir.
- **Kâhin ve regret:** kâhin D4 = birim × detektör hücresinin 5 seed ortalamasının maksimumu. `secici_kos`'un dosya×seed kâhini kullanılmaz, çünkü AUCPR'yi +1.33 şişiriyor (Z5). Tanımlar:
  - regret = kâhin_D4 − yöntem
  - kapatılan açık = (yöntem − R1-skor) / (kâhin_D4 − R1-skor)
  - kuyruk10 = en büyük 10 birim regret'inin ortalaması
- **Validation:** ADBench iç test bölmesi üzerinde aile-LODO-48 dış döngüsü. Kartlardaki bütün HP/τ/α seçimleri yalnız iç aile-LODO'da yapılır (dış katlamanın eğitim aileleri içinde). Anomali oranı ve modalite bayrakları öznitelik olarak kullanılmaz (sızıntı; bkz. H02 notu).
- **Test kilidi:** `data/harici` hiçbir kartta okunmaz. TUT alan varyantlar ona yalnız K5'teki tek-seferlik testte girer.
- **İstatistik:** seed-eşleştirilmiş Δ (n = 5, `leaderboard.py`), ≥4/5 seed tutarlılığı ve birim düzeyi Wilcoxon (57 birim, seed-ortalamalı). Üç manipülasyon kartının birincil karşılaştırmalarına Holm düzeltmesi uygulanır. Her tabloda DeepSVDD'siz 12'li duyarlılık satırı bulunur (K2 bayrağı).

## 1. Sıralama tablosu
Öncelik = beklenen kazanç × başarı olasılığı / maliyet. Kazanç: ana metrikte R1-skor'a göre aralık ortası, AUCPR puanı. Maliyet: uygulama saati + CPU saati.

| Sıra | Kart | Aile | Hedeflenen hata | Beklenen kazanç (orta) | P(TUT) | Maliyet (uyg. + CPU) | Kazanç×P / maliyet |
|---|---|---|---|---|---|---|---|
| 1 | **H01** seç-ya-da-hedge, uyum kapısı | A13 (+ fırsat 2, 3) | Z3, Z4, Z6 | +1.5 AUCPR | 0.50 | 3 + 1 = 4 sa | **0.19** |
| 2 | **H02** MF + landmarker regret-regresyon seçici | A13 (+ fırsat 4) | Z1, Z6 (+Z2) | +0.5 AUCPR | 0.30 | 5 + 1.5 = 6.5 sa | 0.023 |
| 3 | **H03** CVaR_0.8 SBD amacı | A13 (fırsat 4, öğrenmesiz) | Z1 (kuyruk) | ≈ 0 ortalama; kuyruk10 ↓ (çıpasız) | 0.35 | 1 + 0.2 = 1.2 sa | ortalama ölçeğinde ≈ 0 |
| paralel | **H00** sızıntı ölçümü (**KULLANICI ONAYI GEREKİR**, protokol) | A12 | Z7, katkı 1 | bulgu: Y1 doğrulanır mı? | 0.55 | 2 + ≤36 (beklenen ~20) | protokol kolu, ayrı değerlendirilir |

## 2. Neden bu sıra
1. **H01 birinci.** En büyük ve en iyi ölçülmüş hata kütlesini hedefliyor: Z6'ya göre AUCPR regret'inin %28'i 2–3 iyi detektörlü birimlerde ve orada z-ensemble +6.59 kazandırıyor. Z4'e göre ucuz sinyal mevcut (ρ = −0.49).
   - Kapının tek parametresi var. Uç noktaları iki referansa (hep-SBD / hep-ENS) denk geliyor; bu yüzden kötü senaryoda bile ENS-z'ye yakın bir sonuç çıkar.
   - Belirsiz olan K2: ENS-z'yi 4/5 seed'de geçmek. Sinyal yalnız Classical'da zayıf (ρ = −0.25, p = 0.097) ve tersil kesimleri örneklem-içiydi. P = 0.5 bu yüzden.
   - Maliyeti neredeyse sıfır, çünkü hızlı-4 skorları havuzda hazır.
   - Tezin "güven-kapılı hedge" ayağı doğrudan burada sınanıyor.
2. **H02 ikinci.** Tezin adı ("meta-feature based selection") bu karttan çıkıyor. Bu kart ölürse makale B çıkışına döner: "seçim değil hedge". Bu bilginin değeri yüksek.
   - Başarı olasılığı düşük: K3.5'te kazanan tahmini AUCPR'de −1.48 / −9.78 verdi; MetaOD de IForest'tan anlamlı farklı değil (ST p = 0.113, LOTUS ROPE).
   - α = ∞ yuvası sayesinde kötü durum sınırlı (≈ R1-skor).
   - Formüle göre H03'ün üstünde, çünkü H03'ün ana metrikteki beklenen kazancı ≈ 0.
3. **H03 üçüncü.** Ortalama kazanç tavanı mekanik olarak +0.21 AUCPR; değeri yalnız kuyrukta. Yine de neredeyse bedava (< 0.2 CPU-sa).
   - Kuyruk iddiası için zorunlu bir "saman adam" testi sağlıyor. Hakem "riskten kaçınan bir SBD yeterli miydi?" diye soracaktır.
   - TUT alırsa tur-2'de H01 kapısının seç kolu olur.
4. **H00 paralel ve ilk başlatılan.** Kartlarla aynı karar için yarışmıyor. Katkı 1'in kanıtı ve literatür çıpasına göre riski en düşük fırsat.
   - Duvar süresi en uzun kart bu (MetaOD LOO). Kuyrukta ilk başlarsa diğer kartlarla birlikte biter.
   - Protokol bölmesi koşturduğu için kullanıcı onayı gerektiriyor.

**Kapanmış / öldürülmüş kart:** yok (ilk tur).
**Bilinçli olarak kart yapılmayanlar (M1):** R1-sira'dan R1-skor'a geçiş (+1.64), "AUCROC ile seç, AUCPR ile ölç" (34.52) ve hep-ENS-z (+2.65). Bu üçünün sonucu K3.5'te zaten ölçüldü; ön-kayıtlı hipotez olamazlar. Referans ya da ablasyon olarak raporlanırlar.

## 3. Bütçe (konu.md: 6 tur, ~40 hesaplama saati)
| Kalem | CPU-sa | Duvar (12–15 paralel süreç) |
|---|---|---|
| H00 | ≤ 36 (beklenen ~20) | ~3–4 sa |
| H01 | ≤ 1 | < 10 dk |
| H02 | ≤ 1.5 (risk payıyla 3) | < 20 dk |
| H03 | < 0.2 | dakikalar |
| **Kartlar toplamı** | **≈ 23–40** | **≈ 3.5–4.5 sa** |
| Referans kolları: R1-sira/R1-skor/ENS-z | < 0.5 | dakikalar |
| Referans kolları: MetaOD-48 + ELECT-48 | ~6 + ~2 | ~1 sa |
| Referans kolu: MetaEns-48 (KURULUM §9) | **75–100** | katlama-paralel ise ~6–8 sa |

"40 hesaplama saati" **duvar saati** sayılırsa tur 1 yaklaşık 5 saat tutar (MetaEns hariç); MetaEns eklenirse 11–13 saat. **CPU saati** sayılırsa MetaEns tek başına bütçeyi aşar. Seçenekler kullanıcı kararıdır: kaba-39 katlama, 3 seed ya da katlama-paralel köprü.

## 4. Tur-2 planı (koşullu; kart değil)
- H01 ve H02 TUT alırsa → **birleşim kartı** H04 = H02 seçicisi + H01 kapısı. Tezin tam yöntemi budur. İkisi de tek başına TUT almış olmalı (M2).
- H01 TUT, H02 ÖLDÜR → kapının seç kolunda R1-skor kalır. H03 TUT ise seç kolu CVaR-SBD olur (ayrı kart).
- H01 K2 ile ölürse (hep-ENS yeterli) → hedge yerine ensemble türü veya maliyet Pareto'su (z_hızlı4) kartları açılır. Gerekçe referansı "H01 öldü çünkü …" olarak yazılır.
- H00 Y1'i doğrularsa → MetaEns için H00b (katlama-paralel köprü hazırsa).

## 5. Günlük (run_id'ler kuyruk yazıldığında buraya eklenir; kart üstleri değişmez)
- (boş)
- 2026-10-28 (deney-yurutucu): tur-1 kuyrukları yazıldı, hiçbiri başlatılmadı.
  - Ana: `k3-havuz-nb` → `tur1-nb` → `tur1-nb-metaens(-3s)` ve `tur1-nb-h00-metaod(-k1)`.
  - Duyarlılık: `tur1-adbench`, `tur1-adbench-pahali`.
  - Havuz bileşimi 14 detektör (COF dahil). Ana havuz `sonuclar/havuz_nb` (tekrarsız).
  - Ayrıntı: `rakip/KURULUM.md` §10. Run_id'ler koşum bitince eklenecek.
- 2026-10-28 (deney-yurutucu): **Tur 1 KAPANDI.** Ana protokol `tur1-nb-v3`, aşama 3, seed 1–5, 121/57. Kaynak: `sonuclar/tahlil-tur1.md`.
  - **H01 ÖLDÜR (K2):** AUCPR 36.03 ± 1.05; Δ vs R1-skor +1.47 (5/5, p=0.007); Δ vs ENS-z −0.01 (p=0.97).
  - **H02 ÖLDÜR (K1):** 32.97 ± 1.67; Δ vs R1-skor −1.59 (0/5, p=0.019).
  - **H03 ÖLDÜR (K1):** Δkuyruk10 −0.53, iyileşen seed 2/5; AUCPR Δ −0.29.
  - **H00 ARA (YETERSİZ):** MetaOD-LOOd bekleniyor (`tur1-nb-h00-metaod-k1`). Ucuz kollarda şişme AUCPR'de ölçülebilir değil.
  - Hiçbir kart iki SBD'yi birden geçerek TUT almadı. En iyi kol ENS-z (36.04 ± 1.01, referans).
  - Bekleyen paralel rakip: MetaEns (5 seed). Tur-2 önerileri `sonuclar/tahlil-tur1.md` §7'de.
  - Run_id'ler kartların Sonuç bölümlerinde.
