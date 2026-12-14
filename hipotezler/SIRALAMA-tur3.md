# Hipotez sıralaması: Tur 3 (kullanıcı ONAYLADI 2026-10-28 ~17:30: tek kart H07 + paralel K5 hazırlığı; koşum yok)

*hipotez-tasarimcisi · 2026-10-28 · Girdi: tahlil-tur2.md (§2, §6, §7), tahlil_tur2/ozet.json, H04–H06, tahlil-tur1.md, hata-analizi.md, orkestrasyon_durumu.md. Kartlar: **H07**. Ek ön-kayıt: `K5-ablasyon-plani.md` (H04 ablasyonları + R6). Bütçe: 6 turun 2'si kullanıldı (bu, tur 3). Duvar ~17/40 sa.*

## 0. Ortak protokol (tur 2 ile aynı; değişiklik yok)
- **Ebeveyn: `H04`** (z10). Tur 2'nin tek TUT kartı. Run'lar H07.md'de.
- **Açık rakip:** `SabitIF`.
- **Değişmeyenler:**
  - Ana havuz `havuz_nb`, aile-LODO-48, 121 dosya / 57 birim, seed 1–5, pr/roc.
  - Duyarlılık havuzu ADBench.
  - `data/harici` okunmaz.
- **Eşik sınıfları:**
  - SabitIF referanslı tavanlar ve SabitIF paydalı kâhin açığı **bağlayıcı**.
  - R1-skor ve R1-sira referanslı bütün tavanlar **yalnız işaretle** (kullanıcı kararı).
- **Protokol ya da veri değiştiren kart yok. "KULLANICI ONAYI GEREKİR" işaretli kart yok.**
  - Tek onay noktası: R6 bütçe-DUR (> 7 sa projeksiyon) → kullanıcıya sorulur (K5 planı §R6-4).
- **MetaEns (5 seed bitti) ve H00-MetaOD sonuçları H07'nin beklentisine ya da eşiklerine bağlanmadı.** Kart onlardan önce yazıldı. MetaEns yalnız Pareto tablosunda ve R6 maliyet satırında yer alır.

## 1. Sıralama tablosu
| Sıra | Kart | Aile | Hedeflenen hata | Beklenen kazanç (orta) | P(TUT) | Maliyet (uyg. + CPU) | Skor |
|---|---|---|---|---|---|---|---|
| 1 | **H07**: H04 üyelerinde eşit ortalama → AOM (5 kova × 2; round-robin kovalar) | A9 (ensemble birleştirme kuralı) | ENS-z ailesinin AUCPR regret'inin %77'si "tek iyi detektör" birimlerinde (seyrelme) | +0.25 AUCPR (yalnız yön ön-kayıtlı; değer kütüphane A9 alt ucu, belirsizlik bandının ortası değil) | 0.25 | 1.5 + 0.2 = 1.7 sa | **0.037** |

**Karşılaştırma için önceki skorlar:**
- H06: 0.035 (öldü)
- H05: 0.018 (öldü)
- H04: P / maliyet 0.20, ayrı ölçek (TUT)

## 2. Neden bu kart, neden tek kart
- **Hata kütlesi değişmedi:** Classical "tek iyi detektör" birimleri (%77).
- Beş kart bu kütleye **"hangi detektör" sorusunu yanıtlayarak** erişmeyi denedi ve öldü:
  - **H01 öldü (K2), çünkü** hızlı-4 uyum kapısı hep-hedge'e değer katmadı (tavanın %0.3'ü).
  - **H02 öldü (K1), çünkü** dosya başına 14-yollu ridge seçimi küçük Classical ailelerde felaket hatalar üretti (−1.59, 0/5).
  - **H03 öldü (K1), çünkü** CVaR, tek-detektör seçiminde kuyruğu güvenilir biçimde düşürmedi.
  - **H05 öldü (K1), çünkü** etiketle seçilen global üye alt kümesi aile-dışına aktarılmadı (−0.32, 1/5). İç-LODO ya ENS-z yuvasına ya da kuyruğu bozan 5'li ucuz alt kümeye kilitlendi.
  - **H06 öldü (K1), çünkü** ρ_IF ayrışmayı yakaladı ama yönü bilmiyordu. %24 geri kazanım başka birimlerde aynı miktarda kayıpla sıfırlandı (−0.10, 3/5).
- **H07 soruyu değiştirir:** seçim yapmaz, birleştirme kuralıyla seyrelmeyi doğrudan azaltır. Etiket, iç-LODO ya da öğrenilen parametre yoktur.
  - H02/H05'in aşırı uyum kanalı ve H06'nın yön sorunu bu kartta **yapısal olarak yok**.
  - Maliyet H04 ile aynı, yani başarırsa Pareto cephesini doğrudan iter.
- **P = 0.25:**
  - K1'in 4/5 seed şartı ve maksimumun varyans bedeli birlikte zor. ENS-z ailesinde seed std 0.68–1.01 iken beklenen kazanç bu mertebede.
  - AUCROC'ta K3 riski var.
  - Büyüklük çıpası yok.
  - Formül skoru düşük, ama turdaki tek ve en ucuz bilgi kaynağı. Ölürse durma kuralı biçimsel olarak tetiklenir, bu da kendi başına bir karar çıktısıdır.
- **Tek kart olmasının nedenleri:**
  - (i) Kullanıcı kararı.
  - (ii) Bütçe K5'e aktarılıyor: R6 ≈ 4.5–6 sa duvar ve ablasyonlar.
  - (iii) Aynı turda ikinci bir A9 kartı (ör. aile-kovaları) H07 ile aynı kararı ölçerdi (M2). O yüzden H07'nin ablasyonu (d) olarak kaldı.

## 3. Bilinçli olarak kart yapılmayanlar
- **P5** (z10 ile z_hızlı4 arasında maliyet-hedge):
  - H01/H06 dersi: kapı hep-hedge'e değer katmadı.
  - Tahlil önermiyor. Ön-olasılık düşük.
- **P3** (etiketsiz uyum tabanlı budama):
  - "Hangi üye" kararıdır. H05 bu protokolde aktarılabilir üye sinyali olmadığını ikinci kez gösterdi.
  - τ iç-LODO ile seçilir, yani aynı aşırı uyum kanalı var.
  - Büyüklük çıpası yok.
- **H04 + H05 ve H04 + H06 birleşimleri:** M2 gereği yapılmaz; bileşenler TUT almadı.
- **Eşik doz-yanıtı, plasebo, z_hızlı4, DeepSVDD'siz, leave-one-in:** yeni hipotez değil, H04'ün K5 ablasyonları. `K5-ablasyon-plani.md`'de ön-kayıtlı.

## 4. Bütçe ve sıra (bu gece; makine boş)
| Sıra | Kalem | CPU-sa | Duvar | Not |
|---|---|---|---|---|
| 1 | H07 (20 koşum + `_t3` referansları) | < 0.2 | dakikalar | eğitim yok; paralel serbest |
| 2 | H04 K5 ablasyonları (a)–(e), nb + ADBench | ≈ 1–2 | < 1 sa (paralel) | zamanlama ölçmez |
| 3 | R6 temiz zamanlama (30 + 1 köprü dosya × 14 × 3) | ≈ 4.5–6 (tek çekirdek) | **≈ 4.5–6 sa**, makine tek başına | 1–2 bitince başlar (başlama koşulu §R6-2). > 7 sa projeksiyonda DUR + kullanıcı |
| (koşullu) | H07 ablasyonları (yalnız TUT alırsa) | < 0.3 | < 15 dk | R6'dan sonra |
| | **Toplam** | **≈ 6–8.5** | **≈ 6–7.5 sa** | tur 3 sonunda duvar ≈ 24/40 sa |

## 5. Tur-3 sonrası (koşullu; kart değil)
- **H07 ölürse:** tur 2 ve tur 3'ün göreli regret iyileşmesi < %2 olur. **Durma kuralı biçimsel olarak tetiklenir → K5.**
  - Makale yönü B çıkışı: "etiketsiz eşit z-ensemble; seçim, kapı ve global seçim değer katmıyor; maliyet-budaması eşdeğer ve ≈ 10× ucuz."
  - H07 başarısız denemeler tablosuna (D4) "birleştirme kuralı da seyrelmeyi çözmedi" satırıyla girer.
- **H07 TUT alırsa:**
  - Ebeveyn H07 olur. Pareto'da H04'ün yerini alır (aynı maliyet).
  - Tur-3 regret iyileşmesi ≥ %2 ise durma kuralı tetiklenmez. Tur 4 adayları:
    - H07'nin kova ablasyonlarının en iyi *ön-kayıtlı* noktası değil. Ablasyon sonucu yeni kartla ve gerekçeyle denenir.
    - 14 üyede AOM (ENS-z ebeveynli; Pareto dışı).
  - Bu tartışma K5 kararından önce kullanıcıya sunulur.
- **H07 İNCELE:** P-kapısı, kova uygulaması (n_kova = 10 ≡ H04 birim testi) ve maskeleme önce denetlenir.

## 6. Günlük
- 2026-10-28 (hipotez-tasarimcisi): H07 ve K5-ablasyon-plani.md (R6 dahil) ön-kayıt olarak yazıldı. Koşum başlatılmadı.
  - AOM künyesi Crossref ile doğrulandı (10.1145/2830544.2830549).
  - PyOD `aom` varsayılanı (`n_buckets=5`, `static`) yerel kaynakta doğrulandı.
  - Çalışma alanında önceden hesaplanmış AOM çıktısı yok (M1).
- 2026-10-28, aynı oturum, koşum öncesi: koordinatör bildirdi, MetaEns 5 seed ve H00-MetaOD bitti, makine boş.
  - K5 planında §R6-2 (ne zaman, başlama koşulu), §R6-5 ve §Sıra güncellendi: önce H07 + ablasyonlar, ardından R6 bu gece tek başına.
  - Beklenti, eşik ve yorum kurallarında değişiklik yok. H07.md değişmedi.
- 2026-10-28 ~19:45 (deney-yurutucu): kuyruklar yazıldı, BAŞLATILMADI.
  - `tur3-nb` ve `tur3-adbench`: her biri 66 satır.
  - `k5-ablasyon-nb` ve `k5-ablasyon-adbench`: her biri 136 satır.
  - `k5-r6-zamanlama`: 3 satır.
  - H07 K4 birim testi geçti (n_kova=10 ≡ H04, bit-eşit). R6 foreground duman projeksiyonu 4.98 sa.
  - Ayrıntı: `rakip/KURULUM.md` §12.
