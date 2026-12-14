# Hipotez sıralaması: Tur 2 (kullanıcı yönü ONAYLADI 2026-10-28 ~15:10: P1 + P2 + P4; koşum yok)

*hipotez-tasarimcisi · 2026-10-28 · Girdi: sonuclar/tahlil-tur1.md (§4 ENS-z bulgusu, §5 kırmızı bayraklar, §7 P1–P5), sonuclar/tahlil_tur1/ozet.json, H00–H03 ve SIRALAMA.md (tur 1), orkestrasyon_durumu.md (kullanıcı kararları), sonuclar/hata-analizi.md, notlar/literatur-cipa.md. Kartlar: H04, H05, H06. Bütçe: 6 turun 1'i kullanıldı (bu, tur 2); duvar ~40 sa'nin ~12'si harcandı.*

## 0. Ortak protokol (tur-2 kartları için bağlayıcı)
- **Ebeveyn: `ENS-z`.** 14 üyenin transdüktif z-ortalaması, etiketsiz.
  - Tur 1'de TUT alan kart yok. ENS-z referans kolların en iyisi: AUCPR 36.04 ± 1.01, AUCROC 75.36 ± 0.63.
  - Run'lar: `20261028-144404/-144523/-144613/-144649/-144713` (pr) ve `-144411/-144531/-144614/-144651/-144716` (roc).
  - Kartlar ENS-z'ye karşı karar verir.
- **Açık rakip: `SabitIF`** (kullanıcı kararı 12:30). Her kart SabitIF'e karşı Δ, kesin t, birim Wilcoxon ve GA raporlar.
  - "Açık rakibi geçer" yalnız şu üçü birlikte sağlanırsa yazılır: t p < 0.05, ≥ 4/5 seed ve birim Wilcoxon p < 0.05.
  - ENS-z bugün bu ölçütü AUCROC'ta sağlıyor (p = 6e-4). AUCPR'de sağlamıyor (p = 0.18).
- **Protokol tur 1 ile aynı:**
  - Ana havuz `sonuclar/havuz_nb` (bootstrap'sız, 14 detektör), aile-LODO-48, 121 dosya / 57 birim, seed 1–5 eşleştirilmiş, iki hedef (pr / roc).
  - Duyarlılık satırı ADBench birebir havuzu (`sonuclar/havuz`).
  - Kâhin D4 44.83 / 80.77.
  - `data/harici` okunmaz.
  - **Protokol ya da veri değiştiren kart yok. "KULLANICI ONAYI GEREKİR" işaretli kart yok.**
- **Referans kolları yeniden koşulur:** ENS-z ve SabitIF tur-2 kuyruğunda yeniden koşulur. Tur-1 ile bit-eşitlik her kartta P-kapısıdır (K4).
- **Eşik sınıfları:**

| eşik | sınıf | not |
|---|---|---|
| SabitIF'e göre AUCPR > +5 / AUCROC > +3 | **bağlayıcı** | kullanıcı kararı 12:30 |
| Kâhin açığı, **SabitIF paydası** > %50 (seed başına) | **bağlayıcı** | yeni alan `val_closed_gap_IF`; ENS-z'de seed-maksimum %22.5 PR / %29.6 ROC |
| Kâhin açığı, R1-skor paydası, AUCPR > %50 | bağlayıcı | ENS-z %14.4 |
| Kâhin açığı, R1-skor paydası, **AUCROC** > %50 | **yalnız işaretle** | B2: ENS-z_roc s5 = 0.519, kök neden R1-skor_roc s5'in KNN seçimi |
| R1-skor / R1-sira'ya göre AUCPR > +5 (ortalama) | bağlayıcı | **R1-sira artefaktı:** ENS-z zaten +4.59'da. Kartlar Δ_ENS-z > +0.41'de bu kuralı mekanik olarak tetikler. Önceden tanımlı İNCELE içeriği: SabitIF ve ENS-z referanslı bağlayıcı eşikler temizse ve R1-sira_pr tur-1 ile bit-eşitse, "payda artefaktı" olarak kapanır |
| R1-skor / R1-sira'ya göre AUCROC > +3 | **yalnız işaretle** | kullanıcı kararı. ENS-z zaten +3.83 / +4.09, yani üç kartta da işaret **beklenen biçimde** yanacak |
| Karta özgü (ENS-z referanslı) | bağlayıcı | H04: +1.5 PR / +1.0 ROC. H05: +2.0 / +1.3. H06: anahtarlama tavanının %50'si (+1.36 / +0.52); tavanı aşma = kesin hata |

- **İstatistik:**
  - p değerleri kesin t'den (scipy) alınır (B8: `leaderboard.py` normal yaklaşımı kullanmıyor olmalı).
  - Birim düzeyinde Wilcoxon ve 10 000 bootstrap.
  - **Holm:** H05 ve H06'nın ENS-z'ye karşı birincil üstünlük karşılaştırmaları birlikte düzeltilir.
  - H04 bir eşdeğerlik (NI) kartıdır, ayrı bir hipotez ailesidir: tek yönlü %95 alt sınır, marj −0.5 PR / −0.8 ROC.
- **Ön-kayıt uyarısı (M1):** kartlardaki tavanlar (38.76, 38.08) ve kırılım sayıları tur-1 validation çıktılarından alındı. Kartlarda "gözlenmiş, post-hoc" diye etiketli. Etki beklentileri literatür ya da K3.5 çıpasıyla yazıldı. Hiçbiri tur-2 varyantının çıktısı değil.

## 1. Sıralama tablosu
Öncelik = beklenen kazanç × başarı olasılığı / maliyet.
- Kazanç: ana metrikte ENS-z'ye göre aralık ortası, AUCPR puanı.
- Maliyet: uygulama saati + CPU saati.
- H04'ün kazancı doğruluk değil maliyettir. Bu yüzden ayrı ölçekte, P / maliyet olarak verildi.

| Sıra | Kart | Aile | Hedeflenen hata (tahlil-tur1) | Beklenen kazanç (orta) | P(TUT) | Maliyet (uyg. + CPU) | Skor |
|---|---|---|---|---|---|---|---|
| 1 | **H04** maliyet-budamalı ENS-z (14 → 10, > 10 s/dosya üyeler çıkar) | A9 (ensemble bileşimi) → katkı 3 (Pareto) | B6: ENS-z SabitIF'ten ~490× pahalı, maliyetin %71'i COF | AUCPR ≈ 0, AUCROC ≈ −0.25; **maliyet ≈ 11.8× ↓** (294 → 25 s/dosya) | 0.55 | 1 + 0.2 (+1.5 R6 zamanlama) = 2.7 sa | P / maliyet **0.20** (ayrı ölçek) |
| 2 | **H06** ters hedge kapısı (ρ_IF < τ → SabitIF) | A13 (router) | 22 birimde SabitIF'e −137.8 (http, thyroid, annthyroid) | +0.35 AUCPR | 0.25 | 2 + 0.5 = 2.5 sa | **0.035** |
| 3 | **H05** açgözlü global üye seçimi (Caruana 2004, iç-LODO K) | A9 × A13 (meta-öğrenilmiş ensemble seçimi) | regret'in %77'si tek-iyi-detektör birimlerinde (seyrelme) | +0.35 AUCPR | 0.30 | 4 + 2 = 6 sa | **0.018** |

## 2. Neden bu sıra
1. **H04 birinci.** Başarı olasılığı en yüksek, maliyeti en düşük kart.
   - Makalenin katkı 3'ünü (maliyet-regret Pareto'su; literatur-cipa §8-3) tek başına kurar.
   - ENS-z'nin en büyük ikincil bedelini (B6) doğrudan hedefler. M7 gereği bu bedel makalede gizlenemez.
   - P = 0.55, çünkü:
     - AUCPR eşdeğerliği muhtemel. 13 → 4 çıpasında Δ = +0.02 ve o budama DeepSVDD'yi de çıkarıyordu.
     - Belirsiz olan AUCROC. 13 → 4 budaması −1.69 verdi. H04 dört üye çıkarır, beklenen −0.8 … +0.3, marj −0.8.
     - Ek risk: backdoor (DeepSVDD).
   - Doğruluk iddiası yok. Üstünlük çıksa bile "eşdeğer" diye yazılır (önceden sabit).
2. **H06 ikinci (formüle göre).** Ucuz ve açık rakibe karşı AUCPR'deki anlamsızlığı doğrudan hedefleyen tek kart. Kayıpların toplandığı http/thyroid/annthyroid birimlerinde kâhin IForest.
   - **H01 öldü (K2), çünkü** hızlı-4 uyum kapısı hep-hedge'e değer katmadı: sinyal Classical'da zayıftı ve tavanın %0.3'ü alınabildi.
   - H06 iki farkla yeniden dener:
     - (i) Sinyal havuz uyumu değil, iki kol arasındaki ayrışma (ρ_IF).
     - (ii) Seç kolu CBLOF değil, kayıp birimlerinin kâhini olan IForest.
   - P = 0.25 (H01 deneyimi). Ayrışma sinyali yönü (kimin haklı olduğunu) söylemiyor; yön önceden sabit.
3. **H05 üçüncü (formüle göre), ama bilgi değeri en yüksek.** MetaEns'e doğrudan karşı-yanıt: "global ve ucuz alt küme, dosyaya özel açgözlü ensemble'ın ne kadarını alır?"
   - Tezin "meta-öğrenme" ayağı H02'nin ölümünden sonra yalnız bu kartta yaşıyor.
   - **H02 öldü (K1), çünkü** dosya başına 14-yollu ridge seçimi küçük Classical ailelerde felaket hataları üretti (−1.59, birim p = 0.042).
   - H05'in farkları:
     - Katlama başına tek global karar
     - ENS-z yuvası (zarar-verme)
     - Hedef metrikte doğrudan açgözlü amaç
   - P = 0.30. K2 riski var (iç-LODO ENS-z yuvasını ≥ %80 seçerse kart ölür). Uygulama maliyeti en yüksek: önbellekli açgözlü yol ve iç-LODO.
   - Formül skoru H06'nın yarısı. Sıra yalnız yorum önceliğidir.
   - **Koşum sırası bundan bağımsız:** üç kart aynı `tur2-nb` kuyruğunda koşar. H05 en uzun duvar süreli kart olduğu için kuyrukta ilk başlatılır.
4. **H03 öldü (K1), çünkü** tek-detektör kurallarında kuyruk-duyarlı amaç kuyruğu güvenilir biçimde düşürmüyor; kuyruk ancak ensemble ile düşüyor. Tur 2'nin üç kartı bu yüzden ensemble *içeriği* ve *ensemble ile açık rakip arasındaki anahtar* üzerinde. H05 ve H06'da K3 kuyruk koruması H02/H03 dersinden geliyor.
5. **H00:** YETERSİZ (MetaOD-LOOd bekleniyor). Tur-2 kartlarını etkilemez.

## 3. Bilinçli olarak kart yapılmayanlar
- **P3 (etiketsiz uyum tabanlı budama):**
  - Büyüklük çıpası yok (tahlil-tur1 §7).
  - Rayana & Akoglu 2016 ve Schubert vd. 2012 künyeleri bu oturumda yeniden doğrulanmadı.
  - H04 ve H05 ile aynı "üye listesi" kararı için yarışıyor; aynı turda üçüncü bir budama kartı M2 açısından karışıklık yaratır.
  - Tur 3 adayı.
- **P5 (z14 ile z_hızlı4 arası hedge):**
  - Ana havuzda tavanı ölçülmedi; kart yazılmadan önce mevcut skorlardan hesaplanmalı.
  - H04'ün sonucuna da bağlı (H04 TUT alırsa seç kolu z10 olur).
  - Tur 3 adayı.
- **z_hızlı4 tek başına:** K3.5'te ölçüldü. Ön-kayıtlı hipotez olamaz; H04'te ablasyon/referans (M1).
- **Birleşim kartları (H04+H05, H04+H06, H05+H06):** M2 gereği yalnız iki bileşen de tek başına TUT alırsa, ayrı kartla.

## 4. Bütçe
| Kalem | CPU-sa | Duvar | Not |
|---|---|---|---|
| H04 (20 koşum: 5 seed × 2 hedef × 2 havuz) | < 0.2 | dakikalar | eğitim yok |
| H04 R6 temiz zamanlama (15 dosya, 14 detektör, tek süreç) | ~1–1.5 | ~1–1.5 sa | **makine boşken**, MetaEns'ten sonra (~22:00+) |
| H05 (20 koşum) | ≤ 2 (risk payıyla 4) | < 1 sa | önbellekli. **Bütçe-DUR:** duman öngörüsü > 15 CPU-sa (ana) → H05b (aile-gruplu 6-katlı iç CV) |
| H06 (20 koşum) | < 0.5 | < 15 dk | |
| Referans kolları ENS-z, SabitIF (bit-eşitlik) | < 0.1 | dakikalar | |
| **Tur-2 toplamı** | **≈ 4–6 (risk payıyla ≤ 9)** | **≈ 2–3 sa** (uygulama dahil ~7 sa ajan zamanı) | ablasyonlar hariç |

- MetaEns kuyruğu (`--paralel 13`) ~22:00'ye kadar CPU'yu paylaşıyor. Tur-2 kuyruğu `--paralel 2–4` ile koşulmalı.
- R6 zamanlaması MetaEns bitmeden yapılmaz (paylaşımsız olmalı).
- Tur 2 bitince tahmini kullanım: 6 turun 2'si, duvar ~15/40 sa.

## 5. Tur-3 planı (koşullu; kart değil)
- **H05 ya da H06 TUT** → TUT alan tur-3 ebeveyni olur. İkisi de TUT alırsa birleşim kartı (H05 ensemble'ı + H06 kapısı) ayrı kartla açılır (M2).
- **H04 TUT** (eşdeğer ve ucuz) → tur-3 kartları için maliyet ekseni: H05 kütüphanesi = H04 üyeleri, H06 ENS-z kolu = z10. Bunlar birleşim kartlarıdır, ayrı açılır.
- **Üç kart da ölürse** → durma kuralı tartışması (K5'e yaklaşma). Makale B çıkışına yönelir: "eşit z-ensemble SabitIF'i AUCROC'ta anlamlı, AUCPR'de anlamsız geçiyor; seçim, kapı ve meta-öğrenilmiş içerik bu protokolde değer katmıyor." H00 ve maliyet Pareto'su ana katkılar olur. Kalan tur adayları P3 ve P5.
- **MetaEns (~22:00), H05'in önceden kayıtlı yorum matrisine göre okunur** (H05.md "MetaEns'e göre konum"). Hiçbir tur-2 kartının kararını değiştirmez.

## 6. Günlük (run_id'ler kuyruk yazıldığında buraya eklenir; kart üstleri değişmez)
- 2026-10-28 (hipotez-tasarimcisi): H04, H05, H06 ön-kayıt olarak yazıldı. Koşum başlatılmadı. Kuyruk ve beklenti dosyaları (`kuyruk/tur2-nb(.beklenti).json`, `tur2-adbench`) deney-yürütücüde.
- 2026-10-28 ~15:45 (deney-yurutucu): kuyruklar yazıldı, BAŞLATILMADI.
  - `tur2-nb` ve `tur2-adbench`: her biri 112 satır (a1 14 / a2 28 / a3 70).
  - Beklentiler kart notlarından sonra kaydedildi (mtime sırası korundu).
  - H05 bütçe-DUR tetiklenmedi (kestirim 2.2–5.5 CPU-sa < 15); kuyrukta H05 (iç aile-LODO) var.
  - Referans kollar `_t2` adıyla yeniden koşuluyor; tur-1 ile bit-eşitlik satır içinde assert ediliyor.
  - Ayrıntı: `rakip/KURULUM.md` §11.
- 2026-10-28 ~17:30 (deney-yurutucu): **Tur 2 KAPANDI.** Ana protokol `tur2-nb`, aşama 3, seed 1–5, 121/57. Kaynak: `sonuclar/tahlil-tur2.md`.
  - **H04 TUT:** eşdeğerlik. AUCPR 36.24 ± 0.68 (Δ +0.20, L₉₅ −0.21); AUCROC Δ −0.36 (L₉₅ −0.47).
    - Maliyet katı, kartın fit-yalnız tanımıyla 11.79×. KULLANICI KARARI ~17:30: bu tanım bağlayıcı; fit+skor katı 9.61× de raporlanır.
    - Süreler yük altında ölçüldü; R6 temiz zamanlama teyidi bekleniyor.
  - **H05 ÖLDÜR (K1):** Δ −0.32, pozitif seed 1/5; ENS-z yuvası %52.9.
  - **H06 ÖLDÜR (K1):** Δ −0.10, pozitif seed 3/5.
  - Tur-3/K5 önerisi `sonuclar/tahlil-tur2.md` §7'de. Run_id'ler kartların Sonuç bölümlerinde.
