# K5 ablasyon ön-kaydı: H04 (maliyet-budamalı z10) + R6 temiz zamanlama protokolü

*Ön-kayıt: 2026-10-28 (saat: dosya mtime'ı esas). Kullanıcı onayı ~17:30. Hiçbir ablasyon ya da R6 koşumundan ÖNCE yazıldı. Üst bölümler sonradan değiştirilmez; düzeltme = `K5-ablasyon-plani-b.md`.*
*hipotez-tasarimcisi. Girdi: H04.md (ablasyon planı a–e), tahlil-tur2.md (§2 H04, §4 Pareto, §5 B-M1, §7), tahlil_tur2/ozet.json, detektor_maliyet.csv, h04_cikan_uye_kahin_birimleri.csv, hata-analizi.md (§d, K2), rakip/KURULUM.md §8.*

*Koşum öncesi güncelleme (aynı gün, koordinatör bilgisi). MetaEns 5 seed ve H00-MetaOD tamamlandı, makine boş. Bu yalnız §R6-2 "ne zaman", §R6-5 ve §Sıra'yı etkiler. Hiçbir beklenti, eşik ya da yorum kuralı değişmedi. MetaEns doğruluk sonuçları bu planın hiçbir tahminine girdi değildir.*

**Bu plan H04 kartının ablasyon satırını ayrıntılandırır ve iki yerde sıkılaştırır.**
- Plasebo: kartta "seed başına 100 çekiliş" yazıyordu. Burada 1001 alt kümenin tamamı sayılır; geri düşüş en az 200 çekilişle yapılır.
- R6: kartta "15 dosya" yazıyordu. Burada en az 30 dosya × 3 tekrar.
- Kartta olmayan **(e) leave-one-in** eklendi. Bu ablasyonun tahminlerinin bir kısmı tur-2 birim çıktılarından beslendi ve aşağıda öyle etiketlendi.

---

## §0 Ortak kurallar (bütün ablasyonlar)
- **Split:** yalnız **validation** (aile-LODO-48 dış katlamaları; ADBench'te iç test bölmesi). `data/harici` okunmaz. Ablasyonlar K5 test kilidinden önce ve ondan bağımsız koşulur (M4, D1).
- **Hesap:** yeni detektör fit'i yok. Hepsi havuz skor matrislerinden (`sonuclar/havuz_nb`, duyarlılık `sonuclar/havuz`) H04 ile aynı z-standardizasyonu ve maskeleme politikasıyla hesaplanır. Kod: `varyantlar/k5/` (yeni dosya). tur1/tur2 kodu ve rakip kodu değişmez.
- **Tek değişken:** her kol ebeveyninden yalnız **üye kümesiyle** ayrılır (birleştirme = eşit z-ortalaması). (d)'de değişen tek şey havuz bileşimidir.
- **İstatistik:** 5 seed eşleştirilmiş Δ, kesin seed t, birim Wilcoxon (57 birim, seed-ortalamalı), 10 000 bootstrap GA. Her ablasyon ailesinin (a–e) birincil karşılaştırmaları **aile içinde Holm** ile düzeltilir. Ablasyonlar **betimseldir**: hiçbir ablasyon kolu "yeni en iyi" ilan edilmez. Sonradan görülen iyi bir nokta ancak yeni kartla (ve kalan bütçeyle) denenebilir (M1, M9).
- **Bağlayıcı İNCELE (M6):** herhangi bir ablasyon kolu ENS-z'ye göre AUCPR > **+1.5** ya da AUCROC > **+1.0** → İNCELE (H04 kartının eşiği; üye maskeleme ya da z hatası işareti). SabitIF'e göre > +5 / > +3 → İNCELE. Kâhin açığı (SabitIF paydası) seed başına > %50 → İNCELE. R1 referanslı tavanlar yalnız işaretle.
- **P-kapısı (her kol):** n_dosya 121, n_birim 57, kapsam_hatasi 0, NaN yok. Ebeveyn kopyaları (`H04`, `ENS-z`) tur-2 ile bit-eşit. Kolun üye sayısı tanımla aynı.
- **Kuyruk:** `kuyruk/k5-ablasyon-nb.jsonl` (ana) ve `kuyruk/k5-ablasyon-adbench.jsonl` (duyarlılık). Beklenti dosyaları bu plandan, koşumdan önce yazılır (M8). Kapıya P-kapısı ve bağlayıcı İNCELE girer. Yön tahminleri kapıya **girmez**, çünkü betimseldir.
- **ADBench duyarlılık satırı:** (a)–(e)'nin hepsi için **gerekir** (ucuz, < 0.3 CPU-sa; H04'ün kararı iki havuzda raporlandı, ablasyonu da öyle olmalı). Üye listeleri **havuz_nb maliyetlerinden sabitlenir** ve ADBench'te yeniden türetilmez. R6 için ADBench satırı **gerekmez** (bkz. §R6-8).
- **Maliyet sütunu:** bütün kollar için iki satır.
  - (i) Havuz (yük altında) fit ve fit+skor: tur-2 ile karşılaştırılabilirlik için.
  - (ii) R6 temiz maliyet: bitince, aynı detektör tablosundan.
  - Aşağıdaki s/dosya değerleri (i)'dir (`tahlil_tur2/detektor_maliyet.csv`, havuz_nb fit).

**Maliyet tablosu (havuz_nb fit, s/dosya; yük altında):**

| COF | DAGMM | OCSVM | DeepSVDD | SOD | CBLOF | PCA | LODA | COPOD | ECOD | KNN | LOF | IForest | HBOS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 208.95 | 25.85 | 25.58 | 13.97 | 8.96 | 5.65 | 3.96 | 1.49 | 1.16 | 1.15 | 0.84 | 0.73 | 0.60 | 0.44 |

---

## (a) Plasebo: maliyet-körü 4 üye çıkarma

| Alan | İçerik |
|---|---|
| Ebeveyn | H04 (çıkan 4 üye: COF, DAGMM, OCSVM, DeepSVDD). Karşılaştırma ENS-z (14) ile de raporlanır |
| Değişen tek şey | Çıkarılan dört üyenin **kimliği**; sayı (4) ve birleştirme sabit |
| Tasarım | 14 üyeden 4'ünü çıkarmanın bütün **C(14,4) = 1001** alt kümesi sayılır; H04 bunlardan biridir, plasebo dağılımı kalan 1000'dir. Aynı alt küme 5 seed'in hepsinde kullanılır (eşleştirilmiş). Alt küme başına 5-seed ortalaması AUCPR ve AUCROC hesaplanır. **Geri düşüş:** dumanda alt küme × seed başına süre > 3 s ise sabit rng (`default_rng(20261028)`) ile **200** alt küme çekilir; aynı alt kümeler bütün seed'lerde kullanılır (kullanıcı alt sınırı ≥ 20) |
| Ölçülenler | q_PR = H04'ün 5-seed AUCPR'sine eşit ya da onu geçen plasebo alt kümelerinin oranı; q_ROC aynı biçimde. NI geçme oranı: plasebo alt kümelerinden kaçı H04 kartının K1 **ve** K2'sini (ENS-z'ye göre L₉₅ > −0.5 PR / −0.8 ROC, ≥ 4/5) geçiyor. Plasebo maliyet dağılımı. H04, tanım gereği 10'lu alt kümelerin en ucuzudur |
| Beklenen yön (ön-kayıt) | **AUCPR:** H04, plasebo medyanının **üstünde** (q_PR < 0.5). Gerekçe: çıkan dört üyeden ikisi havuzun en zayıfları (57-birim AUCPR: DAGMM 22.4, DeepSVDD 24.7; K3 havuz verisi, tur-1 öncesi). **AUCROC:** H04, plasebo medyanının **altında** (q_ROC > 0.5). Gerekçe: H04'ün CV/NLP'de 10/10 birim AUCROC kaybı; OCSVM ve COF'un gömme uzayındaki katkısı (tur-2, **gözlenmiş, post-hoc**) |
| Yorum kuralı (önceden) | Kural H04'ün AUCPR'si için yazıldı; AUCROC için aynı kural ayrı uygulanır. **q ≤ 0.05:** "Pahalı dört üyenin çıkarılması rastgele dörtlüden anlamlı biçimde daha az zarar veriyor. Maliyet-bilgili budama doğrulukta da özel." **0.05 < q < 0.95:** "Maliyet-bilgili budama doğrulukta özel değil; herhangi bir dörtlü benzer sonuç veriyor. H04'ün katkısı yalnız maliyet ekseni (aynı sayıda üyeyle en ucuz alt küme)." **q ≥ 0.95 (kullanıcının kuralı: plasebo H04'ü %95'in üstünde geçerse):** "Maliyet-bilgili budama özel değil" bulgusu yazılır, ek olarak "pahalı üyeler bu metriğe özel katkı veriyor; H04 eşdeğerliği marj içinde ama budama plasebo dağılımının en kötü %5'inde" cümlesi eklenir. Hangi bant çıkarsa çıksın, NI geçme oranı yazılır. Oran > %80 ise "z-ensemble'da 14 → 10 budaması genel olarak NI geçiyor" bulgusu Pareto argümanını güçlendirir |
| ADBench satırı | **Gerekli** (aynı 1001 alt küme) |
| CPU | 1001 × 5 seed × 2 havuz; z-matrisleri önbellekte, alt küme × seed başına ≈ 0.3–1 s → **0.5–1.5 CPU-sa**, paralel duvar < 20 dk |

## (b) Eşik doz-yanıtı: maliyet eşiği {2, 5, 10, 20, 50} s/dosya

| Alan | İçerik |
|---|---|
| Ebeveyn | H04 (= eşik 10 s) |
| Değişen tek şey | Maliyet eşiği. Ortalama fit > eşik olan üyeler çıkar. Maliyet ölçüsü H04 kartıyla aynı (`detektor_dosya_ort_sn`, havuz_nb fit) |
| Kollar (önceden sabit üye listeleri) | **50 s:** COF çıkar → 13 üye, ≈ 85–90 s/dosya. **20 s:** COF, DAGMM, OCSVM çıkar → 11 üye (DeepSVDD kalır), ≈ 38.9 s. **10 s:** H04, 10 üye, 25.0 s. **5 s:** ek olarak SOD ve CBLOF çıkar → 8 üye (HBOS, IForest, LOF, KNN, ECOD, COPOD, LODA, PCA), ≈ 10.4 s. **2 s:** ek olarak PCA çıkar → 7 üye (HBOS, IForest, LOF, KNN, ECOD, COPOD, LODA), ≈ 6.4 s. **Betimsel ek:** maliyet sırasına göre iç içe 14 alt kümenin tam eğrisi (k = 14 … 1 üye; H04 kartı ablasyon (c)) |
| Beklenen yön | **AUCROC:** eşik düştükçe (50 → 2) **monoton artmayan**. 50 s ≈ ENS-z. **AUCPR:** 50 / 20 / 10 arasında düz (\|Δ\| < 0.5, plato). 5 s ve 2 s'de **düşüş**, çünkü CBLOF çıkıyor (57-birim AUCPR'de en iyi ortalama sıra ve 9 birim kazananı; hata-analizi §a). **Karşı-çıpa:** z_hızlı4 (CBLOF'suz) ADBench 13'lü havuzda AUCPR'de z13 ile aynı (35.56 / 35.54). Bu yüzden AUCPR düşüşü için büyüklük yazılmaz, yalnız yön |
| Yorum kuralı | Eğri betimseldir. **Makale, önceden kayıtlı 10 s eşiğini raporlar.** Eşik sonradan değiştirilmez. 20 / 50 s ile 10 s arasında \|Δ_PR\| < 0.5 ve \|Δ_ROC\| < 0.4 ise "H04 eşiği geniş bir platoda; seçim keskin değil" yazılır. Değilse "sonuç eşik seçimine duyarlı" yazılır ve eğri ana metne girer. 5 s ya da 2 s kolu ENS-z'ye karşı NI'yi (−0.5 / −0.8) geçerse bu bir **gözlemdir, iddia değildir**: "daha ucuz eşik de eşdeğer olabilir; ön-kayıtlı test edilmedi" diye yazılır |
| ADBench satırı | **Gerekli** (aynı üye listeleri) |
| CPU | 5 eşik + 14 iç içe nokta, × 5 seed × 2 havuz → **< 0.1 CPU-sa** |

## (c) z_hızlı4 referansı

| Alan | İçerik |
|---|---|
| Ebeveyn | H04. Ayrıca ENS-z'ye karşı NI testi |
| Değişen tek şey | Üye listesi → {IForest, HBOS, ECOD, PCA} (K3.5 tanımı; ≈ 6.15 s/dosya). Maliyet-eşiği ailesinden **değildir** (PCA içeride, daha ucuz KNN/LOF/COPOD/LODA dışarıda). Önceden tanımlı referanstır, hipotez değil (M1; H04 kartı (d)) |
| Beklenen yön | **AUCPR:** H04 ≈ z_hızlı4. Çıpa: ADBench 13'lü havuzda z_hızlı4 − z13 = +0.02 (hata-analizi §d, gözlenmiş, duyarlılık havuzu). **AUCROC:** z_hızlı4 < H04. Çıpa: ADBench'te z_hızlı4 − z13 = −1.69, H04 − ENS-z = −0.36; ana havuzda beklenen fark H04'e göre ≈ −1.0 … −1.8 (çıpanın aktarımı, doğrulanmamış) |
| Yorum kuralı | z_hızlı4 ENS-z'ye karşı **iki** NI'yi de (K1 −0.5, K2 −0.8; L₉₅ ve ≥ 4/5) geçerse: "4 üyelik çekirdek yeter. H04'ün ek 6 üyesi Pareto'da gereksiz." Bu durumda z_hızlı4 (6.2 s) H04'ü Pareto'da domine eder ve makalede **açıkça** yazılır (M7). Yalnız K1'i geçerse: "AUCPR için 4 üye yeter, AUCROC için H04'ün ek üyeleri gerekli." Bu, H04'ün Pareto'daki varlık gerekçesidir |
| ADBench satırı | **Gerekli.** K3.5 çıpası 13'lü havuzdan geliyordu; 14'lü ADBench havuzunda yeniden hesaplanır |
| CPU | **< 0.05 CPU-sa** |

## (d) DeepSVDD'siz havuz (DeepSVDD uygulama sapması duyarlılığı)

| Alan | İçerik |
|---|---|
| Ebeveyn | ENS-z (14) ve H04 |
| Değişen tek şey | Havuz bileşimi: DeepSVDD havuzdan çıkarılır. **ENS-z13** = 13 üyenin z-ortalaması. H04'ün skoru **değişmez** (DeepSVDD H04 üyesi değil). Değişenler: ENS-z karşılaştırması ve kâhin (D4, 13 detektör) |
| Gerekçe | DeepSVDD bizim torch yeniden yazımımızda literatürden sapıyor: 57 AUCROC hücresinin 39'unda \|Δ\| > 5; backdoor AUCPR 80.15, lit 12.85 (hata-analizi K2; KURULUM P4). H04'ün tek büyük birim kaybı (backdoor −4.38) DeepSVDD'nin kâhin olduğu birim |
| Ölçülenler | H04 − ENS-z13 NI (K1/K2, aynı marjlar). ENS-z13 − ENS-z14. Kâhin13 ile bütün kolların regret'i ve kapatılan açığı (SabitIF, ENS-z13, H04, R1-skor, R1-sira, MetaOD, ELECT, MetaEns). Seçicilerin (R1, MetaOD, ELECT, MetaEns) skorları **yeniden koşulmaz**; DeepSVDD'yi seçtikleri dosya sayısı raporlanır. backdoor birimi |
| Beklenen yön | ENS-z13 − ENS-z14: AUCPR **≤ 0**, backdoor sürüklüyor. H04 − ENS-z13: AUCPR'de H04 − ENS-z14'ün (+0.20) **üstünde**, AUCROC'ta H04 − ENS-z14'ün (−0.36) **daha az negatif** hâli. backdoor H04 − ENS-z13 kaybı \|−4.38\|'den **küçük**. Kâhin13 < kâhin14. Çıpa: ADBench 13'lü havuzda DeepSVDD'siz kâhin 44.41 → 43.69 AUCPR, 80.83 → 80.27 AUCROC (hata-analizi §0) |
| Yorum kuralı | H04 − ENS-z13 NI geçer **ve** H04 − ENS-z14 NI geçmişti (tur 2) → "eşdeğerlik DeepSVDD uygulama sapmasına duyarsız." Birinde L₉₅ marjı keserse → "eşdeğerlik DeepSVDD'nin dahil edilmesine duyarlı" yazılır ve 13'lü satır ana tabloya girer. Kâhin13 ile kapatılan açık oranları ana tabloya **ek sütun** olarak girer (K2 bayrağının gereği) |
| ADBench satırı | **Gerekli** (ADBench havuzunda da aynı DeepSVDD uygulaması var) |
| CPU | **< 0.05 CPU-sa** |

## (e) Leave-one-in: çıkarılan her üyenin tek tek geri eklenmesi

| Alan | İçerik |
|---|---|
| Ebeveyn | H04 |
| Değişen tek şey | Çıkarılan 4 üyeden **biri** geri eklenir → 4 kol, her biri 11 üye: H04+DeepSVDD (≈ 38.9 s), H04+OCSVM (≈ 50.6 s), H04+DAGMM (≈ 50.8 s), H04+COF (≈ 233.9 s) |
| Ölçülenler | Her kolun H04'e göre Δ_PR ve Δ_ROC'u. AUCROC kaybının (ENS-z − H04 = +0.36) geri kazanım payı: Δ_ROC / 0.36. Toplanırlık: dört tekil Δ_ROC toplamı ile +0.36'nın oranı. Classical / CV / NLP. backdoor |
| Beklenen yön | *Tahminler kısmen tur-2 birim çıktılarından (h04_cikan_uye_kahin_birimleri, CV/NLP kırılımı) beslendi; **gözlenmiş, post-hoc bilgiyle yazıldı**, kanıt değeri sınırlı.* **+DeepSVDD:** backdoor AUCPR'yi H04'e göre artırır; genel Δ_PR işareti belirsiz. **+OCSVM** ve **+COF:** Δ_ROC > 0, kazanç CV/NLP'de toplanır. **+DAGMM:** Δ_PR ≤ 0 (havuzun en zayıf üyesi; maskeli hücrelerin kaynağı). En büyük AUCROC geri kazanımı OCSVM ya da COF'tan gelir |
| Yorum kuralı | Tek bir üye AUCROC kaybının ≥ %50'sini (Δ_ROC ≥ +0.18) geri alıyorsa, ek maliyetiyle birlikte **tartışmada** "AUCROC-öncelikli kullanıcı için +X s ile …" diye yazılır. Yeni iddia değildir (ön-kayıtlı test yok). Toplanırlık oranı 0.7–1.3 dışındaysa "üye katkıları etkileşimli" yazılır. **+DAGMM** Δ_PR > 0 çıkarsa ön-kayıtlı yön tutmamış demektir ve raporlanır (D4 dili) |
| ADBench satırı | **Gerekli** |
| CPU | **< 0.1 CPU-sa** |

### Ablasyon bütçe özeti

| ablasyon | kol × seed × havuz | CPU-sa | ADBench satırı |
|---|---|---|---|
| (a) plasebo | 1001 (ya da 200) × 5 × 2 | 0.5–1.5 | evet |
| (b) doz-yanıt | (5 + 14) × 5 × 2 | < 0.1 | evet |
| (c) z_hızlı4 | 1 × 5 × 2 | < 0.05 | evet |
| (d) DeepSVDD'siz | 2 (+ kâhin13) × 5 × 2 | < 0.05 | evet |
| (e) leave-one-in | 4 × 5 × 2 | < 0.1 | evet |
| **Toplam** | | **≈ 1–2 CPU-sa** (duvar < 1 sa, paralel) | |

- Ablasyonlar R6 ile **aynı anda koşulmaz** (R6 makineyi tek başına ister). Önerilen yerleri §Sıra'da.
- H07 TUT alırsa ablasyonları (H07.md) bu bütçeye **< 0.3 CPU-sa** ekler.

---

## §R6 Temiz zamanlama protokolü (H04 maliyet iddiası; tahlil-tur2 B-M1)

**Amaç.** Bütün kolların test-zamanı maliyeti (s/dosya; fit ve skor ayrı) paylaşımsız ve tek süreçte yeniden ölçülür. Kolların maliyetleri bu tek ölçümden yeniden hesaplanır: SabitIF, R1-skor, R1-sira, H01, H04 (= H07), ENS-z, ELECT, MetaOD, MetaEns, H05, H06 ve (b), (c), (e) ablasyon kolları.

**H04 K3 kararına bağlanışı (kullanıcı kararı 17:30, önceden sabit).**
- **Bağlayıcı okuma: fit-yalnız.** fit+skor ayrı satır olarak raporlanır.
- H04 kartının Bütçe satırı R6'yı "kart kararını değiştirmez" diye ön-kaydetmişti. R6 bu yüzden TUT kararını değiştirmez; **iddia metnini** belirler:
  - **Teyit:** R̂_fit ≥ 10 **ve** tabakalı bootstrap %90 GA alt sınırı ≥ 10 → "≥ 10× (fit, temiz ölçüm)".
  - **Kısmi:** R̂_fit ≥ 10, ama GA alt sınırı < 10 → "≈ R̂× (fit, temiz; GA [..])". "≥ 10×" yazılmaz.
  - **Teyit edilmedi:** R̂_fit < 10 → "≈ R̂× (fit, temiz)". "K3'ün ≥ 10× iddiası temiz ölçümde teyit edilmedi" cümlesi makaleye girer.
  - fit+skor için aynı üç kategori ayrı satırda raporlanır (yük altında 9.61×).

### R6-1 Dosya kümesi: maliyete göre tabakalı 30 dosya (121'in tamamı değil)
- **Neden 121 değil:** temiz tek-süreç maliyeti, yük altındaki 347.7 s/dosyadan (14 detektör, fit+skor) B-M1 şişme katsayılarıyla (çıkan üyeler 2.31×, tutulanlar 1.85×) ≈ 150–180 s/dosya/tekrar. 121 × 3 × ~165 s ≈ **15–18 sa** tek süreç eder. Bu, kalan duvar bütçesinin (~23 sa) çoğunu tek ölçüme verir ve bir gecede bitmez. 30 dosya ≈ 4–5 sa.
- **Tabakalama değişkeni:** dosya başına yük altındaki ENS-z fit+skor maliyeti (havuz_nb `hucreler.csv`, 5-seed ortalaması). **Doğruluk ya da etiket bilgisi kullanılmaz.**
- **Tabakalar:** 121 dosya bu maliyete göre sıralanır ve 5 eşit-frekanslı tabakaya (kantil) bölünür (24–25 dosya). Her tabakadan **6 dosya** seçilir → 30 dosya. Orantılı ayırma: örneklem ortalaması kitle ortalamasına yakın, kestirici öz-ağırlıklı.
- **Seçim:** tabaka içindeki dosya adları alfabetik sıralanır, `numpy.random.default_rng(20261028)` ile 6'şar dosya çekilir.
  - **Kabul koşulu:** toplamda ≥ 3 CV ve ≥ 3 NLP dosyası.
  - Sağlanmazsa rng tohumu 20261029, 20261030, … ile koşul sağlanana dek yeniden çekilir. Kullanılan tohum kaydedilir.
- **Köprü dosyası:** `census`. KURULUM §8'de tek-süreç duman zamanlaması var (all-14 fit 295.6 s, COF 229 s). Çekilişte yoksa 31. dosya olarak eklenir; **kestiriciye girmez**, yalnız doğrulama içindir (R6-6, P3).
- Seçilen 30 dosyanın listesi koşumdan önce `sonuclar/r6_zamanlama/dosya_kumesi.json` dosyasına yazılır (tohum, tabaka sınırları, dosya → tabaka).

### R6-2 Ölçüm düzeni
- **Ne zaman: bu gece.** Koordinatör bildirdi: MetaEns 5 seed ve H00-MetaOD bitti, makine şu an boş.
- **Başlama koşulu** (başlangıçta denetlenir ve kaydedilir):
  - (i) Hiçbir kuyruk koşmuyor: tur-3 (H07), K5 ablasyonları, H00-MetaOD'un varsa kalan seed'leri, havuz kuyrukları.
  - (ii) `env/.venv` python'u yalnız R6 süreci. Bu, ölçüm boyunca 10 dakikada bir `Get-Process` anlık görüntüsüyle denetlenir.
  - (iii) MetaEns ve MetaOD `secimler.csv`'leri 5 seed için mevcut. Seçimli kolların maliyeti bunlardan hesaplanır.
- R6 koşarken **başka kuyruk başlatılmaz.** Tur-3 ve ablasyonlar R6'dan önce bitirilir ya da sonraya bırakılır (§Sıra).
- **Tek süreç, tek iş parçacığı:**
  - `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `NUMEXPR_NUM_THREADS` = 1 ve `torch.set_num_threads(1)`. Havuz koşumlarıyla aynı yapılandırma; karşılaştırılabilirlik için.
  - DeepSVDD ve DAGMM CPU'da (havuzla aynı).
- **Kod ve yapılandırma:** havuz_nb ile aynı köprü (`rakip_kos`), aynı hiperparametreler, **seed 1 bölmesi**, detektör `random_state` = 1.
- **Ölçülen:** her (detektör, dosya, tekrar) için:
  - `fit` duvar süresi (`time.perf_counter`) ve CPU süresi (`time.process_time`)
  - `decision_function`(test) duvar ve CPU süresi
  - Veri okuma, z-standardizasyonu ve metrik hesabı **ölçüme girmez**.
- **Isınma:** ölçümden önce her detektör, kümede olmayan küçük bir dosyada (`dosya_kumesi.json`'da önceden adı yazılı) bir kez fit+skor edilir; sonuç atılır. Import, numba derlemesi ve torch başlatma maliyeti bu koşuda kalır.
- **Tekrar:** her (detektör, dosya) için **3 ölçülü tekrar**. Sıra, (detektör, dosya, tekrar) üçlülerinin sabit rng (20261028) ile karıştırılmış permütasyonudur. Bu, termal ve zamana bağlı sürüklenmenin bir detektöre yığılmasını önler.
- **Birincil istatistik:** 3 tekrarın **medyanı** (duvar). CPU süresi ve min/maks ayrıca kaydedilir.
- **Ek ölçümler** (kol maliyetleri için):
  - MetaOD meta-öznitelik çıkarımı (`generate_meta_features`, X_train), dosya başına 3 tekrar.
  - ELECT ve MetaEns'in test-zamanı adımları (meta-öznitelik/landmarker ve seçim adımı; eğitim yok). Rakip kodundaki çıkarım yolu, köprü üzerinden 3 tekrar. Ayrılamayan adım varsa "alt sınır" diye işaretlenir.
- **Sistem:** güç planı ve fan durumu **değiştirilmez**, yalnız kaydedilir (kullanıcı sistemi; termal bekçi çalışmaya devam eder). Ölçüm süresince OneDrive eşitlemesinin duraklatılması **kullanıcıya önerilir** (workspace OneDrive altında). Şef kendi başına değiştirmez. Gece koşumunda kullanıcı yanıt vermezse eşitleme açık kalır, bu durum `kapilar.json`'a yazılır ve P2/P4 kirliliği yakalar.

### R6-3 Kol maliyeti hesabı
- Dosya başına temiz detektör maliyeti c_d(f): fit medyanı; fit+skor için fit medyanı + skor medyanı.
- **Sabit üyeli kollar** (SabitIF, ENS-z, H04/H07, z_hızlı4, doz ve leave-one-in kolları): c_A(f) = Σ_{d ∈ A} c_d(f). Maskeli hücre politikası tur-2 ile aynı: skoru olmayan üye o dosyada sayılmaz.
- **Dosya başına seçimli kollar** (R1-skor, R1-sira, H01, H05, H06, MetaOD, ELECT, MetaEns):
  - Seed başına `secimler.csv`'deki seçim ya da kapı kararı, seed-1 temiz zamanlamasıyla maliyetlendirilir. 5 seed'in ortalaması alınır.
  - MetaOD = seçilen detektör + meta-öznitelik.
  - ELECT = 14 detektörün tamamı (IPM bütün aday skorlarını ister) + kendi adımı.
  - MetaEns = kendi test-zamanı yolu (rakip-kurucu kod yolundan belgeler: tüm adaylar mı, seçilenler mi) + meta-öznitelik.
  - H01 = hızlı-4 + (kapı kararına göre CBLOF ya da ENS-z'nin kalan üyeleri).
- **Varsayım:** zamanlama seed'e bağlı değildir (aynı n_train, d). Bu varsayım R6-6 P5 ile denetlenir.
- **Birincil kestirici (doğrudan, tabakalı):** Ȳ_A = Σ_h W_h · ȳ_{A,h}, W_h = N_h / 121. Oran R̂ = Ȳ_ENS-z / Ȳ_H04. GA: tabaka içinde dosya yeniden örneklemeli bootstrap, 10 000; %90 ve %95.
- **İkincil kestirici (model destekli kalibrasyon):** her detektör için k_d = Σ_{f∈S} temiz_d(f) / Σ_{f∈S} yüklü_d(f). Bu katsayı 121 dosyanın tamamının yük altındaki havuz zamanlamalarına uygulanır, kol maliyetleri ve oran yeniden hesaplanır. Böylece temiz ölçüme göre detektör başına şişme katsayıları da elde edilir; B-M1'in tek-dosya (census) kanıtının yerini alır.
- **Uyum denetimi:** \|R̂_doğrudan − R̂_kalibre\| / R̂_doğrudan > %10 ise iki kestirici birlikte raporlanır ve işaretlenir. **Karar birincil kestiriciyle verilir** (önceden sabit).

### R6-4 Aşamalar (M8)
1. **Duman:** ısınma, ardından 2 küçük dosya × 14 detektör × 1 tekrar. Toplam süre projeksiyonu çıkarılır.
2. **Ön-uçuş:** 1. ve 5. tabakadan birer dosya × 14 × 3 tekrar. Tekrar CV'si ve bit-eşitlik (P1) denetlenir.
3. **Tam:** 30 (+ köprü) dosya × 14 × 3.

**Bütçe-DUR:** duman ya da ön-uçuş projeksiyonu > **7 sa** ise koşum durur ve **kullanıcıya sorulur**. Seçenekler: dosya sayısını düşürmek ya da COF'u 2 tekrara indirmek. Bunlar kullanıcı onayı olmadan uygulanmaz. Gece koşumunda yanıt yoksa koşum bekler; kendiliğinden küçültülmez.

### R6-5 Beklenen süre
- Temiz all-14 fit+skor ≈ 150–180 s/dosya/tekrar.
- Ana ölçüm: 30 dosya × 3 tekrar ≈ 3.8–4.5 sa.
- Ekler:
  - ısınma + duman + ön-uçuş ≈ 0.3 sa
  - MetaOD meta-öznitelik ≈ 0.3–0.5 sa (dosya başına 1–130 s; KURULUM §8)
  - ELECT ve MetaEns test-zamanı adımları ≤ 0.5 sa (ölçülmemiş; kötümser)
  - köprü census ≈ 0.25 sa
  - P5 seed denetimi ≈ 0.1 sa
- **Toplam ≈ 4.5–6 sa duvar**, tek çekirdek.
- Tur-3 ve ablasyonlar önce koşulursa (≈ 1–1.5 sa; §Sıra) R6 bu gece başlar ve gece içinde, sabaha karşı biter.

### R6-6 Geçerlilik kapıları (her biri kayıt altında)

| # | kapı | eşik | ihlal |
|---|---|---|---|
| P1 | R6 skorları havuz_nb seed-1 skorlarıyla aynı mı (aynı yapılandırmanın zamanlandığının kanıtı) | deterministik detektörler bit-eşit (maks \|Δ\| < 1e-9). DeepSVDD/DAGMM için dosya AUCROC \|Δ\| < 0.5 puan | DUR, teşhis |
| P2 | Tekrarlar arası oynaklık | (detektör, dosya) hücrelerinin medyan CV'si < %10. CV > %25 olan hücre oranı < %10 | işaretle. Kirli hücreler sonda yeniden ölçülür |
| P3 | census köprüsü | KURULUM §8 tek-süreç değerleriyle detektör başına ±%25 (COF 229 s, all-14 fit 295.6 s) | işaretle ve raporla |
| P4 | Paylaşımsızlık | başka `env/.venv` python süreci yok. Tekrar başına duvar/CPU oranı ≤ 1.10 | o tekrar geçersiz, sonda yeniden ölçülür |
| P5 | Seed değişmezliği | 1. ve 2. tabakadan 3 dosya × 14 detektör × seed 2 × 1 tekrar; seed-1 medyanına göre medyan \|Δ\| < %15 | işaretle. Aşılırsa seçimli kolların seed başına maliyeti "yaklaşık" diye etiketlenir |
| P6 | Termal | `env/termal/termal_olaylar.log`'da KRİTİK (askıya alma) olayıyla örtüşen tekrar | geçersiz, yeniden ölçülür. UYARI kademesi kaydedilir |

### R6-7 Çıktılar
`sonuclar/r6_zamanlama/`:
- `dosya_kumesi.json`
- `detektor_dosya_sure.csv` (dosya, tabaka, detektör, tekrar, fit_duvar, fit_cpu, skor_duvar, skor_cpu, sıra_no, zaman damgası)
- `kol_maliyet.csv` (kol, fit, fit+skor, doğrudan ve kalibre kestirici, GA)
- `sisme_katsayilari.csv` (k_d)
- `kapilar.json`
- `ozet.json`

Tahlilci bunlarla Pareto tablosunun (tahlil-tur2 §4) "temiz" sütununu ve H04 K3 teyit kategorisini yazar. Süre ve donanım damgası R6 kuralı gereği her satırdadır.

### R6-8 ADBench satırı
**Gerekmez.** Maliyet iddiası ana protokolde (havuz_nb) kurulur; detektör maliyeti n_train ve d ile belirlenir. ADBench havuzunun yük altındaki oranı (11.36×) aynı hücreleri paylaştığı için bağımsız kanıt değildi (B-M1). Gerekirse kalibrasyon katsayıları (k_d) ADBench havuz zamanlamalarına betimsel olarak uygulanabilir. Bu yeni ölçüm değildir.

---

## §Sıra (bu gece; makine boş)
1. **Tur-3 (H07) kuyruğu** (`tur3-nb`, `tur3-adbench`; ≈ 20 koşum + referanslar, dakikalar). Paralel koşabilir.
2. **K5 ablasyonları (a)–(e)**, nb + ADBench. ≈ 1–2 CPU-sa, paralel duvar < 1 sa. Zamanlama ölçmediği için paralellik serbest.
3. **Bunlar bitince, kuyruk ve süreç denetimiyle (R6-2 başlama koşulu) R6 tek başına.** ≈ 4.5–6 sa.
4. Tahlil (H07 kararı, ablasyon tablosu, Pareto "temiz" sütunu, K3 teyidi) R6'dan sonra tek seferde yazılır. H07 kararı R6'yı beklemeden de verilebilir; maliyeti H04 ile aynıdır.

**Neden önce 1–2.** Ucuzlar ve bitince makineyi tamamen boşaltırlar; R6 böylece gece boyunca kesintisiz koşar. Ters sıra (R6 önce) H07 kararını sabaha erteler ve R6 sırasında yanlışlıkla başka bir kuyruğun başlatılması riskini taşır.

**H00-MetaOD-LOOd:** koordinatör seed 1–3'ü bitmiş bildirdi. Seed 4–5 planlıysa R6 ile aynı anda değil, R6'dan önce ya da sonra koşulur.


---

## Uygulama notu — deney-yurutucu (2026-10-28, koşumdan ÖNCE; yukarıdaki bölümler değişmedi)
- **Kod:**
  - `varyantlar/k5/k5_ablasyon.py`: `--ablasyon plasebo` ve `--ablasyon kol`.
  - `varyantlar/k5/r6_zamanlama.py`: `--kume-yaz`, `--asama duman|onucus|tam`.
  - README: `varyantlar/k5/README.md`.
- **(a) Plasebo:**
  - Seed başına tek koşumda 1001 alt kümenin **tamamı** hesaplanıyor (dosya başına Z @ W; hızlı tam AP/AUC, sklearn ile |fark| ≤ 3e-14).
  - Duman süresi alt küme × seed başına 0.024–0.026 s. Plandaki 3 s eşiğinin çok altında, bu yüzden 200'lük geri düşüş **kullanılmadı**.
  - H04 alt kümesi bu yolda H04'ün kendi yoluyla aynı (`plasebo_h04_maks_fark` < 1e-6, kapıda).
  - Çıktı: `plasebo.csv` (alt küme × 57-birim AUCPR/AUCROC × maliyet).
  - q (5-seed tanımı) ve NI geçme oranı tahlilde hesaplanır.
  - **Uyarı:** tek seed'de 1000 alt kümenin maksimumu ENS-z'yi AUCPR'de geçebiliyor (seed 1, scratch: +1.80). Bu seçim etkisidir. Planın "herhangi bir kol > +1.5" kuralı plasebo için **alt küme başına 5-seed ortalamasıyla** tahlilde uygulanır; ilgili alanlar `plasebo_maks_*` adıyla kapı dışı.
- **(b) Eşikler:** iç içe 14 noktalık eğri, maliyet sırası HBOS → COF. Eşik kolları eğrinin noktalarıdır, ayrı (çift) koşum yapılmadı:

  | eşik | nokta | üye sayısı |
  |---|---|---|
  | 50 s | ic13 | 13 |
  | 20 s | ic11 | 11 |
  | 10 s | ic10 (= H04) | 10 |
  | 5 s | ic08 | 8 |
  | 2 s | ic07 | 7 |

  - ic10 ve ic14, tur-2 H04 ve ENS-z ile bit-eşitlik assert'li (duman seed 1: geçti).
- **(c)** `K5c-zhizli4`.
- **(d)** `K5d-ensz13` ve `K5d-h04k13` (H04, bit-eşit). Bütün kol koşumları `--kahin-haric DeepSVDD` ile kâhin13 sütunlarını (`*_k13`) da yazıyor.
- **(e)** `K5e-H04p-{DeepSVDD,OCSVM,DAGMM,COF}`.
- **Kuyruklar:** `k5-ablasyon-nb` ve `k5-ablasyon-adbench`, her biri 136 satır (a1 6 · a2 20 · a3 110).
  - Kapıda: P-kapısı ve bağlayıcı İNCELE. Kol koşumlarında İNCELE seed başına uygulanıyor; bu, ortalamadan daha katı.
  - Yorum kuralları tahlilde.
- **R6:**
  - Dosya kümesi koşumdan önce yazıldı (`sonuclar/r6_zamanlama/dosya_kumesi.json`; tohum 20261028, ilk çekilişte ≥ 3 CV ve ≥ 3 NLP sağlandı). Köprü `9_census` kümede değil, 31. dosya olarak ekleniyor. Isınma dosyası `42_WBC`.
  - Kuyruk `k5-r6-zamanlama`: 3 satır (duman / ön-uçuş / tam). Kapı: `val_projeksiyon_sa` ≤ 7, P1 ihlali 0, başlangıçta başka venv python yok.
  - Foreground duman (scratch, makine boş): projeksiyon **4.98 sa**, P1 0 ihlal. Bu kaba bir kestirim: k_d yalnız iki küçük dosyadan.
  - ELECT/MetaEns test-zamanı ölçümü: ELECT 90 eğitim dosyasıyla, MetaEns ise **40 küçük eğitim dosyasıyla** fit ediliyor. MetaEns seçim adımı bu yüzden **yaklaşık** etiketli.
- **v2 (2026-10-28 ~19:50; arıza kaydı günlükte):**
  - (i) Plasebo artık her alt kümeyi H04/kol koşumlarıyla aynı aritmetikle (`ens_skor`) birleştiriyor. v1'in Z@W yolu ≤ 1 ulp farklıydı; ADBench bootstrap kopyalarında WPBC'de AP 0.0034 değişti ve `plasebo_h04_maks_fark` kapısı durdu.
  - (ii) Beklentideki seed başına `delta_ensz_*` / `delta_if_*` kuralları KALDIRILDI. Planın §0 tanımı ("ablasyon kolu ENS-z'ye göre > +1.5 / +1.0; SabitIF'e göre > +5 / +3") kol düzeyinde ortalamadır ve tahlilde 5-seed ortalamasıyla uygulanır. Şef kararı: ön-kayda hizalama, gevşetme değil.
  - Kuyruklar `k5-ablasyon-nb-v2`, `k5-ablasyon-adbench-v2`.
