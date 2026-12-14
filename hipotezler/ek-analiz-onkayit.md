# Ek ön-kayıtlı analizler: ön-kayıt (E1–E6)

*Ön-kayıt: 2026-10-29, saat dosya mtime'ı esas. deney-yurutucu. Kullanıcı onayı 2026-10-29 ("ek ön-kayıtlı analizler", konudan-makale disiplini).*
*Bu belge **E1–E6'nın hiçbir koşumundan ve hiçbir yeni analiz çıktısından ÖNCE** yazıldı. Üst bölümler sonradan değiştirilmez. Düzeltme gerekirse `ek-analiz-onkayit-b.md` açılır. Uygulama notu en altta, ayrı başlıkla eklenir (K5-ablasyon-plani.md düzeni).*

**Girdi:** `rakip/{KURULUM,YAMALAR}.md`; `scripts/secici_kos.py`; `varyantlar/*/README.md`; `sonuclar/{karar,tahlil-h00,incele-tur1-nb-asama2}.md`; `notlar/literatur-cipa.md`; `rakip/MetaEns @185beda` (README, `run_metaens.py`, `utils/evaluation.py`, `algorithms/{elect,metaens_selector}.py`); MetaEns makalesi (arXiv:2605.16567 HTML, Tablo 1 ve §A.12; okuma 2026-10-29).

---

## §0 Ortak kurallar
- **Test kilidi.** `data/harici` ve `-test` varyantları için **yeni koşum yok**. Test verisine yalnız E6'da dokunulur. E6 mevcut sonuç tablolarından betimseldir ve her çıktı "test açıldıktan sonra, ek analiz olarak (betimsel)" etiketini taşır. Karar kuralına girmez, K5 kararını değiştirmez.
- **Rakip kodu değişmez.** `rakip/*` altında hiçbir dosya yazılmaz. MetaEns verisi `data/metaens_benchmark/` altına açılır. Önbellek ve sonuç yolları köprüde WS içine yönlendirilir (Y6/Y8 tipi çalışma-zamanı yaması). Yeni köprü uyarlamaları `varyantlar/ek_analiz/README.md`'de diff'iyle belgelenir.
- **Kod yerleri.** Koşum kodu `varyantlar/ek_analiz/`, analiz kodu `scripts/analiz/ek_analiz_*.py`. Uzun koşumlar `kuyruk/ek-analiz-*.jsonl` ve `*.beklenti.json` (aşama 1/2/3). Kısa olanlar (≤ 5 dk) foreground'da `kosum.py` ile damgalı koşulur.
- **İstatistik.** Tohum düzeyinde ort ± sd, n. Birim/set düzeyinde 10 000 bootstrap GA95. Bu ek deneylerin hiçbiri yeni "kazanan" ilan etmez. Hepsi açıklayıcı, tanısal ya da duyarlılık ölçümüdür.
- **Durdurma.** Bir mekanik (P) kural düşerse sonuç yorumlanmaz; önce hata ayrımı yapılır: (a) kod/köprü, (b) beklenti, (c) gerçek bulgu. Bilimsel (E) beklenti düşerse sonuç **yine raporlanır** ("ön-kayıtlı yön tutmadı" dili). Eşik sonradan gevşetilmez.

---

## E1 (B6): MetaEns'in kendi düzeninde yeniden üretimi ve havuz/protokol ayrıştırması

**Veri durumu (ön-kayıt anında).**
- Depo verisi README'deki Google Drive bağlantısından indirildi: `metaens_benchmark.zip`, 676 MB, sha256 `cd58a492e2a84ab3380c8b8463482c0cdd259a3dec50726784092afa3e562031`.
- `data/metaens_benchmark/` altına açıldı. İçerik: `data/` (39 set × X/y CSV), `intermediate_files/` (`scores/` 39 skor matrisi + ek dosyalar, `datasets.txt` 39, `models.txt` 297, `AP_full.xlsx`, `imp_wild.npy`, `X_wild.npy`, `y_wild.npy`).
- 39 setin 21'i ODDS (küçük harf adlar), 18'i DAMI. Havuz 8 aile, 297 yapılandırma: ABOD 7, COF 7, HBOS 40, IForest 81, kNN 36, LODA 54, LOF 36, OCSVM 36.
- **Uydurma yok:** hiçbir skor matrisi bizim tarafımızdan üretilmez. Yalnız IForest taban çizgisi (aşağıda) ham X'ten yeniden uydurulur, çünkü makale onu havuz dışı ayrı bir koşum olarak raporluyor.

**Makaleden okunan tanımlar (Tablo 1 ve §A.12).**
- IForest satırı "Naïve & Random Ensembles" grubunda: PyOD varsayılanı, ensemble boyu 200 (benchmark AP'sine göre seçilmiş en iyi sabit boy). 10 tohum, sd 0.0016 → tohumla yeniden uydurulmuş.
- Mega Ensemble: 297 detektörün ortalaması, sd 0 (belirlenimli).
- Global Best: eğitim setlerinde ortalaması en yüksek tek model (LODO-SBD).
- Tohumlar {0, 1, 2, 3, 4, 5, 6, 42, 100, 1000}. PyOD 1.0, sklearn 1.2.
- Tablo 1 (AP / ROC-AUC): IForest 0.3858 / 0.7699 · Global Best 0.3787 / 0.7583 · Mega Ensemble 0.3970 / 0.7737 · ELECT Top-1 0.4069 / 0.7734 · MetaEns 0.4308 / 0.7867.
- README ile makale arasında tutarsızlık var (README: ELECT 0.413, IForest 0.398). Kapı **makale Tablo 1**'e karşı kurulur.

**Ön gözlem (kod okuma, ön-kayıttan önce; sonuç değil).** Yayımlanmış LODO hattında iki nokta var:
1. `MetaEnsSelector._compute_candidate_ranking`, ortak-aktarım sıralamasını **39 setin tamamıyla** (test seti ve etiketleri dahil) ve bütün setlerle eğitilmiş bir ELECT'le bir kez hesaplar. Katlamada yalnız `target_dataset == test` satırları atılır. Diğer hedeflerin aktarım oranlarında test setinin etiketleri yer alır.
2. ELECT'in LODO-kıyas modu (`_select_lodo`, `offline_training`) eğitimden yalnız test setinin kendisini çıkarır. `historical_df`'i kullanmaz.

Bu ikisi "protokol" bileşenine dahildir. (1) ayrıca E1-b2'de ölçülür (koşul aşağıda).

**Tasarım: 2 × 2 (+ etiketsiz tabanlar).** Tohumlar **{0, 1, 2}**: makalenin tohum kümesinin ilk üçü, M5 alt sınırı.

| kod | havuz | dış bölme | ne |
|---|---|---|---|
| **A** = (a) | P297 | yayımlanmış LODO (`run_metaens.py` / `evaluate_selector`, aynen) | yeniden üretim kapısı |
| **B** = (b) | P297 | aile-farkında LODO | yalnız bölme değişir |
| **C** = (c) | D8 | yayımlanmış LODO | yalnız havuz değişir |
| **D** | D8 | aile-farkında LODO | ikisi birden |

Etiketsiz tabanlar (d) bölmeden bağımsızdır (eğitim yok), havuz başına bir kez hesaplanır:
- **IF200:** PyOD `IForest(n_estimators=200)`, ham X'e transdüktif uydurma, tohum = random_state. Makalenin satırı.
- **IFdef:** PyOD `IForest()` varsayılanı. Bizim SabitIF'imizin karşılığı.
- **Mega:** min-max ortalaması (havuzun tamamı).
- **ENS-z:** z-skor ortalaması (havuzun tamamı). Bizim ENS-z tanımı: sütun başına (x − ort)/sd, sd = 0 → 1, eşit ortalama.
- Ayrıca her havuz × bölme için **Global Best** (eğitimde AP ortalaması en yüksek tek yapılandırma) ve **ELECT Top-1** (MetaEns koşumunun birincil seçimi, aynı koşumdan).

**Havuz D8 (önceden sabit):** depo ızgarasında PyOD varsayılanına en yakın yapılandırma, aile başına bir tane.
- `('ABOD', 5)` · `('COF', 20)` · `('HBOS', (10, 0.1))` · `('IForest', (100, 0.9))` · `('kNN', ('largest', 5))` · `('LODA', (10, 100))` · `('LOF', ('minkowski', 20))` · `('OCSVM', ('rbf', 0.5))`.
- IForest'in varsayılanı `max_features=1.0` ızgarada yok; en yakın 0.9 alındı. Izgaranın anlamı `rakip/MetaOD/metaod/models/base_detectors.py`'den: `IForest(n_estimators, max_features)`.
- D8 yalnız C ve D'de kullanılır. Gerekçe: (iii) seçeneği ("8 ailenin varsayılan yapılandırmalarına indirgenmiş havuz"). Bizim 14'lümüzle ortak 7 aile + ABOD.
- **Uygulama:** D8 için `data/metaens_benchmark/intermediate_files_D8/` kurulur. İçinde 8 sütunlu skor CSV'leri, `models.txt` (8), `datasets.txt` (39), `AP_full.xlsx` (8 sütun alt kümesi) bulunur. ELECT'in `imp_wild/X_wild/y_wild` dosyaları **konmaz**; ELECT bunları kendi kodunun "rebuild from score CSVs" yoluyla 8 sütundan yeniden kurar. Böylece havuz, depo kodu açısından "baştan 8 detektör" olur. Meta-öznitelik önbelleği ve ortak sıralaması da 8'lik havuzdan yeniden kurulur.

**Aile haritası (39 set; ön-kayıtlı, ad ve kaynak bilgisinden; `aileler.csv` kurallarıyla tutarlı):**

| aile | üyeler |
|---|---|
| thyroid_uci | annthyroid, Annthyroid, thyroid |
| arrhythmia | arrhythmia, Arrhythmia |
| glass | glass, Glass |
| pima | pima, Pima |
| wisconsin_breast | breastw, wbc, WBC, WDBC, WPBC |
| pendigits | pendigits, PenDigits |
| statlog_landsat | satellite, satimage-2 |
| tekil (21) | Cardiotocography, HeartDisease, InternetAds, PageBlocks, SpamBase, Stamps, Wilt, ALOI, Shuttle, Waveform, ionosphere, letter, lympho, mammography, mnist, musk, optdigits, speech, vertebral, vowels, wine |

- Sonuç: 7 çok-üyeli aile (18 set), toplam 28 dış katlama.
- **Denetim:** aynı exact satır-hash ve `scripts/veri/afin_cakisma.py` (afin, d ≤ 100) denetimi 39 setin ham X'i üzerinde koşulur.
- Kural (önceden): denetim yalnız birleştirme **ekleyebilir**. Koşul: exact kesişim ≥ %50 (küçük set tarafında) ya da afin `gecerli` ve eşleşme oranı ≥ 0.5. Ad tabanlı birleştirmeler (WDBC/WPBC gibi "ihtiyatlı" olanlar dahil) kaldırılmaz.
- Eklenen birleştirme olursa harita koşumdan önce `data/metaens_aileler.csv`'ye yazılır ve uygulama notunda beyan edilir.

**Aile-farkında bölmenin uygulanışı (köprü, rakip kodu değişmez).** Değerlendirme döngüsü `utils.evaluation.evaluate_selector`'ın kendisidir.
- `historical_df`'ten hedefin bütün aile üyeleri çıkarılır. Bunu ince bir seçici alt sınıfı yapar: `fit`'te hedefi "tüm setler − historical" farkından bulur ve aileyi düşer.
- ELECT LODO modunda eğitim indeksinden ve LightGBM eğitim satırlarından aile üyeleri çıkarılır (`_select_lodo` / `offline_training` alt sınıf kopyası; tek değişiklik dışlama kümesi).
- MetaEns ortak sıralamasında hedef ailesinin bütün `target_dataset` satırları atılır.
- Bunların dışında hiçbir hiperparametre, tohum ya da metrik değişmez.

**E1-b2 (koşullu): sızıntısız ortak sıralaması.** P297 × aile düzeninde ortak sıralaması her katlamada yalnız eğitim setleriyle yeniden hesaplanır. Böylece öbür hedeflerin aktarım oranlarından test etiketleri çıkar.
- Koşul: aşama-1 dumanında tek bir sıralama hesabı ≤ 3 dk sürerse kuyruğa girer (28 katlama × 3 tohum). Sürmezse "ölçülmedi, protokol farkı olarak beyan" yazılır.

### E1 mekanik (P) kuralları
- **P1:** 39/39 set değerlendirildi (`fold_skip` yok), her koşumda `n_set = 39`.
- **P2:** A'nın Mega Ensemble değeri, depo `evaluate_selector`'ın kendi AP yoluyla (min-max, 4 ondalık yuvarlama) hesaplanır. Bağımsız numpy hesabıyla |Δ| < 1e-4 olmalı.
- **P3:** A'nın tek katlamalı dumanı, aynı katlamanın aynı tohumla ikinci koşumuyla bit-eşit (seçim listesi ve AP).
- **P4:** B ve D'de her hedef için eğitimde aile üyesi kalmadığı assert edilir (`historical`, ELECT eğitim indeksi, ortak sıralaması satırları). Tekil ailede B ≡ A olmalı (aynı seçim). Bu, bölme dışında hiçbir şeyin değişmediğinin plasebo denetimidir.
- **P5:** D8 skor CSV'leri P297 CSV'lerinin ilgili 8 sütunuyla bit-eşit. C'nin Mega/ENS-z değerleri bu 8 sütundan.

### E1 yeniden üretim kapısı (A; makale Tablo 1'e karşı; 3 tohum ortalaması)

| ölçü | makale | YEŞİL | SARI | KIRMIZI | gerekçe |
|---|---|---|---|---|---|
| Mega Ensemble AP | 0.3970 | \|Δ\| ≤ 0.002 | ≤ 0.005 | > 0.005 | belirlenimli; yalnız yuvarlama ve kütüphane farkı |
| Mega Ensemble ROC | 0.7737 | ≤ 0.002 | ≤ 0.005 | > 0.005 | aynı |
| MetaEns AP | 0.4308 | ≤ 0.010 | ≤ 0.020 | > 0.020 | makale sd 0.0064 (10 tohum). 3 tohumda SE ≈ 0.004, ≈ 2.5 SE. README "kütüphane/donanım farkı olabilir" diyor. 0.020 < MetaEns − IForest kazancı (0.045) |
| ELECT Top-1 AP | 0.4069 | ≤ 0.010 | ≤ 0.020 | > 0.020 | sd 0.0063. `run_metaens.py`'de ELECT `random_state=42` sabit, tohumdan bağımsız |
| IF200 AP | 0.3858 | ≤ 0.010 | ≤ 0.020 | > 0.020 | sd 0.0016. PyOD 1.0 → 3.6.7 ve sklearn 1.2 → 1.9 farkı için pay |
| MetaEns ROC, ELECT ROC, IF200 ROC, Global Best | Tablo 1 | yalnız raporlanır | | | ikincil |

- **Kapı kararı.** YEŞİL: Mega ve MetaEns AP'nin ikisi de YEŞİL. KIRMIZI: herhangi biri KIRMIZI. Arası SARI.
- KIRMIZI'da B–D **yorumlanmaz**. Önce hata ayrımı yapılır (veri yolu, Windows seri havuz, sürüm). Sonra kullanıcıya gidilir.
- SARI'da ayrıştırma raporlanır ama "yeniden üretim kısmi" etiketiyle.

### E1 bilimsel beklentiler (yön; ön-kayıtlı)
Tanım: G(h, b) = MetaEns_AP(h, b) − IF200_AP. İkincil tanım: G_z(h, b) = MetaEns − ENS-z(h).

- **E1-E1 (yeniden üretim):** G(P297, A) ∈ [+0.025, +0.065]. Makale +0.045 ± 0.02.
- **E1-E2 (protokol):** G(P297, B) < G(P297, A). Aile-farkında bölme kazancı düşürür. Büyüklük tahmini: 0.005–0.030 AP.
  - Gerekçe: 39 setin 18'i ODDS/DAMI ikizi ya da kardeşi. ELECT'in Kendall benzerliğiyle "en benzer 5 set" araması ikizi bulur. Bizim ADBench H00'ümüzde ELECT şişmesi çok-dosyalı ailelerde birim başına +0.99 puandı (0.0099 AP).
  - **Tek dosyalı katlamalarda** A ile B'nin seçimleri aynı olmalıdır (P4).
- **E1-E3 (havuz):** G(D8, A) < G(P297, A). Kazancın en az yarısı kaybolur: G(D8, A) ≤ 0.5 · G(P297, A).
  - Gerekçe: makale Tablo A.14 "çeşitlilik ana sürücü" diyor ve HP varyantları ELECT'in IPM sinyalini zenginleştiriyor. Bu bizim Tartışma'daki "havuz bileşimi" hipotezimiz. Sınanmamış, yön tahmini.
- **E1-E4 (etiketsiz):** \|ENS-z(P297) − Mega(P297)\| ≤ 0.015. G_z(D8, D) ≤ +0.005, yani D düzeninde MetaEns, D8 ENS-z'yi anlamlı biçimde geçmez. Bizim harici test bulgumuzun (MetaEns − ENS-z ≈ 0) karşılığı.
- **E1-E5:** IFdef ≤ IF200 + 0.005. Varsayılan 100 ağaç, 200 ağaçtan iyi değil.

### E1 yorum kuralları (önceden)
Ayrıştırma payları G(P297, A) paydasıyla yazılır:
- Protokol payı π_b = [G(P297, A) − G(P297, B)] / G(P297, A).
- Havuz payı π_h = [G(P297, A) − G(D8, A)] / G(P297, A).
- Birleşik pay π_bh = [G(P297, A) − G(D8, D)] / G(P297, A).
- Etkileşim = π_bh − π_b − π_h.

Okuma kuralları:
- **G(P297, A) < 0.010:** kazanç yeniden üretilemedi. Paylar hesaplanmaz. "Kendi düzeninde de IForest'e anlamlı üstünlük gözlenmedi" yazılır ve kapı kararı (SARI/KIRMIZI) belirleyicidir.
- **π_b ≥ 0.5:** "Yayımlanmış kazancın çoğu aile sızıntısına duyarlı."
- **π_h ≥ 0.5:** "Kazancın çoğu HP-zengin havuzdan geliyor. Varsayılan-yapılandırmalı havuzda büyük ölçüde kaybolur."
- **π_bh ≥ 0.8 ve G(D8, D) GA'sı 0'ı içeriyor:** "Bizim koşullarımıza (aile-farkında, varsayılan havuz) yaklaştırıldığında MetaEns'in IForest'e üstünlüğü kendi verisinde de kayboluyor." Bu, makalenin tezini doğrudan ölçen cümledir.
- **İkisi de < 0.5:** "Kalan fark veri/değerlendirme ortamından (ELECT-39 vs ADBench; transdüktif vs %70/30 bölme) gelir. Bu deney onu ayırmaz."

Ek kurallar:
- GA: 39 set üzerinde set-bootstrap (3 tohum ortalamalı fark), 10 000.
- **Kalan farklar beyanı (her durumda):** E1 bizim protokolümüzü birebir taklit etmez. ELECT-39 verisi ADBench değildir. Skorlar transdüktif uydurmadır, bölme yok. D8 bizim 14'lümüzle yalnız 7 aileyi paylaşır.
- Yazım sınırı: hiçbir sonuç "MetaEns'in sonuçları hatalı" diye yazılamaz (`karar.md` YAZILAMAZ #3). Yazılabilecek ifade: "kazanç, yayımlanmış düzenin şu bileşenine duyarlı".

### E1 bütçe-DUR
- Aşama-1 dumanından (P297-A, 2 katlama, tohum 0) tam düzen projeksiyonu çıkarılır.
- Projeksiyon > **40 CPU-sa** (A+B+C+D, 3 tohum) ise kuyruk aşama 2'de durur, kullanıcıya sorulur. Seçenekler: tohum 3 → kalır; önce A, sonra B; D8 önce.
- Kendiliğinden küçültülmez.

---

## E2 (B3): MetaOD seçim değişiminin kaynağı

**Ön gözlem (mevcut loglardan, ön-kayıttan önce; `stdout.log` okuma).**
- (i) Aynı şema içinde iki ayrı süreç bit-eşit iz veriyor: MetaOD iterasyon başına train/valid NDCG, iterasyon sayısı ve seçim. LODO ön-uçuş ↔ tam 6/6 katlama, s1 ve s2. LOOd ön-uçuş ↔ tam 10/10.
- (ii) Şemalar arasında, eğitim kümesi birebir aynı olan katlamada bile iz ayrışıyor. imdb ve yelp, n_train = 120, s1–3: iterasyon-1 **train** NDCG bit-eşit, **valid** NDCG 1e-4 düzeyinde farklı. Sonra iterasyon sayıları ve kısmen seçim değişiyor.
- (iii) Kod: `secici_kos.sec_metaod` her katlamada `np.random.seed(seed)` çağırıyor (satır 330). İç train/valid ayrımı `random.Random(seed)` ile yerel. Önerilen "katlama başına yeniden tohumlama" **zaten yürürlükte**. "Küresel RNG'nin katlamalar boyunca sıralı tüketimi" mekanizması koddan dışlanıyor.
- (iv) LOO koşumları `varyantlar/H00-sizinti/katlama_sarmal.py` üzerinden koşuyor. Bu sarmalayıcı `havuz_ortak`'ı (dolayısıyla numpy'yi) `secici_kos`'un `OMP/MKL/OPENBLAS_NUM_THREADS=1` ayarından **önce** içe aktarıyor. `kosum.py` bu değişkenleri ayarlamıyor. LODO koşumları ise `secici_kos.py`'yi doğrudan çağırıyor.

**Hipotez H-E2.** Seçim değişiminin kaynağı RNG değil, **BLAS iş parçacığı sayısı farkıdır**. LOO yolunda OpenBLAS çok iş parçacıklı başlıyor. PCA/StandardScaler/np.dot'ta ulp düzeyinde farklar oluşuyor. NDCG sıralama tabanlı olduğu için bunlar train izinde görünmüyor. RF bölme eşitliklerini kaydırıyor ve SGD'nin kaotik izinde büyüyor.

**E2-a (tanı, aşama 1–2; foreground ya da kuyruk).** Tek-dosyalı aile katlamaları (imdb; ön-uçuşta ek olarak yelp ve bir Classical tekil katlama), tohum 1–2, MetaOD hedef aucpr:
- (i) `secici_kos.py` doğrudan (LODO, `--katlamalar <aile>`). Mevcut LODO tam koşum iziyle bit-eşit olmalı (yeniden üretim).
- (ii) `katlama_sarmal --sema loo_dosya`, iş parçacığı ortam değişkenleri **dışarıdan 1'e sabit** (yeni sarmal `varyantlar/ek_analiz/tek_is_parcacigi.py`; değişkenleri ayarlar, sonra `runpy` ile hedefi koşar).
- (iii) `katlama_sarmal --sema loo_dosya`, değişkenler ayarsız (eski yol).

Tahminler:
- **E2-T1:** (ii) ≡ (i): iz ve seçim bit-eşit.
- **E2-T2:** (iii), eski LOOd koşumunun aynı katlama iziyle bit-eşit ve (i)'den farklı.
- T1 tutar, T2 tutarsa H-E2 desteklenir.
- T1 tutmazsa H-E2 reddedilir. Kaynak "bulunamadı" yazılır, ek teşhis yapılmaz (bütçe).

**E2-b (ölçüm, aşama 3; kuyruk).** H00-MetaOD-LOOd, hedef aucpr, tohum 1–3, 121 katlama, iş parçacığı 1'e sabit. Dilimli koşulur (8 dilim + birleştirme; mevcut H00 düzeni, aynı önbellek). Ölçülenler:
- (1) Tek-dosyalı ailelerdeki 36 dosyada LODO `MetaOD_pr_nb` (aynı tohum) ile seçim değişimi.
- (2) Düzeltilmiş şişme, ayrı ayrı: 57 birim, 21 çok-dosyalı-aile birimi, 36 tek-dosyalı birim.
- (3) Eski LOOd ile yeni LOOd'nin çok-dosyalı ailelerdeki farkı.

Tahminler:
- **E2-T3:** seçim değişimi **%0.0** (36/36 dosya, 3/3 tohum), tek-dosyalı şişme ≡ 0 (bit).
- **E2-T4:** çok-dosyalı birim şişmesi ≥ 0 (yön). Büyüklük tahmini yok. Eski kestirim +1.71/birim, gürültü düzeltmeli +2.09.

Yorum kuralları:
- **T3 tutarsa:** "%19.4'lük 'gürültü tabanı' MetaOD'un özelliği değil, değerlendirme düzeneğimizin (LOO sarmalayıcısındaki BLAS iş parçacığı farkı) yapıntısıydı." Makaleden "gürültü tabanı" ifadesi kalkar. Şişme yeni değerlerle raporlanır ve kaynağı beyan edilir (sapma tablosu). MetaOD'un ana LODO koşumları (val, 5 tohum) bu yapıntıdan etkilenmez, çünkü hepsi tek iş parçacıklı doğrudan yoldan koştu; E2-a (i) bunu yeniden üretimle sınar.
- **T3 tutmazsa:** kalan değişim oranı raporlanır. "Gürültü tabanı" yine kalkar ve "nedeni belirlenemeyen düzenek belirlenimsizliği" yazılır.
- **B3(b) (test değerleri):** test koşumları yeniden koşulamaz (kilit). `varyantlar/k5/test_secici.py`'nin içe aktarma sırası **kod okumayla** denetlenir. Test MetaOD'u tek iş parçacıklı yoldansa "etkilenmedi", değilse "etkilenmiş olabilir, yeniden koşulamaz" diye beyan edilir.
- **Bütçe:** eski LOOd ≈ 12.5 CPU-sa (3 tohum). Aynı mertebe beklenir. Projeksiyon > 20 CPU-sa ise kullanıcıya sorulur.

---

## E3 (M6): LOF kopya doz–yanıtı, 28 küçük dosyanın tamamı
- **Tasarım:** `scripts/analiz/makale_lof_doz.py` **kod değişikliği olmadan** `--dosyalar <28 dosya>` ile koşulur. Dosyalar: tekrarsız bölmenin ADBench bölmesinden farklı olduğu n < 1000 dosyaların tamamı (KURULUM §10.1). Liste `data/splits`'ten türetilir ve koşumdan önce `sonuclar/ek_analiz/e3_dosyalar.json`'a yazılır.
  - Diğer parametreler: r ∈ {0, 1, 2, 3, 4}, tohum 1–5, tekrar 3, LOF / KNN / IForest, AUCROC birincil.
  - Satır sayısı: 28 × 5 × 3 × 13 = 5 460.
- **ADBench fiilî dozu:** dosya başına ρ_f = ADBench bölmesinde (`adbench_seed<k>.json`) train satırlarının ortalama çokluğu, 5 tohum ortalaması. Bootstrap n → 1000, sonra %70 train. Mevcut bölme dosyalarından hesaplanır (yeni koşum yok).
- **Analiz:** `scripts/analiz/ek_analiz_lof_doz28.py`. Dosya başına:
  - ΔLOF(r = 4) = AUCROC(r = 4) − AUCROC(r = 0);
  - ΔLOF(ρ_f) = eğrinin ρ_f − 1 dozunda doğrusal ara-değeri (r ∈ [0, 4]; ρ_f − 1 > 4 ise r = 4 değeri ve "uç dışı" işareti);
  - betimsel ek: mevcut havuzlardan ADBench-bölmesi − tekrarsız-bölme LOF AUCROC farkı (havuz ve havuz_nb hücreleri).
- **P:** makale_lof_doz'un P1–P5'i aynen (r = 0 havuz_nb ile bit-eşit, satır sayısı, sonluluk, boyut, kollar farklı).

Bilimsel beklentiler (28 dosya × 5 tohum):
- **E3-E1:** LOF ortalama ΔLOF(r = 4) ≤ −5.
- **E3-E2:** dosyaların ≥ %75'inde ΔLOF(r = 4) < 0.
- **E3-E3:** IForest \|ortalama Δ(r = 4)\| < 4.
- **E3-E4:** ortalama ΔLOF(r = 4) < ortalama ΔKNN(r = 4).
- **E3-E5 (betimsel):** Spearman(ρ_f, −ΔLOF_ADBench−nb) > 0.
- Kaynak: 4 dosyalık ön-kayıt (`sonuclar/makale/lof_doz_beklenti.json`) ve sonucu (LOF −24.24, KNN −4.83, IForest −1.25).

Yorum kuralları:
- E3-E1, E3-E2 ve E3-E4 tutarsa: "Artefakt 4 dosyaya özgü değil; 28 küçük dosyanın %X'inde LOF kopya dozuyla düşüyor."
- E3-E2 < %75 ise: "Etki dosyaya bağlı. Ortalama 4 dosyanın seçiminden etkilenmiş" yazılır ve 4 dosyanın seçim ölçütü (bölmesi değişen ilk birimler) metne girer.
- Test anomalisi ≤ 3 olan dosyalar işaretlenir (AUCROC nicemlenmesi; wine platosu).

---

## E4 (B2, M8, M10): birim ağırlıklı SBD ve rastgele seçici (doğrulama, havuz_nb, mevcut matrisler)
- **R1-skor-birim:** R1-skor'un tek farkla aynısı. Eğitim katlamasında detektörün ortalama skoru önce **birim içinde** (eğitimdeki dosyalar), sonra birimler arasında eşit ağırlıkla alınır. Maskeli hücre 0 (Y9, aynı). Seçim `ilk_maskesiz`. Aile-LODO-48, tohum 1–5, hedef pr ve roc.
- **P:** aynı kodun dosya ağırlıklı kipi mevcut `R1-skor_{pr,roc}_nb` koşumlarının `secimler.csv`'si ve `val_*` değerleriyle bit-eşit (\|Δ\| < 1e-9). Bu, yeniden gerçeklemenin doğruluk kanıtıdır.
- **Rastgele seçici:** dosya başına maskesiz 14 detektörden düzgün rastgele biri. 100 tekrar × 5 tohum (`default_rng(20261029 + 1000·tohum + tekrar)`). Ayrıca analitik beklenti (dosya başına maskesiz detektör ortalaması).
- **In-sample not (M8):**
  - IForest'in 57 birimin **tamamı** üzerinde birim ortalamasıyla 14 detektör içindeki sırası;
  - R1-skor-birim'in 48 katlama × 5 tohumda IForest'i seçme oranı;
  - SabitIF'in açık rakip olarak tur-1 ön denemesinden sonra eklendiği (günlük kaydı).

Tahminler:
- **E4-T1:** R1-skor-birim_pr katlama × tohumların ≥ %80'inde IForest seçer. val AUCPR ∈ [34.92 − 0.5, 34.92 + 0.5] (≈ SabitIF).
- **E4-T2:** R1-skor-birim_pr > R1-skor_pr (34.56), 5 tohum ortalaması.
- **E4-T3:** rastgele AUCPR < her seçici (MetaOD 31.82 dahil) ve < SabitIF − 3.
- AUCROC hedefi için yön tahmini yok (betimsel).

Yorum kuralları:
- T1 tutarsa: "Birim ağırlıklı SBD sabit IForest'e indirgenir. SBD'nin IForest'in gerisinde kalması ağırlık uyumsuzluğundandı." R1-skor-birim satırı tabloya girer.
- T3 tutarsa: "Seçiciler rastgele seçimden iyi, sabit IForest'ten değil."

## E5 (M3, B1, B5): mevcut koşumlardan analiz (yeni koşum yok; E2-b sonrası MetaOD satırı güncellenir)
- **(i) Sızıntı aile ayrımı:** H00 kollarında (ELECT pr/roc, R1-skor pr/roc, R1-sira pr/roc LOOd ve LOOb; MetaOD-LOOd pr s1–3 eski ve E2-b yeni) birim başına şişme = LOO − aile-LODO (aynı tohum). Birimler ikiye ayrılır: 21 çok-dosyalı-aile birimi ve 36 tek-dosyalı-aile birimi (`aileler.csv`). Raporlananlar: ort ± tohum sd, birim GA95, + tohum sayısı, seçim değişim oranı.
  - **P:** ELECT/R1 tek-dosyalı şişme ≡ 0 (bit). `tahlil-h00.md` §2 tablosunun sayıları yeniden üretilir (ELECT çok-dosyalı +0.99, MetaOD +1.71).
- **(ii) H01 kapı aktifliği:** `H01_{pr,roc}_nb` s1–5 `secimler.csv` `hedge` sütunu. Raporlananlar:
  - hedge oranı (dosya başına ve birim başına) tohum × hedef;
  - Classical / CV / NLP kırılımı;
  - H01 − ENS-z (kapı katkısı) değerleri `leaderboard.csv`'den.
  - **P:** roc s1/s2 hedge oranı `incele-tur1-nb-asama2.md` ile aynı (%62.8 / %60.3).
- **(iii) B5 Holm:** `ablasyon.csv` (e) leave-one-in satırları. Aile = K5-ablasyon-plani §0'daki (e) ailesi: metrik başına m = 4 karşılaştırma (H04+üye − H04), birim Wilcoxon p (`p_birim_*_H04`), Holm.
  - Çıktı: Holm-düzeltilmiş p ve "renk" bayrağı (Holm p < 0.05). nb ve ab havuzları ayrı.
  - Tahmin (ön hesap): nb AUCROC'ta yalnız OCSVM Holm < 0.05.

## E6 (M4, M5, M19): harici test kırılım duyarlılıkları (betimsel; test açıldıktan sonra, ek analiz olarak)
- **Kaynak:** `sonuclar/test/set_tablosu.csv` (60 set, 5 tohum ortalaması) ve `data/harici` bölme dosyalarından set başına test anomalisi sayısı (5 tohumun en küçüğü). Yeni koşum yok.
- **Satırlar:**
  - kovalar (kaynak OddBench / klasik; d ≤ 10, 11–50, > 50; OddBench içinde d ≤ 10 / d > 10);
  - × {tümü, işaretli 2 set hariç (R10_corn, ecoli), test anomalisi ≥ 5, kâhin D4 AUCROC ≥ 70 ("bilgilendirici")}.
- **Her hücrede:** n, H04 − SabitIF ortalaması ve **medyanı** (AUCPR, AUCROC), işaret sayısı (#H04 > IF / n). "Bilgilendirici" satırda ayrıca H04 − her seçici ve her seçici − SabitIF.
- **Sayımlar:** SabitIF AUCROC < 50 olan set sayısı ve adları; kâhin D4 AUCROC < 70 ve < 60 set sayıları; test anomalisi < 5 set sayısı.
- **Tahmin (ön hesap; P niteliğinde yeniden üretim):**
  - klasik-12 işaretliler hariç ortalama −0.39;
  - d > 50 R10_corn hariç −0.30;
  - d ≤ 10 ecoli hariç −1.33;
  - IForest AUCROC < 50: 11 set;
  - kâhin < 70: 18, < 60: 9.
  - Tutmazsa fark raporlanır (ön hesap ya da yeniden üretim yanlıştır; ikisi de yazılır).
- **Etiket:** çıktı dosyalarının başlığı ve her tablo "test açıldıktan sonra, ek analiz olarak; betimsel; karar kuralına girmez" taşır.

---

## Kuyruk ve aşama özeti (önceden)

| kuyruk | aşama 1 (duman) | aşama 2 (ön-uçuş) | aşama 3 (tam) |
|---|---|---|---|
| `ek-analiz-e1-metaens` | hazırlık: aile haritası + denetim, D8 klasörü, etiketsiz tabanlar, P297/D8 önbellekleri; A 2 katlama s0 (süre) | A, B, C, D × s0, s1 × 4 katlama (2'si çok-üyeli ailelerden) | A, B, C, D × s0, s1, s2 × tüm katlamalar (katlama-dilimli) + birleştirme |
| `ek-analiz-e2-metaod` | E2-a (i)–(iii), imdb s1 | E2-a, 3 katlama × s1, s2 | E2-b: LOOd s1–3 × 8 dilim + birleştirme |
| `ek-analiz-e3-lof` | 29_Pima, s1, LOF, r ∈ {0, 4} | 15_Hepatitis + 29_Pima, s1, 3 detektör | 28 dosya, tam tasarım |

- E4, E5 ve E6 foreground'da `kosum.py` ile damgalı koşulur (her biri < 5 dk).
- Beklenti dosyaları bu plandan, koşumdan önce yazılır.

---

## Uygulama notu (deney-yurutucu, 2026-10-29 ~22:30; yukarıdaki bölümler değişmedi)

**Kod.** `varyantlar/ek_analiz/` ve `scripts/analiz/ek_analiz_*.py`, `scripts/ek_analiz_kuyruk_yaz.py`. Köprü yamalarının diff'leri `varyantlar/ek_analiz/README.md`'de (H1–H6).

**E1 — uygulama ayrıntıları ve plandan sapmalar (koşumdan önce beyan):**
- **Aşama düzeni.** Hazırlık adımları birbirine bağımlı (aile → D8 → önbellekler → etiketsiz). Bu yüzden plandaki "aşama 1 hazırlık" yerine **aşama 0'da tek, sıralı bir satıra** (`E1-hazirlik`) alındı. Aşama 1 yalnız duman ve projeksiyon.
- **Aile haritası.** Denetim (exact + afin, d ≤ 100) hiçbir birleştirme eklemedi: 28 katlama, ön-kayıtla aynı. Denetimin gördüğü çakışmaların hepsi zaten aynı ailede: breastw ⊃ WBC (exact 223/223), satellite ≡ satimage-2 (exact 5801), thyroid ⊂ annthyroid (afin 1.0), ODDS wbc ≈ DAMI WDBC (afin %94–97; ODDS "wbc" aslında Wisconsin Diagnostic). pima/Pima ve glass/Glass afinle eşleşmedi; ad tabanlı birleştirme kural gereği korunur.
- **H2 (sessiz veri hatası, Windows).** Depo, ODDS ikizi olan 6 setin skor ve etiketini Windows'ta DAMI ikizinden okurdu. Köprü harf-duyarlı yol denetimiyle düzeltir. Bu, bütün E1 sonuçlarının ön koşuludur.
- **ENS-z.** Bizim `zs_ens` tanımımızla hesaplanır (taşan/sabit sütun o sette girmez). Depo `zscore` yolu COF float-maks taşmasında AP=0 yazdığı için kullanılmadı.
- **E1-b2 (sızıntısız ortak sıralaması): kuyruğa ALINMADI.** P297 sıralama süresi dönüşten önce ölçülemedi: önbellek üretimi 5 dk foreground sınırını aştı, kuyrukta a0'da ölçülecek. Koşul (≤ 3 dk) değerlendirilemediği için şimdilik "ölçülmedi, protokol farkı olarak beyan". a0 süre kaydı (`siralama_P297_sure_sn`) ≤ 3 dk çıkarsa şef ayrı bir kuyrukla ekleyebilir.
- **Geliştirme sırasında görülen değerler (şeffaflık; kod denetimi amaçlı, scratch, damgasız):**
  - D8 3 katlamalı duman (lodo/aile; tekil letter katlamasında seçim aynı);
  - etiketsiz tabanlar: Mega 0.39703 / ROC 0.77372, IF200 0.3973, IFdef 0.3969.
  - Bu değerler beklenti eşiklerini etkilemedi (eşikler bundan önce yukarıda yazılıydı). Damgalı değerler kuyruk a0'dan gelecek.

**E2:**
- **E2-T1 kapısı** `e2_kontrol.py` satırıyla uygulanır (aşama 2). T1 düşerse aşama 3 (E2-b) başlamaz. Planın "T1 tutmazsa H-E2 reddedilir, ek teşhis yok" kuralının kuyruk karşılığıdır.
- **Ortam ölçümü (threadpoolctl):** sarmal yolu `openblas` 16 iş parçacığı; `tek_is_parcacigi.py` 1; doğrudan `secici_kos` 1.
- **B3(b):** test MetaOD koşumları (`varyantlar/k5/test_secici.py` → `tur1_secici` → `secici_kos`) 1 iş parçacığıyla koştu → yapıntıdan etkilenmedi (kod ve ortam denetimi; test yeniden koşulmadı).
- **Geliştirme denetimi (scratch, damgasız):** (ii) yolu imdb s1'de çalıştı ve izi mevcut LODO tam koşum iziyle bit-eşit çıktı (14/14 iterasyon, seçim DAGMM). Resmî T1/T2/R hükmü kuyruk aşama 2'den gelecek.

**E3:** dosya listesi ve ADBench fiilî dozu (ρ_f) `sonuclar/ek_analiz/e3_dosyalar.json` (28 dosya; ρ_f 1.52–8.75). ρ_f − 1 > 4 olan dosyalar (Hepatitis 8.75, MVTec toothbrush 6.89, wine 5.46) tahlilde "uç dışı" diye işaretlenir.

**E4–E6:** foreground ve damgalı koşuldu:
- `runs/20261029-222450_E4-sbd-birim-rastgele_s0`
- `runs/20261029-222538_E5-sizinti-kapi-holm_s0`
- `runs/20261029-222539_E6-test-kirilim-betimsel_s0`
- Hepsi rc=0. P denetimleri geçti: R1-skor yeniden üretimi bit-eşit; tahlil-h00 ve incele sayıları birebir; E6 ön hesapları birebir.
- İlk deneme göreli python yolu yüzünden başlamadı. Yalnız `config.json` + boş `stdout.log` içeren 3 dizin (`20261029-22242{9,9}/222430_E{4,5,6}*`) silindi; içlerinde koşum yoktu.
- E5'in MetaOD-LOOd1t satırı E2-b bitince aynı betiğin yeniden koşulmasıyla dolar.
- **Ön-kayıt zaman kanıtı.** Bu dosyanın NTFS oluşturma zamanı **21:58:32** (`stat -c %w`). Bu uygulama notu 22:28'de eklendi; mtime bu yüzden güncel. Sıra:
  - ilk deney adımı (aile denetimi, geliştirme) ≈ 22:03 (`data/metaens_aileler.csv` oluşturma 22:04:21);
  - kuyruk beklenti dosyaları 22:20:14;
  - E4 22:24:50.
- **Beklenti düzeltmesi (kuyruk başlamadan, ~22:35).** `ek-analiz-e1-metaens.beklenti.json` aşama-2 `min_kosum` 16 → 8. Aşama 2'de 4 düzen × 2 tohum = 8 satır var (her satır 4 katlama). Yazım hatasıydı; bilimsel bir eşik değil. Plan tablosundaki tanım değişmedi.
