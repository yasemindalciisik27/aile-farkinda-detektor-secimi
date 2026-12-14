# YAMALAR: rakip koduna yapılan uyarlamalar (R2)

**Rakip depolarındaki hiçbir dosya değiştirilmedi.** `git status --porcelain` dört depoda da boş (ADBench @3dac822, MetaOD @aa1b734, ELECT @c5081de, MetaEns @185beda). Aşağıdaki uyarlamaların hepsi **bizim köprü betiklerimizde** (`scripts/rakip_kos.py`, `scripts/secici_kos.py`) yapılan çalışma-zamanı ayarları ya da çağrı argümanlarıdır. Her birinin diff'i, gerekçesi ve etkisi aşağıda.

## A. Havuz (Rakip-0, ADBench denetimsiz protokolü)

### Y1: ADBench DAGMM sarmalayıcısının içe aktarılması (tensorflow/wget yer tutucusu)
`adbench/baseline/DAGMM/run.py` → `adbench.myutils` modül düzeyinde `import tensorflow`, `import wget` yapıyor. DAGMM bunları kullanmıyor; `Utils.set_seed` içindeki `tf.random.set_seed` ise numpy/torch RNG'sini etkilemiyor. TF kurulu değil (yalnız ADBench'in keras tabanlı yarı-denetimli modelleri için gerekli, havuzda yok).
```diff
# scripts/rakip_kos.py :: adbench_dagmm_sinifi()  (rakip kodu DEĞİL)
+ sys.modules["tensorflow"] = ModuleType(random=SimpleNamespace(set_seed=noop), set_random_seed=noop)  # yalnız import anında
+ sys.modules["wget"] = ModuleType()
+ from adbench.baseline.DAGMM.run import DAGMM
+ sys.modules.pop("tensorflow"); sys.modules.pop("wget")   # torch._dynamo find_spec('tensorflow') bozulmasın
```
**Etki:** Yok. DAGMM sınıfı, `TrainerDAGMM` ve `eval` ADBench'teki haliyle koşuyor. Duman testinde seed 1'deki 3 setin ortalaması 76.82, D4'te aynı setler için 76.95.

### Y2: DeepSVDD'de `n_features` argümanı
pyod ≥2.0'da `DeepSVDD(n_features, ...)` zorunlu argüman. ADBench `DeepSVDD()` diye çağırıyordu (pyod 0.9.8 keras).
```diff
- self.model_dict['DeepSVDD']()                       # ADBench baseline/PyOD.py
+ DeepSVDD(n_features=X_train.shape[1], verbose=0)    # rakip_kos.py::model_kur
```
`verbose=0` yalnız günlük çıktısını kapatır, modele etkisi yok. **Çözülemeyen fark (protokol farkı, KURULUM.md P4):** pyod 3.6.7 DeepSVDD'si torch ile yeniden yazılmış bir uygulama. Keras sürümüyle farklar şunlar: `l2_regularizer` 0.1 (keras aktivite düzenlileştirmesi) → 5e-7 (torch weight_decay), öğrenme oranı keras Adam'ın varsayılanı 1e-3 → 1e-4, en iyi epoch'un saklanması. Ayrıca torch sürümü modeli GPU'ya taşımıyor, yalnız CPU'da koşuyor. Varsayılanlar pyod 3.6.7'deki haliyle bırakıldı. Bu yüzden DeepSVDD için literatür çıpası yok.

### Y3: CBLOF'ta KMeans `n_init=10`
pyod CBLOF `KMeans(n_clusters=8, random_state=None)` kuruyor. KMeans'in `n_init` varsayılanı sklearn 0.20.3'te (ADBench'in ortamı, Ek B.4) **10** idi, sklearn ≥1.4'te `'auto'` (k-means++ ile **1**). Tek başlatma CBLOF'u daha oynak hale getirir ve büyük olasılıkla kötüleştirir.
```diff
- CBLOF()                                                         # = KMeans(8, n_init='auto'→1) sklearn 1.9.1
+ CBLOF(clustering_estimator=KMeans(n_clusters=8, n_init=10, random_state=None))   # ADBench'in fiilî davranışı
```
**Etki:** ADBench'in fiilen koştuğu kümeleme davranışı geri geliyor. RNG kaynağı (`random_state=None` → küresel numpy, `set_seed` ile bağlı) değişmedi.

### Y4: PCA'da `svd_solver='full'`
pyod PCA skoru `cdist(X, bileşenler) / explained_variance_ratio_` ile hesaplıyor. sklearn ≥1.5'te `svd_solver='auto'`, n ≥ 1000 ve d ≤ 500 olduğunda `covariance_eigh` seçiyor. Bu yol sıfıra yakın özdeğerleri tam 0'a kırpıyor, sonuçta skorlarda **inf** çıkıyor (census'ta ölçüldü: `ValueError: Input contains infinity`). sklearn 0.20.3 `n_components=None` için `'auto'` modunda her zaman `'full'` (LAPACK SVD) kullanıyordu.
```diff
- PCA()                       # svd_solver='auto' → 'covariance_eigh' → /0 → inf
+ PCA(svd_solver="full")      # ADBench'in sklearn 0.20.3'teki fiilî seçimi
```
**Etki (ölçüldü):** census seed 1'de `auto` ile hata alındı, `full` ile AUCROC 68.41 (D4: 68.74).

*(Y5 numarası kullanılmadı: MetaOD için yama gerekmedi, bkz. §B.)*

### Kapsam dışı bırakılanlar (yama YAPILMADI, protokol farkı olarak yazıldı)
- **ECOD/COPOD:** pyod 0.9.8'de `np.maximum(self.U_skew, self.U_l, self.U_r)` yazıyordu. Burada üçüncü argüman `out` olarak yorumlanıyor, dolayısıyla U_r yok sayılıyordu. 3.6.7'de bu hata düzeltilmiş (`max(U_skew, max(U_l, U_r))`). Hata bilerek **geri getirilmedi**: güncel ve doğru yöntemi kullanıyoruz, fark KURULUM.md P3'te kayıtlı. Dumanda ECOD'un AUCROC farkı −4.06 (3 set).
- **DAGMM cihazı:** ADBench `Utils.get_device(gpu_specific=False)` kullanıyor, yani DAGMM **CPU**'da koşuyor. Biz de CPU'da koşuyoruz. GPU denemesinde sonuçlar sayısal olarak saptı (3 sette 83.03, CPU'da 76.82, D4 76.95) ve koşum 2 kat yavaştı. Bu yüzden GPU kullanılmadı (KURULUM.md P5).

## B. Seçici rakipler

### MetaOD (yzhao062/MetaOD @aa1b734): yama gerekmedi
`metaod.models.core.MetaODClass` ve `gen_meta_features.generate_meta_features` Python 3.11.9, sklearn 1.9.1, pyod 3.6.7 ve pandas 3.1 ile **değişikliksiz** çalıştı (duman rc=0). README'nin istediği `scikit-learn==0.22.1` pini uygulanmadı. **Önceden eğitilmiş model (`saved_models/trained_models.zip`) açılmadı ve kullanılmadı**, çünkü ODDS/DAMI üzerinde eğitilmiş ve bu setler ADBench ile çakışıyor (sızıntı). Model her dış katlamada yalnız eğitim aileleriyle, resmî `train_metaod.py` ayarlarıyla yeniden eğitiliyor. `fix_nan`'ın yalnız eğitim meta-özniteliklerine uygulandığı yerde test meta-özniteliklerindeki NaN'lar eğitim sütun ortalamasıyla dolduruluyor. Bu, `fix_nan`'daki TODO notunun niyetiyle aynı ve köprüde yapılıyor.

### ELECT
Resmî depo (yzhao062/ELECT @c5081de, kod cd1ff8d) bir kütüphane değil. `elect_wild.py` ve `elect_controlled.py`, Google Drive'dan indirilen önceden hesaplanmış ara dosyalara bağlı (`AP_full.xlsx`, `X_wild.npy`, `imp_wild*.npy`) ve 297 model ile 39 veri seti sabit kodlanmış betikler. Bu betikler bizim havuzumuzda değişiklik yapmadan koşturulamıyor. **Kabul görmüş uygulama olarak** ICML 2026 MetaEns yazarlarının ELECT uygulamasını kullanıyoruz (`MetaEns/algorithms/elect.py`, "production mode": IPM'ler (PageRank/HITS/ortalama korelasyon) skor matrisinden hesaplanıyor, LightGBM meta-öğrenici, Weighted-Kendall + EI ile BO). MetaEns makalesindeki ELECT Top-1 satırı bu kodla üretilmiş. Resmî depo yalnız referans ve fark denetimi için pinli tutuluyor.

### Y6: MetaEns `BASE_PATH` bağlama hatası (çalışma-zamanı)
`algorithms/metaens_selector.py`, `from utils.core import BASE_PATH` ile yolu içe aktarma anında bağlıyor. `MetaEns.fit` ise yalnız `utils.core.BASE_PATH`'i geçici dizine çeviriyor. Bu yüzden `_compute_candidate_ranking` `datasets.txt` dosyasını bulamıyor (`FileNotFoundError`). Hata, README'deki "Quick Start" yolunu kendi veri düzenlerinin dışında kullanan herkesi etkiliyor.
```diff
# scripts/secici_kos.py :: _metaens_yol()
+ _orig = MetaEnsSelector.fit
+ def _fit(self, *a, **k): metaens_selector.BASE_PATH = utils.core.BASE_PATH; return _orig(self, *a, **k)
+ MetaEnsSelector.fit = _fit
```

### Y7: MetaEns içindeki ELECT'in üretim moduna yönlendirilmesi (çalışma-zamanı)
`_compute_candidate_ranking`, kendi içinde `ELECT(n_selection=1).fit(full_results_df, models)` ve `select(dataset)` çağırıyor. Bu çağrılar **LODO-kıyas modunda**: depoda bulunmayan ELECT ara dosyalarını istiyorlar, bulamayınca `select` None dönüyor, sıralama tablosu boş kalıyor ve `KeyError('primary_family')` alınıyor. Kod yorumundaki niyet "tüm tarihsel veri setleriyle eğitilmiş taze bir ELECT seçicisi". Bu niyet aynen korunarak ELECT, kendi üretim moduna yönlendirildi (IPM'ler eğitim skor matrislerinden). Seçici yalnız o katlamanın **eğitim** ailelerinin skorlarını görüyor.
```diff
+ class _ELECTUretim(ELECT):
+     fit(hist_df, models, score_matrices=None) → score_matrices = eğitim skorları (katlama içi)
+     select(name, scores=None)               → scores = o eğitim veri setinin skor matrisi
+ metaens_selector.ELECT = _ELECTUretim
```

### Y8: MetaEns `compute_results_dataframe` için Windows spawn uyumu (çalışma-zamanı)
`utils/evaluation.compute_results_dataframe` her zaman `mp.Pool` kullanıyor. Windows'ta süreçler spawn ile başladığı için çocuk süreçler `MetaEns.fit`'in yaptığı `BASE_PATH` yamasını görmüyor, skor CSV'leri okunamıyor ve tablo boş geliyor. Linux'ta fork kullanıldığı için bu sorun oluşmuyor. Fonksiyon gövdesi aynen koşuyor, yalnız havuz süreç içinde ve seri.
```diff
+ utils.evaluation.mp = SimpleNamespace(Pool=_SeriPool, cpu_count=multiprocessing.cpu_count)   # imap_unordered = map
```
**Etki:** Sonuç aynı, `imap_unordered` sırası zaten sırasız birleştiriliyor. Tek fark: süre (paralellik yok).

### Y9: Eksik/sonlu olmayan detektör skorunun maskelenmesi (köprü politikası, 2026-10-28)
**Rakip kodu değişmedi.** Eski `secici_kos.py::yukle()` detektörlerin dosya **kesişimini** alıyordu: bir detektörün skoru olmayan dosya (npz'de anahtar yok: DAGMM cholesky hatası, ADBench D4'teki 7 N/A setiyle örtüşüyor; CBLOF "Could not form valid cluster separation") **bütün seçicilerden** sessizce düşüyordu. Seed başına 7–8 dosya ve 7–8 birim düşüyordu, düşen küme seed'e göre değişiyordu (K3.5 hata-analizi.md, kırmızı bayrak K1). Seçici sonuçları kâhinden farklı birim kümesinde ölçülüyordu ve seed'ler arasında eşleştirilmiş değildi.
```diff
# scripts/secici_kos.py :: yukle()
- ortak = ∩_d {dosyalar(d)}                       # bir detektör eksikse dosya herkesten düşer
+ tum = ∪_d {dosyalar(d)}                         # dosya tutulur
+ P[j] = NaN, maske[j] = True                     # o dosyada skoru yok ya da sonlu olmayan skor içeriyor
+ S[:, maske] = 0.0                               # sabit sütun = bilgi yok (skor tabanlı seçicilerde etkisiz)
```
Maskeli hücrenin her seçicide ele alınışı:

| Seçici | Eğitim matrisinde maskeli hücre | Seçim anında |
|---|---|---|
| SBD | `rankdata(−r)` öncesi −inf, yani o dosyada **en kötü sıra** | global sıralamada ilk **maskesiz** detektör (`ilk_maskesiz`) |
| MetaOD | `MetaODClass` NaN'ı kaldırmıyor (`ndcg_score`, gradyan ağırlığı `10**rating − 1`). Hücre **0** ile dolduruluyor (`en_kotu_doldur`). 0, o dosyadaki her gerçek AUCPR/AUCROC değerinden küçük, yani **en kötü sıra**. NDCG alakası 0, gradyan ağırlığı 0 | `predict` çıktısında maskeli −inf, sonra argmax |
| ELECT | geçmiş AP tablosunda 0 (en kötü). Skor sütunu sabit 0 | Hedef dosyada maske varsa ELECT o dosya için **mevcut detektörlerin alt havuzunda** kuruluyor (eğitim AP tablosu ve skor matrisleri o sütunlarla) ve seçiyor (`_ELECTMaskeli`). Alt havuz modelleri maske başına önbelleğe alınıyor. Sabit sütunun anlamsız IPM'i hiçbir modele girmiyor |
| MetaEns | AP'yi kendisi hesaplıyor, bkz. **Y9b**: sabit sütunun AP'si 0.0 (en kötü) | birincil seçici `_ELECTMaskeli` (`"_new_"` çağrısında hedef dosyanın maskesi). MetaEns içindeki ELECT (Y7) de aynı sınıftan, eğitim veri setinin kendi maskesiyle. Maskeli **ortak** seçilirse listeden çıkarılıyor. Topluluk skoru, `MetaEns.predict(mean)` gövdesinin aynısıyla (`minmax_ort`) kalan sütunlardan hesaplanıyor. Sabit sütun min-max sonrası 0 olduğundan çıkarılması sıralamayı değiştirmiyor. Maskesiz dosyada katlama başına bir kez `MetaEns.predict` ile birebir denetleniyor (`sayac_metaens_predict_farkli` = 0 olmalı) |
| Kâhin | maskeli hücre NaN, `nanmax` yalnız maskesiz detektörler üzerinde | — |

Bir seçici yine de maskeli detektör döndürürse koşum `assert` ile düşüyor (sessiz NaN yok). `metrics.json`'a eklenen alanlar:
- `n_dosya` / `n_birim`: sonlu seçici AUCPR'si olan gerçek dosya ve birim sayısı. Tam koşumda **121 / 57** olmalı.
- `n_dosya_kapsam`, `n_birim_kapsam`, `n_dosya_havuz`
- `n_maskeli_hucre`, `n_sabit_gercek_sutun`
- `sayac_*`: `maske_engel`, `elect_alt_havuz_fit/secim`, `metaens_maskeli_ortak_cikarildi`, `metaens_yedek`, `ap_sabit_sutun_0`, `secim_yok`

### Y9b: MetaEns içinde sabit (maskeli) sütunun AP'si = 0.0 (çalışma-zamanı)
MetaEns AP'yi kendi hesaplıyor. Bu hesap üç yerde yapılıyor:
- `metaens.MetaEns.fit`: geçmiş tablosu ve kNN AP tablosu
- `utils.metrics.compute_all_metrics_for_dataset`: iç ELECT'in `full_results_df`'i
- `algorithms.meta_features`: eğitimdeki "oracle" top-5 birincilleri ve sözde-AP özniteliği

Maskeli sütun sabit 0 olduğu için sklearn burada AP = anomali oranı veriyor. Bu değer en kötü değil, zor dosyalarda maskeli detektörü orta sıraya taşıyabiliyor. Bu üç modüldeki `average_precision_score` adı ince bir sarmalayıcıyla değiştirildi:
```diff
# scripts/secici_kos.py :: _metaens_yol()
+ def _ap_maskeli(y, s, *a, **k): return 0.0 if np.all(s == s[0]) else sklearn_ap(y, s, *a, **k)
+ for mod in (metaens, utils.metrics, algorithms.meta_features): mod.average_precision_score = _ap_maskeli
```
0.0 değeri MetaEns'in kendi hata değeri (`except: ap = 0.0`). Sabit olmayan girdide sklearn'ün aynısı. Gerçek detektörlerde sabit sütun yok: `n_sabit_gercek_sutun = 0`, 5 seed'de denetlendi. Yan etki: `meta_features`'taki sözde-AP özniteliği maskeli (sabit) ortak için anomali oranı yerine 0 oluyor. Bu eğitimde ve testte tutarlı, ve maskeli ortak testte zaten listeden çıkarılıyor. `algorithms.metaens_selector` yamalanmadı: oradaki AP'ler iki sütunlu topluluklar üzerinde, ve maskeli birincil Y9 nedeniyle oluşmuyor.

**Duman yardımcıları (yalnız duman, tam koşumda kullanılmaz; metrics.json'a yazılıyor):**
- `--katlamalar a,b,c`: belirli dış katlamalar
- `--duman-egitim-dmax D`: eğitim dosyaları d ≤ D
- `--duman-egitim-siniri N`: maskeli eğitim dosyalarının hepsi, artı en küçük n'li diğerleri

## Doğrulama
Y1–Y4 havuz dumanında (14 detektör × 3 set × seed 1, 2), Y6–Y8 seçici dumanında (sahte matris: 36 sözde veri seti, 3 aile-LODO katlaması) damgalı koşumlarla rc=0 verdi: `runs/*_duman_s*`, `runs/*_sec_*_duman_s1`.

**Y9/Y9b doğrulaması (2026-10-28, gerçek havuz: 13 detektör, COF bekleniyor, `sonuclar/havuz/skor_indeksi.json`):**
- **SBD, 5 seed, birincil 48, AUCPR** (`runs/*_sec_SBD_maske_duman_s{1..5}`, hepsi rc=0):
  - Her seed'de `n_dosya`=121, `n_birim`=57.
  - Maskeli hücre sayıları: 9/7/7/7/8 (toplam 38 = hata-analizi K3).
  - Seed başına val_aucpr: 30.70 / 33.28 / 35.43 / 34.63 / 30.49, ortalama **32.91** (hata-analizi 32.89).
  - s2–s4 birebir aynı. s1 ve s5'teki fark: CBLOF'un maskeli olduğu vowels (s1) ve Waveform (s5) birimleri eski analizde NaN olup düşüyordu, şimdi KNN seçiliyor.
- **ELECT, 3 maskeli katlama** (kddcup99, wisconsin_breast, vowels), tam eğitim: rc=0, 7/7 dosya, alt havuz ELECT 3 fit / 5 seçim.
- **MetaEns, aynı 3 katlama**, eğitim 12 dosya: rc=0, 7/7 dosya, alt havuz 8 fit / 27 seçim, `predict` denetimi farkı 0, maskeli ortak 0.
- **MetaOD, aynı 3 katlama**, eğitim d≤100: hesap 299.3 s'de bitti, 7/7 dosya, metrics.json yazıldı. Ancak kosum'un 5 dk sınırı süreç çıkışında doldu, damga rc=98.

### Y10: MetaOD RandomForest iş parçacığı sayısı (çalışma-zamanı, 2026-10-28, K4 tur 1)
**Rakip kodu değişmedi.** `MetaODClass.train` her iterasyonda `MultiOutputRegressor(RandomForestRegressor(..., n_jobs=4))` kuruyor. Paralel kuyrukta bu, süreç başına 4 iş parçacığı demek ve aşırı abonelik yaratıyor. Köprü, `metaod.models.core.RandomForestRegressor` adını `n_jobs`'u `--metaod-rf-is-parcacigi` değerine (varsayılan 1) sabitleyen ince bir fabrika ile değiştiriyor:
```diff
# scripts/secici_kos.py :: _metaod_rf_yamasi()  (sec_metaod içinde, MetaODClass'tan hemen önce)
+ def _rf(*a, **k): k["n_jobs"] = _RF_IS[0]; return RandomForestRegressor(*a, **k)
+ metaod.models.core.RandomForestRegressor = _rf
```
**Etki:** Sonuç değişmiyor. `random_state=None` iken ağaç tohumları ana iş parçacığında küresel numpy RNG'sinden sırayla çekiliyor (sklearn). Duman ölçümü (vowels katlaması, eğitim d≤30, seed 1) üç koşumda yapıldı:
- n_jobs=4 (önbelleksiz)
- n_jobs=1 (önbellek soğuk)
- n_jobs=1 (önbellek sıcak)

Üçünde de bütün `val_*` ve `alt_grup` alanları bit-eşit. Süre 254.7 s'den 170.0 s'ye (soğuk), sıcak önbellekle 156.8 s'ye indi (`runs/*_MetaOD_abduman_{onbelleksiz,onbellek_soguk,onbellek_sicak}_s1`). `--metaod-rf-is-parcacigi 0` MetaOD'un kendi değerine (4) döner.

### K4 köprü eklemeleri (yama değil; davranış bayraksızken aynı)
- **`rakip_kos.py --dilim-plani/--dilim`:** COF dosya-dilimi. `havuz_topla.py` dilimleri birleştiriyor. Regresyon: adbench havuzunda (aşama 3 ve aşama 2 `_onucus`) çıktılar eski sürümle bayt-bayt aynı. Duman: 2 dilimin birleşik skorları dilimsiz koşumla bit-eşit.
- **`secici_kos.py --katlama-dilim i/N`:** katlama-paralel çalışma; birleştirme `secici_dilim_birlestir.py` ile. MetaEns dumanında 2 dilimin birleşimi dilimsiz koşumla seçim ve `val_*` düzeyinde bit-eşit.
- **`secici_kos.py --mf-onbellek`:** MetaOD meta-öznitelik disk önbelleği.
  - Anahtar: dosya + split + seed + sha256(X_train).
  - Sızıntı yok, çünkü girdi yalnız etiketsiz X_train (katlamadan bağımsız). Önbelleksiz kod da bu değeri (ds, seed) başına bir kez hesaplayıp bütün katlamalarda kullanıyordu. MinMax, fix_nan ve eğitim katlama içinde kalıyor.
  - Önbellek açık ve kapalı koşumlarda `val_*` bit-eşit.
- **`secici_kos.py --haric/--det-sayisi`:** havuz bileşimi denetimi. Ek metrikler (`secici_metrik.py`) yalnız anahtar ekliyor; mevcut `val_*` hesabı aynı. Örnek: R1-sira 5 seed = 32.9071 ± 2.2453 (Y9: 32.91 ± 2.25).

### Kısa yol: tekrarsız havuz birleştirmesi (köprü eklemesi, 2026-10-28; şef kararı)
`havuz_topla.py --taban-kuyruklar k3-havuz-cpu-v2,k3-havuz-derin` (yalnız bu bayrakla; bayraksız çıktı bayt-bayt aynı, regresyon yeniden koşuldu). Yeni fonksiyon `taban_birlestir`:
- **Kaynaklar:** (detektör, seed) başına nb (tekrarsız) koşumunun dosyaları ile ADBench taban koşumunun kalan dosyaları birleşiyor.
- **Assert'ler:**
  - Bölmesi farklı her dosya nb koşumunda olmalı.
  - Tabandan alınan her dosyanın bölmesi o seed'de indeks düzeyinde aynı olmalı.
  - Birleşik liste 121 dosyayı tam ve tekil örtmeli.
  - `--beklenen-hucre` sayısı tutmalı.
- **Çıktılar:**
  - `dosya_matrisi.csv`'ye köken sütunu `kaynak` ∈ {`nb-kosum`, `adbench-ozdes-split`} ekleniyor (yalnız bu kipte).
  - `ozet.json`'a `koken` sayıları ekleniyor.
  - Birim değeri birleşik hücrelerden rakip_kos kuralıyla yeniden hesaplanıyor.
  - Birleşik skorlar `<cikti>/birlesik/<det>_s<seed>.npz`'ye yazılıyor.
- **Gerekçe:** rakip_kos her dosyada `set_seed(seed)` çağırıyor. Bölme aynıysa skor bit-eşit oluyor; doğrulama KURULUM.md §10.1'de: 14 detektör, 158/158.
- **Duman** (IForest ve DAGMM, seed 1, `--taban-kismi`; `sonuclar/dogrulama/havuz_nb_kisayol_duman`):
  - Birleşik npz'nin tabandan gelen 88 anahtarı ADBench skorlarıyla, nb'den gelen 33 anahtarı nb koşumuyla bit-eşit.
  - Köken sayıları 88/33.
- `--taban-kismi` yalnız duman içindir; tam kipte taban ve nb (detektör, seed) kümeleri birebir olmalı.
