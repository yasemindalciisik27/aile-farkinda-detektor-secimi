# Rakip kurulumu (K3): ADBench havuzu (Rakip-0) ve seçici rakipler

*rakip-kurucu · 2026-10-28 · Makine: yerel Windows 11, Ryzen 7 5700X (16 mantıksal CPU), 31.9 GB RAM, RTX 4060 8 GB · Deney Python'u: `env/.venv` (3.11.9)*

## 1. Pinli depolar (R1)
| Rakip | Depo | Commit (checkout edilen) | Not |
|---|---|---|---|
| ADBench (Rakip-0, havuz protokolü) | github.com/Minqi824/ADBench | `3dac8221081e190f157d78e93bfa8867f90d0965` (2026-01-08) | Son kod commit'i `af14c3b` ile kod açısından eşdeğer; aradaki fark yalnız README |
| MetaOD (R2) | github.com/yzhao062/MetaOD | `aa1b73452affca07781da2037f11e45eb75d1d3f` (2021-08-09, son kod commit'i) | HEAD `a4c6447` yalnız CITATION ve LICENSE ekliyor |
| ELECT (R4a, referans) | github.com/yzhao062/ELECT | `c5081de26fa9a239a26df779940bd1600efd7904` (HEAD; kod `cd1ff8d`) | Kütüphane değil, ara dosyalara bağlı betik. Koşum MetaEns'teki uygulamayla yapılıyor (YAMALAR §B) |
| MetaEns (R4b, ICML 2026) | github.com/ph-phuc/MetaEns | `185bedac844b47c20ddae6e93b0b00280ace34c4` (2026-10-09) | ELECT uygulaması da bu depodan (`algorithms/elect.py`) |

```bash
# WS kökünden (Git Bash), kopyala-çalıştır
cd rakip
git clone https://github.com/Minqi824/ADBench.git && (cd ADBench && git checkout 3dac8221081e190f157d78e93bfa8867f90d0965)
git clone https://github.com/yzhao062/MetaOD.git  && (cd MetaOD  && git checkout aa1b73452affca07781da2037f11e45eb75d1d3f)
git clone https://github.com/yzhao062/ELECT.git   && (cd ELECT   && git checkout c5081de26fa9a239a26df779940bd1600efd7904)
git clone https://github.com/ph-phuc/MetaEns.git  && (cd MetaEns && git checkout 185bedac844b47c20ddae6e93b0b00280ace34c4)
cd ..
# ek bağımlılıklar (MetaEns: polars; ELECT-port: openpyxl). Diğerleri env/KURULUM.md'de zaten kuruldu.
uv pip install --python env/.venv/Scripts/python.exe polars openpyxl
uv pip freeze --python env/.venv/Scripts/python.exe > env/requirements.lock      # 77 paket
# ADBench'in kendi bağımlılıkları (tensorflow, keras, rtdl, delu, copulas) KURULMADI: havuzdaki 14 denetimsiz
# detektörün hiçbiri bunları kullanmıyor (DAGMM saf torch; içe aktarma yer tutucusu YAMALAR Y1).
# n > 10.000 dosyalar için alt-örneklem önbelleği (yalnız bellek ve G/Ç; içerik split indeksleriyle birebir aynı):
env/.venv/Scripts/python.exe -I scripts/havuz_onbellek.py          # data/_onbellek, 60 MB, ~11 s
```
Sürümler: pyod 3.6.7, scikit-learn 1.9.1, numpy 2.4.6, scipy 1.17.1, torch 2.6.0+cu124, pandas 3.1.0, lightgbm 4.7.0, polars 2.1.0 (`env/requirements.lock`).

## 2. Havuz koşturucusu: `scripts/rakip_kos.py` (ADBench denetimsiz protokolü, birebir)
Bir koşum = (detektör, seed, split sürümü, set kümesi). Her dosya şu adımlardan geçiyor:
1. `data/splits/adbench_seed<k>.json`'daki ADBench DataGenerator indeksleri kullanılıyor: n<1000 ise 1000'e bootstrap, n>10k ise 10k alt-örnek, sonra tabakalı 70/30 bölme.
2. `MinMaxScaler.fit(X_train)` uygulanıyor.
3. `Utils.set_seed(seed)` eşdeğeri çağrılıyor (np, random, torch, cudnn deterministik).
4. `<PyOD>()` varsayılan HP ile kuruluyor, `fit(X_train, y_train=0)` (la=0.0, etiketsiz ve kirli train) çalışıyor, ardından `decision_function(X_test)`. DAGMM için ADBench'in kendi sarmalayıcısı kullanılıyor: `predict_score(X_train, X_test)`.
5. `roc_auc_score` ve `average_precision_score` hesaplanıp ×100 ile yüzdeye çevriliyor.
6. Hata olursa hücre NaN olarak yazılıyor, nedeni `hucreler.csv`'nin `hata` sütununa düşüyor (ADBench `run.py` `model_fit` ile aynı davranış).

Birim değeri: CV ve NLP için sınıf/bozulma dosyalarının ortalaması (CIFAR10 10, FashionMNIST 10, SVHN 10, MNIST-C 16, MVTec-AD 15, 20news 6, agnews 4 dosya). Toplam **57 birim / 121 dosya**.

**metrics.json (standart sözlük):** `val_aucroc`, `val_aucpr` (57 birim ortalaması, %), `lit_aucroc_ayni_birimler`, `n_birim(_gecerli)`, `n_hucre(_nan)`, `egitim_sure_sn` (fit+inference toplamı), `toplam_sure_sn`, `cihaz`, `alt_grup` (birim → AUCROC, NaN = −1).
> **`val_*` hakkında (bilinçli adlandırma):** Bu değerler ADBench'in **kendi iç test bölmesindeki** (%30) sonuçlar. Replikasyon aşamasında literatür protokolü budur, Tablo D4/D5 de bu bölmeden raporlanmış. Bizim **kilitli test kümemiz** ise harici küme (`data/harici`, 61 set). O küme bu koşturucuya hiç girmiyor, yalnız K5'te bir kez açılacak. Seçiciler için ADBench içindeki her şey (bu iç bölme dahil) aile-LODO doğrulama düzeyindedir.

Diğer çıktılar ({RUN_DIR}): `hucreler.csv` (dosya × aucroc/aucpr/fit/inf/hata), `birimler.csv` (+ D4/D5 değeri), **`skorlar.npz`** (dosya başına test skorları + test indeksleri + y_test; seçiciler ve K3.5 hata analizi bunu okuyor, `preds.*` karşılığı), `progress.json` (`kosum.py --kural` için), `ortam.json` (sürümler, split sha, commit).

Paralellik: süreç başına BLAS/OpenMP/torch **1 iş parçacığı** (`--is-parcacigi 1`). Paralellik kuyruk düzeyinde sağlanıyor.

## 3. Protokol farkları (R3)
| # | Konu | ADBench (makale/kod) | Bizde | Neden | Beklenen etki |
|---|---|---|---|---|---|
| P1 | PyOD / sklearn | pyod 0.9.8 (makale Ek B.4; pip `adbench` pyod 1.0.0), sklearn 0.20.3 | pyod 3.6.7, sklearn 1.9.1 | Konu kartı güncel pyod istiyor; eski sürümler Python 3.11'de kurulamıyor | 14 detektörün `__init__` varsayılan HP'leri imza düzeyinde aynı (`rakip/denetim/pyod_hp_0.9.8_vs_3.6.7.json`; yalnız SOD'a backend argümanları, LODA'ya `random_state=None` eklenmiş, ikisi de varsayılanda davranışı değiştirmiyor). İç farklar P2–P5'te |
| P2 | sklearn varsayılan kaymaları | KMeans n_init=10; PCA 'auto'→'full' | **Geri getirildi**: CBLOF `KMeans(n_init=10)`, PCA `svd_solver='full'` (YAMALAR Y3, Y4) | ADBench'in fiilen koştuğu davranışı korumak; aksi halde CBLOF zayıflar, PCA'da inf çıkar | Saman adam yok |
| P3 | ECOD/COPOD | 0.9.8 hatası: `np.maximum(U_skew, U_l, U_r)`, U_r yok sayılıyor | 3.6.7 düzeltilmiş hali | Doğru yöntemi kullanıyoruz; hata geri getirilmedi | Set başına ±5–13 puan değişebilir (Livernoche vd. 2024'te ECOD +8.8/+13.5). Beklentide ek pay var |
| P4 | DeepSVDD | pyod 0.9.8 keras (l2 aktivite 0.1, lr 1e-3) | pyod 3.6.7 torch (weight_decay 5e-7, lr 1e-4), `n_features` zorunlu | Keras sürümü artık yok | **Çıpa yok.** Dumanda 76.0, D4'te aynı setler 52.0. Yeni uygulama belirgin biçimde daha iyi. Kapıda yalnız işaret ve çökme denetimi yapılıyor |
| P5 | DAGMM cihazı | CPU (`get_device(gpu_specific=False)`) | **CPU** | ADBench ile aynı. GPU ölçümü 2× yavaş ve sayısal olarak sapıyor (83.0 / 76.8, D4 77.0) | Yok |
| P6 | CV/NLP seed'leri | Yalnız seed 1 ("computational cost") | Seed 1–5 (kendi split'leriyle) | Seçicilerin seed varyansı için | Beklenen değer aynı, varyans daha düşük. Kapı karşılaştırmasında seed {1,2,3} kullanılır |
| P7 | Seed sayısı | 3 ({1,2,3}) | 5 ({1..5}) | Konu kartı 5 seed istiyor | `replikasyon_kapisi.py` bütün seed'leri ortalar. 3 seed'lik değer `havuz_topla.py --seedler 1,2,3` ile ayrıca raporlanır |
| P8 | Split eşdeğerliği | sklearn 0.20 `train_test_split(X, y, stratify=y)` | Aynı mantık, sklearn 1.9.1 (K2 `splitler.py`) | — | `StratifiedShuffleSplit` RNG tüketiminin sürümler arasında aynı olduğu **varsayım** (K2 açık sorun 5). Duman hücreleri D4 ile 1 puan içinde (IForest cardio 93.24/93.19, thyroid 98.41/98.30) ve bu varsayımla tutarlı |
| P9 | Zaman sınırı | Yok (ADBench her hücreyi koştu; D4'te COF ve SOD dahil boş hücre yok) | Hücre düzeyinde yok. Satır düzeyinde `kosum.py --kural sabit_sn=3600` (progress 1 saat ilerlemezse öldürür) | Termal bekçi süreçleri askıya alabildiği için duvar-saati zaman aşımı konmadı | Eksik hücre yalnız hata olursa oluşur (NaN + neden) |
| P10 | Hata davranışı | `except → NaN` | Aynı. Ayrıca sonlu olmayan skor da NaN sayılır | — | DAGMM'nin ADBench'te N/A olduğu 7 sette biz değer üretebiliriz. Ortalamalar geçerli birimler üzerinden alınır |

Yamalar ve diff'ler için: `rakip/YAMALAR.md`.

## 4. Doğrulama sonuçları (foreground duman, damgalı)
**Çıpa:** `notlar/cipa-dogrulama.md`. PDF ile 2×798 hücre karşılaştırıldı, fark yok. IForest 73.91/34.70, kâhin 80.27/44.14 değişmedi. DAGMM N/A sayısı 9'dan 7'ye düzeltildi.

**Havuz dumanı** (glass, cardio, thyroid × 14 detektör × seed 1, 2 = 28 koşum, hepsi rc=0; `sonuclar/havuz_duman/ozet.md`). AUCROC, iki seed ortalaması, bizim / D4 aynı setler:

IForest 89.84/89.54 · CBLOF 88.07/89.20 · PCA 84.23/86.06 · HBOS 86.15/85.84 · COPOD 86.14/86.36 · KNN 83.91/84.95 · SOD 79.00/79.81 · LODA 78.17/79.26 · COF 76.76/78.17 · LOF 73.61/74.13 · OCSVM 70.79/72.40 · DAGMM 77.96/76.95 · **ECOD 85.25/89.31 (P3)** · **DeepSVDD 76.05/52.03 (P4)**.

Sıra korelasyonu Spearman ρ = 0.94. Kâhin 93.95 / lit 92.26.

**Seed bağlılığı (R5):** split seed'i sabitken model seed'i değiştirildiğinde IForest, LODA, CBLOF, DeepSVDD ve DAGMM skorları değişiyor; aynı seed iki kez koşulduğunda skorlar bit-bit aynı. OCSVM beklendiği gibi deterministik. Farklı seed'ler bütün kollarda farklı sonuç veriyor (split de seed'e bağlı).

**Seçici dumanı** (sahte matris: duman havuzunun 3 dosyası × 12 bootstrap alt-örneği = 36 sözde veri seti, 3 aile-LODO katlaması, seed 1, hedef AUCPR; hepsi rc=0):
| Seçici | val_aucroc | val_aucpr | süre |
|---|---|---|---|
| SBD | 86.03 | 40.42 | 2.7 s |
| ELECT (MetaEns-port, üretim modu) | 83.42 | 32.95 | 4.3 s |
| MetaEns (+ELECT birincil) | 86.82 | 32.33 | 206 s (ort. topluluk 5.8 detektör) |
| MetaOD (katlama içi yeniden eğitim, n_factors = min(30, n_train) = 20) | 76.41 | 18.26 | 227 s |
| Kâhin | 94.38 | 60.24 | — |

Bu sayılar yalnız kod yolunun çalıştığını gösteriyor. 3 aile üzerinde bilimsel bir anlamları yok.

## 5. Kuyruklar (yazıldı, BAŞLATILMADI; kosum-izleme K1)
| Kuyruk | Satır | Aşamalar | Komut | Önerilen | Tahmini duvar süresi |
|---|---|---|---|---|---|
| `k3-havuz-cpu` | 96 | a1: 12 (duman, 3 set × 12 detektör × s1) · a2: 24 (ön-uçuş, 10 birim × 12 × s1,2) · a3: 60 (57 birim / 121 dosya × 12 × s1–5) | `rakip_kos.py --split adbench --cihaz cpu` | `kos --kademeli --paralel 12` | a1 <1 dk · a2 ~30 dk (COF belirliyor) · a3 **~3.5–4.5 saat** (COF satırı başına ~3.5 sa, 5 satır paralel; diğer 55 satır ~3.5 CPU-sa). Toplam ~4–5 sa |
| `k3-havuz-derin` (istenen "k3-havuz-gpu" yerine) | 16 | a1: 2 · a2: 4 · a3: 10 (DeepSVDD, DAGMM × s1–5) | `rakip_kos.py --cihaz cpu` | `kos --kademeli --paralel 3`, cpu kuyruğuyla eşzamanlı (12+3 = 15 süreç / 16 iş parçacığı) | a3 satırı başına ~20–25 dk → ~1.5 sa |

**Neden GPU kuyruğu yok:** pyod 3.6.7 DeepSVDD modeli cihaza taşımıyor (yalnız CPU). ADBench DAGMM'yi CPU'da koştu ve GPU'da hem 2× yavaş hem sayısal olarak sapıyor (P5). GPU bu havuzda kullanılmıyor.

**Bellek:** COF 'fast' n×n mesafe matrisi kuruyor (7000² × 8 B ≈ 0.4 GB, argsort ile ~1 GB/süreç). Aynı anda 5 COF süreci ≈ 5–6 GB, diğerleri <1 GB/süreç. Toplam <16 GB, 32 GB sınırının altında. census (299k×500, 1.2 GB) önbellekten 10k satır olarak okunuyor.

**Ön-kayıtlı beklentiler:** `kuyruk/k3-havuz-cpu.beklenti.json`, `kuyruk/k3-havuz-derin.beklenti.json` (`scripts/beklenti_yaz.py` ile koşumlardan önce üretildi).
- Toleranslar: T57 = 1.5 (literatur-cipa §1.5). k birimlik alt kümede T57·√(57/k): ön-uçuşta 3.58, dumanda 6.5.
- Ek paylar: ECOD/COPOD (P3) +4.5, LODA ×1.6, DAGMM +6.
- DeepSVDD için çıpa yok, yalnız [45, 95] denetimi (P4).
- Mekanik kurallar: sonlu, [0,100], seed'ler farklı, kollar farklı, süre aralığı.
- Not: beklentiden önce, zamanlama ölçümü için yalnız census seed 1 tüm detektörlerde görüldü. Toleranslar bu ölçümden türetilmedi.
- Canlı kural (`--kural`): `nan_kes`, `sabit_sn = 3600`. Tam aşamada 60 dosyadan sonra yürüyen AUCROC < 40 ise öldürür; bu işaret ters dönmesini yakalar.

**Bootstrap'sız split (`--split tekrarsiz`) kuyruğa ALINMADI.** Köprü bunu destekliyor; protokol kararı kullanıcıda.

## 6. Kapı için önerilen argümanlar (kuyruklar bitince şef koşar)
```bash
# Kapı 1: IForest AUCROC (varyant adı = detektör adı; yalnız aşama 3 koşumları bu adı taşır)
python SK/replikasyon_kapisi.py --kok WS --metrik val_aucroc --yon max --baseline IForest --lit 73.91 --lit-ust 73.91 --tolerans 1.5 --kaynak "Han vd. 2022 (ADBench), Ek Tablo D4 (arXiv v2 s.37), IForest, 57 set ortalaması (PDF ile doğrulandı), %70/30 tabakalı, varsayılan HP; bizde pyod 3.6.7, 5 seed"
# Kapı 2: IForest AUCPR
python SK/replikasyon_kapisi.py --kok WS --metrik val_aucpr --yon max --baseline IForest --lit 34.70 --lit-ust 34.70 --tolerans 2.0 --kaynak "Han vd. 2022 (ADBench), Ek Tablo D5 (arXiv v2 s.38), IForest, 57 set ortalaması (PDF ile doğrulandı)"
# Kapı 3: kâhin (önce topla ve kahin14 varyantı olarak damgala; tek değer olduğu için --min-seed 1)
python araclar/kosum.py --kok . --varyant kahin14 --seed 123 -- env/.venv/Scripts/python.exe scripts/havuz_topla.py --seedler 1,2,3 --out "{RUN_DIR}/metrics.json"
python SK/replikasyon_kapisi.py --kok WS --metrik val_aucroc --yon max --baseline kahin14 --min-seed 1 --lit 80.27 --lit-ust 80.27 --tolerans 1.5 --kaynak "Han vd. 2022 (ADBench), Ek Tablo D4, birim başına 14 detektörün maksimumu (hücre = 3 seed ortalaması), 57 set ortalaması"
```
- Kapı 3, ECOD/COPOD (P3) ve özellikle DeepSVDD (P4) farklarından etkilenebilir. DeepSVDD bizde çok daha iyi olduğu için kâhin yukarı kayabilir.
- Duyarlılık için `havuz_topla.py` 12 detektörlük kâhini de verebiliyor (lit 80.16).
- Nitel ölçütler (literatur-cipa §1.5 (a)–(c)) `sonuclar/havuz/ozet.md`'de: Spearman sıra korelasyonu, |Δ|>5 hücreleri, Friedman p-değeri.

## 7. Seçici köprüsü: `scripts/secici_kos.py`
- Girdi: `sonuclar/havuz/skor_indeksi.json` (`havuz_topla.py` üretir).
- Dış döngü `data/splits/meta_lodo.json` aileleri üzerinden kuruluyor (`--katlama birincil` 48, `kaba` 39). Meta-örnek = dosya (121); sonuç birime (57) ortalanıyor.
- `--hedef aucpr|aucroc`. MetaEns her durumda AP ile eğitiliyor (kendi tasarımı).
- Çıktılar: `secimler.csv` (katlama, dosya, seçim, aucroc, aucpr, kâhin), `metrics.json` (`val_aucroc`, `val_aucpr`, `val_kahin_*`, `val_regret_*`, `ort_topluluk_boyu`).
- **MetaOD'un önceden eğitilmiş modeli KULLANILMIYOR.** Model her katlamada eğitim aileleriyle yeniden eğitiliyor.
- **Eksik skor maskelemesi (YAMALAR.md Y9/Y9b, 2026-10-28):** Dosyalar detektörlerin **birleşiminden** yükleniyor, hiçbir dosya düşmüyor. Bir dosyada skoru olmayan ya da sonlu olmayan skor içeren detektör **yalnız o dosyanın** aday kümesinden çıkıyor. Bu durumlar DAGMM'nin 7 N/A seti, SpamBase'teki 1 sonlu olmayan skor ve CBLOF'un kümeleme hatası. Eğitimde maskeli hücre o dosyada en kötü sırada sayılıyor (SBD: −inf; MetaOD/ELECT: 0; MetaEns: sabit sütunun AP'si 0). Seçim anında maskeli detektör seçilemiyor. Kâhin de aynı maskeyle hesaplanıyor. `metrics.json` `n_dosya`/`n_birim` alanlarını taşıyor; tam koşumda **121/57** olmalı (beklenti dosyasına mekanik kural olarak eklenmeli).
- Yalnız duman için bayraklar: `--katlamalar`, `--duman-egitim-dmax`, `--duman-egitim-siniri`. Tam koşum satırlarında **kullanılmaz**. Kullanıldıklarında değerleri metrics.json'a yazılıyor.
- **Y9 dumanı (gerçek havuz, 13 detektör):**
  - SBD, 5 seed × 48 katlama: her seed'de 121/121 dosya, 57/57 birim. AUCPR 30.70 / 33.28 / 35.43 / 34.63 / 30.49, ortalama **32.91 ± 2.25** (hata-analizi.md LODO-SBD 32.89). Fark yalnız vowels (s1) ve Waveform (s5) birimlerinden geliyor: eski hesapta seçilen CBLOF orada NaN olduğu için bu birimler düşüyordu.
  - Karşılaştırma için eski kesişim kuralı 113–114 dosya ve 49–50 birim değerlendiriyordu. Maskeli dosyaları dışlayan yeniden hesapta kâhin ~42–43 çıkıyor, maskeli kuralla ~45.7. Yani eski kural kâhini düşürüyor ve birim kümesini seed'e göre değiştiriyordu.
  - ELECT ve MetaEns 3 maskeli katlamada (kddcup99, wisconsin_breast, vowels) rc=0, 7/7 dosya. MetaOD hesabı 299 s'de bitirdi ama damgası rc=98 (5 dk sınırı süreç çıkışında doldu).

**Tam koşum kuyruğu bu turda yazılmadı** (havuz matrisi henüz yok). Maliyet riski aşağıda.

## 8. Süre ve donanım (R6)
- Foreground duman: 32 damgalı koşum, toplam **618 s** (havuz 28 × 4–15 s; seçici 4 koşum, en uzunu MetaOD 227 s).
- Zamanlama ölçümleri (census, n_train 7000, d 500, tek iş parçacığı): IForest 0.2 s · PCA 1.1 · LODA 0.1 · COPOD/ECOD 1.3 · KNN 1.3 · LOF 1.4 · HBOS 2.6 · CBLOF 2.8 · OCSVM 8.4 · SOD 11 · DAGMM (CPU) 16.6 · DeepSVDD 18.5 · **COF 229 s**.
- Tam havuzun tahmini maliyeti: CPU kuyruğu ~21 CPU-saat, derin kuyruk ~3.6 CPU-saat.
- **Y9 dumanı (2026-10-28):**
  - SBD: 5 × ~17 s.
  - ELECT, 3 katlama, tam eğitim (117–120 dosya): 24.8 s.
  - MetaEns, 3 katlama, 12 eğitim dosyası: 144 s.
  - MetaOD, 3 katlama, eğitim d≤100 (~40 dosya): 299 s, rc=98.
  - MetaOD ikinci deneme (d≤30, 20 dosya): erken durma tetiklenmedi, 50 iterasyon sürdü, 1. katlamada 300 s sınırına takıldı (rc=98, metrik yok).
- **MetaOD maliyet ölçümleri (tek iş parçacığı):**
  - `generate_meta_features`: census (7000×500) 130.6 s; census'ta 300 satıra inince bile 85 s, yani maliyet d ile büyüyor. Karşılaştırma: backdoor (7000×196) 19.8 s, fraud (7000×29) 1.0 s.
  - 121 dosyanın 76'sı d ≥ 500 (CV/NLP gömmeleri).
  - `MetaODClass.train`: iterasyon başına ~5 s (RF 100 ağaç × n_factors çıktı, n_jobs=4). Erken durma 6–50 iterasyonda geliyor.
  - Seed başına kaba tahmin: meta-öznitelikler ~1.5–3 saat (seed'e özgü X_train), eğitim ~1–3 saat.

## 9. Açık riskler
1. **MetaEns maliyeti:** aday sıralaması katlama başına O(D²·m). Duman 24 eğitim setinde katlama başına ~60 s sürdü. 121 dosya ve 48 katlamada seed başına **~15–20 CPU-saat** sürebilir (kaba tahmin, D² ölçeklemesi). Seçenekler: katlama düzeyinde paralellik için köprüye `--katlama-dilim` eklemek, ya da MetaEns'i kaba (39) katlamada koşmak. Karar şefte/kullanıcıda.
2. **MetaOD `n_factors=30`, 14 detektörlük havuzda:** resmî ayar 302 modellik havuz için. 14 öğede matris ayrıştırması fazla parametreli. Ayar resmî değerde bırakıldı. Havuz büyürse (HP ızgarası) daha anlamlı olur.
3. **P3/P4** kâhin kapısını ve detektör sıralamasını kaydırabilir. Kapı 1 ve 2 (IForest) bunlardan etkilenmez.
4. **Split RNG eşdeğerliği** (P8) bir varsayım. Hücre düzeyinde |Δ|>5 sapmalar çıkarsa ilk bakılacak yer burası.
5. Termal bekçi süreçleri askıya alırsa COF satırları 3.5 saatin üstüne çıkabilir. `sabit_sn = 3600` bir askıya alma bir saati geçerse koşumu öldürür (rc=95). O durumda yalnız ilgili satırlar `<ad>-tekrar` kuyruğuyla yeniden koşulur.
6. ADBench'in yarı-denetimli ve denetimli modelleri (TF/keras) kurulmadı. Kapsam dışı (konu kartı: yalnız denetimsiz havuz).
7. **Y9 kalan riskleri:**
   - (a) ELECT ve MetaEns'in birincil seçicisi, maskeli dosyada alt havuzda (12 detektör) ayrı eğitilmiş bir ELECT kullanıyor, yani aynı katlamadaki diğer dosyalardan farklı bir model.
   - (b) MetaEns'te maskeli ortak listeden sonradan çıkarılıyor; o ortak yerine başka ortak aranmıyor. Dumanda bu hiç olmadı (`sayac_metaens_maskeli_ortak_cikarildi` = 0).
   - (c) Y9b'nin "sabit sütun → AP 0" kuralı gerçek bir sabit detektörü de etkilerdi. Şu an böyle bir sütun yok (`n_sabit_gercek_sutun` = 0); COF eklendiğinde yeniden denetlenmeli.
   - (d) `hata_kirilim.py`'nin LODO-SBD'si hâlâ eski NaN kuralını kullanıyor: seçilen detektör NaN ise birim düşüyor. Etki ≤0.35 puan/seed, ortalamada 0.01.
8. **MetaOD meta-öznitelik maliyeti:** Bkz. §8. K4 kuyruğundan önce meta-özniteliklerin (seed, split, dosya) başına diske önbelleklenmesi önerilir. Yalnız X_train'e bağlı ve deterministik oldukları için 48 katlama ve tekrar koşumlar arasında paylaşılabilirler.

## 10. K4 tur 1: ana protokol havuzu ve seçici kuyrukları (deney-yurutucu, 2026-10-28; BAŞLATILMADI)

Kullanıcı kararları (2026-10-28 sabah):
- Ana protokol `--split tekrarsiz` (bootstrap yok). ADBench birebir protokolü yalnız duyarlılık için.
- Pahalı rakipler 5 seed ile koşulacak: MetaEns katlama-paralel, MetaOD meta-öznitelik önbelleğiyle.
- "40 saat" duvar saati.

Köprü eklemelerinin diff'leri ve doğrulamaları YAMALAR.md'de (Y10 ve "K4 köprü eklemeleri"). Varyant betikleri `varyantlar/tur1/`, `varyantlar/H00-sizinti/`.

| Kuyruk | Satır (a1/a2/a3) | Ne | Önkoşul | Önerilen | Tahmini duvar |
|---|---|---|---|---|---|
| `k3-havuz-nb` | 150 (15/30/105) | 14 detektör × seed 1–5, split tekrarsiz. COF 8 dosya-dilimi × 5 seed (`scripts/planlar/COF_tekrarsiz_tam_d8.json`, LPT dengeli, dilim başına ~55 dk) | yok | `kos --kademeli --paralel 11` (ADBench COF'u 5 çekirdekte ~10:30'a kadar sürüyor); daha sonra başlatılırsa 15 | a1 ~2 dk · a2 ~45 dk · a3 ~4–5 sa (~55 CPU-sa: COF ~37–40, diğerleri ~18) |
| `tur1-nb` | 305 (31/66/208) | Ana protokol. Kollar: R1-sira, R1-skor, ENS-z, ENS-sira, H01, H02, H03 × 2 hedef; ELECT × 2; MetaOD-48 × 2 (4 dilim + birleştirme); H00 ucuz kollar (R1-sira, R1-skor, ELECT × LOOd/LOOb × 2 hedef); MF ön-doldurma. Aşama 2'de MetaEns (2 tam katlama), MetaOD (6 katlama), H00-MetaOD-LOOd (10 katlama) süre ölçümü | `k3-havuz-nb` bitti **ve** `havuz_topla.py --kuyruklar k3-havuz-nb --asama 3 --ek _nb --split tekrarsiz --seedler 1,2,3,4,5 --cikti sonuclar/havuz_nb` + `havuz_karsilastir.py` (rc=0) | `--paralel 14` | a1 ~5 dk · a2 ~1–1.5 sa · a3 ~2.5–4 sa (MetaOD-48 ~27–40 CPU-sa + MF ~6–9 + ucuzlar ~3) |
| `tur1-nb-metaens` | 45 (5 seed × 8 dilim + 5 birleştirme) | MetaEns tam (AP ile eğitilir; hedef bağımsız) | `tur1-nb` aşama 2 geçti | `--paralel 14` | katlama başına 5–25 dk × 240 katlama → 20–100 CPU-sa → **~1.5–7 sa** (aşama-2 ölçümüyle kesinleşir) |
| `tur1-nb-metaens-3s` | 27 | Aynısı, seed 1–3 (M5 alt sınırı) | aynı; **ikisinden yalnız biri** | 14 | %60'ı |
| `tur1-nb-h00-metaod` | 70 | H00 MetaOD LOOd (8 dilim) + LOOb (4 dilim) × 5 seed, aucpr | `tur1-nb` aşama 2; kart K1 ≤ 36 CPU-sa | 14 | ~60 CPU-sa → ~4.5 sa |
| `tur1-nb-h00-metaod-k1` | 27 | Kart K1 tetiklenirse: LOOd seed 1–3 | aynı | 14 | ~25 CPU-sa → ~2 sa |
| `tur1-adbench` | 214 (23/46/145) | Duyarlılık: ucuz kollar + ELECT + H00 ucuz + R1-sira13 tekrar kontrolü (`--haric COF`, beklenti 32.91 ± 0.3) | ADBench COF bitti **ve** `havuz_topla.py --kuyruklar k3-havuz-cpu-v2,k3-havuz-derin --asama 3 --seedler 1,2,3,4,5 --cikti sonuclar/havuz` yeniden koşuldu (14 detektör) | 14 | ~30 dk |
| `tur1-adbench-pahali` | 125 | Duyarlılık için MetaOD-48 × 2 hedef + MetaEns × 5 seed | bütçe kararı | 14 | ~57–155 CPU-sa → 4–11 sa |

**Bellek:**
- Seçici süreci ~0.5–1 GB (14 detektörün skor matrisleri). 14 süreç yaklaşık 14 GB.
- COF (tekrarsız) dilim süreci ~1 GB.
- Toplam 32 GB altında.

**İş parçacığı:**
- Bütün köprüler OMP/MKL=1.
- MetaOD RF n_jobs=1 (Y10). Daha önce 4'tü, paralel kuyrukta aşırı abonelik oluşuyordu.

**Sıralama bağımlılığı:**
```
k3-havuz-nb → havuz_topla(nb) + havuz_karsilastir → tur1-nb (a1 → a2 → a3)
                                                  └→ a2 bitince: tur1-nb-metaens(-3s) + tur1-nb-h00-metaod(-k1)
k3-havuz-cpu-v2 (COF) → havuz_topla(adbench, 14) → tur1-adbench [→ tur1-adbench-pahali]
```

**Aşama kapıları** (ön-kayıtlı `kuyruk/<ad>.beklenti.json`):
- **k3-havuz-nb:**
  - Mekanik kurallar.
  - Aşama 1: IForest duman ∈ [71.3, 100].
  - Aşama 2: 13 detektörün ön-uçuş ortalaması, ADBench bölmesinin ölçülmüş ön-uçuş ortalamasının ±4.0 içinde olmalı. Gerekçe: 10 birimin 8'inde bölme bit-eşit. Pima ve wine için Hanley–McNeil SE, ±3σ.
  - Aşama 3 (şef kontrolü): IForest_nb ∈ 73.88 ± 2.35.
- **tur1-*:** metrik `val_hedef`.
  - Mekanik kurallar: `kapsam_hatasi = 0`, `n_dosya_kayip = 0`, seed'ler farklı.
  - Kart İNCELE eşikleri `tavan` kuralı olarak: +5 AUCPR / +3 AUCROC; H03 için +1.
  - Ters-yön sınırları `yon_vs` kuralı olarak (aşama 2, 2 seed, tam katlama).
  - H00 şişmesi > +5 ya da < −1.5 ise İNCELE.
  - Aşama 3: `n_dosya = 121`, `n_birim = 57`, kapatılan açık ≤ 0.5.
  - `kollar_farkli` bilerek kapalı: H03 ≡ R1-skor gibi eşitlikler kart-öldürme sonucudur, kod hatası değil.

**Açık riskler (K4):**
1. **MetaEns tam-eğitim katlama süresi ölçülmedi.** Duman verisi: 12/30/45 eğitim dosyasında katlama başına ~40/94/150 s. 117 dosyada 5–25 dk bekleniyor. Aşama 2 bunu ölçüyor. Şef 5 ya da 3 seed kuyruğunu buna göre seçer.
2. **MetaOD tam-eğitim katlama süresi.** d≤30 ile 30 dosyada, RF n_jobs=1, 50 iterasyon: ~140 s. Tam eğitimde 200–300 s varsayıldı. H00 K1'in tetiklenmesi olası.
3. **COF ADBench havuzu** 08:51'de 106/121'deydi (MNIST-C dosyası başına ~10 dk). Bitiş tahmini ~10:30. Durum notundaki "~08:00" tahmini tutmadı.
4. **Kısa yol (uygulanmadı, öneri):** 121 dosyanın 93'ünde tekrarsız bölme ADBench bölmesiyle indeks düzeyinde aynı, ve dumanda bit-eşitlik doğrulandı. Bu yüzden `k3-havuz-nb` yalnız değişen 14 birimle (28 dosya, COF dahil hepsi küçük) koşulup kalan hücreler ADBench havuzundan alınabilirdi. Kazanç: ~55 CPU-sa ve ~4 sa duvar. Gereken iş: havuz_topla'ya `--taban` birleştirmesi ve bit-eşitlik denetimi, yaklaşık 30–45 dk. Kullanıcı kararı.

### 10.1 Ana havuz için kısa yol (`k3-havuz-nb-kisa`)
Şef kararı 2026-10-28; §10 risk 4 onaylandı. **`k3-havuz-nb` arşivde kalıyor ve koşulmayacak.**

**Yöntem:**
- Tekrarsız bölme yalnız n<1000 olan 28 dosyada ADBench bölmesinden farklı. Bu dosyalar 14 birimde: 20news, Hepatitis, Ionosphere, Lymphography, MVTec-AD, Pima, Stamps, WBC, WDBC, WPBC, breastw, glass, vertebral, wine. Kalan 93 dosyada iki bölmenin train/test indeksleri 5 seed'in hepsinde aynı (`data/splits`).
- `rakip_kos.hucre()` her dosyada `set_seed(seed)` çağırıyor. Dolayısıyla bir dosyanın skoru yalnız (detektör, dosya verisi, seed)'e bağlı.
- Bu yüzden yalnız 14 birim koşuluyor: 33 dosya, çünkü 20news'in 6 dosyasından 5'i değişmiyor ama birim tutarlılığı için birim bütün olarak koşuluyor. 14 detektör × seed 1–5. COF 2 dosya-dilimiyle (`scripts/planlar/COF_tekrarsiz_degisen14_d2.json`).
- Kalan 88 dosyanın hücreleri ADBench havuzundan alınıyor: aynı detektör ve seed, k3-havuz-cpu-v2 ve k3-havuz-derin aşama-3 koşumları.

**Birleştirme:** `havuz_topla.py --taban-kuyruklar` (birleştirme kodu ve doğrulamalar YAMALAR.md "Kısa yol" notunda).

**Bit-eşitlik önkoşulu:** `scripts/bit_esitlik_denetimi.py`, foreground ve damgalı.
- Yol: rakip_kos'un kendi `hucre()`'si, tekrarsız `H.veri` ile.
- Karşılaştırma: ADBench koşumunun `skorlar.npz`'siyle `np.array_equal`. Ayrıca test_idx ve X_train eşitliği assert ediliyor.
- Dosyalar: değişmeyen dosyalardan tohum 20261028 ile 6 dosya; şartlar en az 1 CV, 1 NLP, 1 büyük-n Classical.
  - FashionMNIST_9 (CV), imdb (NLP), 9_census (n=299k), 1_ALOI (n=49k), 16_http (n=567k), 31_satimage-2.
  - COF için 40_vowels (küçük, değişmeyen).

| detektör | bit-eşit / hücre | seed |
|---|---|---|
| PCA, OCSVM, LOF, CBLOF, HBOS, KNN, SOD, COPOD, ECOD, DeepSVDD, LODA, IForest | her biri 12/12 | 1, 3 |
| DAGMM | 12/12 (16_http'de iki bölmede de cholesky hatası, eşit sayıldı) | 1, 3 |
| COF | 2/2 | 1, 2 |

- **Toplam 158/158.** Hiçbir detektör için kısa yol iptal edilmedi.
- COF seed 3 için ADBench referansı tam koşum bitince oluşacak. Seed 3–5, aşama-4 satırında aynı betikle denetleniyor.
- Koşumlar: `runs/20261028-085556_bit_esitlik_kisayol_s1`, `runs/20261028-085923_bit_esitlik_kisayol_s3`, `runs/20261028-090236_bit_esitlik_kisayol_COF_s2`.
- İlk deneme `runs/20261028-085526_bit_esitlik_kisayol_s1` rc=1 verdi. Neden: ADBench'te hata veren hücrenin (DAGMM/16_http) referansı "yok" olarak ele alınmıyordu. Betik düzeltildi, koşum tekrarlandı.

**`k3-havuz-nb-kisa`: 121 satır (a1 15 / a2 30 / a3 75 / a4 1)**
- **a1:** duman (glass değişir; cardio ve thyroid değişmez).
- **a2:** ön-uçuş, Pima, wine, 20news, Hepatitis × seed 1,2.
- **a3:** 14 birim × 14 detektör × seed 1–5. Aşama 3→4 kapısı otomatik.
- **a4:** `scripts/kisa_yol_birlestir.py`. Sırasıyla:
  - ADBench `k3-havuz-cpu-v2` kuyruk damgasını bekler (≤300 dk).
  - COF bit-eşitliğini seed 3–5'te denetler.
  - `havuz_topla` taban birleştirmesini yapar ve `sonuclar/havuz_nb`'ye yazar (`--beklenen-hucre 8470`).
  - `havuz_karsilastir` çalıştırır.
  - Hücre sayılarını assert eder: toplam 8470, ADBench'ten 88 × 14 × 5 = 6160, nb 33 × 14 × 5 = 2310.

**Beklenti** (`kuyruk/k3-havuz-nb-kisa.beklenti.json`):
- **a4 kuralları:** `n_nan_ozdes = 28`. Bunlar ADBench havuzunda da boş olan hücreler: değişmeyen dosyalarda DAGMM 26, CBLOF 2, COF 0 bekleniyor. `n_nan_nb ≤ 200`. `cof_bit_farkli = 0`.
- **a2 aralıkları:** ADBench bölmesinin aynı 4 birimdeki değeri ± 3σ (Hanley–McNeil). DAGMM için aralık yok.
- **a3 aralığı:** IForest_nbk, aynı 14 birimde ADBench değeri 76.98 ± 3.44 içinde olmalı.

**Önerilen çalıştırma:** `kos --kademeli --paralel 11`. ADBench COF ~10:30'a kadar 5 çekirdek kullanıyor.

**Tahmini süre:**
- a1 ~2 dk, a2 ~10 dk, a3 ~15–25 dk (~2 CPU-sa; DAGMM ve DeepSVDD en uzunu).
- a4, ADBench COF bitince (~10:30) ~5 dk.
- Toplam: başlangıç +30 dk ya da ~10:35, hangisi geç gelirse.
- Kazanç: tam `k3-havuz-nb`'ye göre ~55 CPU-sa ve ~4.5 sa duvar.

**Bulgu: DAGMM tekrarsız küçük setlerde sık çöküyor.**
- Foreground dumanda, seed 1, değişen 33 dosyanın 18'inde `_LinAlgError: cholesky` ya da `ZeroDivisionError` alındı.
- ADBench bölmesinde bu dosyalardan yalnız WBC ve breastw hata vermişti. Bootstrap, n'yi 1000'e çıkararak bunu gizliyordu.
- Y9 maskelemesi dosyaları tutuyor; DAGMM o dosyalarda aday olmuyor. Ana havuzda maskeli hücre sayısı artacak (5 seed'de ~90).
- Kâhin ve seçici sonuçlarında DeepSVDD'siz duyarlılık satırının yanında bu da not edilmeli.

**Pahalı kollar için şef kararı (2026-10-28):**
- `tur1-nb-metaens` (5 seed) KOŞULACAK.
- `tur1-nb-h00-metaod-k1` (kart K1) KOŞULACAK.
- `tur1-nb-metaens-3s`, `tur1-nb-h00-metaod` ve `tur1-adbench-pahali` KOŞULMAYACAK; kuyruk dosyalarının baş notları buna göre işaretlendi.
- `tur1-nb`, `k3-havuz-nb-kisa` aşama 4 rc=0 bitince başlar.

### 10.2 tur1-nb-v3 (2026-10-28 ~12:30): kullanıcı onaylı protokol sapması
**Neden:** `tur1-nb-v2` aşama 2'de AUCROC tavanlarına takılıp durdu. İNCELE #2 raporu: `sonuclar/incele-tur1-nb-asama2.md`.
- Kod hatası ya da sızıntı bulunmadı.
- AUCROC tavanları ADBench havuzundan türetilmişti. Ana havuzda (tekrarsız) R1-skor ve R1-sira AUCROC'ta zayıf ve kararsız referanslar.

**Değişiklikler:**
- Yeni kol `SabitIF`: her dosyada IForest, etiketsiz, seed-eşli (`varyantlar/tur1/tur1_secici.py --yontem SabitIF`). Seed 1 tam koşumu havuzdaki IForest ortalamasını birebir veriyor (74.551 / 35.0793).
- Kısmi koşumlar:
  - `metrics.json`'a yeni alanlar: `kismi_katlama`, `n_katlama_degerlendirilen`, `n_dosya_degerlendirilen`. secici_kos, tur1_secici ve secici_dilim_birlestir bunları yazıyor.
  - v3 kuyruğunda kısmi satırların varyant adı `_kismi` ekiyle bitiyor. Toplam 40 satır: aşama 1'in bütün katlama-sınırlı satırları; aşama 2'de MetaEns (2 katlama), MetaOD (6 katlama) ve H00-MetaOD-LOOd (10 katlama) satırları ile bunların dilim ve birleştirme satırları.
- Kuyruk `tur1-nb-v3`: 321 satır (a1 33 / a2 70 / a3 218). Tanım: `tur1-nb-v2` satırları + SabitIF × 2 hedef × aşama 1/2/3. Birleştirme satırları `--kuyruk tur1-nb-v3` ile.
- Beklenti v3 (eşik sayıları değişmedi):
  - Yeni bağlayıcı tavanlar:
    - H01_roc ve H03_roc için +3.0 / +1.0 AUCROC tavanları SabitIF_roc'a karşı.
    - H01_pr için SabitIF_pr'ye karşı +5 AUCPR tavanı.
  - `isaretle` (UYARI, durdurmaz):
    - R1-skor/R1-sira referanslı AUCROC tavanları (H01, H02, H03, ELECT, MetaOD).
    - H02_pr – R1-skor_pr yön kuralı.
  - AYNEN bağlayıcı kalanlar:
    - AUCPR +5 tavanları (R1-skor, R1-sira).
    - Aşama 3'te kapatılan açık ≤ 0.5.
    - H00 şişme kuralları.
    - Mekanik kurallar.
- Regresyon (havuz_nb, seed 1, tam katlama): R1-sira, R1-skor, ENS-z, ENS-sira, H01, H02, H03 (iki hedef) ve ELECT_pr. Seçimler ve `val_*` v2 aşama-2 koşumlarıyla bit-eşit.
- Bağımlılık: `tur1-nb-metaens` (5 seed) ve `tur1-nb-h00-metaod-k1`, `tur1-nb-v3` aşama 2 geçtikten sonra koşar. Bu iki kuyrukta kısmi satır yok.

## 11. K4b tur 2 (deney-yurutucu, 2026-10-28; BAŞLATILMADI)
**Kollar:** `varyantlar/tur2/tur2_secici.py` (README orada). Ebeveyn ENS-z, açık rakip SabitIF; ana havuz `sonuclar/havuz_nb`, duyarlılık `sonuclar/havuz` (14'lü).

| kuyruk | satır (a1/a2/a3) | ne | önkoşul | önerilen | tahmini duvar |
|---|---|---|---|---|---|
| `tur2-nb` | 112 (14/28/70) | H05, H06, H04 × 2 hedef + referanslar ENS-z, SabitIF, R1-skor, R1-sira (`_t2`; tur1-nb-v3 ile bit-eşitlik) | havuz_nb (hazır) | `kos --kademeli --paralel 3` (MetaEns ~22:00'a kadar 13 çekirdek kullanıyor). MetaEns bittiyse 12 | a1 ~2 dk · a2 ~8 dk · a3 ~25–35 dk (paralel 3) |
| `tur2-adbench` | 112 (14/28/70) | aynı kollar, ADBench havuzu (tur1-adbench-v3 ile bit-eşitlik; SabitIF_ab'nin tur-1 karşılığı yok) | sonuclar/havuz 14'lü (hazır) | `--paralel 3` | ~aynı |

**Süre ve bütçe:**
- H05 en uzun kol: koşum başına ~1–5 dk (önbellek, ilk katlamada ~41 s kurulum). Diğer kollar koşum başına ~15–20 s.
- CPU toplamı: ana kuyruk ≈ 1–1.5 CPU-sa, adbench ≈ aynı.
- **H05 bütçe-DUR (kart K5): tetiklenmedi.** Duman ölçümü: 64.6 s (pr) ve 42.8 s (roc), 3 katlama. Kötümser kestirim ≈ 5.5 CPU-sa, gerçekçi ≈ 2.2 CPU-sa; eşik 15 CPU-sa. Kuyrukta H05 (iç aile-LODO) var. H05b (`--h05-ic grup6`) kodu hazır ama kuyrukta değil.

**Beklenti (eşik sınıfları SIRALAMA-tur2 §0; metrik `val_hedef`):**
- **Bağlayıcı:**
  - SabitIF'e göre +5 AUCPR / +3 AUCROC.
  - Karta özgü ENS-z tavanları: H04 +1.5/+1.0, H05 +2.0/+1.3, H06 +1.36/+0.52.
  - R1-skor'a göre +5 AUCPR.
  - Kâhin açığı: `val_closed_gap_IF` ≤ 0.5 (SabitIF paydası, seed başına), `val_closed_gap_R1s_aucpr` ≤ 0.5.
  - H06 tavan payı ≤ 0.5. Ayrıca H06 sonucu dosya×seed tavanını aşarsa satır içinde assert ile düşer.
  - Arıza alarmı: üç kartta ENS-z'ye göre AUCPR ≥ −2.0.
  - Referanslar için `tur1_bit_esit` = 1.
  - Aşama 3'te `n_dosya` = 121, `n_birim` = 57; ayrıca `kapsam_hatasi` = 0.
- **`isaretle` (UYARI, durdurmaz):** R1-sira'ya göre AUCPR +5 (kullanıcı kararı ~15:45) ve R1-skor/R1-sira'ya göre AUCROC +3 (12:30).
- **Kapıya girmeyenler (tahlilde):**
  - R1-skor paydalı AUCROC kâhin açığı (yalnız işaretle; `ikincil_aralik` işaretle desteklemiyor).
  - H04 maliyet katı ≥ 10 (K3; kural H04'e sınırlanamıyor).
  - H04 eşdeğerliği için kesin tek yönlü alt sınır (K1/K2). Kapıda ortalama Δ ≥ −0.5 PR / −0.8 ROC `yon_vs` olarak var: aşama 2'de işaretli, aşama 3'te bağlayıcı.
- `kollar_farkli` yok: H04 pr ve roc kopyaları tasarım gereği bit-eşit.
- **Kâhin açığı (SabitIF paydası):** yeni `secici_metrik.py` alanı `val_closed_gap_IF`. Tur-1 kollarına da ek anahtar olarak yazılıyor; değerleri değişmedi.

## 12. Tur 3 (H07) + K5 hazırlığı (deney-yurutucu, 2026-10-28; BAŞLATILMADI)
| kuyruk | satır (a1/a2/a3) | ne | önerilen | tahmini duvar |
|---|---|---|---|---|
| `tur3-nb` | 66 (10/16/40) | H07 × 2 hedef + H04/ENS-z/SabitIF `_t3` (tur-2 bit-eşitlik) + K4 birim testi (n_kova=10 ≡ H04) | `kos --kademeli --paralel 12` | ~10 dk |
| `tur3-adbench` | 66 (10/16/40) | aynısı, ADBench havuzu | 12 | ~10 dk |
| `k5-ablasyon-nb` | 136 (6/20/110) | (a) plasebo 1001 (tek koşum/seed, ~25 s), (b) iç içe 14 nokta, (c) z_hızlı4, (d) ENS-z13 + H04 (kâhin13), (e) leave-one-in ×4 | 12 | ~15–20 dk |
| `k5-ablasyon-adbench` | 136 (6/20/110) | aynısı, ADBench | 12 | ~15–20 dk |
| `k5-r6-zamanlama` | 3 (1/1/1) | R6 temiz zamanlama (30 + census × 14 × 3 + MetaOD MF + ELECT/MetaEns adımı + P5) | **`--paralel 1`, başka hiçbir kuyruk koşmazken** | duman ~1 dk · ön-uçuş ~20–45 dk · tam ≈ 5 sa (foreground duman projeksiyonu 4.98 sa, kaba) |

**Sıra (plan §Sıra):** tur3-nb, tur3-adbench, k5-ablasyon-nb ve k5-ablasyon-adbench paralel koşabilir. Hepsi bitince ve süreç denetimi temizse `k5-r6-zamanlama` tek başına koşar.
- R6 başlangıçta başka env/.venv python süreci olup olmadığını denetler. Kuyruk ve kosum süreçleri (ataları) hariç tutulur; varsa kapı durdurur.
- Projeksiyon > 7 sa ise aşama kapısı durdurur; o durumda kullanıcıya sorulur.

**Doğrulamalar (2026-10-28, foreground):**
- **H07:**
  - K4: n_kova=10, tur-2 H04 ile bit-eşit (pr/roc); n_kova=1 = bağımsız max.
  - Kova ataması kartla aynı (assert).
  - Maliyet H04 ile aynı.
- **Referanslar:** tur-2 ile bit-eşit.
- **K5:**
  - ic10 ≡ H04 ve ic14 ≡ ENS-z (bit-eşit).
  - Plasebo: 1001 alt küme, H04 alt kümesi eşdeğer (3e-14).
- **R6:** duman rc=0, P1 0 ihlal. Tam aşamanın fonksiyonları (test-zamanı adımları, kol maliyeti, P3) sentetik girdiyle sınandı.
- **Ortak kod:** `secici_metrik.py` ve tur1/tur2 kodu değişmedi. Yeni dosyalar: `varyantlar/tur3/`, `varyantlar/k5/`, `scripts/tur3_k5_kuyruk_yaz.py`.

### 12.1 v2 düzeltmeleri (2026-10-28 ~19:50; arıza: günlük)
**Sorun:** v1 AOM toplaması ve v1 plasebo, H04 ile cebirsel olarak aynıydı ama ≤ 1 ulp farklı skor üretiyordu. ADBench bootstrap kopyalarında bu, eşit skorları bozup AP'yi değiştirdi. K4 testi ve plasebo-H04 kapısı bu yüzden durdu.

**Düzeltme:** iki yol da H04'ün kendi ifadesine (`T2.ens_skor`) bağlandı.

**Doğrulama:**
- ADBench K4 (n_kova=10 ≡ H04): seed 1–5'te bit-eşit.
- v2 kodu, tur3-nb aşama-3 H07 koşumlarını 10/10 bit-eşit üretiyor. tur3-nb geçerli.
- K5 beklentisi: seed başına `delta_*` kuralları kaldırıldı. Plan §0 eşikleri ortalama olarak tanımlıyor; uygulama tahlilde (şef kararı).

**Yeni kuyruklar:**

| kuyruk | satır (a1/a2/a3) |
|---|---|
| `tur3-adbench-v2` | 66 (10/16/40) |
| `k5-ablasyon-nb-v2` | 136 (6/20/110) |
| `k5-ablasyon-adbench-v2` | 136 (6/20/110) |

Hepsi duman aşamasından başlar. Öneri: `--paralel 12`. R6'dan önce koşulur. Eski üç kuyruk geçersiz; tur3-nb geçerli.

## 13. R6 v2 + K5 harici test (deney-yurutucu, 2026-10-29; BAŞLATILMADI)

**R6 v2 (`k5-r6-zamanlama-v2`, 3 satır).** Ön-uçuş P1 ihlalinin kök nedeni: aynı süreçte SOD (pyod, numba) çalıştıktan sonra CBLOF'un KMeans float32 hesabı ≤ 6.4e-7 göreli fark veriyor; AUC değişmiyor. Yeni süreçte bit-eşit; veri, HP, seed ve iş parçacığı yapılandırması aynı. P1 v2 kuralı: bit-eşit VEYA (AUC|Δ| ≤ 1e-9 ve maks|Δ| ≤ rtol·max(|ref|,1)); rtol float32 için 1e-5, float64 için 1e-9. İkinci ısınma dosyası float32 (numba yeniden derlemesi). Duman projeksiyonu 5.23 sa. `--paralel 1`, makinede tek başına koşulur.

**K5 harici test.** Ön-kayıt: `sonuclar/test-protokolu.md`. Üreteç: `scripts/k5_test_kuyruk_yaz.py`.

| kuyruk | satır (a0/a1/a2/a3) | ne | kestirim |
|---|---|---|---|
| `k5-test-havuz` | 120 (1/14/30/75) | a0 `harici_hazirla.py` (bölme, sha, COF planı); 14 det × 61 set × 5 seed, COF 2 dilim | 6–20 CPU-sa, `--paralel 12` ile ~1–2.5 sa |
| `k5-test-secici` | 78 (1/11/11/55) | a0 `harici_topla.py` (P-kapısı: IForest kaybı → DUR); 11 kol-hedef × seed 1–5 | ~3–4 CPU-sa, ~0.5–1 sa |

- Sıra: R6-v2 → k5-test-havuz → k5-test-secici. Seçici a0 havuzun a3 çıktısını okur. R6 ile test aynı anda koşulmaz.
- Beklentiler mekanik: sonlu, [0,100], kapsam, IForest makul aralığı (duman [43.2,100], ön-uçuş [57.0,90.4]; ADBench IForest dağılımından), projeksiyon (havuz ön-uçuş ≤ 820 s, seçici ön-uçuş ≤ 6000 s ≈ 8 sa sınırı). Test sonucuna göre durdurma yok.
- Anahtarlar `test_*`, varyant adları `-test` sonekli. Tahlil: `scripts/analiz/test_tahlil.py` (iskelet, kuyruklar bitince şef koşar).

### 13.1 Düzeltme 1 (2026-10-29 ~00:55): k5-test-havuz a0 stratify hatası
- `odd_DifferentialExpression` (n=104 014, 5 anomali) ADBench'in düzgün 10k alt-örneğinde 0–1 anomaliyle kalıyordu.
- Yeni kural: n>10k için oranı koruyan tabakalı alt-örnek; a_eff<4 olan set dışlanır. Sonuç 60 set, ön-uçuş 9 set, 4200 havuz hücresi.
- `data/harici/splits/` foreground'da yeniden üretildi (60×5, anomalisiz test hücresi 0). Aşama 0 artık byte-eşitlik denetimi yapıyor.
- **Geçerli kuyruklar: `k5-test-havuz-v2` (120) → `k5-test-secici-v2` (78).** `k5-test-havuz` ve `k5-test-secici` geçersiz.
- Protokol: `sonuclar/test-protokolu.md` "Düzeltme 1".
