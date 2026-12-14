# varyantlar/ek_analiz: Ek ön-kayıtlı analizler (ön-kayıt `hipotezler/ek-analiz-onkayit.md`)

Bu deneyler bir "varyant" değil, ön-kayıtlı **yeniden üretim, tanı ve duyarlılık ölçümleri**dir. Ebeveynden farklar:
- **E1:** MetaEns'i kendi verisinde, kendi düzeninde koşar. Tek değişkenler havuz (P297 → D8) ve dış bölme (yayımlanmış LODO → aile-farkında). Bizim protokolümüze dokunmaz.
- **E2:** MetaOD LOO koşumunu BLAS/OpenMP iş parçacığı sayısı 1'e sabitlenmiş olarak tekrarlar. Tek değişken iş parçacığı ortamı.
- **E3:** `makale_lof_doz.py`'yi kod değişikliği olmadan 28 dosyada koşar.
- **E4–E6:** mevcut matris ve koşumlardan analizdir (`scripts/analiz/ek_analiz_*.py`).

## Dosyalar
| dosya | ne |
|---|---|
| `me_kopru.py` | MetaEns köprüsü (yamalar H1–H6, aşağıda) |
| `e1_hazirla.py` | `aile` · `d8` · `etiketsiz` · `onbellek --havuz` · `hepsi` (aşama-0 tek satır, sıralı) |
| `e1_metaens_kendi.py` | `kos --havuz P297\|D8 --bolme lodo\|aile --seed s [--dilim i/N \| --katlamalar ..]` · `birlestir` |
| `tek_is_parcacigi.py` | E2: iş parçacığı ortamını içe aktarmadan önce 1'e sabitler, hedefi `runpy` ile koşar |
| `e2_kontrol.py` | E2 aşama-2 kapısı: T1/T2/R iz ve seçim bit-eşitliği |
| `../../scripts/ek_analiz_kuyruk_yaz.py` | 3 kuyruk + beklenti + `sonuclar/ek_analiz/e3_dosyalar.json` (üzerine yazmaz) |
| `../../scripts/analiz/ek_analiz_e4_sbd_rastgele.py`, `ek_analiz_e5_sizinti_kapi_holm.py`, `ek_analiz_e6_test_kirilim.py`, `ek_analiz_ortak.py` | E4–E6 (foreground, damgalı) |

## Nasıl koşulur
```bash
# kuyruklar (şef başlatır; kosum-izleme K1/K2)
python araclar/kuyruk.py --kok . kos ek-analiz-e3-lof --kademeli --paralel 1
python araclar/kuyruk.py --kok . kos ek-analiz-e2-metaod --kademeli --paralel 12
python araclar/kuyruk.py --kok . kos ek-analiz-e1-metaens --kademeli --paralel 10
# analizler (foreground, <1 dk; E2-b bittikten sonra E5 yeniden koşulursa MetaOD-LOOd1t satırı da dolar)
python araclar/kosum.py --kok . --varyant E5-sizinti-kapi-holm --seed 0 -- <PY> scripts/analiz/ek_analiz_e5_sizinti_kapi_holm.py --out {RUN_DIR}/metrics.json
```

## MetaEns köprü yamaları (rakip kodu DEĞİŞMEZ; `git status` temiz kalır)
- **H1 BASE_PATH.** `utils.core.BASE_PATH` ve içe aktarma anında kopyalayan modüller (`algorithms.*`, `utils.metrics`) `WS/data/metaens_benchmark`'a yönlenir. Veri depo içine konmaz. Önbellek `WS/data/_onbellek/metaens_kendi/`'de.
- **H2 Windows büyük/küçük harf (sessiz veri hatası; önemli).** Depo, dosyayı önce `{ad}_y.csv` / `scores/{ad}.csv`, sonra `{ad}.mat_y.csv` / `{ad}.mat.csv` diye arar. Windows dosya sistemi harfe duyarsızdır, bu yüzden ODDS `glass` için `glass_y.csv` araması DAMI `Glass_y.csv`'yi, `glass.csv` araması `Glass.csv`'yi bulur. Etkilenen setler: annthyroid, arrhythmia, glass, pima, wbc, pendigits. Bu setler sessizce DAMI ikizleriyle değişirdi (glass/Glass ve pima/Pima'da n aynı olduğu için hata da vermezdi). Linux'ta olmaz; yayımlanmış sonuçlar Linux'ta (HPC) üretildi.
  ```diff
  + os.path.exists = _exists_cs   # BASE altındaki yol: dizin listesinde BİREBİR ad varsa True; BASE dışı: aynı
  ```
  Doğrulama: D8 `glass.mat.csv` ile `Glass.csv` artık farklı içerik. (Düzeltmesiz yol ölçülmedi; etkisi bu nedenle sayısallaştırılmadı.)
- **H3 seri havuz.** `compute_results_dataframe`'in `mp.Pool`'u yerine süreç içi seri havuz kullanılır (Y8'in aynısı).
- **H4 ortak sıralamasının ELECT'i.** `_compute_candidate_ranking` içindeki `ELECT(n_selection=1)` depo varsayılan yolunu kullanırdı → `base_path=BASE`, `intermediate_folder=<havuz klasörü>`. P297'de Linux depo düzeniyle aynı davranış. D8'de ELECT 8 sütunlu klasörden kurulur.
- **H5 ExtraTrees `n_jobs=-1 → 1`.** `clf_params`/`reg_params` aynen korunur, yalnız `n_jobs` değişir. Ağaç tohumları `random_state`'ten önceden çekildiği için sonuç değişmez (Y10 ile aynı tür).
- **H6 aile-farkında bölme (yalnız `--bolme aile`).** Değerlendirme döngüsü depo `evaluate_selector`'ıdır. Üç ince müdahale var:
  - `Secici.fit` hedefi "tüm setler − historical" farkından bulur ve ailesini düşer;
  - ortak sıralamasında aile üyelerinin `target_dataset` satırları atılır;
  - `AileELECT._select_lodo` ve `_offline_haric`, ELECT LODO-kıyas modunun kopyasıdır; tek fark dışlama kümesidir (hedef + aile).
  - Tekil ailede depo yoluyla aynı seçimi verir (P4). Duman: letter katlaması lodo ≡ aile.
- **Depo içi döngüsel içe aktarma:** `algorithms.metaens_selector` `utils.evaluation`'dan önce içe aktarılır (`secici_kos.py` ile aynı sıra).
- **D8 klasörü** (`data/metaens_benchmark/intermediate_files_D8`) 8 sütunlu alt kümedir: skor CSV'leri, `models.txt`, `datasets.txt` ve `AP_full.xlsx`. `imp/X/y_wild` yoktur; ELECT bunları kendi "rebuild from score CSVs" yoluyla kurar. P5: 39/39 set bit-eşit.
- **ENS-z (E1):** bizim tanımımız (`tur1_secici.zs_ens`, v2). Taşan ya da sabit sütun o sette ensemble'a girmez. Depo `zscore` normalizasyonu COF'un float-maks taşmasında (breastw, thyroid) NaN üretip AP=0 yazıyor; o yol **kullanılmadı**.

## E2 bulgusu (kod/ortam, koşumdan önce): iş parçacığı sırası
`varyantlar/H00-sizinti/katlama_sarmal.py`, `havuz_ortak`'ı (numpy) `secici_kos`'un `setdefault(OMP/MKL/OPENBLAS=1)`'inden önce içe aktarıyor. `threadpoolctl` ölçümü: sarmal yolunda `openblas` **16** iş parçacığı, `tek_is_parcacigi.py` ile **1**. LODO koşumları (`secici_kos.py` doğrudan) 1 iş parçacığıyla koştu.
