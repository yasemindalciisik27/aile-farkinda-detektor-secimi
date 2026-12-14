# varyantlar/k5 — K5 ablasyonları ve R6 temiz zamanlama (plan: `hipotezler/K5-ablasyon-plani.md`)

## k5_ablasyon.py
- **`--ablasyon kol --kol-adi AD --uyeler a,b,... [--kahin-haric DeepSVDD] [--esit-ref VARYANT@KUYRUK]`:**
  - Sabit üye listeli z-ortalama. 14 üyede ENS-z ifadesi, aksi halde H04'ün `ens_skor`'u kullanılır.
  - Ek alanlar: `delta_ensz_*`, `delta_if_*`, `*_k13` (kâhin13), `ref_bit_esit`.
- **`--ablasyon plasebo`:**
  - C(14,4) = 1001 alt kümenin tamamı tek koşumda (`--cekilis N` = plan geri düşüşü).
  - Çıktı: `plasebo.csv`. `metrics.json`'da H04 alt kümesi değeri (`val_*`), plasebo medyanı, seed-düzeyi q ve `plasebo_h04_maks_fark` var.
  - `plasebo_maks_*` alanları kapı dışı (seçim etkisi).

**Kollar** (havuz_nb maliyet sırası: HBOS, IForest, LOF, KNN, ECOD, COPOD, LODA, PCA, CBLOF, SOD, DeepSVDD, OCSVM, DAGMM, COF):

| ad | üyeler |
|---|---|
| K5b-ic01 … ic14 | en ucuz k üye. Eşikler: 50 s = ic13, 20 s = ic11, 10 s = ic10 (= H04), 5 s = ic08, 2 s = ic07 |
| K5c-zhizli4 | IForest, HBOS, ECOD, PCA |
| K5d-ensz13 | DeepSVDD hariç 13 üye |
| K5d-h04k13 | H04 (kâhin13 sütunları için) |
| K5e-H04p-X | H04 + X (X ∈ DeepSVDD, OCSVM, DAGMM, COF) |

## r6_zamanlama.py (§R6)
- **`--kume-yaz`:** `sonuclar/r6_zamanlama/dosya_kumesi.json`. ENS-z yüklü maliyetine göre 5 eşit-frekanslı tabaka, tabaka başına 6 dosya; köprü census, ısınma dosyası. Koşumdan önce yazıldı.
- **`--asama duman|onucus|tam`:**
  - **Ölçüm düzeni:** tek süreç, tek iş parçacığı. rakip_kos ile aynı yapılandırma (set_seed, model_kur/DAGMM, seed 1 tekrarsız). Isınma, karışık sıra (rng 20261028). fit ve skor ayrı; duvar ve CPU.
  - **Geçerlilik:** P1 (havuz_nb skorlarıyla eşitlik), P4 (başka venv python / duvar-CPU oranı), P6 (termal KRİTİK). Geçersiz tekrar sonda yeniden ölçülür.
  - **Yalnız tam aşamada:**
    - P2 (CV), P3 (census köprüsü), P5 (seed 2).
    - Kol maliyetleri (§R6-3): doğrudan tabakalı kestirici + 10 000 bootstrap GA; kalibre kestirici k_d.
    - K3 kategorisi: teyit / kısmi / teyit edilmedi.
  - **Çıktılar:** `sonuclar/r6_zamanlama/{detektor_dosya_sure.csv, kol_maliyet.csv, sisme_katsayilari.csv, kapilar.json, ozet.json}`.
- **Bilinen yaklaşıklık:** MetaEns test-zamanı seçim adımı, 40 küçük eğitim dosyasıyla fit edilmiş bir modelle ölçülür ("yaklaşık").
