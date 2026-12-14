# varyantlar/tur1 — tur-1 seçici kolları (K4, 2026-10-28)

`tur1_secici.py --yontem {R1-skor, ENS-z, ENS-sira, H01, H02, H03}`. R1-sira, MetaOD, ELECT ve MetaEns `scripts/secici_kos.py` ile koşar (seçim kodu değişmedi). H00 için `../H00-sizinti/`.

| Kol | Ebeveynden farkı (tek cümle) | Kart |
|---|---|---|
| R1-skor | R1-sira'nın ortalama-sıra kuralı yerine dosya-ağırlıklı ortalama skor (referans, ebeveyn) | SIRALAMA §0 |
| ENS-z / ENS-sira | Seçim yok: havuzun z-skor / sıra ortalaması (referans; hedeften bağımsız, iki hedef için de koşulur) | SIRALAMA §0 |
| H01 | R1-skor seçimine, `uyum_ort < τ` ise ENS-z'ye geçen tek parametreli kapı eklenir (τ iç aile-LODO, 11 nokta) | H01 |
| H02 | Global seçim yerine detektör başına ridge (log n, log d + 24 landmarker; α ∈ {0.1, 1, 10, 100, 1000, ∞}, iç aile-LODO) | H02 |
| H03 | Ortalama regret yerine CVaR_0.8 regret'i en küçük tek detektör | H03 |

## Nasıl koşulur
```bash
env/.venv/Scripts/python.exe varyantlar/tur1/tur1_secici.py --yontem H01 --seed 1 --hedef aucpr \
    --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json --det-sayisi 14 --out {RUN_DIR}/metrics.json   # [--katlama-siniri 3] duman
```
Tam koşumlar `kuyruk/tur1-nb.jsonl` (ana, tekrarsız havuz) ve `kuyruk/tur1-adbench.jsonl` (duyarlılık) içinde. Kuyruk satırlarında `_pr` ya da `_roc` hedefi, `_nb` ya da `_ab` havuzu gösterir; `_duman` aşama 1, `_onucus` aşama 2 demektir.

## Ortak tanımlar (secici_metrik.py, bütün kollarda aynı)
- **Kapsam:** 121 dosya / 57 birim. `kapsam_hatasi = 0` olmalı. Y9 maskesi: maskeli detektör yalnız o dosyada aday olamaz.
- **Kâhin D4:** `<havuz>/birim_matrisi.csv`, hücre = seed ortalaması, birim başına maks. Bundan türeyenler: `val_regretD4_*`, `val_kuyruk10_*`, `val_kuyruk5_*`.
- **Kapatılan açık:** `val_closed_gap_R1s`. R1-skor her katlamada aynı eğitim dosyalarıyla, koşum içinde yeniden hesaplanır.
- **`val_hedef`:** hedef metrik. Beklenti dosyaları bunu okur.
- **İkincil metrikler:** `val_secim_maliyeti_sn` (dosya_matrisi fit_sn; çıkarım dahil değil), `val_farkli_secim_sayisi`, `val_secim_entropi`.
- **H01'e özgü:** `val_hedge_orani`, `val_kapsama`, `val_tau_uc_orani` (K3), `val_tavan_anahtarlama`, `val_tavan_kazanc_payi`.
- **H02'ye özgü:** `val_alpha_inf_orani` (K2), `val_alpha_inf_r1s_ayni_orani`.
- **H03'e özgü:** `val_ayni_secim_orani_R1s` (K3).
- **Katlama kayıtları:** `katlama_kaydi.json` (τ/α/seçim), `secimler.csv` (dosya başına seçim, hedge, R1-skor ve ENS-z değeri).

## Etiket kullanımı (assert'li)
- Landmarker'lar ve ensemble skorları yalnız test skorlarından (`npz` `__skor`) hesaplanır.
- `EtiketsizNPZ` sarmalayıcısı `__y` anahtarına erişimde `AssertionError` verir.
- `landmarker(cols)` imzası etiket almaz (modül düzeyinde `inspect` assert'i).
- Etiketler yalnız eğitim dosyalarının puan matrisinde (seçim, τ, α) ve dış değerlendirmede kullanılır. Anomali oranı ve CV/NLP bayrağı öznitelik değildir.

## Doğrulamalar (foreground duman, 2026-10-28)
- **Landmarker:** 5 seed ortalaması `sonuclar/hata_analizi/g_landmarker_ozellikleri.csv` ile en fazla 5e-6 farklı (CSV yuvarlaması); sütun sırası aynı.
- **Kollar:** bütün kollar × 2 hedef, 3 katlama: rc=0 (`runs/*_{R1-skor,ENS-z,ENS-sira,H01,H02,H03}_{pr,roc}_abduman_s1`).

## Kartla uygulama arasındaki farklar (bilerek; kart üstü değişmedi)
- **H02 öznitelik sayısı:** kart "hata_kirilim.py'deki 23 öznitelik" diyor. Bu tanım 24 sütun üretiyor: 16 dağılım + 6 ikili uyum + `uyum_ort` + `ust5_jaccard_ort`. Aynı CSV K3.5'te de "23" diye anılmıştı. Kart "tanımın aynısı" dediği için 24 sütun alındı; log n ve log d ile toplam **26 öznitelik**. `uyum_ort` 6 ikili uyumun doğrusal birleşimi olduğundan ridge için bilgi eklemez.
- **H02 α=∞ ve R1-skor:** kart ikisini "birebir aynı" sayıyor. Ancak kartın uygulama notuna göre NaN hücreler regresyondan çıkarılıyor; R1-skor'da ise maskeli hücre 0 sayılıyor. Eğitimde maskeli hücre (DAGMM/CBLOF) bulunan katlamada iki kural farklı seçim yapabilir. Ölçüm `val_alpha_inf_r1s_ayni_orani` alanında.
- **H01 τ uçları:** kartın "hep ebeveyn / hep ENS-z" denkliğini birebir sağlamak için %0 ve %100 noktaları −∞ ve +∞ olarak uygulandı.
- **H01 eşitlik kuralı:** eşitlikte küçük τ seçilir (daha az hedge).
- **H02 eşitlik kuralı:** eşitlikte büyük α seçilir (daha çok büzülme).

## v2 düzeltmesi (2026-10-28 ~11:00; arıza kaydı `gunluk/deney-gunlugu.md`)
**Sorun:** pyod COF, çok tekrarlı satırlı dosyalarda (11_donors, 33_skin, 23_mammography) skor olarak float maksimumu (1.797e308) üretiyor. Değer sonlu olduğu için Y9 maskesine girmiyordu, ama:
- ENS-z'nin z-standardizasyonu taşıyor ve skor NaN oluyordu; bu dosyalar düşüyordu.
- H01'in iç-LODO τ seçiminde NaN puanlı τ, `np.argmax` tarafından seçiliyordu.

**Düzeltme:**
- `zs_ens`: mean ya da std sonlu değilse, ya da std = 0 ise o detektör o dosyada ENS-z'ye girmiyor.
- ENS ve iç-LODO puanlarına sonluluk assert'leri eklendi.
- ortam.json'a `ensz_dislanan` alanı eklendi.

**Regresyon:**
- R1-skor, ENS-sira, H02 ve H03 dosya düzeyinde bit-eşit.
- ENS-z yalnız düşen dosyalarda değişti.
- Landmarker `zs` tanımı değişmedi (hata_kirilim ile birebir).
- **Geçersiz kuyruklar:** `tur1-adbench` ve `tur1-nb`. Geçerli olanlar `tur1-adbench-v2` ve `tur1-nb-v2`.

## v3 (2026-10-28 ~12:30): SabitIF kolu ve kısmi koşum işareti
- **`--yontem SabitIF`:** her dosyada IForest kullanır, eğitim ve etiket yoktur. Maskeli IForest çıkarsa assert ile düşer.
  - Gerekçe: literatürün "tek varsayılan detektör" referansı (İNCELE #2, kullanıcı onayı).
  - Seed 1 tam koşumu havuzdaki IForest ortalamasıyla birebir aynı.
- **`metrics.json` yeni alanları:** `kismi_katlama` (true = duman ya da süre ölçümü; karar ve kanıt için kullanılmaz), `n_katlama_degerlendirilen`, `n_dosya_degerlendirilen`.
- **Regresyon:** diğer kollar v2 ile seçim ve val_* düzeyinde bit-eşit.
