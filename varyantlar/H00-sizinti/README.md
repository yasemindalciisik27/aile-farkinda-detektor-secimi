# varyantlar/H00-sizinti — dış-döngü bölmesi sızıntı ölçümü (kart: hipotezler/H00.md)

**Ebeveynden farkı:** yalnız aile eşlemesi değişir. Aile-LODO-48 yerine iki şema kullanılır:
- `loo_dosya`: 121 katlama, aile[d] = d.
- `loo_birim`: 57 katlama, aile[d] = ADBench-57 birimi.

Öğrenici, HP, havuz, seed ve metrik aynı kalır.

`katlama_sarmal.py`, `havuz_ortak.aileler()`'in `family` sütununu çalışma anında yamalar, sonra hedef betiğin `main()`'ini aynı argümanlarla çağırır:
- `--betik secici` → `scripts/secici_kos.py` (SBD = R1-sira, ELECT, MetaOD)
- `--betik tur1` → `varyantlar/tur1/tur1_secici.py` (R1-skor)

## Nasıl koşulur
```bash
env/.venv/Scripts/python.exe varyantlar/H00-sizinti/katlama_sarmal.py --sema loo_dosya --betik secici -- \
    --secici ELECT --seed 1 --hedef aucpr --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json --det-sayisi 14 --out {RUN_DIR}/metrics.json
```
- **Şişme:** ebeveyniyle seed-eşleştirilmiş fark. Örnek: `H00-ELECT-LOOd_pr_nb − ELECT_pr_nb`.
  - Komut: `leaderboard.py --metrik val_aucpr --baseline ELECT_pr_nb`.
- **Ek alanlar:**
  - `val_ezber_orani`: seçimin, aynı birincil ailedeki bir kardeşin o seed'deki kâhin detektörüyle aynı olduğu dosya oranı.
  - `n_ezber_aday`
  - `katlama_semasi`
  - ortam.json içinde `aile_semasi`

## Kuyruklar
- **`tur1-nb`:** R1-sira, R1-skor ve ELECT × {LOOd, LOOb} × {aucpr, aucroc} × seed 1–5. Aşama 2 bunlara ek olarak `H00-MetaOD-LOOd_pr_nb_onucus` satırını içerir: seed 1, 10 katlama, katlama başına süre ölçümü.
- **`tur1-nb-h00-metaod`:** MetaOD LOOd (8 dilim) ve LOOb (4 dilim) × seed 1–5, hedef aucpr. Kart budur; bütçe tavanı 36 CPU-sa.
- **`tur1-nb-h00-metaod-k1`:** kartın **K1** kuralı tetiklenirse kullanılır. Ön-uçuştan kestirilen H00 toplamı > 36 CPU-sa ise MetaOD LOOd yalnız seed 1–3'te koşar; LOOb'ye MetaOD girmez, orada yalnız ELECT ve SBD kalır. Bu da bütçeyi aşarsa MetaOD kolu durur.
  - Seçim şefindir. Ölçü: aşama 2'deki `egitim_sure_sn / n_katlama` × (121 × 5 + 57 × 5).
- **Hedef aucroc:** MetaOD-LOO için yalnız aucpr koşulur (kart: "Hedef aucpr"). Ucuz kollar (SBD, R1-skor, ELECT) iki hedefte de koşar.

## Doğrulama (foreground duman, 2026-10-28)
- SBD loo_dosya: 121 katlama. R1-skor loo_birim: 57 katlama.
- 3-katlama dumanları rc=0: `runs/*_H00-{R1-sira-LOOd,R1-skor-LOOb,ELECT-LOOd,MetaOD-LOOd}_pr_abduman_s1`.
