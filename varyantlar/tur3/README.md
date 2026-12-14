# varyantlar/tur3 — H07 (AOM birleştirme) ve sabit-kol değerlendiricisi (2026-10-28)

`tur3_secici.py --yontem {H07, H04, ENS-z, SabitIF}`. Kart: `hipotezler/H07.md`.

| kol | ebeveynden (H04) farkı | not |
|---|---|---|
| H07 | Aynı 10 üye; eşit ortalama yerine AOM: 5 kova × 2, round-robin (kartta sabit), kova içi max, kovalar arası ortalama | `--n-kova 10` → H04 ile bit-eşit (K4 birim testi), `--n-kova 1` → üyelerin max'ı |
| H04, ENS-z, SabitIF (`_t3`) | referans; tur2_secici ile | `--tur2-kuyruk` → tur-2 koşumuyla bit-eşitlik assert'i |

```bash
env/.venv/Scripts/python.exe varyantlar/tur3/tur3_secici.py --yontem H07 --seed 1 --hedef aucpr \
    --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json --det-sayisi 14 --out {RUN_DIR}/metrics.json   # [--katlama-siniri 3]
```

- **`sabit_kol(...)`:** eğitimsiz, sabit üyeli z-ensemble kollarının ortak değerlendiricisi. H04 ile aynı maskeleme, ölçüm (sklearn), maliyet ve metrik kodunu kullanır. K5 ablasyonları da bunu kullanıyor.
- **Doğrulamalar (2026-10-28):**
  - `n_kova=10`, tur-2 H04 (pr ve roc, seed 1) ile dosya düzeyinde bit-eşit.
  - `n_kova=1`, bağımsız hesaplanan max ile aynı.
  - Referanslar tur-2 ile bit-eşit.
  - Dumanlar rc=0.
