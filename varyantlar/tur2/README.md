# varyantlar/tur2 — tur-2 kolları (K4b, 2026-10-28)

`tur2_secici.py --yontem {H04, H05, H06, ENS-z, SabitIF, R1-skor, R1-sira}`. Kartlar: `hipotezler/H04–H06.md`, `SIRALAMA-tur2.md`.

| kol | ebeveynden (ENS-z) farkı, tek cümle | kart |
|---|---|---|
| H04 | Üye listesinden fit süresi > 10 s/dosya olan 4 detektör (COF, DAGMM, OCSVM, DeepSVDD) çıkar; 10 üyeli z-ortalama | H04 |
| H05 | Eşit 14'lü ortalama yerine, eğitim aileleriyle Caruana açgözlü ileri seçimle bulunan tek global ağırlıklı çoklu-küme (K ya da ENS-z yuvası iç aile-LODO ile) | H05 |
| H06 | ρ_IF < τ ise SabitIF (IForest), değilse ENS-z; τ iç aile-LODO ile | H06 |
| ENS-z, SabitIF, R1-skor, R1-sira | Referans: tur-1 koduyla aynı koşum. Tam katlamada tur-1 koşumuyla bit-eşitlik assert'i (`--tur1-kuyruk`) | — |

```bash
env/.venv/Scripts/python.exe varyantlar/tur2/tur2_secici.py --yontem H05 --seed 1 --hedef aucpr \
    --skor-indeksi sonuclar/havuz_nb/skor_indeksi.json --det-sayisi 14 --out {RUN_DIR}/metrics.json   # [--katlama-siniri 3]
```

**Yeni alanlar:**
- **H04:** `val_uye_sayisi`.
- **H05:** `val_ensz_yuva_orani`, `val_K_ort`, `val_etkin_uye`, `val_iyimserlik`, `val_iyimserlik_ensz`, `val_destek_jaccard`, `val_ort_agirlik_COF_DAGMM`.
- **H06:** `val_hedge_orani` (IForest'e geçiş), `val_tau_uc_orani`, `val_tavan_anahtarlama`, `val_tavan_kazanc_payi`.
- **Hepsi:**
  - Maliyet: `val_secim_maliyeti(_fitinf)_sn`, `val_maliyet_kat_ENSz(_fitinf)`.
  - Kâhin açığı ve referans değerleri: `val_closed_gap_IF`, `val_ensz_hedef`, `val_sabitif_hedef`.
  - Veri tipi kırılımı: `val_<metrik>_{Classical,CV,NLP}`.
  - Kısmi koşum: `kismi_katlama`.
- `None` değerli `val_*` alanları yazılmaz (beklenti kontrolü `float(None)`'da düşmesin).
- **Katlama kaydı:** `katlama_kaydi.json` — H05'te ağırlıklar, K ve iyimserlik; H06'da τ.

**Doğrulamalar (2026-10-28):**
- `hizli_perf`, sklearn ile en fazla 2e-14 farklı (3000 rastgele ve bağlı skor vakası).
- Referans kollar tur-1 ile bit-eşit (seed 1, havuz_nb, 8 kol × hedef; ADBench'te ENS-z).
- tur-1 kollarının `val_*` değerleri değişmedi.
- Dumanlar (`runs/*_{H04,H05,H06}_{pr,roc}_nbduman_fg_s1`) rc=0.
